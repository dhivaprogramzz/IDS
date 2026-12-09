"""Module 1 pipeline orchestrator

Usage: python main.py
"""
from pathlib import Path
import json
import sys

from src.data_loader import load_excel, inspect_dataset
from src.preprocessing import clean_data, prepare_features_and_target
from src.feature_selection import select_kbest_anova, evaluate_k_candidates
from src.train_models import (
    train_random_forest,
    train_xgboost,
    train_lightgbm,
    train_voting_ensemble
)
from src.evaluate_models import evaluate_model
from src.explainability import get_shap_sample, explain_tree_model, calculate_global_shap_importance, save_global_shap_results
from src.utils import save_pickle, save_json, ensure_dir

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import joblib
import numpy as np
import pandas as pd
from src.plotting import plt
import time


RANDOM_STATE = 42
TARGET_COLUMN = "newLabel"


def detect_target_column(df):
    candidates = ["newlabel", "label", "target", "class", "attack_type", "y"]
    normalized_columns = {str(column).strip().casefold(): column for column in df.columns}
    for candidate in candidates:
        if candidate in normalized_columns:
            return normalized_columns[candidate]
    raise KeyError("No obvious target column found. Please set TARGET_COLUMN in main.py to an existing column name.")


def main():
    project_root = Path(__file__).parent.resolve()
    dataset_path = project_root / "dataset" / "IDS2025.xlsx"

    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}. Place the original file there and re-run.")
        sys.exit(1)

    # prepare folders
    models_dir = project_root / "models"
    results_dir = project_root / "results"
    ensure_dir(models_dir)
    ensure_dir(results_dir)

    # 1. Load
    df = load_excel(dataset_path)

    # 2. Inspect
    summary = inspect_dataset(df)
    target_column = detect_target_column(df)
    (results_dir / "dataset_summary.json").write_text(json.dumps({
        "dataset_filename": str(dataset_path.name),
        "shape": summary["shape"],
        "dtypes": summary["dtypes"],
        "head": summary["head"],
        "null_counts": summary["null_counts"],
        "duplicate_rows": summary["duplicate_rows"],
        "infinite_values": summary["infinite_values"],
        "non_numeric_columns": summary["non_numeric_columns"],
        "target_column": target_column,
    }, default=str, indent=2))

    # 3. Clean
    df_clean = clean_data(df, target_column=target_column)
    removed_columns = [column for column in df.columns if column not in df_clean.columns]
    save_json({
        "removed_columns": removed_columns,
        "duplicate_rows_removed": int(summary["duplicate_rows"]),
        "constant_columns_removed": removed_columns,
    }, results_dir / "cleaning_summary.json")

    # 4. Prepare target/features
    X, y = prepare_features_and_target(df_clean, target_column)

    # record basic numbers (pre-imputation)
    (results_dir / "dataset_info.json").write_text(json.dumps({
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "target_column": target_column,
    }, indent=2))

    plt.figure(figsize=(10, 6))
    y.value_counts().plot(kind="bar", color="#176b87")
    plt.xlabel("Class")
    plt.ylabel("Samples")
    plt.title("Class Distribution")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(results_dir / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 5. Split (do this BEFORE any statistic-fitting like imputation)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y if len(y.unique()) > 1 else None
    )

    # Fit label encoder on training labels only and transform both sets
    label_encoder = LabelEncoder()
    label_encoder.fit(y_train)
    y_train = label_encoder.transform(y_train)
    y_test = label_encoder.transform(y_test)

    print("\nLabel encoding:")
    for encoded_value, class_name in enumerate(label_encoder.classes_):
        print(f"{encoded_value} -> {class_name}")

    # Save label encoder for later
    save_pickle(label_encoder, models_dir / "label_encoder.pkl")
    save_json({i: c for i, c in enumerate(label_encoder.classes_)}, models_dir / "label_mapping.json")

    # Save input feature order before any selection
    input_features = list(X.columns)
    save_json(input_features, models_dir / "input_features.json")

    # 6. Imputation: fit imputer ONLY on X_train numeric columns
    X_train_for_k = X_train.copy()
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) != X_train.shape[1]:
        non_numeric = [column for column in X_train.columns if column not in numeric_cols]
        raise TypeError(f"Non-numeric feature columns require explicit preprocessing: {non_numeric}")
    imputer = SimpleImputer(strategy="median")
    imputer.fit(X_train[numeric_cols])

    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[numeric_cols] = imputer.transform(X_train[numeric_cols])
    X_test[numeric_cols] = imputer.transform(X_test[numeric_cols])

    # persist imputer
    save_pickle(imputer, models_dir / "imputer.pkl")
    save_json(numeric_cols, models_dir / "imputer_features.json")


    # 7. ANOVA K selection: evaluate a few candidate K values using CV on training data only
    n_features = X_train.shape[1]
    candidate_k = [10, 20, 30, 40, 50]
    candidate_k = [k for k in candidate_k if k <= n_features]
    if not candidate_k:
        candidate_k = [min(30, n_features)]

    print(f"Evaluating K candidates: {candidate_k}")
    # Pass the pre-imputation training frame so each CV fold fits its own imputer.
    k_results = evaluate_k_candidates(
        X_train_for_k, pd.Series(y_train), candidate_k, cv=3, random_state=RANDOM_STATE
    )

    # save k selection results
    k_df = pd.DataFrame(k_results)
    k_df.to_csv(results_dir / "k_selection_results.csv", index=False)

    # plot K vs validation f1
    plt.figure(figsize=(8, 5))
    plt.errorbar(k_df['K'], k_df['mean_validation_f1'], yerr=k_df['std_validation_f1'], marker='o')
    plt.xlabel('Number of Selected Features (K)')
    plt.ylabel('Validation weighted F1')
    plt.title('K selection via CV on training data')
    plt.grid(True)
    plt.savefig(results_dir / 'k_selection.png', bbox_inches='tight')
    plt.close()

    # choose best K (highest mean_validation_f1, tie-breaker: smaller K)
    best_row = k_df.sort_values(['mean_validation_f1', 'K'], ascending=[False, True]).iloc[0]
    best_k = int(best_row['K'])
    print(f"Best K selected: {best_k} (mean val F1={best_row['mean_validation_f1']:.4f})")

    # 8. Final ANOVA selection fitted on full training set
    selector, selected = select_kbest_anova(X_train, y_train, k=best_k)
    selected_features = list(selected)
    save_pickle(selector, models_dir / "feature_selector.pkl")
    save_json(selected_features, models_dir / "selected_features.json")

    # keep only selected features for training
    X_train_sel = X_train[selected_features]
    X_test_sel = X_test[selected_features]

    # export feature scores and plot
    try:
        scores = selector.scores_
        pvalues = selector.pvalues_ if hasattr(selector, 'pvalues_') else [None] * len(scores)
        features_all = list(X_train.columns)
        fs_df = pd.DataFrame({
            'Feature': features_all,
            'ANOVA_Score': [float(s) if s is not None else None for s in scores],
            'PValue': [float(p) if p is not None else None for p in pvalues]
        })
        fs_df['Selected'] = fs_df['Feature'].isin(selected_features)
        fs_df['Rank'] = fs_df['ANOVA_Score'].rank(ascending=False, method='min')
        fs_df = fs_df.sort_values('ANOVA_Score', ascending=False)
        fs_df.to_csv(results_dir / 'feature_scores.csv', index=False)

        # plot top 20
        topn = min(20, len(fs_df))
        plt.figure(figsize=(10, 6))
        plt.barh(fs_df['Feature'].head(topn)[::-1], fs_df['ANOVA_Score'].head(topn)[::-1])
        plt.xlabel('ANOVA F-score')
        plt.title('Top features by ANOVA F-score')
        plt.tight_layout()
        plt.savefig(results_dir / 'feature_selection.png', bbox_inches='tight')
        plt.close()
    except Exception as exc:
        print('Warning: could not export feature scores/plot:', exc)

    # 7. Train Random Forest
    train_start = time.perf_counter()
    rf = train_random_forest(X_train_sel, y_train, random_state=RANDOM_STATE)
    rf_training_time = time.perf_counter() - train_start

    # 8. Train XGBoost
    train_start = time.perf_counter()
    xgb_model = train_xgboost(X_train_sel, y_train, random_state=RANDOM_STATE)
    xgb_training_time = time.perf_counter() - train_start

    # 9.Train LightGBM
    train_start = time.perf_counter()
    lgb_model = train_lightgbm(X_train_sel, y_train, random_state=RANDOM_STATE) #added
    lgb_training_time = time.perf_counter() - train_start

    # 9. Train Voting Ensemble
    estimators = [("rf", rf), ("xgb", xgb_model), ("lgb", lgb_model)] #added
    train_start = time.perf_counter()
    ensemble = train_voting_ensemble(estimators, X_train_sel, y_train)
    ensemble_training_time = time.perf_counter() - train_start

    # 10. Evaluate all models
    rf_metrics, rf_cm, rf_report = evaluate_model(rf, X_test_sel, y_test, results_dir / "random_forest", label_encoder, rf_training_time)
    xgb_metrics, xgb_cm, xgb_report = evaluate_model(xgb_model, X_test_sel, y_test, results_dir / "xgboost", label_encoder, xgb_training_time)
    lgb_metrics, lgb_cm, lgb_report = evaluate_model(lgb_model,X_test_sel,y_test,results_dir / "lightgbm",label_encoder,lgb_training_time) #added
    ens_metrics, ens_cm, ens_report = evaluate_model(ensemble, X_test_sel, y_test, results_dir / "ensemble", label_encoder, ensemble_training_time)

    # 11. Compare models (simple comparison)
    comparison = {
        "random_forest": rf_metrics,
        "xgboost": xgb_metrics,
        "lightgbm": lgb_metrics,
        "ensemble": ens_metrics,
    }
    comparison_df = pd.DataFrame(comparison).T.reset_index().rename(columns={"index": "Model"})
    comparison_df.to_csv(results_dir / "model_comparison.csv", index=False)
    (results_dir / "model_comparison.json").write_text(json.dumps(comparison, indent=2))

    # Select using weighted F1, macro F1, minority recall, macro recall,
    # macro precision, and latency as transparent tie-breakers.
    minority_recall = {}
    for model_name in comparison:
        per_class = pd.read_csv(results_dir / "per_class_metrics" / f"{model_name}_per_class.csv")
        infiltration = per_class[per_class["Class"].str.casefold() == "infiltration"]
        minority_recall[model_name] = float(infiltration["Recall"].iloc[0]) if not infiltration.empty else 0.0
    best_name = max(comparison, key=lambda name: (
        comparison[name]["f1_weighted"], comparison[name]["f1_macro"],
        minority_recall[name], comparison[name]["recall_macro"],
        comparison[name]["precision_macro"],
        -comparison[name]["prediction_time_sec"],
    ))
    save_json({
        "selected_model": best_name,
        "selection_priority": [
            "f1_weighted", "f1_macro", "infiltration_recall",
            "recall_macro", "precision_macro", "lower_prediction_time",
        ],
        "infiltration_recall": minority_recall,
        "metrics_considered": comparison,
    }, results_dir / "model_selection.json")
    best_model = {"random_forest": rf, "xgboost": xgb_model, "lightgbm": lgb_model, "ensemble": ensemble}[best_name]

    # 13. Save model and preprocessing objects
    joblib.dump(best_model, models_dir / "final_model.pkl")
    joblib.dump(selector, models_dir / "feature_selector.pkl")
    joblib.dump(label_encoder, models_dir / "label_encoder.pkl")

    # Explain only the individual tree models using selected training features.
    shap_sample = get_shap_sample(X_train_sel, sample_size=1000, random_state=RANDOM_STATE)
    shap_dir = results_dir
    for model_name, model in (("random_forest", rf), ("xgboost", xgb_model), ("lightgbm", lgb_model)):
        shap_values = explain_tree_model(model, shap_sample)
        importance = calculate_global_shap_importance(shap_values, selected_features)
        save_global_shap_results(
            importance,
            shap_dir / f"shap_{model_name}_feature_importance",
            plot_alias=shap_dir / f"shap_{model_name}_global.png",
        )
        print(f"\n{model_name.replace('_', ' ').title()} Top 10 Features:")
        for rank, row in importance.head(10).iterrows():
            print(f"{int(row['Rank'])}. {row['Feature']} - {row['Mean_Absolute_SHAP_Value']:.6f}")

    print("\n==============================")
    print("SHAP GLOBAL FEATURE IMPORTANCE")
    print("==============================")
    print(f"SHAP files saved in: {results_dir}")
    print(f"Completed. Best model: {best_name}. Artifacts saved in 'models/' and 'results/'")


if __name__ == "__main__":
    main()