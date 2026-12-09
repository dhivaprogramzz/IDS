
"""
train_models.py

Model training utilities for the IDS2025 project.

Models:
1. Random Forest
2. XGBoost
3. LightGBM
4. Soft Voting Ensemble

Important:
- All models receive the same 50 selected features.
- Feature order is preserved.
- LightGBM may internally convert spaces to underscores.
- The schema checker accounts for this LightGBM behavior.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# ============================================================
# 1. CONSTANTS
# ============================================================

EXPECTED_FEATURE_COUNT = 50


# ============================================================
# 2. MODEL INPUT VALIDATION
# ============================================================

def prepare_model_input(X):
    """
    Validate model input.

    The original feature names are preserved.
    No spaces are replaced with underscores here.
    """

    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "Model input X must be a pandas DataFrame."
        )

    X = X.copy()

    # Check feature count
    if X.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, "
            f"but received {X.shape[1]}."
        )

    # Check duplicate columns
    if X.columns.duplicated().any():

        duplicated = X.columns[
            X.columns.duplicated()
        ].tolist()

        raise ValueError(
            f"Duplicate feature names detected: "
            f"{duplicated}"
        )

    # Check missing values
    if X.isnull().any().any():

        missing_columns = X.columns[
            X.isnull().any()
        ].tolist()

        raise ValueError(
            "Missing values detected in model input: "
            f"{missing_columns}"
        )

    # Check infinite values
    numeric_values = X.select_dtypes(
        include=[np.number]
    )

    if np.isinf(
        numeric_values.to_numpy()
    ).any():

        raise ValueError(
            "Infinite values detected in model input."
        )

    # Check non-numeric columns
    non_numeric_columns = X.select_dtypes(
        exclude=[np.number]
    ).columns.tolist()

    if non_numeric_columns:

        raise TypeError(
            "Non-numeric columns detected: "
            f"{non_numeric_columns}"
        )

    return X


# ============================================================
# 3. RANDOM FOREST
# ============================================================

def train_random_forest(
    X_train,
    y_train,
    random_state=42
):
    """
    Train Random Forest classifier.
    """

    X_train = prepare_model_input(X_train)

    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced"
    )

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Random Forest training completed "
        f"in {training_time:.4f} seconds."
    )

    return model


# ============================================================
# 4. XGBOOST
# ============================================================

def train_xgboost(
    X_train,
    y_train,
    random_state=42
):
    """
    Train XGBoost classifier.
    """

    X_train = prepare_model_input(X_train)

    print("\nTraining XGBoost...")

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        eval_metric="mlogloss",
        n_jobs=-1
    )

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    print(
        f"XGBoost training completed "
        f"in {training_time:.4f} seconds."
    )

    return model


# ============================================================
# 5. LIGHTGBM
# ============================================================

def train_lightgbm(
    X_train,
    y_train,
    random_state=42
):
    """
    Train LightGBM classifier.

    IMPORTANT:
    The original DataFrame column names are passed to LightGBM.

    LightGBM may internally store names such as:

        Source Port

    as:

        Source_Port

    This is handled by verify_estimator_schemas().
    """

    X_train = prepare_model_input(X_train)

    print("\nTraining LightGBM...")

    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1
    )

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    print(
        f"LightGBM training completed "
        f"in {training_time:.4f} seconds."
    )

    return model


# ============================================================
# 6. FEATURE SCHEMA VERIFICATION
# ============================================================

def verify_estimator_schemas(
    estimators,
    expected_features
):
    """
    Verify that all estimators use the same 50 features
    in the same order.

    LightGBM automatically converts spaces to underscores
    in its stored feature names.

    Therefore:

        Source Port
        Source_Port

    are considered equivalent ONLY for schema checking.

    Feature order is still checked strictly.
    """

    expected_features = list(
        expected_features
    )

    print("\n" + "=" * 60)
    print("VERIFYING ESTIMATOR FEATURE SCHEMAS")
    print("=" * 60)

    # --------------------------------------------------------
    # Normalize feature names only for comparison
    # --------------------------------------------------------

    def normalize_feature_name(name):
        return str(name).replace(
            " ",
            "_"
        )

    normalized_expected = [
        normalize_feature_name(feature)
        for feature in expected_features
    ]

    # --------------------------------------------------------
    # Check every estimator
    # --------------------------------------------------------

    for name, estimator in estimators:

        print(
            f"\n{name}: "
            f"{type(estimator).__name__}"
        )

        # Check feature_names_in_
        if not hasattr(
            estimator,
            "feature_names_in_"
        ):
            raise ValueError(
                f"{name} does not contain "
                "feature_names_in_."
            )

        actual_features = list(
            estimator.feature_names_in_
        )

        print(
            f"Features: {len(actual_features)}"
        )

        # ----------------------------------------------------
        # Check feature count
        # ----------------------------------------------------

        if len(actual_features) != len(
            expected_features
        ):

            raise ValueError(
                f"Feature count mismatch in {name}. "
                f"Expected {len(expected_features)}, "
                f"got {len(actual_features)}."
            )

        # ----------------------------------------------------
        # Normalize actual names
        # ----------------------------------------------------

        normalized_actual = [
            normalize_feature_name(feature)
            for feature in actual_features
        ]

        # ----------------------------------------------------
        # Compare names AND order
        # ----------------------------------------------------

        if normalized_actual != normalized_expected:

            print("\nExpected features:")

            for i, feature in enumerate(
                expected_features,
                start=1
            ):
                print(
                    f"{i:02d}. {feature}"
                )

            print(
                f"\nActual features for {name}:"
            )

            for i, feature in enumerate(
                actual_features,
                start=1
            ):
                print(
                    f"{i:02d}. {feature}"
                )

            differences = []

            for index, (
                expected,
                actual
            ) in enumerate(
                zip(
                    normalized_expected,
                    normalized_actual
                ),
                start=1
            ):

                if expected != actual:

                    differences.append(
                        f"Position {index}: "
                        f"expected '{expected}', "
                        f"got '{actual}'"
                    )

            raise ValueError(
                f"\nFeature schema mismatch "
                f"in {name}.\n"
                + "\n".join(differences)
            )

        # ----------------------------------------------------
        # LightGBM information
        # ----------------------------------------------------

        if name == "lgb":

            print(
                "LightGBM feature-name normalization "
                "detected."
            )

            print(
                "Spaces and underscores are treated "
                "as equivalent for schema checking."
            )

        print(
            "Feature schema: VERIFIED"
        )

    print(
        "\nAll estimator schemas match."
    )

    print("=" * 60)


# ============================================================
# 7. VOTING ENSEMBLE
# ============================================================

def train_voting_ensemble(
    estimators,
    X_train,
    y_train
):
    """
    Train a soft Voting Ensemble.

    The individual estimators are verified before the
    ensemble is created.
    """

    X_train = prepare_model_input(
        X_train
    )

    expected_features = list(
        X_train.columns
    )

    # --------------------------------------------------------
    # Verify RF, XGBoost and LightGBM
    # --------------------------------------------------------

    verify_estimator_schemas(
        estimators,
        expected_features
    )

    print(
        "\nTraining Voting Ensemble..."
    )

    ensemble = VotingClassifier(
        estimators=estimators,
        voting="soft",
        n_jobs=1
    )

    start_time = time.perf_counter()

    ensemble.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    print(
        "Voting Ensemble training completed "
        f"in {training_time:.4f} seconds."
    )

    # --------------------------------------------------------
    # Verify ensemble schema
    # --------------------------------------------------------

    if hasattr(
        ensemble,
        "feature_names_in_"
    ):

        ensemble_features = list(
            ensemble.feature_names_in_
        )

        normalized_ensemble = [
            str(feature).replace(
                " ",
                "_"
            )
            for feature in ensemble_features
        ]

        normalized_expected = [
            str(feature).replace(
                " ",
                "_"
            )
            for feature in expected_features
        ]

        if normalized_ensemble != (
            normalized_expected
        ):

            raise ValueError(
                "Voting Ensemble feature schema "
                "does not match training features."
            )

        print(
            "Voting Ensemble feature schema: VERIFIED"
        )

    return ensemble


# ============================================================
# 8. MODEL EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name="Model"
):
    """
    Evaluate a trained model.
    """

    X_test = prepare_model_input(
        X_test
    )

    print(
        f"\nEvaluating {model_name}..."
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    start_time = time.perf_counter()

    y_pred = model.predict(
        X_test
    )

    prediction_time = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision_macro = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    precision_weighted = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall_macro = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall_weighted = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        f"\n{model_name} Results"
    )

    print(
        f"Accuracy:           {accuracy:.4f}"
    )

    print(
        f"Precision Macro:    {precision_macro:.4f}"
    )

    print(
        f"Precision Weighted: {precision_weighted:.4f}"
    )

    print(
        f"Recall Macro:       {recall_macro:.4f}"
    )

    print(
        f"Recall Weighted:    {recall_weighted:.4f}"
    )

    print(
        f"F1 Macro:           {f1_macro:.4f}"
    )

    print(
        f"F1 Weighted:        {f1_weighted:.4f}"
    )

    print(
        f"Prediction Time:    "
        f"{prediction_time:.4f} seconds"
    )

    print(
        "\nClassification Report:"
    )

    print(report)

    return (
        {
            "model": model_name,
            "accuracy": float(
                accuracy
            ),
            "precision_macro": float(
                precision_macro
            ),
            "precision_weighted": float(
                precision_weighted
            ),
            "recall_macro": float(
                recall_macro
            ),
            "recall_weighted": float(
                recall_weighted
            ),
            "f1_macro": float(
                f1_macro
            ),
            "f1_weighted": float(
                f1_weighted
            ),
            "prediction_time_sec": float(
                prediction_time
            ),
            "confusion_matrix": cm.tolist(),
            "classification_report": report
        },
        y_pred,
        cm
    )


# ============================================================
# 9. FEATURE IMPORTANCE
# ============================================================

def get_feature_importance(
    model,
    feature_names
):
    """
    Return feature importance for models that support it.

    Supported:
        Random Forest
        XGBoost
        LightGBM

    VotingClassifier does not directly expose
    feature_importances_.
    """

    if not hasattr(
        model,
        "feature_importances_"
    ):
        return None

    importance = np.asarray(
        model.feature_importances_
    )

    feature_names = list(
        feature_names
    )

    if len(importance) != len(
        feature_names
    ):

        raise ValueError(
            "Feature importance length does not "
            "match feature count."
        )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return importance_df


# ============================================================
# 10. SAVE FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    model,
    feature_names,
    output_path
):
    """
    Save feature importance to CSV.
    """

    importance_df = get_feature_importance(
        model,
        feature_names
    )

    if importance_df is None:
        return None

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    importance_df.to_csv(
        output_path,
        index=False
    )

    return importance_df


# ============================================================
# 11. TRAIN ALL MODELS
# ============================================================

def train_all_models(
    X_train,
    y_train,
    random_state=42
):
    """
    Train:

        1. Random Forest
        2. XGBoost
        3. LightGBM
        4. Voting Ensemble

    All models use the same 50-feature DataFrame.
    """

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    X_train = prepare_model_input(
        X_train
    )

    print(
        "\n"
        + "=" * 60
    )

    print(
        "TRAINING ALL MODELS"
    )

    print(
        "=" * 60
    )

    print(
        f"Training rows: "
        f"{len(X_train)}"
    )

    print(
        f"Training features: "
        f"{X_train.shape[1]}"
    )

    # --------------------------------------------------------
    # Display feature schema
    # --------------------------------------------------------

    print(
        "\nFeature schema used by all models:"
    )

    for i, feature in enumerate(
        X_train.columns,
        start=1
    ):

        print(
            f"{i:02d}. {feature}"
        )

    # --------------------------------------------------------
    # Train Random Forest
    # --------------------------------------------------------

    rf = train_random_forest(
        X_train,
        y_train,
        random_state
    )

    # --------------------------------------------------------
    # Train XGBoost
    # --------------------------------------------------------

    xgb_model = train_xgboost(
        X_train,
        y_train,
        random_state
    )

    # --------------------------------------------------------
    # Train LightGBM
    # --------------------------------------------------------

    lgb_model = train_lightgbm(
        X_train,
        y_train,
        random_state
    )

    # --------------------------------------------------------
    # Create estimator list
    # --------------------------------------------------------

    estimators = [
        ("rf", rf),
        ("xgb", xgb_model),
        ("lgb", lgb_model)
    ]

    # --------------------------------------------------------
    # Verify individual models
    # --------------------------------------------------------

    verify_estimator_schemas(
        estimators,
        list(X_train.columns)
    )

    # --------------------------------------------------------
    # Train Voting Ensemble
    # --------------------------------------------------------

    ensemble = train_voting_ensemble(
        estimators,
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 60
    )

    print(
        "ALL MODELS TRAINED SUCCESSFULLY"
    )

    print(
        "=" * 60
    )

    return (
        rf,
        xgb_model,
        lgb_model,
        ensemble
    )

