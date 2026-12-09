"""Module 2 — Explainable AI pipeline.

Usage: python module2.py
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from src.artifact_loader import load_artifacts, get_tree_models, prepare_test_data
from src.shap_explainer import explain_local_shap, save_local_shap_plot
from src.lime_explainer import build_lime_explainer, explain_local_lime, save_lime_html
from src.explanation_comparison import (
    compare_explanations,
    validate_explanations_across_samples,
    generate_human_readable_explanation,
    save_comparison_outputs,
)
from src.utils import ensure_dir, save_json


RANDOM_STATE = 42
TOP_K = 5
VALIDATION_SAMPLE_COUNT = 8


def select_representative_samples(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    label_encoder,
    sample_count: int,
    random_state: int = RANDOM_STATE,
) -> list[int]:
    """Pick one sample per class when possible, then fill remaining slots."""
    rng = np.random.default_rng(random_state)
    class_names = list(label_encoder.classes_)
    selected = []

    for class_index, class_name in enumerate(class_names):
        class_positions = np.where(y_test == class_index)[0]
        if len(class_positions) == 0:
            continue
        selected.append(int(rng.choice(class_positions)))

    remaining = sample_count - len(selected)
    if remaining > 0:
        pool = [index for index in range(len(X_test)) if index not in selected]
        if pool:
            extra = rng.choice(pool, size=min(remaining, len(pool)), replace=False)
            selected.extend(int(index) for index in extra)

    return selected[:sample_count]


def explain_sample(
    sample_id: int,
    test_index: int,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    X_train: pd.DataFrame,
    artifacts: dict,
    tree_models: dict,
    output_dir: Path,
) -> dict:
    """Generate SHAP, LIME, comparison, and human-readable outputs for one sample."""
    label_encoder = artifacts["label_encoder"]
    model = artifacts["model"]
    class_names = [str(name) for name in label_encoder.classes_]

    sample = X_test.iloc[[test_index]]
    actual_class = class_names[int(y_test[test_index])]

    probabilities = model.predict_proba(sample)[0]
    predicted_class_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_class_index]
    confidence = float(probabilities[predicted_class_index])

    shap_summary, shap_details = explain_local_shap(
        sample=sample,
        tree_models=tree_models,
        feature_names=list(sample.columns),
        predicted_class_index=predicted_class_index,
    )
    shap_details["per_model"].to_csv(output_dir / f"shap_local_sample_{sample_id}.csv", index=False)
    save_local_shap_plot(
        shap_summary,
        output_dir / f"local_explanation_sample_{sample_id}.png",
        predicted_class_name=predicted_class,
    )
    save_json({
        "sample_id": sample_id,
        "test_index": test_index,
        "actual_class": actual_class,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "metadata": shap_details["metadata"],
        "features": shap_summary.to_dict(orient="records"),
    }, output_dir / f"local_explanation_sample_{sample_id}.json")

    lime_explainer = build_lime_explainer(X_train, class_names, random_state=RANDOM_STATE)
    lime_summary, lime_explanation = explain_local_lime(
        explainer=lime_explainer,
        sample=sample,
        predict_proba_fn=model.predict_proba,
        predicted_class_index=predicted_class_index,
        num_features=min(10, sample.shape[1]),
    )
    lime_summary.to_csv(output_dir / f"lime_local_sample_{sample_id}.csv", index=False)
    save_lime_html(lime_explanation, output_dir / f"lime_local_sample_{sample_id}.html")

    comparison = compare_explanations(shap_summary, lime_summary, top_k=TOP_K)
    human_readable = generate_human_readable_explanation(
        predicted_class=predicted_class,
        confidence=confidence,
        shap_summary=shap_summary,
        top_n=TOP_K,
    )
    save_comparison_outputs(comparison, human_readable, output_dir, sample_id)

    print(f"\nSample {sample_id} (test index {test_index})")
    print(f"Actual: {actual_class} | Predicted: {predicted_class} | Confidence: {confidence * 100:.2f}%")
    print("SHAP top features:", ", ".join(comparison["shap_top_features"]))
    print("LIME top features:", ", ".join(comparison["lime_top_features"]))
    print("Overlap:", ", ".join(comparison["overlap_features"]) or "None")
    print(human_readable)

    return {
        "sample_id": sample_id,
        "test_index": test_index,
        "actual_class": actual_class,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "shap_summary": shap_summary,
        "lime_summary": lime_summary,
        "comparison": comparison,
        "human_readable": human_readable,
    }


def main():
    project_root = Path(__file__).parent.resolve()
    output_dir = project_root / "results" / "shap"
    ensure_dir(output_dir)

    try:
        artifacts = load_artifacts(project_root)
    except FileNotFoundError as exc:
        print(exc)
        print("Run Module 1 first: python main.py")
        sys.exit(1)

    X_train, y_train, X_test, y_test = prepare_test_data(project_root, artifacts)
    tree_models = get_tree_models(artifacts["model"])
    label_encoder = artifacts["label_encoder"]

    sample_indices = select_representative_samples(
        X_test,
        y_test,
        label_encoder,
        sample_count=VALIDATION_SAMPLE_COUNT,
        random_state=RANDOM_STATE,
    )

    sample_results = []
    for sample_id, test_index in enumerate(sample_indices, start=1):
        sample_results.append(
            explain_sample(
                sample_id=sample_id,
                test_index=test_index,
                X_test=X_test,
                y_test=y_test,
                X_train=X_train,
                artifacts=artifacts,
                tree_models=tree_models,
                output_dir=output_dir,
            )
        )

    validation_df = validate_explanations_across_samples(sample_results, top_k=TOP_K)
    validation_df.to_csv(output_dir / "explanation_agreement_summary.csv", index=False)
    save_json({
        "metric_name": "Feature Ranking Overlap",
        "top_k": TOP_K,
        "sample_count": len(sample_results),
        "mean_overlap_count": float(validation_df["overlap_count"].mean()),
        "mean_overlap_ratio": float(validation_df["overlap_ratio"].mean()),
        "limitations": (
            "This agreement score only measures whether SHAP and LIME rank similar "
            "features among the top contributors. It is not a ground-truth validation "
            "of explanation correctness."
        ),
        "samples": validation_df.to_dict(orient="records"),
    }, output_dir / "explanation_agreement_summary.json")

    print(f"Mean top-{TOP_K} feature overlap: {validation_df['overlap_ratio'].mean():.2f}")


if __name__ == "__main__":
    main()
