"""Compare SHAP and LIME explanations and generate human-readable summaries."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import save_json


def compare_explanations(
    shap_summary: pd.DataFrame,
    lime_summary: pd.DataFrame,
    top_k: int = 5,
) -> dict:
    """Compare top-ranked SHAP and LIME features for the same prediction."""
    shap_top = shap_summary.head(top_k)["Feature"].tolist()
    lime_top = lime_summary.head(top_k)["Feature"].tolist()
    overlap = [feature for feature in shap_top if feature in lime_top]

    comparison_df = shap_summary.merge(
        lime_summary[["Feature", "LIME Weight", "Feature Condition"]],
        on="Feature",
        how="outer",
    )
    comparison_df["SHAP Rank"] = comparison_df["Feature"].map(
        {feature: rank for rank, feature in enumerate(shap_top, start=1)}
    )
    comparison_df["LIME Rank"] = comparison_df["Feature"].map(
        {feature: rank for rank, feature in enumerate(lime_top, start=1)}
    )
    comparison_df = comparison_df.sort_values(
        ["SHAP Rank", "LIME Rank"],
        na_position="last",
        ignore_index=True,
    )

    return {
        "top_k": top_k,
        "shap_top_features": shap_top,
        "lime_top_features": lime_top,
        "overlap_features": overlap,
        "overlap_count": len(overlap),
        "overlap_ratio": float(len(overlap) / top_k) if top_k else 0.0,
        "comparison_table": comparison_df,
    }


def validate_explanations_across_samples(
    sample_results: list[dict],
    top_k: int = 5,
) -> pd.DataFrame:
    """Measure feature-ranking overlap between SHAP and LIME across multiple samples."""
    rows = []
    for result in sample_results:
        comparison = compare_explanations(
            result["shap_summary"],
            result["lime_summary"],
            top_k=top_k,
        )
        rows.append({
            "sample_id": result["sample_id"],
            "test_index": result["test_index"],
            "actual_class": result["actual_class"],
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "top_k": top_k,
            "overlap_count": comparison["overlap_count"],
            "overlap_ratio": comparison["overlap_ratio"],
            "shap_top_features": ", ".join(comparison["shap_top_features"]),
            "lime_top_features": ", ".join(comparison["lime_top_features"]),
            "overlap_features": ", ".join(comparison["overlap_features"]),
        })

    return pd.DataFrame(rows)


def generate_human_readable_explanation(
    predicted_class: str,
    confidence: float,
    shap_summary: pd.DataFrame,
    top_n: int = 5,
) -> str:
    """Convert SHAP values into a plain-language explanation."""
    lines = [
        f"Prediction: {predicted_class}",
        f"Confidence: {confidence * 100:.1f}%",
        "",
        "The prediction was mainly influenced by:",
        "",
    ]

    top_features = shap_summary.head(top_n)
    strong_threshold = top_features["Absolute SHAP"].max() * 0.6 if not top_features.empty else 0.0

    for index, row in top_features.iterrows():
        direction = "toward" if row["SHAP Value"] >= 0 else "against"
        strength = "Strong contribution" if row["Absolute SHAP"] >= strong_threshold else "Contributed"
        lines.append(f"{index + 1}. {row['Feature']}")
        lines.append(f"   -> {strength} {direction} {predicted_class}")
        lines.append("")

    return "\n".join(lines).strip()


def save_comparison_outputs(
    comparison: dict,
    human_readable: str,
    output_dir: Path,
    sample_id: int,
):
    """Save comparison CSV/JSON and human-readable text for one sample."""
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison["comparison_table"].to_csv(
        output_dir / f"explanation_comparison_sample_{sample_id}.csv",
        index=False,
    )
    save_json({
        "sample_id": sample_id,
        "top_k": comparison["top_k"],
        "shap_top_features": comparison["shap_top_features"],
        "lime_top_features": comparison["lime_top_features"],
        "overlap_features": comparison["overlap_features"],
        "overlap_count": comparison["overlap_count"],
        "overlap_ratio": comparison["overlap_ratio"],
        "limitations": (
            "Feature ranking overlap is a consistency check between SHAP and LIME. "
            "It does not prove explanation correctness because the methods optimize "
            "different local surrogate objectives."
        ),
        "human_readable_explanation": human_readable,
    }, output_dir / f"explanation_comparison_sample_{sample_id}.json")

    (output_dir / f"human_readable_explanation_sample_{sample_id}.txt").write_text(
        human_readable,
        encoding="utf-8",
    )
