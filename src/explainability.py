"""Global SHAP explanations for the individual tree-based models."""

from pathlib import Path

import numpy as np
import pandas as pd
from src.plotting import plt
import shap


def get_shap_sample(X_train: pd.DataFrame, sample_size: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Return a reproducible representative sample from training data."""
    sample_count = min(int(sample_size), len(X_train))
    return X_train.sample(n=sample_count, random_state=random_state) if sample_count < len(X_train) else X_train.copy()


def explain_tree_model(model, X_sample: pd.DataFrame):
    """Compute TreeExplainer values without explaining the VotingClassifier."""
    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(X_sample)


def calculate_global_shap_importance(shap_values, feature_names) -> pd.DataFrame:
    """Aggregate binary or multiclass SHAP values to one score per feature."""
    values = shap_values.values if hasattr(shap_values, "values") else shap_values
    if isinstance(values, list):
        values = np.stack([np.asarray(item) for item in values], axis=-1)
    values = np.asarray(values)
    feature_count = len(feature_names)

    if values.ndim == 2:
        importance = np.mean(np.abs(values), axis=0)
    elif values.ndim == 3:
        if values.shape[1] == feature_count:
            importance = np.mean(np.abs(values), axis=(0, 2))
        elif values.shape[2] == feature_count:
            importance = np.mean(np.abs(values), axis=(0, 1))
        else:
            raise ValueError(f"Could not identify feature axis in SHAP output shape {values.shape}")
    else:
        raise ValueError(f"Unsupported SHAP output shape: {values.shape}")

    importance = pd.DataFrame({
        "Feature": list(feature_names),
        "Mean_Absolute_SHAP_Value": importance.astype(float),
    }).sort_values("Mean_Absolute_SHAP_Value", ascending=False, ignore_index=True)
    importance["Rank"] = np.arange(1, len(importance) + 1)
    return importance


def save_global_shap_results(
    importance: pd.DataFrame,
    output_prefix: Path,
    top_n: int = 20,
    plot_alias: Path | None = None,
):
    """Save the sorted global CSV and a readable top-feature bar plot."""
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(output_prefix.with_suffix(".csv"), index=False)
    plot_data = importance.head(min(top_n, len(importance))).sort_values("Mean_Absolute_SHAP_Value")
    plt.figure(figsize=(10, max(6, len(plot_data) * 0.3)))
    plt.barh(plot_data["Feature"], plot_data["Mean_Absolute_SHAP_Value"], color="#176b87")
    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("Feature")
    plt.title(f"Global SHAP Importance: {output_prefix.stem.replace('_global_shap', '')}")
    plt.tight_layout()
    plt.savefig(output_prefix.with_suffix(".png"), dpi=150, bbox_inches="tight")
    if plot_alias is not None:
        plt.savefig(plot_alias, dpi=150, bbox_inches="tight")
    plt.close()