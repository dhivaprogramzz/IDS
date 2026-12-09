"""Local SHAP explanations for individual predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
import shap

from src.plotting import plt


def _class_shap_values(
    shap_values,
    class_index: int,
    feature_count: int
) -> np.ndarray:
    """
    Extract SHAP contributions for one class
    from multiclass TreeExplainer output.
    """

    values = (
        shap_values.values
        if hasattr(shap_values, "values")
        else shap_values
    )

    # Older SHAP versions may return a list
    if isinstance(values, list):
        return np.asarray(values[class_index])

    values = np.asarray(values)

    # Binary / single-output case
    if values.ndim == 2:
        return values

    # Multiclass case
    if values.ndim == 3:

        # Shape:
        # samples x features x classes
        if values.shape[1] == feature_count:
            return values[:, :, class_index]

        # Shape:
        # samples x classes x features
        if values.shape[2] == feature_count:
            return values[:, class_index, :]

    raise ValueError(
        f"Unsupported SHAP output shape: {values.shape}"
    )


def explain_local_shap(
    sample: pd.DataFrame,
    tree_models: dict,
    feature_names: list[str],
    predicted_class_index: int,
) -> tuple[pd.DataFrame, dict]:
    """
    Explain one sample using every underlying tree model.

    For the three-model ensemble:
        Random Forest
        XGBoost
        LightGBM

    SHAP values from the individual models are averaged
    to produce the final local explanation.
    """

    per_model = {}

    class_values = []

    for model_name, model in tree_models.items():

        # TreeExplainer supports:
        # Random Forest
        # XGBoost
        # LightGBM
        explainer = shap.TreeExplainer(model)

        shap_values = explainer.shap_values(sample)

        class_shap = _class_shap_values(
            shap_values,
            predicted_class_index,
            len(feature_names)
        )

        # One sample -> remove sample dimension
        if class_shap.ndim == 2:
            class_shap = class_shap[0]

        class_shap = class_shap.astype(float)

        per_model[model_name] = class_shap

        class_values.append(class_shap)

    if not class_values:
        raise ValueError(
            "No tree models were found for SHAP explanation."
        )

    # ---------------------------------------------------------
    # Average SHAP values from RF + XGBoost + LightGBM
    # ---------------------------------------------------------

    mean_shap = np.mean(
        np.vstack(class_values),
        axis=0
    )

    sample_values = (
        sample.iloc[0]
        .to_numpy(dtype=float)
    )

    # ---------------------------------------------------------
    # Detailed per-model SHAP dataframe
    # ---------------------------------------------------------

    rows = []

    for model_name, values in per_model.items():

        for feature_name, feature_value, shap_value in zip(
            feature_names,
            sample_values,
            values
        ):

            rows.append({
                "Model": model_name,
                "Feature": feature_name,
                "Feature Value": float(feature_value),
                "SHAP Value": float(shap_value),
                "Absolute SHAP": float(abs(shap_value)),
                "Contribution": (
                    "Supports prediction"
                    if shap_value >= 0
                    else "Opposes prediction"
                ),
            })

    per_model_df = pd.DataFrame(rows)

    # ---------------------------------------------------------
    # Combined explanation
    # ---------------------------------------------------------

    summary = pd.DataFrame({
        "Feature": feature_names,
        "Feature Value": sample_values,
        "SHAP Value": mean_shap,
        "Absolute SHAP": np.abs(mean_shap),
    })

    summary["Contribution"] = np.where(
        summary["SHAP Value"] >= 0,
        "Supports prediction",
        "Opposes prediction",
    )

    # Highest absolute SHAP contribution first
    summary = summary.sort_values(
        "Absolute SHAP",
        ascending=False,
        ignore_index=True
    )

    summary["Rank"] = np.arange(
        1,
        len(summary) + 1
    )

    # ---------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------

    metadata = {
        "model": (
            "Random Forest, XGBoost and LightGBM "
            "base models; mean SHAP used for "
            "local explanation"
        ),
        "predicted_class_index": int(
            predicted_class_index
        ),
        "base_models": list(
            tree_models.keys()
        ),
        "aggregation": "mean",
    }

    return summary, {
        "per_model": per_model_df,
        "metadata": metadata,
    }


def save_local_shap_plot(
    summary: pd.DataFrame,
    output_path: Path,
    predicted_class_name: str,
    top_n: int = 15,
):
    """Save a horizontal bar chart for top local SHAP features."""

    plot_data = (
        summary
        .head(top_n)
        .sort_values("SHAP Value")
    )

    colors = [
        "#d1495b"
        if value < 0
        else "#176b87"
        for value in plot_data["SHAP Value"]
    ]

    plt.figure(
        figsize=(
            10,
            max(
                5,
                len(plot_data) * 0.35
            )
        )
    )

    plt.barh(
        plot_data["Feature"],
        plot_data["SHAP Value"],
        color=colors
    )

    plt.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.xlabel("SHAP Value")
    plt.ylabel("Feature")

    plt.title(
        f"Local SHAP Explanation: "
        f"{predicted_class_name}"
    )

    plt.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()