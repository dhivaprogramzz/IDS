"""Local LIME explanations for individual predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer


def _extract_feature_name(condition: str, feature_names: list[str]) -> str:
    """Map a LIME rule back to the original IDS feature name."""
    for feature_name in sorted(feature_names, key=len, reverse=True):
        if feature_name in condition:
            return feature_name
    return condition.strip()


def build_lime_explainer(
    X_train: pd.DataFrame,
    class_names: list[str],
    random_state: int = 42,
) -> LimeTabularExplainer:
    """Create a tabular LIME explainer using the training feature distribution."""
    return LimeTabularExplainer(
        training_data=X_train.to_numpy(dtype=float),
        feature_names=list(X_train.columns),
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=random_state,
    )


def explain_local_lime(
    explainer: LimeTabularExplainer,
    sample: pd.DataFrame,
    predict_proba_fn,
    predicted_class_index: int,
    num_features: int = 10,
    num_samples: int = 5000,
) -> pd.DataFrame:
    """Explain one sample with LIME using the trained model's predict_proba function."""
    explanation = explainer.explain_instance(
        data_row=sample.iloc[0].to_numpy(dtype=float),
        predict_fn=predict_proba_fn,
        num_features=num_features,
        top_labels=1,
        num_samples=num_samples,
    )

    lime_pairs = explanation.as_list(label=predicted_class_index)
    feature_values = sample.iloc[0].to_dict()
    feature_names = list(sample.columns)

    rows = []
    for condition, weight in lime_pairs:
        feature_name = _extract_feature_name(condition, feature_names)
        feature_value = feature_values.get(feature_name)
        rows.append({
            "Feature": feature_name,
            "Feature Condition": condition,
            "Feature Value": feature_value,
            "LIME Weight": float(weight),
            "Absolute LIME": float(abs(weight)),
            "Contribution": "Supports prediction" if weight >= 0 else "Opposes prediction",
        })

    lime_df = pd.DataFrame(rows)
    lime_df = lime_df.sort_values("Absolute LIME", ascending=False, ignore_index=True)
    lime_df["Rank"] = np.arange(1, len(lime_df) + 1)
    return lime_df, explanation


def save_lime_html(explanation, output_path: Path):
    """Persist the interactive LIME explanation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    explanation.save_to_file(str(output_path))
