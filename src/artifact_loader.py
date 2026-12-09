"""Load Module 1 artifacts for Module 2 explainability."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split

from src.data_loader import load_excel
from src.preprocessing import clean_data, prepare_features_and_target
from src.utils import load_json


RANDOM_STATE = 42
TARGET_COLUMN = "newLabel"


def detect_target_column(df: pd.DataFrame) -> str:
    candidates = ["newlabel", "label", "target", "class", "attack_type", "y"]

    normalized_columns = {
        str(column).strip().casefold(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate in normalized_columns:
            return normalized_columns[candidate]

    raise KeyError("No obvious target column found.")


def load_artifacts(project_root: Path) -> dict:
    """Load trained model and preprocessing objects produced by Module 1."""

    models_dir = project_root / "models"

    required = [
        "final_model.pkl",
        "feature_selector.pkl",
        "imputer.pkl",
        "label_encoder.pkl",
        "selected_features.json",
        "input_features.json",
        "imputer_features.json",
    ]

    missing = [
        name
        for name in required
        if not (models_dir / name).exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing Module 1 artifacts: {missing}"
        )

    model = joblib.load(models_dir / "final_model.pkl")
    feature_selector = joblib.load(models_dir / "feature_selector.pkl")
    imputer = joblib.load(models_dir / "imputer.pkl")
    label_encoder = joblib.load(models_dir / "label_encoder.pkl")

    selected_features = load_json(
        models_dir / "selected_features.json"
    )

    input_features = load_json(
        models_dir / "input_features.json"
    )

    imputer_features = load_json(
        models_dir / "imputer_features.json"
    )

    return {
        "model": model,
        "feature_selector": feature_selector,
        "imputer": imputer,
        "label_encoder": label_encoder,
        "selected_features": selected_features,
        "input_features": input_features,
        "imputer_features": imputer_features,
    }


def get_tree_models(model) -> dict:
    """
    Return the individual tree models used by the saved model.

    If the saved model is a soft-voting ensemble, return:
        Random Forest
        XGBoost
        LightGBM

    If the saved model is a single tree model, return that model.
    """

    if isinstance(model, VotingClassifier):

        estimators = model.named_estimators_

        tree_models = {}

        for name, estimator in estimators.items():

            if estimator is None:
                continue

            tree_models[name] = estimator

        return tree_models

    return {"model": model}


def prepare_test_data(
    project_root: Path,
    artifacts: dict
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    np.ndarray
]:
    """Rebuild the Module 1 test split and selected feature matrix."""

    dataset_path = (
        project_root
        / "dataset"
        / "IDS2025.xlsx"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}"
        )

    # Load original dataset
    df = load_excel(dataset_path)

    # Find target column
    target_column = detect_target_column(df)

    # Apply the same cleaning used in Module 1
    df_clean = clean_data(
        df,
        target_column=target_column
    )

    # Separate features and target
    X, y = prepare_features_and_target(
        df_clean,
        target_column
    )

    # Recreate the SAME train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y if len(y.unique()) > 1 else None,
    )

    # Encode labels using Module 1 label encoder
    label_encoder = artifacts["label_encoder"]

    y_train_encoded = label_encoder.transform(
        y_train
    )

    y_test_encoded = label_encoder.transform(
        y_test
    )

    # Apply saved imputer
    imputer = artifacts["imputer"]
    imputer_features = artifacts["imputer_features"]

    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[imputer_features] = imputer.transform(
        X_train[imputer_features]
    )

    X_test[imputer_features] = imputer.transform(
        X_test[imputer_features]
    )

    # Apply the SAME ANOVA-selected features
    selected_features = artifacts["selected_features"]

    X_train_sel = X_train[selected_features]
    X_test_sel = X_test[selected_features]

    return (
        X_train_sel,
        pd.Series(
            y_train_encoded,
            index=X_train_sel.index
        ),
        X_test_sel,
        y_test_encoded,
    )