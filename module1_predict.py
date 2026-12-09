"""Predict and explain labeled held-out dataset rows with saved Module 1 artifacts.

Usage: python module1_predict.py --class PortScan
       python module1_predict.py --all-classes
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.artifact_loader import get_tree_models, load_artifacts, prepare_test_data
from src.lime_explainer import build_lime_explainer, explain_local_lime
from src.shap_explainer import explain_local_shap


def _records(frame):
    records = frame.to_dict(orient="records")
    return [
        {
            key: value.item() if hasattr(value, "item") else value
            for key, value in record.items()
        }
        for record in records
    ]


def _select_samples(args, class_names, y_test):
    if args.all_classes:
        requested_classes = class_names
    else:
        requested_classes = [args.class_name]

    selected = []
    for requested in requested_classes:
        class_index = next(
            (index for index, name in enumerate(class_names) if name.casefold() == requested.casefold()),
            None,
        )
        if class_index is None:
            supported = ", ".join(class_names)
            raise ValueError(f"Unsupported class {requested!r}. Supported classes: {supported}")

        positions = np.flatnonzero(y_test == class_index)
        if len(positions) == 0:
            raise ValueError(f"No held-out dataset row is available for class {class_names[class_index]!r}")
        selected.append((class_index, int(positions[0])))

    return selected


def prepare_model_input(features, artifacts):
    """Apply Module 1's saved imputer and feature order to raw named flow features."""
    expected_features = artifacts["input_features"]
    missing = [name for name in expected_features if name not in features.columns]
    if missing:
        raise ValueError(f"Flow features are missing required columns: {missing}")

    ordered = features.loc[:, expected_features].copy()
    ordered = ordered.replace([np.inf, -np.inf], np.nan)
    imputer_features = artifacts["imputer_features"]
    ordered[imputer_features] = artifacts["imputer"].transform(ordered[imputer_features])
    return ordered.loc[:, artifacts["selected_features"]]


def predict_and_explain(sample, artifacts, lime_explainer, input_source, flow_id=None):
    """Return a Module 2-compatible prediction/explanation record for one selected row."""
    feature_names = list(artifacts["selected_features"])
    if list(sample.columns) != feature_names or len(sample) != 1:
        raise ValueError("sample must be one row in the saved selected-feature order")

    model = artifacts["model"]
    class_names = [str(name) for name in artifacts["label_encoder"].classes_]
    probabilities = model.predict_proba(sample)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])

    shap_summary, shap_details = explain_local_shap(
        sample=sample,
        tree_models=get_tree_models(model),
        feature_names=feature_names,
        predicted_class_index=predicted_index,
    )

    def predict_proba_for_lime(values):
        named_values = pd.DataFrame(values, columns=feature_names)
        return model.predict_proba(named_values)

    lime_summary, _ = explain_local_lime(
        explainer=lime_explainer,
        sample=sample,
        predict_proba_fn=predict_proba_for_lime,
        predicted_class_index=predicted_index,
        num_features=min(10, sample.shape[1]),
    )

    return {
        "flow_id": flow_id,
        "input_source": input_source,
        "integration_source": input_source.get("type", "dataset"),
        "input": {
            "feature_names": feature_names,
            "feature_values": [float(value) for value in sample.iloc[0].to_numpy()],
        },
        "prediction": {
            "class_index": predicted_index,
            "class_name": predicted_class,
            "confidence": confidence,
            "probabilities": {
                name: float(probabilities[index])
                for index, name in enumerate(class_names)
            },
        },
        "shap": {
            "model": ", ".join(shap_details["metadata"]["base_models"]),
            "predicted_class": predicted_class,
            "features": _records(shap_summary),
        },
        "lime": {
            "predicted_class": predicted_class,
            "features": _records(lime_summary),
        },
    }


def main() -> int:
    project_root = Path(__file__).parent.resolve()
    parser = argparse.ArgumentParser(
        description="Run saved Module 1 predictions and Module 2 explanations on labeled held-out data."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--class", dest="class_name", help="Supported dataset label to test")
    selection.add_argument("--all-classes", action="store_true", help="Test one held-out row per supported label")
    parser.add_argument("--list-classes", action="store_true", help="Print model classes and exit")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "results" / "module2" / "prediction.json",
        help="Path for the Module 1/2-compatible result JSON",
    )
    args = parser.parse_args()

    try:
        artifacts = load_artifacts(project_root)
        class_names = [str(name) for name in artifacts["label_encoder"].classes_]
        if args.list_classes:
            print("\n".join(class_names))
            return 0
        if not args.all_classes and args.class_name is None:
            parser.error("choose --class or --all-classes")

        model_classes = np.asarray(artifacts["model"].classes_, dtype=int)
        if not np.array_equal(model_classes, np.arange(len(class_names))):
            raise ValueError("Saved model classes do not align with the saved label encoder")

        X_train, _, X_test, y_test = prepare_test_data(project_root, artifacts)
        samples = _select_samples(args, class_names, y_test)
        lime_explainer = build_lime_explainer(X_train, class_names)
        results = []

        for expected_index, test_position in samples:
            sample = X_test.iloc[[test_position]]
            actual_index = int(y_test[test_position])
            if actual_index != expected_index:
                raise ValueError("Selected dataset row does not match its requested label")

            row_index = int(sample.index[0])
            result = predict_and_explain(
                sample=sample,
                artifacts=artifacts,
                lime_explainer=lime_explainer,
                input_source={
                    "type": "dataset",
                    "dataset": "IDS2025.xlsx",
                    "split": "held-out test",
                    "row_index": row_index,
                    "row_index_basis": "cleaned dataset after duplicate removal",
                    "actual_label": class_names[actual_index],
                },
                flow_id=f"dataset-row-{row_index}",
            )
            results.append(result)
            print(
                f"Actual: {class_names[actual_index]} | Predicted: {result['prediction']['class_name']} "
                f"| Confidence: {result['prediction']['confidence']:.6f} | Dataset row: {row_index}"
            )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output_file:
            json.dump(results[0] if len(results) == 1 else results, output_file, indent=2, allow_nan=False)
            output_file.write("\n")
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        print(f"Module 1 prediction error: {exc}", file=sys.stderr)
        return 1

    print(f"Prediction and explanation JSON written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())