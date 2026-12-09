from pathlib import Path
from src.plotting import plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
import json
import pandas as pd
import time


def evaluate_model(model, X_test, y_test, result_prefix: Path, label_encoder=None, training_time_sec=None):
    """
    Evaluate a trained model and save:

    - Confusion matrix
    - Classification report
    - Metrics
    """

    result_prefix.parent.mkdir(parents=True, exist_ok=True)

    # -----------------------------------
    # Make predictions
    # -----------------------------------
    prediction_start = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time_sec = time.perf_counter() - prediction_start

    labels = list(range(len(label_encoder.classes_))) if label_encoder is not None else sorted(set(y_test) | set(y_pred))
    class_names = [str(label_encoder.classes_[label]) for label in labels] if label_encoder is not None else [str(label) for label in labels]

    # -----------------------------------
    # Calculate metrics
    # -----------------------------------
    acc = accuracy_score(y_test, y_pred)

    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    report = classification_report(y_test, y_pred, labels=labels, target_names=class_names, zero_division=0)
    per_class_precision, per_class_recall, per_class_f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, zero_division=0
    )

    # -----------------------------------
    # Confusion Matrix
    # -----------------------------------
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    figure_width = max(8, min(20, 5 + len(class_names) * 0.6))
    plt.figure(figsize=(figure_width, figure_width * 0.75))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues", xticklabels=class_names, yticklabels=class_names
    )

    plt.title(f"Confusion Matrix - {result_prefix.name}")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    # Create:
    # results/random_forest_confusion_matrix.png
    cm_path = result_prefix.parent / (
        result_prefix.name + "_confusion_matrix.png"
    )

    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()

    # -----------------------------------
    # Classification Report
    # -----------------------------------
    report_path = result_prefix.parent / (
        result_prefix.name + "_classification_report.txt"
    )

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report)

    per_class_dir = result_prefix.parent / "per_class_metrics"
    per_class_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "Class": class_names,
        "Precision": per_class_precision,
        "Recall": per_class_recall,
        "F1_Score": per_class_f1,
        "Support": support,
    }).to_csv(per_class_dir / f"{result_prefix.name}_per_class.csv", index=False)

    # -----------------------------------
    # Metrics
    # -----------------------------------
    metrics = {
        "accuracy": float(acc),
        "precision_weighted": float(weighted_precision),
        "recall_weighted": float(weighted_recall),
        "f1_weighted": float(weighted_f1),
        "precision_macro": float(macro_precision),
        "recall_macro": float(macro_recall),
        "f1_macro": float(macro_f1),
        "prediction_time_sec": float(prediction_time_sec),
    }
    if training_time_sec is not None:
        metrics["training_time_sec"] = float(training_time_sec)

    metrics_path = result_prefix.parent / (
        result_prefix.name + "_metrics.json"
    )

    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(
        f"\n{result_prefix.name} evaluation completed"
    )

    print(f"Accuracy: {acc:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f} | Macro F1: {macro_f1:.4f}")
    print(f"Prediction time: {prediction_time_sec:.4f} seconds")

    return metrics, str(cm_path), str(report_path)