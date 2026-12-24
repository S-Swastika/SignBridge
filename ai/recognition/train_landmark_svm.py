"""Train and evaluate a first SVM baseline from extracted hand landmarks.

Run from the repository root:
    python ai/recognition/train_landmark_svm.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "datasets" / "processed" / "realsign_static" / "landmarks.csv"
WEBCAM_SAMPLES = ROOT / "datasets" / "interim" / "webcam_samples" / "features.csv"
MENDELEY_FEATURES = ROOT / "datasets" / "processed" / "mendeley_static_isl" / "alphabet_landmarks.csv"
OUTPUT = ROOT / "datasets" / "processed" / "realsign_static"
FEATURE_COLUMNS = [f"f{i:03d}" for i in range(128)]
# Favor confirmed examples from the app user's camera domain so retraining can
# adapt to their hand shape and framing while retaining the larger corpora.
WEBCAM_SAMPLE_WEIGHT = 20.0
MENDELEY_SAMPLE_WEIGHT = 1.0


def read_partition(partition: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values: list[list[float]] = []
    labels: list[str] = []
    weights: list[float] = []
    with FEATURES.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["partition"] != partition or row["status"] != "detected":
                continue
            values.append([float(row[column]) for column in FEATURE_COLUMNS])
            labels.append(row["label"])
            weights.append(1.0)
    webcam_count = 0
    if partition == "train" and WEBCAM_SAMPLES.is_file():
        with WEBCAM_SAMPLES.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                values.append([float(row[column]) for column in FEATURE_COLUMNS])
                labels.append(row["label"])
                weights.append(WEBCAM_SAMPLE_WEIGHT)
                webcam_count += 1
    mendeley_count = 0
    if partition == "train" and MENDELEY_FEATURES.is_file():
        with MENDELEY_FEATURES.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["status"] != "detected":
                    continue
                values.append([float(row[column]) for column in FEATURE_COLUMNS])
                labels.append(row["label"])
                weights.append(MENDELEY_SAMPLE_WEIGHT)
                mendeley_count += 1
    if not values:
        raise SystemExit(f"No detected hand landmarks for partition {partition!r} in {FEATURES}")
    return np.asarray(values, dtype=np.float32), np.asarray(labels), np.asarray(weights, dtype=np.float32)


def partition_total(partition: str) -> int:
    with FEATURES.open(newline="", encoding="utf-8") as stream:
        return sum(1 for row in csv.DictReader(stream) if row["partition"] == partition)


def main() -> None:
    if not FEATURES.is_file():
        raise SystemExit(f"Feature file not found: {FEATURES}; run extract_landmarks.py first")

    x_train, y_train, train_weights = read_partition("train")
    x_validation, y_validation, _ = read_partition("validation")
    x_test, y_test, _ = read_partition("test")

    model = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, class_weight="balanced", random_state=20261220, max_iter=10000),
    )
    model.fit(x_train, y_train, linearsvc__sample_weight=train_weights)

    results: dict[str, dict[str, float | int]] = {}
    report_rows: list[dict[str, str | float | int]] = []
    matrix_rows: list[dict[str, str | int]] = []
    labels = sorted(set(y_train) | set(y_validation) | set(y_test))
    for partition, x, y in (
        ("validation", x_validation, y_validation),
        ("test", x_test, y_test),
    ):
        predicted = model.predict(x)
        results[partition] = {
            "detected_samples": int(len(y)),
            "total_samples": partition_total(partition),
            "detection_rate": float(len(y) / partition_total(partition)),
            "accuracy_when_detected": float(accuracy_score(y, predicted)),
            "macro_f1_when_detected": float(f1_score(y, predicted, labels=labels, average="macro", zero_division=0)),
            "accuracy_all_samples": float(accuracy_score(y, predicted) * len(y) / partition_total(partition)),
        }
        report = classification_report(
            y, predicted, labels=labels, output_dict=True, zero_division=0
        )
        for label in labels:
            metrics = report.get(label, {})
            report_rows.append({
                "partition": partition,
                "label": label,
                "precision": metrics.get("precision", 0.0),
                "recall": metrics.get("recall", 0.0),
                "f1-score": metrics.get("f1-score", 0.0),
                "support": metrics.get("support", 0),
            })
        matrix = confusion_matrix(y, predicted, labels=labels)
        for actual_index, actual in enumerate(labels):
            row: dict[str, str | int] = {"partition": partition, "actual": actual}
            row.update({f"predicted_{guess}": int(matrix[actual_index, guess_index]) for guess_index, guess in enumerate(labels)})
            matrix_rows.append(row)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT / "landmark_linear_svm.joblib"
    joblib.dump({"model": model, "labels": labels, "feature_columns": FEATURE_COLUMNS}, model_path)
    metrics_path = OUTPUT / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (OUTPUT / "per_letter_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("partition", "label", "precision", "recall", "f1-score", "support"))
        writer.writeheader()
        writer.writerows(report_rows)
    with (OUTPUT / "confusion_matrices.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("partition", "actual", *[f"predicted_{label}" for label in labels]))
        writer.writeheader()
        writer.writerows(matrix_rows)

    print(json.dumps(results, indent=2))
    if WEBCAM_SAMPLES.is_file():
        with WEBCAM_SAMPLES.open(newline="", encoding="utf-8") as stream:
            webcam_count = sum(1 for _ in csv.DictReader(stream))
        print(f"Included {webcam_count} labeled webcam samples in training (weight {WEBCAM_SAMPLE_WEIGHT:g} each).")
    if MENDELEY_FEATURES.is_file():
        with MENDELEY_FEATURES.open(newline="", encoding="utf-8") as stream:
            mendeley_count = sum(1 for row in csv.DictReader(stream) if row["status"] == "detected")
        print(f"Included {mendeley_count} detected Mendeley alphabet images in training (weight {MENDELEY_SAMPLE_WEIGHT:g} each).")
    print(f"Saved model to {model_path.relative_to(ROOT)}")
    print("Test metrics are image-disjoint, not signer-independent.")


if __name__ == "__main__":
    main()
