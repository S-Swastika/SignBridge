"""Build the deployable full-dataset ISL word bundle from word_features.npz."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

try:
    from .train_word_svm import build_classifier, compute_centroids
except ImportError:
    from train_word_svm import build_classifier, compute_centroids

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "processed" / "isl_words" / "word_features.npz"
OUT = ROOT / "datasets" / "processed" / "isl_words"
SEED = 20261222


def main() -> None:
    data = np.load(DATA, allow_pickle=False)
    X = np.asarray(data["X"], dtype=np.float32)
    y = np.asarray(data["y"]).astype(str)
    supplemental_count = int(data["supplemental_count"][0]) if "supplemental_count" in data else 0
    counts = Counter(y.tolist())
    ordered = [label for label, _ in counts.most_common()]

    if supplemental_count:
        source_count = len(y) - supplemental_count
        x_train, x_test, y_train, y_test = train_test_split(
            X[:source_count], y[:source_count], test_size=0.2, random_state=SEED, stratify=y[:source_count]
        )
        x_train = np.concatenate((x_train, X[source_count:]))
        y_train = np.concatenate((y_train, y[source_count:]))
    else:
        x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    eval_model = build_classifier()
    eval_model.fit(x_train, y_train)
    probs = eval_model.predict_proba(x_test)
    pred = eval_model.classes_[probs.argmax(axis=1)]
    maxp = probs.max(axis=1)
    gated = maxp >= 0.35

    global_model = build_classifier()
    global_model.fit(X, y)
    centroid_labels, centroids = compute_centroids(global_model, X, y)

    model_path = OUT / "isl_word_svm_all_words.joblib"
    bundle = {
        "format": "signbridge-word-mlp-v2",
        "global_model": global_model,
        "frames": 12,
        "feature_count": 128,
        "labels": sorted(set(y)),
        "centroid_labels": centroid_labels.tolist(),
        "centroids": centroids,
        "min_confidence": 0.35,
        "min_margin": 0.10,
        "min_cosine_sim": 0.42,
        "min_motion": 0.025,
        "supplemental_word_examples_train_only": supplemental_count,
    }
    joblib.dump(bundle, model_path, compress=3)

    metrics = {
        "classes": len(ordered),
        "total_clips": len(y),
        "model_type": "StandardScaler + MLPClassifier(768, 384) with cosine OOD & motion gates",
        "global_selector_holdout_accuracy": float(accuracy_score(y_test, pred)),
        "global_selector_holdout_macro_f1": float(f1_score(y_test, pred, labels=ordered, average="macro", zero_division=0)),
        "gated_coverage": float(gated.mean()),
        "gated_holdout_accuracy": float(accuracy_score(y_test[gated], pred[gated])) if gated.any() else 0.0,
        "split_note": "Random clip holdout from source datasets. Locally confirmed examples are training-only.",
        "model_file": model_path.name,
    }
    (OUT / "all_words_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
