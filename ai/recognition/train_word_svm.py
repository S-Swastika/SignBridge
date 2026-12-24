"""Train an isolated ISL word classifier from all local and downloaded datasets.

Each clip is sampled at 12 evenly spaced timestamps. Hand landmarks are
normalized with the shared 128-feature left/right wrist-relative encoder and
flattened into a 1,536-dimensional vector. Sparse clips (<6 active hand frames)
are filtered out, duplicate spelling variants are merged, and an MLP classifier
with L2-normalized class centroids is trained for calibrated confidence gating.
"""
from __future__ import annotations

import csv
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import h5py
import joblib
import mediapipe as mp
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

try:
    from .landmark_features import FEATURE_COUNT, MAX_HANDS, features_for_result
except ImportError:
    from landmark_features import FEATURE_COUNT, MAX_HANDS, features_for_result

ROOT = Path(__file__).resolve().parents[2]
INCLUDE_DIR = ROOT / "datasets" / "raw" / "include"
AMRITA_DIR = ROOT / "datasets" / "raw" / "amrita_slr" / "sign project"
EMERGENCY_DIR = ROOT / "datasets" / "raw" / "emergency_words" / "Cropped_Data"
VIDIT_DIR = ROOT / "datasets" / "raw" / "isl_isolated_40words"
ISL500_DIR = ROOT / "datasets" / "raw" / "isl500" / "MediaPipe"

MODEL = ROOT / "ai" / "assets" / "hand_landmarker.task"
OUT = ROOT / "datasets" / "processed" / "isl_words"
SUPPLEMENTAL = ROOT / "datasets" / "interim" / "webcam_samples" / "confirmed_word_features.npz"

FRAMES = 12
MIN_ACTIVE_FRAMES = 6
MIN_CLIPS_PER_WORD = 4
EXTS = {".mov", ".mp4", ".avi", ".m4v"}
# Electronics-2 duplicates Electronics (SHA-256 identical) and ProcessedData_vivit
# duplicates INCLUDE clips by filename; People-2 and Places-2 add 10 new classes.
INCLUDE_CATEGORIES = {
    "Adjectives",
    "Animals",
    "Clothes",
    "Colours",
    "Days_and_Time",
    "Electronics",
    "Greetings",
    "Home",
    "Jobs",
    "Means_of_Transportation",
    "People",
    "People-2",
    "Places",
    "Places-2",
    "Pronouns",
    "Seasons",
    "Society",
}

LABEL_ALIASES = {
    "goodafternoon": "good afternoon",
    "goodevening": "good evening",
    "goodmorning": "good morning",
    "goodnight": "good night",
    "thankyou": "thank you",
    "tommorow": "tomorrow",
    "photgraph": "photograph",
    "umberlla": "umbrella",
    "tootbrush": "toothbrush",
    "ex. monsoon": "monsoon",
    "big large": "big",
    "store or shop": "shop",
    "alot": "a lot",
    "bullockcart": "bullock cart",
    "daydream": "day dream",
    "hideandseek": "hide and seek",
    "newsreader": "news reader",
    "washface": "wash face",
    "washhands": "wash hands",
    "youareperfect": "you are perfect",
    "youngersister": "younger sister",
    "bandaid": "band aid",
    "animals": "animal",
    "birds": "bird",
    "gloves": "glove",
    "sports": "sport",
    "things": "thing",
}

_WORKER_DETECTOR = None


def normalize_label(raw: str) -> str:
    label = re.sub(r"^\s*\d+\.\s*", "", raw).strip().lower()
    label = re.sub(r"_cropped$", "", label)
    label = label.replace("_", " ")
    label = re.sub(r"\s+", " ", label).strip()
    return LABEL_ALIASES.get(label, label)


def _init_video_worker() -> None:
    global _WORKER_DETECTOR
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=MAX_HANDS,
    )
    _WORKER_DETECTOR = mp.tasks.vision.HandLandmarker.create_from_options(opts)


def _extract_video_item(item: tuple[str, str]) -> tuple[np.ndarray | None, str, str]:
    path_str, label = item
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        return None, label, path_str
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count < 1:
        cap.release()
        return None, label, path_str
    targets = [int(i) for i in np.linspace(0, max(0, count - 1), FRAMES).astype(int)]
    unique_targets = set(targets)
    last_target = targets[-1]
    sampled: dict[int, list[float]] = {}
    for frame_idx in range(last_target + 1):
        if not cap.grab():
            break
        if frame_idx in unique_targets:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = _WORKER_DETECTOR.detect(image)
                sampled[frame_idx] = features_for_result(result) or [0.0] * FEATURE_COUNT
    cap.release()
    values = [sampled.get(idx, [0.0] * FEATURE_COUNT) for idx in targets]
    vec = np.asarray(values, dtype=np.float32).reshape(-1)
    if not np.any(vec):
        return None, label, path_str
    return vec, label, path_str


def _norm_h5_hand(pts: np.ndarray) -> list[float]:
    if not np.any(pts):
        return [0.0] * 64
    centered = pts - pts[0]
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < 1e-8:
        scale = 1.0
    normalized = (centered / scale).reshape(-1).tolist()
    normalized.append(1.0)
    return normalized


def _extract_h5_item(item: tuple[str, str]) -> tuple[np.ndarray | None, str, str]:
    path_str, label = item
    try:
        with h5py.File(path_str, "r") as handle:
            arr = np.asarray(handle["intermediate"], dtype=np.float32)
    except Exception:
        return None, label, path_str
    if arr.ndim != 4 or arr.shape[1:] != (2, 21, 3):
        return None, label, path_str
    active = np.flatnonzero(np.any(arr != 0, axis=(1, 2, 3)))
    if len(active) < 3:
        return None, label, path_str
    span = arr[int(active[0]) : int(active[-1]) + 1]
    indices = np.linspace(0, len(span) - 1, FRAMES, dtype=int)
    rows: list[list[float]] = []
    for idx in indices:
        left_vec = _norm_h5_hand(span[int(idx), 0])
        right_vec = _norm_h5_hand(span[int(idx), 1])
        rows.append(left_vec + right_vec)
    return np.asarray(rows, dtype=np.float32).reshape(-1), label, path_str


def extract_or_load_video_cache(
    name: str,
    items: list[tuple[str, str]],
    workers: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / f"cache_{name}.npz"
    if cache_path.is_file():
        stored = np.load(cache_path, allow_pickle=False)
        X = np.asarray(stored["X"], dtype=np.float32)
        y = np.asarray([normalize_label(str(v)) for v in stored["y"]], dtype=str)
        print(f"[{name}] Reused {len(y)} cached clips across {len(set(y))} words.", flush=True)
        return X, y, 0

    if not items:
        return np.empty((0, FRAMES * FEATURE_COUNT), dtype=np.float32), np.empty((0,), dtype=str), 0

    print(f"[{name}] Extracting landmarks from {len(items)} video clips ({workers} workers)...", flush=True)
    X_list: list[np.ndarray] = []
    y_list: list[str] = []
    bad = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_video_worker) as pool:
        for idx, (vec, label, _) in enumerate(pool.map(_extract_video_item, items, chunksize=16), 1):
            if vec is None:
                bad += 1
            else:
                X_list.append(vec)
                y_list.append(label)
            if idx % 500 == 0 or idx == len(items):
                print(f"[{name}] {idx}/{len(items)} clips ({len(y_list)} valid, {bad} skipped)", flush=True)

    X = np.asarray(X_list, dtype=np.float32) if X_list else np.empty((0, FRAMES * FEATURE_COUNT), dtype=np.float32)
    y = np.asarray(y_list, dtype=str)
    np.savez_compressed(cache_path, X=X, y=y)
    return X, y, bad


def extract_or_load_h5_cache(name: str, items: list[tuple[str, str]], workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / f"cache_{name}.npz"
    if cache_path.is_file():
        stored = np.load(cache_path, allow_pickle=False)
        X = np.asarray(stored["X"], dtype=np.float32)
        y = np.asarray([normalize_label(str(v)) for v in stored["y"]], dtype=str)
        if "groups" in stored and len(stored["X"]) == len(items):
            groups = np.asarray(stored["groups"]).astype(str)
            print(f"[{name}] Reused {len(y)} cached clips across {len(set(y))} words.", flush=True)
            return X, y, groups, 0
        if len(stored["X"]) == len(items):
            groups = np.asarray([Path(p).parent.name for p, _ in items], dtype=str)
            np.savez_compressed(cache_path, X=X, y=y, groups=groups)
            print(f"[{name}] Reused {len(y)} cached clips across {len(set(y))} words.", flush=True)
            return X, y, groups, 0

    if not items:
        return (
            np.empty((0, FRAMES * FEATURE_COUNT), dtype=np.float32),
            np.empty((0,), dtype=str),
            np.empty((0,), dtype=str),
            0,
        )

    print(f"[{name}] Converting {len(items)} MediaPipe .h5 clips ({workers} workers)...", flush=True)
    X_list: list[np.ndarray] = []
    y_list: list[str] = []
    g_list: list[str] = []
    bad = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx, (vec, label, path_str) in enumerate(pool.map(_extract_h5_item, items, chunksize=64), 1):
            if vec is None:
                bad += 1
            else:
                X_list.append(vec)
                y_list.append(label)
                g_list.append(Path(path_str).parent.name)
            if idx % 2000 == 0 or idx == len(items):
                print(f"[{name}] {idx}/{len(items)} clips ({len(y_list)} valid, {bad} skipped)", flush=True)

    X = np.asarray(X_list, dtype=np.float32) if X_list else np.empty((0, FRAMES * FEATURE_COUNT), dtype=np.float32)
    y = np.asarray(y_list, dtype=str)
    groups = np.asarray(g_list, dtype=str)
    np.savez_compressed(cache_path, X=X, y=y, groups=groups)
    return X, y, groups, bad


def gather_include_items() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for category in sorted(INCLUDE_CATEGORIES):
        folder = INCLUDE_DIR / category
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in EXTS:
                items.append((str(p), normalize_label(p.parent.name)))
    return items


def gather_folder_items(folder: Path) -> list[tuple[str, str]]:
    if not folder.is_dir():
        return []
    return [
        (str(p), normalize_label(p.parent.name))
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() in EXTS
    ]


def gather_vidit40_items() -> list[tuple[str, str]]:
    meta = VIDIT_DIR / "metadata.csv"
    if not meta.is_file():
        return []
    items: list[tuple[str, str]] = []
    with meta.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("dataset", "").strip().upper() == "INCLUDE":
                continue
            rel = row.get("video_path", "").strip()
            if not rel:
                continue
            clip_path = VIDIT_DIR / rel
            if clip_path.is_file():
                label = normalize_label(row.get("normalized_word") or clip_path.parent.name)
                items.append((str(clip_path), label))
    return items


def gather_isl500_items() -> list[tuple[str, str]]:
    if not ISL500_DIR.is_dir():
        return []
    items: list[tuple[str, str]] = []
    for p in sorted(ISL500_DIR.rglob("*.h5")):
        if "__" not in p.name:
            continue
        word = normalize_label(p.name.split("__", 1)[0])
        items.append((str(p), word))
    return items


def filter_active_clips(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    if not len(X):
        return X, y, 0
    active_counts = np.any(X.reshape(-1, FRAMES, FEATURE_COUNT) != 0, axis=2).sum(axis=1)
    keep = active_counts >= MIN_ACTIVE_FRAMES
    dropped = int((~keep).sum())
    return X[keep], y[keep], dropped


def build_classifier() -> object:
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(768, 384),
            alpha=1e-3,
            batch_size=256,
            max_iter=80,
            early_stopping=True,
            n_iter_no_change=8,
            random_state=20261222,
        ),
    )


def compute_centroids(model: object, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scaler = model.named_steps["standardscaler"]
    X_norm = normalize(scaler.transform(X))
    classes = np.asarray(sorted(set(y.tolist())), dtype=str)
    centroids = np.vstack([X_norm[y == label].mean(axis=0) for label in classes]).astype(np.float32)
    centroids = normalize(centroids).astype(np.float32)
    return classes, centroids


def evaluate_signer_independent_isl500(X_500: np.ndarray, y_500: np.ndarray, groups_500: np.ndarray) -> dict[str, float] | None:
    if len(set(groups_500.tolist())) < 5:
        return None
    active_counts = np.any(X_500.reshape(-1, FRAMES, FEATURE_COUNT) != 0, axis=2).sum(axis=1)
    keep = active_counts >= MIN_ACTIVE_FRAMES
    X_c, y_c, g_c = X_500[keep], y_500[keep], groups_500[keep]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=20261222)
    tr, te = next(gss.split(X_c, y_c, g_c))
    clf = build_classifier()
    clf.fit(X_c[tr], y_c[tr])
    probs = clf.predict_proba(X_c[te])
    preds = clf.classes_[probs.argmax(axis=1)]
    maxp = probs.max(axis=1)
    gated = maxp >= 0.35
    return {
        "isl500_unseen_signer_accuracy": float(accuracy_score(y_c[te], preds)),
        "isl500_unseen_signer_macro_f1": float(f1_score(y_c[te], preds, average="macro", zero_division=0)),
        "isl500_unseen_signer_gated_coverage": float(gated.mean()),
        "isl500_unseen_signer_gated_accuracy": float(accuracy_score(y_c[te][gated], preds[gated])) if gated.any() else 0.0,
    }


def main() -> None:
    if not MODEL.is_file():
        raise SystemExit(f"Missing landmarker asset: {MODEL}")

    workers = min(8, os.cpu_count() or 4)
    datasets_loaded: list[str] = []
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    skipped_total = 0
    sparse_dropped_total = 0

    for name, label, items in [
        ("include_clean", "INCLUDE (15 categories + People-2 + Places-2)", gather_include_items()),
        ("amrita", "Amrita SLR", gather_folder_items(AMRITA_DIR)),
        ("emergency", "Emergency words (cropped clips)", gather_folder_items(EMERGENCY_DIR)),
        ("vidit40", "vidit031/isl-isolated-40words (non-INCLUDE)", gather_vidit40_items()),
    ]:
        if not items:
            continue
        X_part, y_part, bad = extract_or_load_video_cache(name, items, workers)
        X_part, y_part, sparse_dropped = filter_active_clips(X_part, y_part)
        skipped_total += bad
        sparse_dropped_total += sparse_dropped
        if len(y_part):
            datasets_loaded.append(label)
            X_parts.append(X_part)
            y_parts.append(y_part)

    isl500_metrics: dict[str, float] | None = None
    isl500_items = gather_isl500_items()
    if isl500_items:
        X_500, y_500, groups_500, bad_500 = extract_or_load_h5_cache("isl500", isl500_items, workers)
        skipped_total += bad_500
        isl500_metrics = evaluate_signer_independent_isl500(X_500, y_500, groups_500)
        X_500, y_500, sparse_dropped_500 = filter_active_clips(X_500, y_500)
        sparse_dropped_total += sparse_dropped_500
        if len(y_500):
            datasets_loaded.append("ISL500/ISL-DATA (15 signers)")
            X_parts.append(X_500)
            y_parts.append(y_500)

    if not X_parts:
        raise SystemExit("No word dataset clips found.")

    X = np.concatenate(X_parts)
    y = np.concatenate(y_parts)

    supplemental_count = 0
    if SUPPLEMENTAL.is_file():
        supplemental = np.load(SUPPLEMENTAL, allow_pickle=False)
        supplemental_X = np.asarray(supplemental["X"], dtype=np.float32)
        supplemental_y = np.asarray([normalize_label(str(v)) for v in supplemental["y"]], dtype=str)
        if supplemental_X.ndim != 2 or supplemental_X.shape[1] != FRAMES * FEATURE_COUNT:
            raise SystemExit(f"Invalid supplemental feature shape: {supplemental_X.shape}")
        if len(supplemental_X) != len(supplemental_y):
            raise SystemExit("Supplemental feature and label counts do not match.")
        X = np.concatenate((X, supplemental_X))
        y = np.concatenate((y, supplemental_y))
        supplemental_count = len(supplemental_y)
        datasets_loaded.append("locally confirmed word examples")
        print(f"Included {supplemental_count} locally confirmed word examples.", flush=True)

    counts = {lab: int((y == lab).sum()) for lab in sorted(set(y))}
    eligible = np.array([counts[v] >= MIN_CLIPS_PER_WORD for v in y])
    X, y = X[eligible], y[eligible]

    if supplemental_count:
        source_count = len(y) - supplemental_count
        xtr, xte, ytr, yte = train_test_split(
            X[:source_count], y[:source_count], test_size=0.2, random_state=20261222, stratify=y[:source_count]
        )
        xtr = np.concatenate((xtr, X[source_count:]))
        ytr = np.concatenate((ytr, y[source_count:]))
    else:
        xtr, xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=20261222, stratify=y)

    print(f"Fitting MLP classifier on {len(ytr)} train clips across {len(set(y))} words (test={len(yte)})...", flush=True)
    model = build_classifier()
    model.fit(xtr, ytr)
    probs = model.predict_proba(xte)
    pred = model.classes_[probs.argmax(axis=1)]
    maxp = probs.max(axis=1)
    gated = maxp >= 0.35

    OUT.mkdir(parents=True, exist_ok=True)
    classes, centroids = compute_centroids(model, xtr, ytr)
    joblib.dump(
        {
            "format": "signbridge-word-mlp-v2",
            "model": model,
            "labels": sorted(set(y)),
            "centroid_labels": classes.tolist(),
            "centroids": centroids,
            "frames": FRAMES,
            "feature_count": FEATURE_COUNT,
            "min_confidence": 0.35,
            "min_margin": 0.10,
            "min_cosine_sim": 0.42,
            "min_motion": 0.025,
        },
        OUT / "isl_word_svm.joblib",
        compress=3,
    )
    report = classification_report(yte, pred, output_dict=True, zero_division=0)
    metrics: dict[str, object] = {
        "datasets": datasets_loaded,
        "model_type": "StandardScaler + MLPClassifier(768, 384) with cosine OOD & motion gates",
        "clips_used": int(len(y)),
        "skipped_unreadable_clips": int(skipped_total),
        "dropped_sparse_clips": int(sparse_dropped_total),
        "supplemental_word_examples": supplemental_count,
        "classes": len(set(y)),
        "train_clips": len(ytr),
        "test_clips": len(yte),
        "test_accuracy": float(accuracy_score(yte, pred)),
        "test_macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
        "gated_coverage": float(gated.mean()),
        "gated_test_accuracy": float(accuracy_score(yte[gated], pred[gated])) if gated.any() else 0.0,
        "split_note": "Random clip holdout across combined clean datasets (plus ISL500 unseen-signer holdout). Locally confirmed examples are training-only.",
    }
    if isl500_metrics:
        metrics.update(isl500_metrics)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "per_word_metrics.json").write_text(
        json.dumps({k: v for k, v in report.items() if isinstance(v, dict)}, indent=2) + "\n"
    )
    np.savez_compressed(OUT / "word_features.npz", X=X, y=y, supplemental_count=np.array([supplemental_count]))
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Saved model and metrics under {OUT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
