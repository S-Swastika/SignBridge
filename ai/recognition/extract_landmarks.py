"""Extract normalized two-hand MediaPipe landmarks for the clean manifest.

Run from the repository root after installing the recognition dependencies and
placing Google's Hand Landmarker bundle at ai/assets/hand_landmarker.task:
    python ai/recognition/extract_landmarks.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
from landmark_features import FEATURE_COUNT, MAX_HANDS, features_for_result


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "datasets" / "processed" / "realsign_static" / "manifest.csv"
MODEL = ROOT / "ai" / "assets" / "hand_landmarker.task"
OUTPUT = ROOT / "datasets" / "processed" / "realsign_static" / "landmarks.csv"
SUMMARY = ROOT / "datasets" / "processed" / "realsign_static" / "landmark_summary.json"
def main() -> None:
    if not MANIFEST.is_file():
        raise SystemExit(f"Manifest not found: {MANIFEST}; run prepare_static_dataset.py first")
    if not MODEL.is_file():
        raise SystemExit(
            f"Model bundle not found: {MODEL}\n"
            "Download the Hand Landmarker full model from Google's official Hand Landmarker page."
        )

    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=RunningMode.IMAGE,
        num_hands=MAX_HANDS,
    )

    headers = ["path", "label", "partition", "status"] + [f"f{i:03d}" for i in range(FEATURE_COUNT)]
    totals: Counter[str] = Counter()
    detections: Counter[str] = Counter()
    per_class: dict[str, Counter[str]] = defaultdict(Counter)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with HandLandmarker.create_from_options(options) as landmarker, OUTPUT.open(
        "w", newline="", encoding="utf-8"
    ) as output_stream:
        writer = csv.DictWriter(output_stream, fieldnames=headers)
        writer.writeheader()
        for number, sample in enumerate(samples, start=1):
            path = ROOT / sample["path"]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                status = "unreadable_image"
                vector = None
            else:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect(mp_image)
                vector = features_for_result(result)
                status = "detected" if vector is not None else "no_hand"

            row = {
                "path": sample["path"],
                "label": sample["label"],
                "partition": sample["partition"],
                "status": status,
            }
            row.update({f"f{i:03d}": value for i, value in enumerate(vector or [""] * FEATURE_COUNT)})
            writer.writerow(row)
            key = f"{sample['partition']}:{status}"
            totals[key] += 1
            per_class[sample["label"]][key] += 1
            if status == "detected":
                detections[sample["partition"]] += 1
            if number % 1000 == 0:
                print(f"Processed {number}/{len(samples)} images")

    summary = {
        "source_manifest": str(MANIFEST.relative_to(ROOT)),
        "model": str(MODEL.relative_to(ROOT)),
        "feature_count": FEATURE_COUNT,
        "hand_slots": ["left", "right"],
        "processed_images": len(samples),
        "counts_by_partition_and_status": dict(sorted(totals.items())),
        "detection_rate_by_partition": {
            partition: detections[partition] / sum(count for key, count in totals.items() if key.startswith(partition + ":"))
            for partition in ("train", "validation", "test")
        },
        "counts_by_class": {label: dict(sorted(counts.items())) for label, counts in sorted(per_class.items())},
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")
    print(f"Wrote {SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
