"""Extract MediaPipe features from Mendeley's English-alphabet images in-place.

This reads JPEG entries directly from the large ZIP and does not extract them.
Run from the repository root:
    ./.venv/bin/python ai/recognition/extract_mendeley_alphabet.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from landmark_features import FEATURE_COUNT, MAX_HANDS, features_for_result


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DIR = ROOT / "datasets" / "raw" / "mendeley_static_isl"
OUTPUT_DIR = ROOT / "datasets" / "processed" / "mendeley_static_isl"
FEATURES_PATH = OUTPUT_DIR / "alphabet_landmarks.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
BASE_MANIFEST = ROOT / "datasets" / "processed" / "realsign_static" / "manifest.csv"
FEATURE_COLUMNS = [f"f{i:03d}" for i in range(FEATURE_COUNT)]


def main() -> None:
    archives = list(ARCHIVE_DIR.glob("*.zip"))
    if len(archives) != 1:
        raise SystemExit(f"Expected one ZIP file in {ARCHIVE_DIR}, found {len(archives)}")
    archive_path = archives[0]

    existing_hashes: set[str] = set()
    if BASE_MANIFEST.is_file():
        with BASE_MANIFEST.open(newline="", encoding="utf-8") as stream:
            existing_hashes = {row["sha256"] for row in csv.DictReader(stream)}

    entries: list[tuple[zipfile.ZipInfo, str, str, str]] = []
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir() or not info.filename.lower().endswith((".jpg", ".jpeg")):
                continue
            parts = info.filename.split("/")
            try:
                alphabet_index = parts.index("English Alphabet")
                raw_label = parts[alphabet_index + 1]
            except (ValueError, IndexError):
                continue
            if raw_label in ("E1", "E2"):
                label = "E"
            elif len(raw_label) == 1 and raw_label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                label = raw_label
            else:
                continue
            age_group = parts[alphabet_index - 2] if alphabet_index >= 2 else "unknown"
            sleeve_group = parts[alphabet_index - 1] if alphabet_index >= 1 else "unknown"
            entries.append((info, label, age_group, sleeve_group))

        if not entries:
            raise SystemExit("No English-alphabet images found in the archive.")
        entries.sort(key=lambda item: item[0].filename)
        print(f"Found {len(entries)} alphabet images. Processing from ZIP without extracting.", flush=True)

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ROOT / "ai" / "assets" / "hand_landmarker.task")),
            running_mode=RunningMode.IMAGE,
            num_hands=MAX_HANDS,
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        counts: Counter[str] = Counter()
        detected: Counter[str] = Counter()
        duplicates = 0
        seen_hashes = set(existing_hashes)
        headers = ["path", "label", "age_group", "sleeve_group", "sha256", "status", *FEATURE_COLUMNS]
        with HandLandmarker.create_from_options(options) as landmarker, FEATURES_PATH.open(
            "w", newline="", encoding="utf-8"
        ) as output_stream:
            writer = csv.DictWriter(output_stream, fieldnames=headers)
            writer.writeheader()
            for number, (info, label, age_group, sleeve_group) in enumerate(entries, 1):
                image_bytes = archive.read(info)
                digest = hashlib.sha256(image_bytes).hexdigest()
                if digest in seen_hashes:
                    duplicates += 1
                    continue
                seen_hashes.add(digest)
                image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    counts[f"{label}:invalid"] += 1
                    continue
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                vector = features_for_result(result)
                status = "detected" if vector is not None else "no_hand"
                row = {
                    "path": f"{archive_path.relative_to(ROOT).as_posix()}!{info.filename}",
                    "label": label,
                    "age_group": age_group,
                    "sleeve_group": sleeve_group,
                    "sha256": digest,
                    "status": status,
                }
                row.update({column: value for column, value in zip(FEATURE_COLUMNS, vector or [""] * FEATURE_COUNT)})
                writer.writerow(row)
                counts[f"{label}:{status}"] += 1
                if status == "detected":
                    detected[label] += 1
                if number % 500 == 0:
                    print(f"Processed {number}/{len(entries)} archive entries", flush=True)

    summary = {
        "source": "Mendeley Data 10.17632/7tsw22y96w.1",
        "archive": archive_path.relative_to(ROOT).as_posix(),
        "selected_scope": "English alphabet only; E1 and E2 mapped to E",
        "alphabet_entries": len(entries),
        "duplicate_images_skipped_including_RealSign": duplicates,
        "counts_by_label_and_status": dict(sorted(counts.items())),
        "detected_by_label": dict(sorted(detected.items())),
        "features_file": FEATURES_PATH.relative_to(ROOT).as_posix(),
        "signer_ids_available": False,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {FEATURES_PATH.relative_to(ROOT)}", flush=True)
    print(f"Wrote {SUMMARY_PATH.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
