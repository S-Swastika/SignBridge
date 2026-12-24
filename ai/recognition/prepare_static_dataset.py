"""Build a deduplicated, image-disjoint manifest for RealSign alphabet images.

Run from the repository root:
    python3 ai/recognition/prepare_static_dataset.py

    The raw download is read only. Outputs are written under datasets/processed/ and
are ignored by Git. This split is image-disjoint, not signer-independent.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import struct
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets" / "raw" / "realsign"
OUTPUT = ROOT / "datasets" / "processed" / "realsign_static"
SEED = 20261220
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15


def jpeg_dimensions(path: Path) -> tuple[int, int] | None:
    """Return JPEG (width, height) from its frame header, or None if invalid."""
    try:
        with path.open("rb") as stream:
            if stream.read(2) != b"\xff\xd8":
                return None
            while True:
                byte = stream.read(1)
                if not byte:
                    return None
                if byte != b"\xff":
                    continue
                while byte == b"\xff":
                    byte = stream.read(1)
                if not byte:
                    return None
                marker = byte[0]
                if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7 or marker == 0x01:
                    continue
                length_bytes = stream.read(2)
                if len(length_bytes) != 2:
                    return None
                length = struct.unpack(">H", length_bytes)[0]
                if length < 2:
                    return None
                segment = stream.read(length - 2)
                if len(segment) != length - 2:
                    return None
                if marker in {
                    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
                }:
                    if len(segment) < 5:
                        return None
                    height, width = struct.unpack(">HH", segment[1:5])
                    return (width, height) if width > 0 and height > 0 else None
    except OSError:
        return None


def main() -> None:
    if not SOURCE.is_dir():
        raise SystemExit(f"Dataset directory not found: {SOURCE}")

    # Hash all source splits together, so an exact copy can only be assigned
    # once even if the upstream archive placed it in multiple partitions.
    by_hash: dict[str, dict[str, object]] = {}
    rejected: list[dict[str, str]] = []
    duplicate_occurrences = 0
    source_roots = [SOURCE / split for split in ("Training", "Validation", "Testing")]

    for source_root in source_roots:
        for path in sorted(source_root.glob("*/*")):
            if not path.is_file():
                continue
            label = path.parent.name
            relative_path = path.relative_to(ROOT).as_posix()
            dimensions = jpeg_dimensions(path)
            if dimensions is None:
                rejected.append({"path": relative_path, "reason": "not a readable JPEG"})
                continue

            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            existing = by_hash.get(digest)
            if existing is not None:
                if existing["label"] != label:
                    raise SystemExit(
                        f"Exact duplicate has conflicting labels: {existing['path']} and {relative_path}"
                    )
                duplicate_occurrences += 1
                continue

            width, height = dimensions
            by_hash[digest] = {
                "path": relative_path,
                "label": label,
                "sha256": digest,
                "width": width,
                "height": height,
            }

    by_label: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in by_hash.values():
        by_label[str(item["label"])].append(item)

    records: list[dict[str, object]] = []
    counts: dict[str, dict[str, int]] = {}
    for label in sorted(by_label):
        samples = sorted(by_label[label], key=lambda item: str(item["sha256"]))
        # Use a per-label seed so the split remains stable if class ordering changes.
        label_seed = SEED + sum((i + 1) * ord(ch) for i, ch in enumerate(label))
        random.Random(label_seed).shuffle(samples)
        n = len(samples)
        n_train = int(n * TRAIN_FRACTION)
        n_validation = int(n * VALIDATION_FRACTION)
        assignments = (
            ["train"] * n_train
            + ["validation"] * n_validation
            + ["test"] * (n - n_train - n_validation)
        )
        counts[label] = Counter(assignments)
        for item, partition in zip(samples, assignments):
            records.append({**item, "partition": partition})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "manifest.csv"
    fields = ("path", "label", "partition", "sha256", "width", "height")
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: (row["partition"], row["label"], row["path"])))

    rejected_path = OUTPUT / "excluded_files.csv"
    with rejected_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("path", "reason"))
        writer.writeheader()
        writer.writerows(rejected)

    summary = {
        "source": "RealSign-Indian-Sign-Language-Dataset",
        "seed": SEED,
        "split_method": "per-class deterministic random split after exact SHA-256 deduplication",
        "split_fractions_approx": {"train": TRAIN_FRACTION, "validation": VALIDATION_FRACTION, "test": 1 - TRAIN_FRACTION - VALIDATION_FRACTION},
        "signer_independent": False,
        "unique_valid_images": len(records),
        "exact_duplicate_occurrences_excluded": duplicate_occurrences,
        "invalid_files_excluded": len(rejected),
        "class_counts": {label: dict(counts[label]) for label in sorted(counts)},
        "manifest": "manifest.csv",
        "excluded_files": "excluded_files.csv",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {manifest_path.relative_to(ROOT)}")
    print(f"Unique valid images: {len(records)}; exact duplicates excluded: {duplicate_occurrences}; invalid files excluded: {len(rejected)}")
    print("Image-disjoint split created. Signer independence is not established.")


if __name__ == "__main__":
    main()
