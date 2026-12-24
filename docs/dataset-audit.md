# RealSign dataset audit

## Scope

Audited the extracted `Training`, `Validation`, and `Testing` class folders
under `datasets/raw/realsign/`. Checked file counts, JPEG signatures and dimensions,
exact SHA-256 duplicates, and ZIP integrity. The `Letters` reference folder was
counted separately. Raw files were left unchanged.

## Findings

- The three splits contain 25,977 files in 26 class folders: Training 18,198,
  Validation 2,579, and Testing 5,200.
- Two files named `Testing/E/301.jpg` and `Testing/K/301.jpg` are each 314-byte
  Python source scripts, not images. The archive preserves them as-is. Excluding
  these, all 25,975 split files have valid JPEG signatures and readable image
  dimensions. There are 12,517 distinct image dimensions, so preprocessing
  should resize or crop consistently.
- Training counts are 700 per class except H and I, which have 699 each.
- Validation counts are 100 per class except J, Q, U, and Y, which have 101;
  K has 75.
- Testing counts are 200 per class in the file listing, but E and K each have
  only 199 valid image files after excluding the mislabeled scripts.
- Among valid images, there are 890 repeated file occurrences with identical
  SHA-256 hashes. Of these, 711 cross split occurrences share the same label:
  99 between Training and Validation, 611 between Training and Testing, and 1
  between Validation and Testing. No cross split exact duplicate had conflicting
  labels. Exact duplicates also occur within splits.
- `unzip -t datasets/raw/realsign/Dataset.zip` completed with no archive errors.
- The source describes four signers but does not map signers to splits.

## Cleanup applied

The raw dataset remains unchanged. Run
`python3 ai/recognition/prepare_static_dataset.py` to regenerate the clean
manifest under `datasets/processed/realsign_static/`. The script pools all three
source splits, excludes files without a valid JPEG frame header, deduplicates
by exact SHA-256, and deterministically assigns each remaining image once to a
stratified 70/15/15 train/validation/test split. The generated manifest has
25,085 unique valid images; 890 exact duplicate occurrences and two invalid
files are excluded.

This removes exact-image leakage from the generated split. Since signer IDs are
unavailable, describe evaluation as image-disjoint, not signer-independent.
Do not use the original Testing folder for a headline test score.
