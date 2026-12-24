# Static alphabet recognition baseline

The first baseline extracts MediaPipe hand landmarks and trains a linear SVM.
The cleaned manifest is image-disjoint, but signer identity is unavailable, so
results are not signer-independent.

Training also includes detected hand landmarks from the English alphabet
portion of the Mendeley static ISL dataset. E1/E2 are combined as E, exact
duplicate images already present in the RealSign source are skipped, and
Mendeley rows are given weight 1.0. The locally confirmed webcam examples are
given weight 20.0 so they have more influence on the user's camera domain. The
Mendeley data is not used in validation or test scoring.
The source page restricts use to research; see
`datasets/raw/mendeley_static_isl/README.md` for attribution and terms notes.

## 1. Prepare the hand landmark model

Download Google's [Hand Landmarker full model bundle](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task)
and save it as `ai/assets/hand_landmarker.task`. The file is ignored by Git.

## 2. Extract features

From the repository root, with the project virtual environment active:

```bash
python ai/recognition/extract_landmarks.py
```

This writes `datasets/processed/realsign_static/landmarks.csv` and
`landmark_summary.json`. The CSV includes a status for each image so landmark
detection coverage can be checked before training.

## 3. Train and evaluate

```bash
python ai/recognition/train_landmark_svm.py
```

The trainer fits on `train`, reports validation and held-out test accuracy and
macro F1, and writes per-letter metrics, confusion matrices, and a local model
under `datasets/processed/realsign_static/`. The original raw dataset is not used
as a separate split. When
`datasets/processed/mendeley_static_isl/alphabet_landmarks.csv` exists, detected
Mendeley alphabet rows are added to training automatically.

## First run

The initial run processed 25,085 images. MediaPipe found at least one hand in
89.1% of training images, 89.0% of validation images, and 88.3% of test images.
Among test images with a detected hand, the linear SVM reached 99.1% accuracy
and 99.1% macro F1. Counting missed hand detections as incorrect gives 87.5%
accuracy over all test images. Treat these as provisional image-disjoint
results: signer IDs are unavailable and near-duplicate images were not removed.

## Connect the local app

The FastAPI route `POST /api/recognize/static` accepts one image as multipart
field `file`. The WebSocket route `/api/recognize/live` accepts sampled JPEG
frames and returns a prediction after each one. The React prototype streams a
frame roughly every 250 ms while the camera is running; frames are sent only
when the previous response has arrived. Choose **Choose image instead** to use
a still image.

In **Collect examples**, the app waits for a hand to be detected in four
consecutive frames, then freezes one corresponding frame and asks the user to
confirm or correct the label. The gate does not require the model to predict
the same letter repeatedly, so unstable predictions still reach review. Only a
confirmed or corrected candidate is saved.
Confirmed images and landmark features stay under the ignored local path
`datasets/interim/webcam_samples/`; streamed frames are not saved automatically.
Use a separate signer ID for each person and a new session ID for each
collection session. Vary hand position, angle, distance, and lighting. After
collecting examples, retrain with
`./.venv/bin/python ai/recognition/train_landmark_svm.py` and restart the API
to load the updated model. Webcam examples are included in training only; the
original dataset validation/test metrics do not measure webcam performance.

See the root README for local run commands.
