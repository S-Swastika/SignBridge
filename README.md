# SignBridge

SignBridge is organized as a Chrome extension, a React web application, a
shared FastAPI backend, and AI components for sign recognition and translation.

## Project structure

- `extension/` — Chrome extension for supported calls
- `web/` — settings and personalization app
- `backend/` — shared Python/FastAPI service
- `ai/` — recognition, translation, speech, and avatar components
- `shared/` — contracts and sign vocabulary shared across components
- `docs/` — architecture, setup, and evaluation notes
- `datasets/` — the single home for dataset files and generated training data
  - `raw/` — source archives and extracted datasets, including `include/`
  - `processed/` — manifests, features, metrics, and trained models
  - `interim/` — locally collected webcam examples

## Dataset acknowledgment

Boggaram, Aaptha; Boggaram, Ankith; Srinivasa Ramanujan, Ashwin; Sharma, Aryan; and R, Bharathi. *RealSign-Indian-Sign-Language-Dataset: An Open-Source Indian Sign Language Database*. [GitHub repository](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset).

The original archive is preserved at `datasets/raw/realsign/Dataset.zip` and
extracted alongside its license and citation metadata. See
[`datasets/raw/realsign/README.md`](datasets/raw/realsign/README.md) for details and
[`docs/dataset-audit.md`](docs/dataset-audit.md) for the intake audit.
Run `python3 ai/recognition/prepare_static_dataset.py` to create a deduplicated,
image-disjoint manifest for static alphabet recognition. Generated manifests
and raw image files are kept out of Git.
See [`docs/recognition-baseline.md`](docs/recognition-baseline.md) for the
MediaPipe landmark extraction and SVM training steps.

The static alphabet model also uses the English alphabet portion of the
Mendeley Data dataset *Static gestures of Indian Sign Language (ISL) for
English Alphabet, Hindi Vowels and Numerals* (DOI: 10.17632/7tsw22y96w.1).
The archive is kept under `datasets/raw/mendeley_static_isl/`; only alphabet
images are used, with E1/E2 combined as E. The dataset page describes research
use only, so retain attribution and do not redistribute or use commercially
without clarifying its terms. See
[`datasets/raw/mendeley_static_isl/README.md`](datasets/raw/mendeley_static_isl/README.md).

## Local static recognition demo

Install the backend requirements into `.venv`, then start the API from the
repository root:

```bash
./.venv/bin/python -m pip install -r backend/requirements.txt
./.venv/bin/python -m uvicorn backend.app.main:app --reload
```

In a second terminal, start the React app:

```bash
cd web
npm install
npm run dev
```

Open the local URL printed by Vite. Start live recognition to stream sampled
camera frames to the local FastAPI service, or choose an image for a one-shot
prediction. The camera stream stops when you select **Stop live recognition**.
To collect corrective examples, switch to **Collect examples** and enter a
signer ID and session ID. After a hand is detected in four consecutive frames,
the app freezes one frame and asks you to confirm or correct the predicted
letter. Only confirmed or corrected examples are saved locally in the ignored
`datasets/interim/webcam_samples/` folder.
After collecting samples, retrain with
`./.venv/bin/python ai/recognition/train_landmark_svm.py` and restart the API.

## Chrome extension prototype

The extension opens SignBridge in a standard Chrome toolbar popup. Reload the
unpacked extension at `chrome://extensions` after changing its files, then click
the SignBridge toolbar icon during a browser call. English is the only supported
caption language in this prototype. Choose either **ISL word vocabulary (590 signs)**
or **English alphabet (A–Z)**, then click **Start translation** right away to
start live recognition directly, show the SignBridge caption overlay on the call
page, and close the popup. Reopen the extension icon at any time to pause, insert
spaces, clear captions, switch recognition mode, or end the session.

Optionally, enter or create a **6-letter room code** (`POST /api/calls`) for
explicit cross-platform pairing (recommended on WhatsApp Web or Zoom where URLs
don't carry unique meeting IDs), or leave it blank to auto-match by call URL.
You can also click **Ask the other participant** to invite other SignBridge
users in the same call room to enable live English captions; starting translation
does not depend on anyone accepting. SignBridge captures the signer's own camera
locally (falling back to tab capture if camera access is unavailable), runs
MediaPipe Hand Landmarker in-browser via bundled WASM, streams only 128-float
landmark vectors to FastAPI (`/api/recognize/live-words` or `/api/recognize/live`),
and relays interim/final utterances and invitations over `/api/calls/{room_id}`
(while keeping legacy `/api/captions/auto/{room_id}` available).

Because this local prototype has no published Chrome Web Store install URL and uses
Chrome's `activeTab` permission model rather than always-on content scripts on
video-call sites, participants without the unpacked extension—or participants who
have not opened SignBridge on their call tab yet—cannot be prompted automatically
from another participant's browser. Both participants need the unpacked extension
loaded, must open SignBridge on the call tab, and must reach the same backend
(`http://127.0.0.1:8000` locally, or a deployed HTTPS/WSS endpoint for separate
machines). The extension offers two local modes: static A–Z recognition and
isolated ISL word recognition across 590 deduplicated labels combined from INCLUDE
(15 categories plus `People-2` and `Places-2`), Amrita SLR, cropped Emergency
words, `vidit031/isl-isolated-40words` (non-INCLUDE clips), and `ISL500/ISL-DATA`
(up to 4 takes per signer across 15 signers).
Word mode uses a rolling window of up to 24 frames (starting predictions once 12
frames are available and flushing shorter completed signs when hands leave) and
samples 12 frames for each prediction, matching the temporal span used during
training. Sparse clips (`< 6` active frames) are excluded and spelling variants
are merged; a confidence-gated `MLPClassifier` with temporal motion and cosine
out-of-distribution checks reached 70.5% accuracy (72.2% gated at 96.7%
coverage) and 67.7% macro F1 on a random clip holdout across 34,728 clean clips,
and 73.5% accuracy (74.8% gated) on an unseen-signer `ISL500` split. Locally
confirmed word examples under `datasets/interim/webcam_samples/confirmed_word_features.npz`
are included in retraining when present.

Download additional open-access word datasets and retrain the isolated-word
models from the repository root with:

```bash
./.venv/bin/python ai/recognition/download_word_datasets.py
./.venv/bin/python ai/recognition/train_word_svm.py
./.venv/bin/python ai/recognition/train_word_batches.py
```

## Backend API, persistence, and tests

The FastAPI backend ([`backend/app/main.py`](backend/app/main.py)) includes:

- **Auth & user APIs** (`/api/auth/*`, `/api/me/settings`, `/api/me/dictionary`, opt-in `/api/me/history`) backed by SQLite ([`backend/app/storage/store.py`](backend/app/storage/store.py); configurable via `SIGNBRIDGE_DB_PATH`, `SIGNBRIDGE_JWT_SECRET`, and `SIGNBRIDGE_ALLOWED_ORIGINS`).
- **Recognition & personalization** (`/api/recognize/vocabulary`, `/api/recognize/static`, `/api/recognize/static-samples`, `/api/recognize/word-samples`, `/api/recognize/live`, and `/api/recognize/live-words` accepting JPEG bytes or JSON landmark/flush/reset events with pause-based utterance segmentation).
- **Bidirectional call rooms & translation** (`POST /api/calls` room-code generator, `WS /api/calls/{room_id}` typed bidirectional events, legacy `WS /api/captions/auto/{room_id}`, and `POST /api/translate/gloss-to-text` / `POST /api/translate/text-to-isl`).
- **Shared contracts** in [`shared/api-schemas/contracts.json`](shared/api-schemas/contracts.json) and [`shared/sign-vocabulary/vocabulary.json`](shared/sign-vocabulary/vocabulary.json).

Run the backend test suite from the repository root:

```bash
./.venv/bin/python -m pip install -r backend/requirements-dev.txt
./.venv/bin/python -m pytest backend/tests -v
```
Continuous sentence translation and Hindi language translation are not implemented.
