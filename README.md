# SignBridge 
<!-- :) -->
SignBridge is organized as a Chrome extension, a React web application, a
shared FastAPI backend, and AI components for sign recognition and translation.

## Project structure

- `extension/` — Chrome extension for supported calls
- `web/` — settings and personalization app
- `backend/` — shared Python/FastAPI service
- `ai/` — recognition, translation, speech, and avatar components
- `shared/` — contracts and sign vocabulary shared across components
- `docs/` — architecture, setup, and evaluation notes

## Dataset acknowledgment

Boggaram, Aaptha; Boggaram, Ankith; Srinivasa Ramanujan, Ashwin; Sharma, Aryan; and R, Bharathi. *RealSign-Indian-Sign-Language-Dataset: An Open-Source Indian Sign Language Database*. [GitHub repository](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset).

The original archive is preserved at `data/raw/realsign/Dataset.zip` and
extracted alongside its license and citation metadata. See
[`data/raw/realsign/README.md`](data/raw/realsign/README.md) for details and
[`docs/dataset-audit.md`](docs/dataset-audit.md) for the intake audit.
Run `python3 ai/recognition/prepare_static_dataset.py` to create a deduplicated,
image-disjoint manifest for static alphabet recognition. Generated manifests
and raw image files are kept out of Git.
See [`docs/recognition-baseline.md`](docs/recognition-baseline.md) for the
MediaPipe landmark extraction and SVM training steps.

The static alphabet model also uses the English alphabet portion of the
Mendeley Data dataset *Static gestures of Indian Sign Language (ISL) for
English Alphabet, Hindi Vowels and Numerals* (DOI: 10.17632/7tsw22y96w.1).
The archive is kept under `data/raw/mendeley_static_isl/`; only alphabet
images are used, with E1/E2 combined as E. The dataset page describes research
use only, so retain attribution and do not redistribute or use commercially
without clarifying its terms. See
[`data/raw/mendeley_static_isl/README.md`](data/raw/mendeley_static_isl/README.md).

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
`data/interim/webcam_samples/` folder.
After collecting samples, retrain with
`./.venv/bin/python ai/recognition/train_landmark_svm.py` and restart the API.

## Chrome extension prototype

The extension opens SignBridge in a standard Chrome toolbar popup. Reload the
unpacked extension at `chrome://extensions` after changing its files, then click
the SignBridge toolbar icon during a browser call. Choose a target language and
start the session. SignBridge pairs extension instances by hashing the current
call URL; the receiver's captions are overlaid on their call page. The signer
selects **Start live recognition** to capture the call tab and send sampled
frames to the local API at `http://127.0.0.1:8000`.

Caption relay uses the FastAPI websocket at `/api/captions/auto/{room_id}`. Both
participants need the extension and must connect to the same reachable backend.
The current extension points to localhost, so this works only when both browser
instances can reach that same machine. For participants on separate computers,
deploy the backend with HTTPS/WSS and configure the extension to use its public
address. The trained model currently recognizes stabilized A–Z letter poses;
it does not recognize complete words or translate them into Hindi.
