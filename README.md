# Expression Analyzer

Real-time webcam analysis of **visible facial expressions** (happy, sad, angry, surprised, fearful, neutral).
Flask + OpenCV + MediaPipe Face Mesh + a Keras CNN trained on FER-2013.

> **Scope and limits.** The model maps facial muscle patterns to expression categories. It does not know what anyone
> feels, and facial expressions do not reliably reveal emotion, personality or mental health. FER-2013 labels are noisy
> (human agreement is ~65%), so expect roughly 60-68% test accuracy. Do not use it for hiring, education, security,
> medical or other decisions about people. Only analyze people who know and consent. Frames are processed in memory
> and never saved.

## Architecture
```
app.py              Flask routes, camera worker thread (OpenCV), MJPEG stream, upload endpoint
core/detector.py    MediaPipe Face Mesh: up to 5 faces, bounding boxes, eye/eyebrow/nose/lip landmarks
core/preprocess.py  Crop (+15% margin) -> grayscale -> 48x48
core/inference.py   Keras model, batch inference for all faces, per-face EMA smoothing
core/analytics.py   Session history, summaries, trend buckets, CSV export
train.py            Trains on FER-2013, saves model + evaluation metrics (accuracy/precision/recall/F1/confusion matrix)
templates/index.html Dashboard (live feed, face cards, distribution chart, trend, history, upload, metrics)
```

## Setup (Python 3.10-3.11 recommended)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Model setup
1. Download FER-2013 (image-folder version, e.g. Kaggle "msambare/fer2013") and extract to:
   `data/fer2013/train/<class>/*.png` and `data/fer2013/test/<class>/*.png`
   (classes: angry, disgust, fear, happy, neutral, sad, surprise; `disgust` is ignored).
2. Train and evaluate (about 20-40 min on a GPU, longer on CPU):
   ```bash
   python train.py --data data/fer2013 --epochs 60
   ```
   This writes `models/emotion_cnn.keras`, `models/labels.json` and `models/metrics.json`, and prints the
   classification report and confusion matrix on the held-out test split.
3. **Using your own pretrained model instead:** save a Keras model taking `48x48x1` grayscale input (raw 0-255; add a
   `Rescaling(1/255)` layer inside) with a 6-way softmax, and put the output order in `models/labels.json`.

## Run
```bash
python app.py        # then open http://127.0.0.1:5000 and press "Start camera"
```
Set `CAMERA_INDEX=1` to use another camera. The dashboard loads Chart.js from a CDN; to run fully offline, download it
and change the `<script>` tag. On macOS, grant camera permission to your terminal app.

## Testing
```bash
pytest -q
```
Unit tests cover preprocessing, analytics, the detector on a blank frame, and the model output contract (skipped until
a model is trained). Manual end-to-end checklist:
1. Start camera: video appears with a face box, landmarks and label; fps is shown.
2. Two or more faces in view: each gets its own box, card and entry in the Face selector.
3. Cover the camera or leave frame: face cards clear, no errors.
4. Make clearly different expressions: confidence bars and the live chart shift; history and trend fill in.
5. Reset session empties analytics; Export CSV downloads the history.
6. Upload a JPG/PNG with faces: annotated image and per-face probabilities; a non-face image shows "No face found".
7. Stop camera, then start again: works without restarting the server.

## Notes
- Smoothing (EMA, `smoothing=0.5` in `core/inference.py`) trades responsiveness for stability.
- Face ids are assigned left to right each frame, so they can swap if people cross paths.
- History is stored in memory for the current server session only.
