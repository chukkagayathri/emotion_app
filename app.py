"""Flask backend: OpenCV webcam worker + MJPEG stream + JSON APIs."""
import base64
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

from core.analytics import SessionAnalytics
from core.detector import FaceDetector, draw_landmarks
from core.inference import ExpressionClassifier
from core.preprocess import preprocess

CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", 0))
COLORS = {"happy": (60, 200, 90), "sad": (230, 140, 60), "angry": (60, 60, 230),
          "surprised": (40, 200, 240), "fearful": (200, 90, 170), "neutral": (170, 170, 170)}

app = Flask(__name__)
clf = ExpressionClassifier()
analytics = SessionAnalytics(clf.labels)
upload_detector, upload_lock = FaceDetector(static=True), threading.Lock()


def analyse(frame, detector, smooth):
    """Detect faces, classify, and annotate `frame` in place. Returns list of face results."""
    faces = detector.detect(frame)
    crops = [(f, preprocess(frame, f["box"])) for f in faces]
    crops = [(f, c) for f, c in crops if c is not None]
    results = []
    if crops:
        probs = clf.predict([c for _, c in crops], smooth=smooth)
        for i, ((f, _), p) in enumerate(zip(crops, probs)):
            label, conf = clf.top(p)
            results.append({"id": i + 1, "label": label, "confidence": round(conf, 3),
                            "probs": {l: round(float(v), 3) for l, v in zip(clf.labels, p)}, "box": list(f["box"])})
            x1, y1, x2, y2 = f["box"]
            color = COLORS.get(label, (255, 255, 255))
            draw_landmarks(frame, f)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"#{i + 1} {label} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(frame, text, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return results


class CameraWorker:
    def __init__(self):
        self.running, self.jpeg, self.state, self.error = False, None, {"faces": [], "fps": 0}, None
        self._thread = None

    def start(self):
        if self.running:
            return True
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            self.error = f"Could not open camera index {CAMERA_INDEX}. Check permissions or set CAMERA_INDEX."
            return False
        self.error, self.running = None, True
        self._thread = threading.Thread(target=self._loop, args=(cap,), daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=3)

    def _loop(self, cap):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        detector, last, fps = FaceDetector(static=False), time.time(), 0.0
        while self.running:
            ok, frame = cap.read()
            if not ok:
                self.error, self.running = "Camera stopped returning frames.", False
                break
            frame = cv2.flip(frame, 1)
            results = analyse(frame, detector, smooth=True)
            analytics.log(results)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
            last = now
            self.state = {"faces": results, "fps": round(fps, 1), "ts": now}
            self.jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        cap.release()
        self.running = False
        self.state = {"faces": [], "fps": 0}


cam = CameraWorker()


@app.route("/")
def index():
    return render_template("index.html", labels=clf.labels)


@app.route("/video_feed")
def video_feed():
    def gen():
        while cam.running:
            if cam.jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + cam.jpeg + b"\r\n"
            time.sleep(0.03)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/camera/<action>")
def camera(action):
    ok = cam.start() if action == "start" else (cam.stop() or True)
    return jsonify(running=cam.running, ok=ok, error=cam.error)


@app.get("/api/state")
def state():
    return jsonify(running=cam.running, error=cam.error, **cam.state)


@app.get("/api/analytics")
def get_analytics():
    return jsonify(summary=analytics.summary(), trend=analytics.trend(), history=analytics.history(15))


@app.post("/api/reset")
def reset():
    analytics.reset()
    return jsonify(ok=True)


@app.get("/api/export.csv")
def export():
    return Response(analytics.to_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=expression_session.csv"})


@app.get("/api/metrics")
def metrics():
    p = Path("models/metrics.json")
    return jsonify(json.loads(p.read_text()) if p.exists() else {})


@app.post("/api/upload")
def upload():
    f = request.files.get("image")
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR) if f else None
    if img is None:
        return jsonify(error="Upload a valid JPG/PNG image."), 400
    h, w = img.shape[:2]
    if max(h, w) > 1280:
        s = 1280 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
    with upload_lock:
        results = analyse(img, upload_detector, smooth=False)
    b64 = base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()
    return jsonify(faces=results, image="data:image/jpeg;base64," + b64)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True)
