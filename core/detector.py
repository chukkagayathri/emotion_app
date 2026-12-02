"""Multi-face detection + landmarks using MediaPipe Face Mesh (468 points)."""
import cv2
import mediapipe as mp
import numpy as np

_fm = mp.solutions.face_mesh
NOSE = [1, 2, 4, 5, 6, 19, 94, 98, 168, 195, 197, 327, 331, 275, 45, 220]
# BGR colours per landmark group
GROUPS = [
    (_fm.FACEMESH_LEFT_EYE, (255, 200, 60)), (_fm.FACEMESH_RIGHT_EYE, (255, 200, 60)),
    (_fm.FACEMESH_LEFT_EYEBROW, (80, 200, 255)), (_fm.FACEMESH_RIGHT_EYEBROW, (80, 200, 255)),
    (_fm.FACEMESH_LIPS, (120, 120, 255)),
]


class FaceDetector:
    def __init__(self, static=False, max_faces=5):
        self.mesh = _fm.FaceMesh(static_image_mode=static, max_num_faces=max_faces,
                                 min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        res = self.mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        faces = []
        for lm in res.multi_face_landmarks or []:
            pts = np.array([(p.x * w, p.y * h) for p in lm.landmark], dtype=np.float32)
            x1, y1 = pts.min(0).astype(int)
            x2, y2 = pts.max(0).astype(int)
            faces.append({"box": (max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))),
                          "landmarks": pts})
        faces.sort(key=lambda f: f["box"][0])  # stable left-to-right ids
        return faces


def draw_landmarks(img, face):
    pts = face["landmarks"]
    for conns, color in GROUPS:
        for a, b in conns:
            cv2.line(img, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), color, 1, cv2.LINE_AA)
    for i in NOSE:
        cv2.circle(img, tuple(pts[i].astype(int)), 1, (90, 230, 120), -1, cv2.LINE_AA)
