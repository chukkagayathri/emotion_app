"""Face cropping and normalisation. Output matches the CNN input: 48x48x1, raw 0-255 floats
(the model rescales internally)."""
import cv2
import numpy as np

SIZE = 48


def crop_face(frame, box, margin=0.15):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    return frame[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)]


def preprocess(frame, box):
    face = crop_face(frame, box)
    if face.size == 0 or min(face.shape[:2]) < 10:
        return None
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return gray.astype("float32")[..., None]
