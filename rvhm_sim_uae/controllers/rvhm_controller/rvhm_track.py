"""Step 2: car tracking box + simulated plate reading.
Tracking: the empty-road picture is the reference; anything that differs is the car.
Plate reading (OCR) is SIMULATED: it returns the plate printed on that car in cars.json,
with a fixed confidence, so the pipeline can be shown before real OCR is added."""
import json
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "cars.json")) as fh:
    CARS = json.load(fh)
BLUE = (255, 90, 0)          # BGR, a strong blue
MIN_AREA = 8000              # pixels; ignores small specks


SCALE = 0.5                  # detection runs on a half-size image (4x fewer pixels)


class Tracker:
    def __init__(self, empty_frame, min_area=MIN_AREA):
        small = cv2.resize(empty_frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        self.ref = cv2.GaussianBlur(small, (7, 7), 0).astype(np.float32)
        self.min_area = min_area * SCALE * SCALE

    def car_box(self, frame):
        small = cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(small, (7, 7), 0).astype(np.float32)
        diff = cv2.absdiff(g, self.ref).max(axis=2)
        mask = ((diff > 30) * 255).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) > self.min_area]
        if not cnts:
            return None
        x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        s = 1.0 / SCALE
        return int(x * s), int(y * s), int(w * s), int(h * s)


def simulated_ocr(car_id):
    """Returns (plate text, confidence). Replace with PaddleOCR later."""
    return CARS[str(car_id)]["plate"], 0.97


def draw_tracked(frame, box, car_id):
    out = frame.copy()
    if box is None:
        cv2.putText(out, "car not detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return out
    x, y, w, h = box
    plate, conf = simulated_ocr(car_id)
    cv2.rectangle(out, (x, y), (x + w, y + h), BLUE, 4)
    label = f"car  |  plate {plate}  ({conf:.0%})"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    top = max(0, y - th - 14)
    cv2.rectangle(out, (x, top), (x + tw + 12, top + th + 12), BLUE, -1)
    cv2.putText(out, label, (x + 6, top + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out
