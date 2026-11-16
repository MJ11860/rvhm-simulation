"""
RVHM Prototype - Roadside Vehicle Health Monitoring (proof of concept)
Ajman University - Computer Engineering Graduation Project

Pipeline: video -> vehicle detection -> ROI analysis (lights, tires)
          -> severity score (1-10) -> JSON alert log.

NOTE: Detection here uses classical OpenCV (background subtraction + colour
analysis) so it runs anywhere. In the full project, detect_vehicles() is
replaced by YOLO + ByteTrack, and the ROI checks by trained CNN classifiers.
Usage:  python rvhm_prototype.py input.mp4 [--out out.mp4]
"""
import cv2, json, sys, time
import numpy as np

# ---------- Stage 1: vehicle detection (stand-in for YOLO + ByteTrack) ----------
class RefBackground:
    """Fixed-camera gantry: the empty road is learned from the first frame,
    then slowly updated where no vehicle is present."""
    def __init__(self): self.ref = None
    def apply(self, frame):
        g = cv2.GaussianBlur(frame, (7, 7), 0).astype(np.float32)
        if self.ref is None: self.ref = g
        diff = cv2.absdiff(g, self.ref).max(axis=2)
        mask = (diff > 30).astype(np.uint8) * 255
        if np.count_nonzero(mask) < 500:                       # road empty -> adapt
            self.ref = 0.95 * self.ref + 0.05 * g
        return mask

def make_detector():
    return RefBackground()

def detect_vehicles(frame, bg, min_area=6000):
    mask = bg.apply(frame)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > min_area]

# ---------- Stage 2a: light check (left/right symmetry) ----------
def check_lights(frame, box):
    x, y, w, h = box
    roi = frame[y + int(0.35*h): y + int(0.70*h), x: x + w]           # lamp band
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 120, 150), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 150), (180, 255, 255))
    half = roi.shape[1] // 2
    left, right = int(np.count_nonzero(red[:, :half])), int(np.count_nonzero(red[:, half:]))
    lit = [left > 40, right > 40]
    return {"left_on": lit[0], "right_on": lit[1], "failed": not all(lit)}

# ---------- Stage 2b: tire check (left/right height ratio) ----------
def tire_heights(frame, box):
    x, y, w, h = box
    band = frame[y + int(0.70*h): y + h, x: x + w]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    dark = (gray < 45).astype(np.uint8)
    half = dark.shape[1] // 2
    def height(m):
        rows = np.where(m.sum(axis=1) > 8)[0]
        return 0 if len(rows) == 0 else rows.max() - rows.min() + 1
    return height(dark[:, :half]), height(dark[:, half:])

def check_tires(frame, box, ratio_thresh=0.80):
    hl, hr = tire_heights(frame, box)
    if min(hl, hr) == 0 or max(hl, hr) == 0:
        return {"left_h": hl, "right_h": hr, "ratio": 0.0, "flat": False}
    ratio = min(hl, hr) / max(hl, hr)
    return {"left_h": int(hl), "right_h": int(hr), "ratio": round(float(ratio), 2),
            "flat": ratio < ratio_thresh, "side": "left" if hl < hr else "right"}

# ---------- Stage 3: severity scoring ----------
def severity(lights, tires):
    score, issues = 0, []
    if lights["failed"]:
        both_off = not lights["left_on"] and not lights["right_on"]
        score += 6 if both_off else 4
        issues.append("Both lights out" if both_off else "One light out")
    if tires["flat"]:
        score += 5 if tires["ratio"] > 0.6 else 7
        issues.append(f"Under-inflated/flat tire ({tires['side']})")
    return min(score, 10), issues

# ---------- Stage 4: voice alert (simulated owner lookup) ----------
OWNERS = {"SIMULATED-0000": "Demo Owner"}          # real system: authority registration data

def speak_alert(alert):
    """Speak critical alerts (severity >= 7) with text-to-speech; print otherwise."""
    msg = f"Warning. {', '.join(alert['issues'])}. Pull over safely."
    print(f"[ALERT to {OWNERS.get(alert['plate'], 'unknown')}] severity {alert['severity']}/10: {msg}")
    if alert["severity"] >= 7:
        try:
            import pyttsx3
            engine = pyttsx3.init(); engine.say(msg); engine.runAndWait()
        except Exception:
            pass                                        # TTS not installed: text only

# ---------- Main loop ----------
def run(path, out_path=None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)) if out_path else None
    bg, alerts, n, t0 = make_detector(), [], 0, time.time()
    seen, last_saved = {}, None
    while True:
        ok, frame = cap.read()
        if not ok: break
        n += 1
        for box in detect_vehicles(frame, bg):
            x, y, w, h = box
            # analyse only when the vehicle is fully inside the frame (stable view)
            if x < 5 or x + w > W - 5 or y + h > H - 5 or w < 150: continue
            lights, tires = check_lights(frame, box), check_tires(frame, box)
            score, issues = severity(lights, tires)
            colour = (0, 0, 255) if score else (0, 200, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
            label = f"Severity {score}/10: " + ", ".join(issues) if score else "OK"
            cv2.putText(frame, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
            key = str(issues)
            if score and frame_gap(seen, n, key):
                seen[key] = n
                alerts.append({"frame": n, "time_s": round(n / fps, 2), "severity": score,
                               "issues": issues, "plate": "SIMULATED-0000"})
                if last_saved is None and out_path:
                    cv2.imwrite(out_path.replace(".mp4", "_alert.jpg"), frame); last_saved = n
        if writer: writer.write(frame)
    dt = time.time() - t0
    cap.release(); writer and writer.release()
    return {"frames": n, "processing_fps": round(n / dt, 1), "alerts": alerts}

def frame_gap(seen, n, key=None, gap=70):
    """Report each defect once per vehicle pass (avoid duplicate alerts)."""
    return n - seen.get(key, -10**9) > gap

if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    result = run(src, out)
    for a in result["alerts"]: speak_alert(a)
    print(json.dumps(result, indent=2))
    json.dump(result, open("alerts.json", "w"), indent=2)
