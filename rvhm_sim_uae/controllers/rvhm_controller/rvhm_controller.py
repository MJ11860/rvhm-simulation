"""RVHM simulation controller - UAE highway version.
Drives the four test cars under the gantry, shows their labels, and saves the
gantry camera pictures to  rvhm_sim/snapshots/  (the folder opens when the run ends).
Each car gets a clean picture, an ALERT picture (severity /10 + notification type) and a row in report.csv.
Detection and alerts are added in the next step."""
import csv
import os
import sys
import numpy as np
import cv2
from controller import Supervisor, Display
import rvhm_alerts as alerts
import rvhm_track as track

START_X, END_X, SNAP_X, SPEED = -60.0, 70.0, 16.8, 20.0   # metres, metres, metres (car centre when its rear is 14.5 m from the camera), metres/second (72 km/h)
INFO = {i: alerts.describe(i) for i in range(1, 5)}
rows = []

robot = Supervisor()
dt = int(robot.getBasicTimeStep())
cam = robot.getDevice("gantry_cam")
cam.enable(dt)
W, H = cam.getWidth(), cam.getHeight()

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
folder = os.path.join(ROOT, "snapshots")
os.makedirs(folder, exist_ok=True)


def grab():
    raw = cam.getImage()                                   # Webots gives BGRA bytes
    return np.frombuffer(raw, np.uint8).reshape((H, W, 4))[:, :, :3].copy()


def save(name, img):
    path = os.path.join(folder, name)
    cv2.imwrite(path, img)
    print("saved", path)


tracker = None              # gantry camera tracker (used for the saved pictures)
tracker_app = None         # approaching-side camera tracker (used for the approach display)
app_cam = robot.getDevice("approach_cam")
app_cam.enable(dt)
RW, RH = app_cam.getWidth(), app_cam.getHeight()


def grab_app():
    raw = app_cam.getImage()
    return np.frombuffer(raw, np.uint8).reshape((RH, RW, 4))[:, :, :3].copy()
current_car = 0
frame_no = 0
LIVE_EVERY = 4                # update the displays every 4th step (about 8 times a second)
display_app = robot.getDevice("approach_display")       # view of the car coming toward the camera
display_pov = robot.getDevice("gantry_pov_display")   # view from the gantry camera itself
DW, DH = 1280, 720


def push(dev, frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    ir = dev.imageNew(rgb.tobytes(), Display.RGB, DW, DH)
    dev.imagePaste(ir, 0, 0, False)
    dev.imageDelete(ir)


def tag_view(out, text, colour):
    """writes BEFORE / AFTER in a coloured box at the top left of the picture"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 1.2, 3)
    cv2.rectangle(out, (10, 10), (30 + tw, 30 + th + 10), colour, -1)
    cv2.putText(out, text, (20, 30 + th), font, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    return out


def annotate_live(frame, trk, tag, colour):
    box = trk.car_box(frame)
    if box is None:
        out = frame.copy()
        cv2.putText(out, "road clear", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    else:
        out = track.draw_tracked(frame, box, current_car)
    return tag_view(out, tag, colour)


def show_live():
    """approaching-side view (approach_display) + the gantry camera's own view (gantry_pov_display)"""
    push(display_app, annotate_live(grab_app(), tracker_app, "APPROACHING", (0, 140, 255)))
    if tracker is not None:
        push(display_pov, annotate_live(grab(), tracker, "DEPARTING", (60, 60, 200)))


def step():
    if robot.step(dt) == -1:                               # simulation was closed
        sys.exit(0)
    global frame_no
    frame_no += 1
    if tracker_app is not None and frame_no % LIVE_EVERY == 0:
        show_live()


robot.setLabel(0, "RVHM simulation", 0.01, 0.01, 0.07, 0x1F3A5F, 0.0, "Arial")
robot.setLabel(2, "Pictures are saved in: " + folder, 0.01, 0.95, 0.04, 0x444444, 0.0, "Arial")

step()
step()
empty = grab()
save("00_empty_road.png", empty)
tracker = track.Tracker(empty)
tracker_app = track.Tracker(grab_app())

for i in range(1, 5):
    car = robot.getFromDef(f"CAR{i}").getField("translation")
    sign = robot.getFromDef(f"SIGN{i}").getField("translation")
    score = alerts.severity(i)
    level, _, note1, note2 = alerts.level_of(score)
    note = (note1 + " " + note2).strip()
    robot.setLabel(1, f"Car {i} of 4: {INFO[i]}", 0.01, 0.075, 0.06, 0xC62828 if score else 0x2E7D32, 0.0, "Arial")
    robot.setLabel(3, f"Severity {score}/10 - {level}.  Notification: {note}", 0.01, 0.13, 0.045, 0xC62828 if score else 0x2E7D32, 0.0, "Arial")
    print(f"Car {i}: {INFO[i]} -> severity {score}/10 {level}; notification: {note}")
    current_car = i
    x, snapped = START_X, False
    while x < END_X:
        car.setSFVec3f([x, 0.0, 0.0])
        step()
        if not snapped and x >= SNAP_X:
            sign.setSFVec3f([x - 4.6, 0.0, -50.0])         # hide the label so the camera picture is clean
            step()
            clean = grab()
            save(f"car{i}_rear.png", clean)
            box = tracker.car_box(clean)
            plate, conf = track.simulated_ocr(i)
            save(f"car{i}_rear_TRACKED.png", track.draw_tracked(clean, box, i))
            save(f"car{i}_rear_ALERT.png", alerts.annotate(clean, i))
            rows.append([i, INFO[i], score, level, note, plate, f"{conf:.2f}", box is not None, f"car{i}_rear.png", f"car{i}_rear_TRACKED.png", f"car{i}_rear_ALERT.png"])
            snapped = True
        x += SPEED * dt / 1000.0
    car.setSFVec3f([START_X, 0.0, -20.0])                  # hide the car and its label again
    sign.setSFVec3f([START_X, 0.0, -50.0])
    for _ in range(int(500 / dt)):
        step()

with open(os.path.join(folder, "report.csv"), "w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["car", "defects", "severity_out_of_10", "level", "notification", "plate_simulated_ocr", "ocr_confidence", "car_detected", "clean_picture", "tracked_picture", "alert_picture"])
    writer.writerows(rows)
robot.setLabel(3, "", 0.01, 0.13, 0.045, 0x1F3A5F, 0.0, "Arial")
robot.setLabel(1, "Done: pictures + report.csv saved", 0.01, 0.075, 0.06, 0x1F3A5F, 0.0, "Arial")
print("Done. Pictures are in:", folder)
try:
    os.startfile(folder)                                   # opens the folder on Windows
except Exception:
    pass
robot.simulationSetMode(robot.SIMULATION_MODE_PAUSE)
