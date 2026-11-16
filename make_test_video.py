"""Generates a synthetic rear-view test video: 4 cars pass the camera.
Car 1: healthy | Car 2: one taillight out | Car 3: flat tire | Car 4: healthy"""
import cv2, numpy as np
W, H, FPS = 960, 540, 25
cars = [dict(left=True, right=True, tire_l=60, tire_r=60, colour=(170, 120, 60)),
        dict(left=True, right=False, tire_l=60, tire_r=60, colour=(90, 90, 160)),
        dict(left=True, right=True, tire_l=60, tire_r=36, colour=(60, 150, 90)),
        dict(left=True, right=True, tire_l=60, tire_r=60, colour=(150, 150, 150))]
vw = cv2.VideoWriter("test_traffic.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
road = np.full((H, W, 3), (95, 95, 95), np.uint8)
cv2.rectangle(road, (0, 0), (W, 170), (200, 180, 150), -1)           # sky/horizon
for cx in range(0, W, 80): cv2.line(road, (cx, 400), (cx + 40, 400), (200, 200, 200), 3)
rng = np.random.default_rng(1)
def draw_car(f, x, c):
    y0 = 200; w, h = 300, 260
    cv2.rectangle(f, (x, y0), (x + w, y0 + h - 60), c, -1)                   # body
    cv2.rectangle(f, (x + 50, y0 - 40), (x + w - 50, y0 + 40), (60, 60, 60), -1)  # rear window
    cv2.rectangle(f, (x + 110, y0 + 110), (x + w - 110, y0 + 150), (230, 230, 230), -1)  # plate
    for lx, on in ((x + 15, c_on[0]), (x + w - 75, c_on[1])):                # taillights
        cv2.rectangle(f, (lx, y0 + 90), (lx + 60, y0 + 130), (0, 0, 230) if on else (40, 40, 70), -1)
    for tx, th in ((x + 20, c_h[0]), (x + w - 100, c_h[1])):                 # tires
        cv2.rectangle(f, (tx, y0 + h - 60 + (60 - th)), (tx + 80, y0 + h), (15, 15, 15), -1)
frames_per_car, gap = 90, 25
for car in cars:
    c_on, c_h = (car["left"], car["right"]), (car["tire_l"], car["tire_r"])
    for i in range(frames_per_car + gap):
        f = road.copy()
        if i < frames_per_car:
            x = int(-320 + (W + 340 - 0) * i / frames_per_car * 1.0) if False else int(-320 + (W + 320) * i / frames_per_car)
            draw_car(f, x, car["colour"])
        f = cv2.add(f, rng.integers(0, 8, f.shape, dtype=np.uint8))
        vw.write(f)
vw.release()
print("test_traffic.mp4 created")
