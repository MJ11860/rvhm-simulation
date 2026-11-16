"""Severity rating and notification type for the RVHM simulation.
For now the rating comes from the KNOWN faults of each test car (same scoring rules as the
prototype). In the next step it will come from the detection run on the camera picture."""
import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX

# fault name, points   (one light out = 4, flat tire below 60 % height = 7)
FAULTS = {
    1: [],
    2: [("Taillight off (right)", 4)],
    3: [("Flat tire (rear left)", 7)],
    4: [("Taillight off (right)", 4), ("Flat tire (rear left)", 7)],
}


def severity(car_id):
    return min(10, sum(points for _, points in FAULTS[car_id]))


def describe(car_id):
    names = [name for name, _ in FAULTS[car_id]]
    return " + ".join(names) if names else "No defects"


def level_of(score):
    """returns (level name, BGR colour, notification line 1, notification line 2)"""
    if score == 0:
        return "OK", (60, 150, 60), "None - vehicle is OK", ""
    if score <= 3:
        return "MINOR", (0, 150, 200), "SMS / app report after the trip", ""
    if score <= 6:
        return "MODERATE", (0, 120, 230), "Voice message + SMS report after the trip", ""
    return "CRITICAL", (40, 40, 200), "Alert sound + voice message NOW", "+ roadside sign + SMS report"


def annotate(img, car_id):
    """banner at the TOP of the picture (the car is in the middle, so it stays visible)"""
    score = severity(car_id)
    level, colour, line1, line2 = level_of(score)
    out = img.copy()
    h, w = out.shape[:2]
    k = w / 914.0                                          # text scale for the picture width
    bh = int(112 * k)
    white = (255, 255, 255)
    cv2.rectangle(out, (0, 0), (w, bh), colour, -1)
    cv2.putText(out, f"CAR {car_id} | {describe(car_id)}", (int(10 * k), int(24 * k)), FONT, 0.62 * k, white, max(1, int(2 * k)), cv2.LINE_AA)
    cv2.putText(out, f"SEVERITY {score}/10 - {level}", (int(10 * k), int(56 * k)), FONT, 0.75 * k, white, max(1, int(2 * k)), cv2.LINE_AA)
    for n in range(10):                                    # rating meter
        x = w - int(225 * k) + int(n * 21 * k)
        cv2.rectangle(out, (x, int(36 * k)), (x + int(18 * k), int(58 * k)), white, -1 if n < score else max(1, int(k)))
    cv2.putText(out, "Notification: " + line1, (int(10 * k), int(84 * k)), FONT, 0.55 * k, white, max(1, int(k)), cv2.LINE_AA)
    if line2:
        cv2.putText(out, line2, (int(10 * k), int(104 * k)), FONT, 0.55 * k, white, max(1, int(k)), cv2.LINE_AA)
    return out
