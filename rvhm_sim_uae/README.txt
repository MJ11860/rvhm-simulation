MAIN VERSION (fast controller, runs at about 1x). Based on v12.

RVHM simulation - UAE highway version, step 2 (Webots project)
1. Unzip into a NEW folder.
2. Open Webots > File > Open World... > worlds\rvhm_uae.wbt
3. Press Play. Four cars drive under the gantry at 72 km/h.
4. Results are in the "snapshots" folder (opens by itself when the run finishes):
   carN_rear.png          clean camera picture
   carN_rear_TRACKED.png  blue box around the car, with the simulated plate reading
   carN_rear_ALERT.png    severity /10 and notification type
   report.csv             all results, including plate and whether the car was detected
LIVE: after Play, open Overlays and use these two DISPLAY overlays (they show the blue box):
  gantry_pov_display   DEPARTING: the view from the gantry camera; the car going away from it
  approach_display     APPROACHING: the view from the gantry looking back the other way; the car coming toward the camera
Do not open the CAMERA overlays (gantry_cam, approach_cam). They show the raw picture with no box and are not needed.
