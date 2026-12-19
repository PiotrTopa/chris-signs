# lanecamd against Argoverse 2 (rear cameras with 3D ground truth)

Argoverse 2 sensor dataset: public S3 bucket (no login), CC BY-NC-SA 4.0. Each 16 s log has `ring_rear_left` /
`ring_rear_right` video (20 fps, 2048x1550) and cuboids of every vehicle in the car's frame at 10 Hz.

Work in a data directory with a venv holding `pyarrow pillow numpy` (`venv/`), not in this repo:

    scan.py                    rank the val logs (needs scan/<log>/annotations.feather + city_SE3_egovehicle.feather)
    fetch.sh <log-id>          rear cameras + calibration + annotations, and 800 px wide copies in small-<log8>/
    evalcam.py <log-id> <camera> --run     replay on poco2 (`lanecamd --images`), compare positions, speeds, lane guard

The frames must be copied to poco2 `~/lanecam/av2/small-<log8>/` first. The lens distortion of the dataset's
cameras is not corrected.

Results 2026-12-19 (logs f6cc0ebf, 19f53e16: traffic following in the adjacent lanes; 02678d04: quiet street):

| true range | range error, median abs | across, median abs | closing speed error, median abs |
|---|---|---|---|
| 0-10 m | 1.0-1.5 m (bias +1 m) | 0.1-0.4 m | 0.2-0.3 m/s |
| 10-20 m | 1.0-1.5 m | 0.4-0.6 m | 0.3-0.4 m/s |
| 20-35 m | 0.8-1.9 m | 0.4-0.7 m | 0.5-1.0 m/s |
| 35-80 m | 3-7 m | 1.8-2.7 m | 2.8-3.7 m/s |

Lane guard, per frame, against the same rule applied to the ground truth: lane not free -> reported clear in
1-8 % of frames; lane free -> blocked in 0-13 % on the quiet log (the busy logs have too few free frames to say).

## Through the full stack (2026-12-19)

roadsense + chris-integrator running on the car phone (bench, live front camera), integrator source
`{"kind":"camera_objects","id":"ring_rear_left","mount":{"x_m":1.09,"y_m":0.12,"yaw_deg":153.4}}`, the recorded ego
speed fed as `motion` by `feedsample.py` on the phone (it also logs `/v2/tracks`), and on poco2
`lanecamd --images av2/small-f6cc0ebf/ring_rear_left ... --realtime --post http://10.42.0.1:8090/v2/vehicle`.
184 scans posted (11.5 Hz), all accepted; the integrator assigned 1178 of 1214 detections to tracks. Its tracks behind
the car against the ground truth (vehicle centres): 60 % within 6 m of a real vehicle; of those, along-track error
median abs 0.8 m (0-15 m behind), 2.0 m (15-30 m), 2.8 m (30-80 m); across 0.1-1.2 m; relative speed 0.9 m/s.
The integrator derives the velocity itself and does not use lanecamd's.
