import math
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

MODEL_PATH = Path("models/pose_landmarker_lite.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23),
         (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]

if not MODEL_PATH.exists():
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_poses=2)
landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

source = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(source)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
frame_no = 0
prev_wrists = None
speed = 0.0

while True:
    success, frame = cap.read()
    if not success:
        break
    h, w = frame.shape[:2]
    if w > 960:
        frame = cv2.resize(frame, (960, int(h * 960 / w)))
        h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_image, int(frame_no * 1000 / fps))
    frame_no += 1

    speed = 0.0
    for person in result.pose_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in person]
        for a, b in BONES:
            cv2.line(frame, points[a], points[b], (0, 255, 0), 2)
        for point in points:
            cv2.circle(frame, point, 4, (0, 255, 255), -1)

    if result.pose_landmarks:
        first = result.pose_landmarks[0]
        wrists = [(first[i].x, first[i].y) for i in (15, 16)]
        if prev_wrists:
            moved = sum(math.dist(a, b) for a, b in zip(wrists, prev_wrists)) / 2
            speed = moved * fps
        prev_wrists = wrists
    else:
        prev_wrists = None

    cv2.putText(frame, f"Arm motion: {speed:.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("Pose demo (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

print("Frames processed:", frame_no)

cap.release()
landmarker.close()
cv2.destroyAllWindows()