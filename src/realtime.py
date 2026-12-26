import sys
from collections import deque

import os
import time
from alert import send_alert
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "models/best_transfer_224.keras"
IMG_SIZE = 224
WINDOW = 8
PREDICT_EVERY = 5
THRESHOLD = 0.5
SUSTAIN = 3
COOLDOWN = 300

model = tf.keras.models.load_model(MODEL_PATH)
source = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(source)

recent = deque(maxlen=WINDOW)
frame_count = 0
avg_prob = 0.0
high_count = 0
last_alert = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    h, w = frame.shape[:2]
    if w > 960:
        frame = cv2.resize(frame, (960, int(h * 960 / w)))
    frame_count += 1

    if frame_count % PREDICT_EVERY == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE)).astype("float32")
        prob = model(rgb[np.newaxis], training=False).numpy()[0][0]
        recent.append(float(prob))
        avg_prob = float(np.mean(recent))
        high_count = high_count + 1 if avg_prob > THRESHOLD else 0
        if high_count>= SUSTAIN and time.time() - last_alert > COOLDOWN:
            os.makedirs("outputs/alerts", exist_ok=True)
            snapshot = f"outputs/alerts/alert_{int(time.time())}.jpg"
            cv2.imwrite(snapshot,frame)
            send_alert(snapshot, avg_prob)
            last_alert = time.time()

    is_assault = avg_prob > THRESHOLD
    label = "ASSAULT" if is_assault else "Normal"
    color = (0, 0, 255) if is_assault else (0, 200, 0)
    cv2.putText(frame, f"{label} ({avg_prob:.2f})", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.imshow("Assault Detection (press q to quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()