import cv2
import numpy as np
from pathlib import Path

RAW_DIR = Path("data/raw")
FRAMES_DIR = Path("data/frames")
NUM_FRAMES = 16
IMG_SIZE = 224

def extract_frames(video_path,save_dir):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return

    indicas = np.linspace(0, total-1, NUM_FRAMES, dtype=int)
    for i , idx in enumerate(indicas):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.resize(frame, (IMG_SIZE,IMG_SIZE))
        cv2.imwrite(str(save_dir/f"{video_path.stem}_{i:02d}.jpg"),frame)
    cap.release()

for class_dir in RAW_DIR.iterdir():
    out_dir = FRAMES_DIR / class_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = list(class_dir.glob("*.mp4"))
    for n, video in enumerate(videos, 1):
        extract_frames(video,out_dir)
        if n % 100 == 0:
            print(class_dir.name, n, "/" , len(videos))

print("Done")