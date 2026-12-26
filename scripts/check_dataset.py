import cv2
from pathlib import Path

raw_dir = Path("data/raw")

for class_dir in raw_dir.iterdir():
    videos = list(class_dir.glob("*.mp4"))
    print(class_dir.name, "->",len(videos),"videos")

cap = cv2.VideoCapture(str(videos[0]))
print("FPS:",cap.get(cv2.CAP_PROP_FPS))
print("Frames:",int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
print("Size:",int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),"x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
cap.release()