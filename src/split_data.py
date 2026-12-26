import pandas as pd 
from pathlib import Path
from sklearn.model_selection import train_test_split

FRAMES_DIR = Path("data/frames")
CLASSES = {"NonViolence":0,"Violence":1}

rows = []
for class_name, label in CLASSES.items():
    for img in (FRAMES_DIR/class_name).glob("*.jpg"):
        video_id = class_name + "_" + img.stem.rsplit("_",1)[0]
        rows.append({"path": str (img),"label":label,"video_id":video_id})
frames = pd.DataFrame(rows)

videos = frames[["video_id","label"]].drop_duplicates()

train_v, temp_v = train_test_split(
    videos,test_size=0.30,stratify=videos["label"],random_state=42)
val_v, test_v = train_test_split(
    temp_v, test_size=0.50,stratify=temp_v["label"],random_state=42)

frames["split"] = "train"
frames.loc[frames["video_id"].isin(val_v["video_id"]), "split"] = "val"
frames.loc[frames["video_id"].isin(test_v["video_id"]), "split"] = "test"

frames.to_csv("data/splits.csv", index=False)
print(frames.groupby(["split","label"]).size().unstack())