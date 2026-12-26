import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report,confusion_matrix,ConfusionMatrixDisplay)

IMG_SIZE = 224
BATCH_SIZE = 32
NAMES = ["NonViolence","Violence"]

df = pd.read_csv("data/splits.csv")
test_df = df[df["split"] == "test"].reset_index(drop=True)

def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    return tf.image.resize(img, (IMG_SIZE,IMG_SIZE))

test_ds = (tf.data.Dataset.from_tensor_slices(test_df["path"].values)
           .map(load_image,num_parallel_calls=tf.data.AUTOTUNE)
           .batch(BATCH_SIZE)
           .prefetch(tf.data.AUTOTUNE))

model = tf.keras.models.load_model("models/best_transfer_224.keras")
test_df["prob"] = model.predict(test_ds).ravel()
test_df["pred"] = (test_df["prob"]> 0.5).astype(int)

print("FRAME-LEVEL RESULTS")
print(classification_report(test_df["label"],test_df["pred"], target_names=NAMES))

video_df = test_df.groupby("video_id").agg(
    label=("label","first"), prob=("prob","mean"))
video_df["pred"] = (video_df["prob"] > 0.5).astype(int)

print("VIDEO-LEVEL RESULTS")
print(classification_report(video_df["label"],video_df["pred"], target_names=NAMES))

cm = confusion_matrix(video_df["label"],video_df["pred"])
ConfusionMatrixDisplay(cm , display_labels=NAMES).plot()
plt.savefig("outputs/confusion_matrix_transfer_224.png")