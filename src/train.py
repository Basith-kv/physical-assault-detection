import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from model import build_cnn

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

df = pd.read_csv("data/splits.csv")

def load_image(path,label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE,IMG_SIZE))
    return img, label

def make_dataset(split, shuffle=False):
    part = df[df["split"] == split]
    paths = part["path"].values
    labels = part ["label"].values.astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((paths,labels))
    if shuffle:
        ds = ds.shuffle(len(part), seed=42)
    ds = ds.map(load_image,num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset("train",shuffle=True)
val_ds = make_dataset("val")

model = build_cnn(IMG_SIZE)
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("models/best_cnn_224.keras",save_best_only=True)
]
history = model.fit(train_ds,validation_data=val_ds,
                    epochs=EPOCHS,callbacks=callbacks)

fig , axes = plt.subplots(1,2,figsize=(10,4))
for ax, metric in zip(axes,["accuracy","loss"]):
    ax.plot(history.history[metric], label="train")
    ax.plot(history.history["val_" + metric], label="val")
    ax.set_xlabel("Epoch")
    ax.set_title(metric)
    ax.legend()
plt.savefig("outputs/training_curves_224.png")
print("Saved model and plot")