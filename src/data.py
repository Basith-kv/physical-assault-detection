import pandas as pd
import tensorflow as tf

IMG_SIZE = 224
BATCH_SIZE = 32

df = pd.read_csv("data/splits.csv")

def load_image(path,label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE,IMG_SIZE))
    return img, label

def make_dataset(split, shuffle=False):
    part = df[df["split"] == split]
    paths = part["path"].values
    labels = part["label"].values.astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((paths,labels))
    if shuffle:
        ds = ds.shuffle(len(part), seed=42)
    ds = ds.map(load_image,num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)