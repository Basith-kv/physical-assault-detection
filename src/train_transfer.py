import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers,models,applications
from data import IMG_SIZE,make_dataset

EPOCHS = 5

def build_transfer(img_size=IMG_SIZE):
    base = applications.MobileNetV2(
        input_shape = (img_size,img_size,3),
        include_top=False,
        weights="imagenet")
    base.trainable = False

    model = models.Sequential([
        layers.Input(shape=(img_size,img_size,3)),
        layers.Rescaling(1/127.5,offset=-1),
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics = ["accuracy"])
    return model

train_ds = make_dataset("train",shuffle=True)
val_ds = make_dataset("val")

model = build_transfer()
model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("models/best_transfer_224.keras",
                                       save_best_only=True)
]
history = model.fit(train_ds,validation_data=val_ds,
                    epochs=EPOCHS,callbacks=callbacks)

fig, axes = plt.subplots(1,2,figsize=(10,4))
for ax, metric in zip(axes,["accuracy","loss"]):
    ax.plot(history.history[metric],label="train")
    ax.plot(history.history["val_"+metric],label="val")
    ax.set_xlabel("Epoch")
    ax.set_title(metric)
    ax.legend()
plt.savefig("outputs/training_curves_transfer.png")
print("Saved model and Plot")