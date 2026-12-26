from tensorflow.keras import layers,models

def build_cnn(img_size=224):
    model = models.Sequential([
        layers.Input(shape=(img_size,img_size,3)),
        layers.Rescaling(1.0/255),
        layers.Conv2D(32,3,activation="relu"),
        layers.MaxPool2D(),
        layers.Conv2D(64,3,activation="relu"),
        layers.MaxPool2D(),
        layers.Conv2D(128,3,activation="relu"),
        layers.MaxPool2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(64,activation="relu"),
        layers.Dense(1,activation="sigmoid"),
    ])
    model.compile(optimizer="adam",
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model

if __name__ == "__main__":
    build_cnn().summary()