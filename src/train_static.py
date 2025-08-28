import os
import numpy as np
import tensorflow as tf
from dataset_loader import load_static_data
from sklearn.preprocessing import LabelEncoder

def build_cnn(input_shape, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=input_shape),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam", 
        loss="sparse_categorical_crossentropy", 
        metrics=["accuracy"]
    )
    return model

def train():
    
    X, y = load_static_data("../data/processed/")

    X = np.expand_dims(X, -1)   

    le = LabelEncoder()
    y = le.fit_transform(y)

    model = build_cnn(X.shape[1:], len(np.unique(y)))

    history = model.fit(
        X, y,
        epochs=10,
        batch_size=32,
        validation_split=0.2,
        shuffle=True
    )

    #Save model+label encoder
    os.makedirs("../models", exist_ok=True)
    model.save("../models/gesture_cnn.h5")
    np.save("../models/label_classes.npy", le.classes_)
    print("✅ Model trained and saved at ../models/gesture_cnn.h5")
    print("✅ Label classes saved at ../models/label_classes.npy")

if __name__ == "__main__":
    train()
