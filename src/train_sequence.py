import tensorflow as tf
from src.dataset_loader import load_sequence_data

def build_lstm(input_shape, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(64, return_sequences=True, input_shape=input_shape),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def train():
    X, y = load_sequence_data("../data/processed/")
    model = build_lstm(X.shape[1:], len(set(y)))
    model.fit(X, y, epochs=15, batch_size=16, validation_split=0.2)
    model.save("../models/sequence_lstm.h5")
