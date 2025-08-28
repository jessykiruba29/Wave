import os
import numpy as np

# Default path to processed dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed")


def load_static_data(path=PROCESSED_PATH):
    """
    Loads all static gesture .npy files from processed folder.
    Returns:
        X: np.array of shape (num_samples, IMG_SIZE, IMG_SIZE)
        y: np.array of gesture names corresponding to each sample
    """
    X, y = [], []

    for file in os.listdir(path):
        if file.endswith("_processed.npy"):
            data = np.load(os.path.join(path, file))
            # Extract gesture name from filename
            label = file.split("_processed.npy")[0]

            # If single sample saved as 2D array, expand dims
            if data.ndim == 2:
                data = np.expand_dims(data, 0)

            for sample in data:
                X.append(sample)
                y.append(label)

    X = np.array(X)
    y = np.array(y)
    return X, y


def load_sequence_data(path=PROCESSED_PATH):
    """
    Placeholder for sequence gestures (fast gestures) if you implement them later.
    Expects X_seq.npy and y_seq.npy.
    """
    X_seq = np.load(os.path.join(path, "X_seq.npy"))
    y_seq = np.load(os.path.join(path, "y_seq.npy"))
    return X_seq, y_seq
