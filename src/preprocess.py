import os
import cv2
import numpy as np

RAW_PATH = os.path.join("..", "data", "raw", "leapGestRecog")
PROCESSED_PATH = os.path.join("..", "data", "processed")

IMG_SIZE = 64  # target image size

os.makedirs(PROCESSED_PATH, exist_ok=True)

def preprocess_images():
    for folder in os.listdir(RAW_PATH):
        folder_path = os.path.join(RAW_PATH, folder)
        if not os.path.isdir(folder_path):
            continue

        for gesture_name in os.listdir(folder_path):
            gesture_path = os.path.join(folder_path, gesture_name)
            if not os.path.isdir(gesture_path):
                continue

            images = []
            for file in os.listdir(gesture_path):
                if file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".pgm")):
                    img_path = os.path.join(gesture_path, file)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # grayscale
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img = img.astype("float32") / 255.0  # normalize
                    images.append(img)

            if images:
                images = np.array(images)
                save_name = f"{gesture_name}_processed.npy"
                np.save(os.path.join(PROCESSED_PATH, save_name), images)
                print(f"✅ Saved {save_name} with {len(images)} samples")

if __name__ == "__main__":
    preprocess_images()
