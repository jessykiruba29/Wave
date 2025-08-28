import cv2
import numpy as np
import tensorflow as tf
from cvzone.HandTrackingModule import HandDetector

cnn = tf.keras.models.load_model("../models/gesture_cnn.h5")
LABELS = np.load("../models/label_classes.npy", allow_pickle=True) 

detector = HandDetector(detectionCon=0.8, maxHands=1)

def preprocess_hand(img, bbox, size=64):
    """Crop hand from bbox, convert to grayscale 64x64 for CNN input."""
    x, y, w, h = bbox
    margin = 20
    x1, y1 = max(0, x - margin), max(0, y - margin)
    x2, y2 = min(img.shape[1], x + w + margin), min(img.shape[0], y + h + margin)

    hand_img = img[y1:y2, x1:x2]
    if hand_img.size == 0:
        return None

    hand_img = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
    hand_img = cv2.resize(hand_img, (size, size))
    hand_img = hand_img.astype("float32") / 255.0
    hand_img = np.expand_dims(hand_img, axis=-1)  # (64,64,1)
    hand_img = np.expand_dims(hand_img, axis=0)   # (1,64,64,1)
    return hand_img

def run_live_recognition():
    cap = cv2.VideoCapture(0)

    while True:
        success, img = cap.read()
        if not success:
            break

        hands, img = detector.findHands(img)

        prediction_text = "No hand"
        if hands:
            hand = hands[0]
            bbox = hand["bbox"]

            hand_input = preprocess_hand(img, bbox)
            if hand_input is not None:
                pred = cnn.predict(hand_input, verbose=0)
                class_id = np.argmax(pred)
                label = LABELS[class_id]         
                confidence = np.max(pred)
                prediction_text = f"{label} ({confidence:.2f})"

        cv2.putText(img, prediction_text, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Gesture Recognition", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_live_recognition()
