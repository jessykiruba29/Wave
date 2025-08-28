import cv2
import os
import numpy as np
from cvzone.HandTrackingModule import HandDetector

def capture_static_gesture(label_name="gesture", save_path="../data/raw/"):
    cap = cv2.VideoCapture(0)
    detector = HandDetector(maxHands=1, detectionCon=0.7)  

    collected = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        
        hands, frame = detector.findHands(frame)  

        if hands:
            hand = hands[0]
            lmList = hand["lmList"]

            h, w, _ = frame.shape
            landmarks = [[x / w, y / h, z] for (x, y, z) in lmList]
            collected.append(landmarks)

        cv2.imshow("Capture Gesture", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    os.makedirs(f"{save_path}/{label_name}", exist_ok=True)
    np.save(f"{save_path}/{label_name}/data.npy", np.array(collected))
    print(f"Saved {len(collected)} frames for {label_name}")
