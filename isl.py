import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import pickle
import tensorflow as tf
import mediapipe as mp
from collections import deque

# ===============================
# LOAD MODEL AND LABELS
# ===============================
MODEL_PATH = "isl_model.h5"
LABELS_PATH = "labels.pkl"

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH, "rb") as f:
    class_names = pickle.load(f)

print("Model loaded")
print("Input shape:", model.input_shape)

# ===============================
# MEDIAPIPE HAND SETUP
# ===============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

# ===============================
# CAMERA SETUP (WINDOWS FIX)
# ===============================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Camera not accessible")
    exit()

cv2.namedWindow("ISL Live Prediction", cv2.WINDOW_NORMAL)
cv2.namedWindow("Model Input", cv2.WINDOW_NORMAL)

# ===============================
# VARIABLES
# ===============================
prediction_text = "Show your hand"
confidence_text = ""

# Prediction smoothing buffer
pred_buffer = deque(maxlen=7)

# ===============================
# MAIN LOOP
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            # Bounding box with padding
            x_coords = [int(lm.x * w) for lm in hand_landmarks.landmark]
            y_coords = [int(lm.y * h) for lm in hand_landmarks.landmark]

            padding = 60
            x_min = max(min(x_coords) - padding, 0)
            x_max = min(max(x_coords) + padding, w)
            y_min = max(min(y_coords) - padding, 0)
            y_max = min(max(y_coords) + padding, h)

            hand_roi = frame[y_min:y_max, x_min:x_max]

            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            if hand_roi.size != 0:
                # ===============================
                # PREPROCESS
                # ===============================
                img = cv2.resize(hand_roi, (256, 256), interpolation=cv2.INTER_AREA)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                # Contrast normalization
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                img = clahe.apply(img)

                img = img / 255.0

                # Invert to match training distribution
                img = 1.0 - img

                img = img.reshape(1, 256, 256, 1)

                # Debug: what model sees
                cv2.imshow("Model Input", img[0])

                # ===============================
                # PREDICTION (EVERY FRAME)
                # ===============================
                predictions = model.predict(img, verbose=0)
                class_id = np.argmax(predictions)
                confidence = float(np.max(predictions))

                if confidence >= 0.75:
                    pred_buffer.append(class_id)

                    most_common = max(
                        set(pred_buffer),
                        key=pred_buffer.count
                    )

                    prediction_text = class_names[most_common]
                    confidence_text = f"Confidence: {confidence:.2f}"
                else:
                    prediction_text = "Hold steady..."
                    confidence_text = f"Low confidence ({confidence:.2f})"

            break  # single hand only

    # ===============================
    # DISPLAY
    # ===============================
    cv2.putText(
        frame,
        f"Sign: {prediction_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        confidence_text,
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("ISL Live Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===============================
# CLEANUP
# ===============================
cap.release()
cv2.destroyAllWindows()
hands.close()
