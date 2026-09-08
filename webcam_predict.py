import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


model = tf.keras.models.load_model("model.keras")
labels = np.load("label_classes.npy", allow_pickle=True)

CONFIDENCE_THRESHOLD = 0.80

# -----------------------------
# Configure MediaPipe Hand Landmarker
# -----------------------------

base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)


# -----------------------------
# Open the webcam
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam opened successfully. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame.")
        break

    # Convert OpenCV image (BGR) to RGB
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Create MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=image_rgb
    )

    # Detect hand
    result = detector.detect(mp_image)

    # Check if a hand was found
    if result.hand_landmarks:

        # Get the first detected hand
        landmarks = result.hand_landmarks[0]

        # Convert landmarks into 63 features
        features = []

        for lm in landmarks:
            features.extend([
                lm.x,
                lm.y,
                lm.z
            ])

        # Convert to NumPy array
        features = np.array(features, dtype=np.float32)

        # Reshape to (1, 63)
        features = features.reshape(1, 63)

        # Run prediction
        prediction = model.predict(features, verbose=0)

        predicted_index = np.argmax(prediction)

        confidence = prediction[0][predicted_index]

        print(
          f"Prediction: {labels[predicted_index]} | "
          f"Confidence: {confidence * 100:.2f}%"
        )

        if confidence >= CONFIDENCE_THRESHOLD:

            predicted_label = labels[predicted_index]

            cv2.putText(
                frame,
                f"Prediction: {predicted_label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.2f}%",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

        else:

            cv2.putText(
                frame,
                "Uncertain Prediction",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 165, 255),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.2f}%",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2
            )

        cv2.imshow("ASL Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()