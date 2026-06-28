import cv2
import numpy as np
from tensorflow.keras.models import load_model

# =====================================
# Load Trained Model
# =====================================

model = load_model("hand_gesture_model.h5")

# =====================================
# Labels
# =====================================

labels = {
    0: "Palm",
    1: "L",
    2: "Fist",
    3: "Fist Moved",
    4: "Thumb",
    5: "Index",
    6: "OK",
    7: "Palm Moved",
    8: "C",
    9: "Down"
}

# =====================================
# Open Webcam
# =====================================

cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

print("Press Q to quit")

# =====================================
# Main Loop
# =====================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # -----------------------------
    # Define ROI (Region Of Interest)
    # -----------------------------

    x1 = 150
    y1 = 100

    x2 = 450
    y2 = 400

    roi = frame[y1:y2, x1:x2]

    # -----------------------------
    # Preprocess ROI
    # -----------------------------

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    resized = cv2.resize(
        gray,
        (64, 64)
    )

    normalized = resized / 255.0

    input_image = normalized.reshape(
        1,
        64,
        64,
        1
    )

    # -----------------------------
    # Prediction
    # -----------------------------

    prediction = model.predict(
        input_image,
        verbose=0
    )

    class_id = np.argmax(prediction)

    confidence = np.max(prediction)

    gesture = labels[class_id]

    # -----------------------------
    # Draw ROI Box
    # -----------------------------

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # -----------------------------
    # Display Gesture
    # -----------------------------

    cv2.putText(
        frame,
        f"{gesture}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence:.2f}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        "Place hand inside green box",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow(
        "Hand Gesture Recognition",
        frame
    )

    key = cv2.waitKey(1)

    if key & 0xFF == ord('q'):
        break

# =====================================
# Cleanup
# =====================================

cap.release()

cv2.destroyAllWindows()