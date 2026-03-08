import cv2
import numpy as np
import tensorflow as tf
from collections import deque

# Load model
model = tf.keras.models.load_model("models/sign_language_cnn.h5")

# Class labels
class_names = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["nothing"]

IMG_SIZE = 64
CONFIDENCE_THRESHOLD = 0.80
SMOOTHING_FRAMES = 8

prediction_buffer = deque(maxlen=SMOOTHING_FRAMES)
final_label = "No Hand Detected"

cap = cv2.VideoCapture(0)
print("Webcam started | Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ROI box
    x1, y1, x2, y2 = 100, 100, 350, 350
    roi = frame[y1:y2, x1:x2]
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    # Preprocess
    img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    pred = model.predict(img, verbose=0)
    confidence = float(np.max(pred))
    label = class_names[np.argmax(pred)]

    if label == "nothing" or confidence < CONFIDENCE_THRESHOLD:
        prediction_buffer.clear()
        final_label = "No Hand Detected"
    else:
        prediction_buffer.append(label)
        if len(prediction_buffer) == SMOOTHING_FRAMES:
            final_label = max(set(prediction_buffer), key=prediction_buffer.count)

    # Display
    cv2.putText(frame, f"Prediction: {final_label}",
                (30,50), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0,255,0), 3)

    cv2.putText(frame, "Show hand inside box | Press q to quit",
                (30,460), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0,255,255), 2)

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
