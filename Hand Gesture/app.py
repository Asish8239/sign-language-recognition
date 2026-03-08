import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import time
from PIL import Image

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(
    page_title="Hand Gesture Recognition",
    layout="wide"
)

IMG_SIZE = 64
MODEL_PATH = "models/sign_language_cnn.h5"
ASSETS_PATH = "assets/asl_alphabet_chart.png"

CLASS_NAMES = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z','Nothing'
]

# -----------------------------
# LOAD MODEL (ONCE)
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# -----------------------------
# TITLE + DESCRIPTION
# -----------------------------
st.title("🤟 Hand Gesture Recognition for Sign Language")

st.markdown(
    """
    This application recognizes **American Sign Language (ASL)** hand gestures  
    using a **CNN-based Deep Learning model**.
    """
)

# -----------------------------
# ASL ALPHABET CHART
# -----------------------------
with st.expander("📘 View ASL Alphabet Chart (Click to Expand)", expanded=True):
    asl_chart = Image.open(ASSETS_PATH)
    st.image(
        asl_chart,
        caption="American Sign Language (ASL) Alphabet Chart",
        use_container_width=True
    )

# -----------------------------
# USAGE INSTRUCTIONS
# -----------------------------
st.subheader("🧪 How to Use")

st.markdown(
    """
    **For best accuracy:**
    1. Refer to the **ASL chart above**
    2. Use **one hand only**
    3. Keep hand **inside the camera frame**
    4. Ensure **good lighting**
    5. Hold the gesture steady for **1–2 seconds**
    
    🟢 If no valid gesture is detected, the model will show **Nothing**
    """
)

st.divider()

# -----------------------------
# IMAGE PREDICTION
# -----------------------------
st.subheader("🖼️ Image Prediction")

uploaded_file = st.file_uploader(
    "Upload an image of a hand gesture",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=250)

    img = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)
    class_id = np.argmax(preds)
    confidence = np.max(preds)

    st.success(
        f"**Prediction:** {CLASS_NAMES[class_id]}  \n"
        f"**Confidence:** {confidence:.2f}"
    )

st.divider()

# -----------------------------
# WEBCAM PREDICTION
# -----------------------------
st.subheader("📹 Real-Time Webcam Prediction")

start_cam = st.checkbox("Start Webcam")

if start_cam:
    frame_window = st.image([])
    cap = cv2.VideoCapture(0)

    st.warning("Press **Stop Webcam** checkbox to stop")

    while start_cam:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to access webcam")
            break

        # Flip for natural interaction
        frame = cv2.flip(frame, 1)

        # ROI (center crop)
        h, w, _ = frame.shape
        size = 300
        x1 = w//2 - size//2
        y1 = h//2 - size//2
        x2 = x1 + size
        y2 = y1 + size

        roi = frame[y1:y2, x1:x2]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        # Preprocess ROI
        img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        preds = model.predict(img, verbose=0)
        class_id = np.argmax(preds)
        confidence = np.max(preds)

        label = CLASS_NAMES[class_id]

        # Confidence threshold
        if confidence < 0.70:
            label = "Nothing"

        cv2.putText(
            frame,
            f"{label} ({confidence:.2f})",
            (10,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        frame_window.image(frame, channels="BGR")
        time.sleep(0.03)

    cap.release()
