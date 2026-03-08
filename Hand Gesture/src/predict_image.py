import cv2
import numpy as np
import tensorflow as tf
import argparse
import os

# -------- Argument Parsing --------
parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True, help="Path to input image")
args = parser.parse_args()

image_path = args.image

if not os.path.exists(image_path):
    print("Image path does not exist!")
    exit()

# -------- LOAD MODEL (THIS WAS THE PROBLEM) --------
model = tf.keras.models.load_model("models/sign_language_cnn.h5")

# 👆 if your file name is different, change ONLY this line

# -------- CLASS LABELS --------
class_names = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# -------- IMAGE PREPROCESSING --------
img = cv2.imread(image_path)
img = cv2.resize(img, (64, 64))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = img / 255.0
img = np.expand_dims(img, axis=0)

# -------- PREDICTION --------
pred = model.predict(img)
predicted_class = class_names[np.argmax(pred)]

print(f"Predicted Letter: {predicted_class}")
