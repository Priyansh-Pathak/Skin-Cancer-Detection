import numpy as np
import cv2
import tensorflow as tf
import os

# ================= CONFIG =================
IMG_SIZE = 224

MODEL_PATH = os.path.join("..", "model", "skin_cancer_model.h5")
THRESHOLD_PATH = os.path.join("..", "model", "best_threshold.npy")

# ================= LOAD MODEL =================
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
threshold = np.load(THRESHOLD_PATH)

print("Model and threshold loaded")
print("Decision threshold:", threshold)

# ================= IMAGE PREPROCESS =================
def preprocess_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Invalid image path")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    return img

# ================= PREDICTION =================
def predict_image(image_path):
    img = preprocess_image(image_path)

    prob = model.predict(img)[0][0]

    prediction = "Melanoma" if prob >= threshold else "Benign"

    confidence = prob if prediction == "Melanoma" else (1 - prob)

    return {
        "prediction": prediction,
        "probability": float(prob),
        "confidence": float(confidence)
    }
