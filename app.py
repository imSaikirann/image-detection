import streamlit as st
import cv2
import numpy as np
from joblib import load
from skimage.feature import hog
from PIL import Image

MODEL_PATH = "model/fake_detector.pkl"
IMG_SIZE = (128, 128)

model = load(MODEL_PATH)


def extract_features(image):
    image = image.resize(IMG_SIZE)
    img_np = np.array(image)

    gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.reshape(1, -1)


st.title("🕵️ Fake Image Detector")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    features = extract_features(image)
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0]

    if prediction == 0:
        st.success(f"✅ REAL IMAGE (Confidence: {prob[0]*100:.2f}%)")
    else:
        st.error(f"🚨 FAKE IMAGE (Confidence: {prob[1]*100:.2f}%)")