import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from joblib import dump
from skimage.feature import hog

DATASET_PATH = "dataset"
IMG_SIZE = (128, 128)


def extract_features(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, IMG_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )
    return features


X = []
y = []

print("Loading dataset...")

for label, folder in enumerate(["real", "fake"]):
    folder_path = os.path.join(DATASET_PATH, folder)

    for file in os.listdir(folder_path):
        path = os.path.join(folder_path, file)
        features = extract_features(path)

        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Training model...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = SVC(kernel="linear", probability=True)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

os.makedirs("model", exist_ok=True)
dump(model, "model/fake_detector.pkl")

print("✅ Model saved!")