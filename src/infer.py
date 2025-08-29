# infer.py
"""
Predicts mango leaf disease from a new image using the trained model.
"""
import os
import sys
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from data_loader import IMG_HEIGHT, IMG_WIDTH

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'mango_leaf_cnn.h5')

CLASS_NAMES = [
    'Anthracnose', 'Bacterial Canker', 'Cutting Weevil', 'Die Back', 'Gall Midge', 'Healthy', 'Powdery Mildew', 'Sooty Mould'
]

def predict(img_path):
    model = load_model(MODEL_PATH)
    img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_array)
    class_idx = np.argmax(preds, axis=1)[0]
    return CLASS_NAMES[class_idx]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer.py <image_path>")
    else:
        img_path = sys.argv[1]
        result = predict(img_path)
        print(f"Predicted Disease: {result}")
