import streamlit as st
import numpy as np
from PIL import Image
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from src.data_loader import IMG_HEIGHT, IMG_WIDTH

MODEL_PATH = os.path.join('models', 'mango_leaf_cnn.h5')
CLASS_NAMES = [
    'Anthracnose', 'Bacterial Canker', 'Cutting Weevil', 'Die Back', 'Gall Midge', 'Healthy', 'Powdery Mildew', 'Sooty Mould'
]

def predict(img):
    model = load_model(MODEL_PATH)
    img = img.resize((IMG_HEIGHT, IMG_WIDTH))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_array)
    class_idx = np.argmax(preds, axis=1)[0]
    return CLASS_NAMES[class_idx]

st.title('🍃 Mango Leaf Disease Detection')
st.write('Upload a mango leaf image to predict the disease type.')

uploaded_file = st.file_uploader('Choose an image...', type=['jpg', 'jpeg', 'png'])
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_column_width=True)
    st.write('Predicting...')
    result = predict(img)
    st.success(f'Predicted Disease: {result}')
