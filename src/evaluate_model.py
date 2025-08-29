# evaluate_model.py
"""
Evaluates the trained mango leaf disease detection model and reports accuracy and confusion matrix.
"""
import os
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import get_data_generators

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'mango_leaf_cnn.h5')

_, val_gen = get_data_generators()
model = load_model(MODEL_PATH)

val_steps = val_gen.samples // val_gen.batch_size
predictions = model.predict(val_gen, steps=val_steps)
y_pred = np.argmax(predictions, axis=1)
y_true = val_gen.classes[:len(y_pred)]

print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=list(val_gen.class_indices.keys())))
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
