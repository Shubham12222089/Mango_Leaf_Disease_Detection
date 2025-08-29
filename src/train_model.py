# train_model.py
"""
Builds, trains, and saves a CNN model for mango leaf disease classification.
"""
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from data_loader import get_data_generators, IMG_HEIGHT, IMG_WIDTH

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'mango_leaf_cnn.h5')

train_gen, val_gen = get_data_generators()
num_classes = train_gen.num_classes

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), kernel_regularizer='l2'),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu', kernel_regularizer='l2'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu', kernel_regularizer='l2'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu', kernel_regularizer='l2'),
    Dropout(0.6),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ModelCheckpoint(MODEL_PATH, save_best_only=True)
]

history = model.fit(
    train_gen,
    epochs=10,
    validation_data=val_gen,
    callbacks=callbacks
)

model.save(MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
