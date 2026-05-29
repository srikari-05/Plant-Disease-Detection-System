import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# Load saved model
model = tf.keras.models.load_model("plant_disease_model.h5")

# Dataset folder path
dataset_path = "Dataset"

# Read class names automatically
class_names = sorted(os.listdir(dataset_path))

# Test image path
img_path = "test.jpg"

# Load image
img = image.load_img(img_path, target_size=(128, 128))

# Convert image to array
img_array = image.img_to_array(img)

# Expand dimensions
img_array = np.expand_dims(img_array, axis=0)

# Normalize image
img_array = img_array / 255.0

# Predict
prediction = model.predict(img_array)

# Get predicted class index
predicted_index = np.argmax(prediction)

# Get disease name
predicted_class = class_names[predicted_index]

# Confidence score
confidence = np.max(prediction) * 100

# Print result
print("\n===== Prediction Result =====")
print("Predicted Disease :", predicted_class)
print("Confidence :", round(confidence, 2), "%")