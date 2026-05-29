import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# Load model
model = tf.keras.models.load_model("plant_disease_model.h5")

# Dataset folder path
dataset_path = "PlantVillage"

# Automatically get class names
class_names = sorted(os.listdir(dataset_path))

# Test image path
img_path = "test.jpg"

# Load and preprocess image
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Prediction
prediction = model.predict(img_array)

predicted_index = np.argmax(prediction)
predicted_class = class_names[predicted_index]

confidence = np.max(prediction) * 100

print(f"Predicted Disease: {predicted_class}")
print(f"Confidence: {confidence:.2f}%")