from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import os

# Initialize Flask App
app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("plant_disease_model.h5")

# Dataset path
dataset_path = "Dataset"

# Get class names
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

class_names = list(train_data.class_indices.keys())

# Disease information
disease_info = {

    "Tomato_Early_blight": {
        "suggestions": [
            "Apply copper-based fungicides.",
            "Remove infected leaves immediately.",
            "Maintain proper spacing between plants.",
            "Use disease-resistant varieties."
        ],
        "precautions": [
            "Avoid overhead watering.",
            "Keep soil dry and clean.",
            "Rotate crops regularly.",
            "Monitor leaves frequently."
        ]
    },

    "Potato___Late_blight": {
        "suggestions": [
            "Use certified disease-free seeds.",
            "Apply fungicides regularly.",
            "Destroy infected plants."
        ],
        "precautions": [
            "Avoid excessive moisture.",
            "Ensure proper drainage.",
            "Maintain field hygiene."
        ]
    },

    "Pepper__bell___Bacterial_spot": {
        "suggestions": [
            "Apply copper sprays.",
            "Use healthy seeds.",
            "Remove infected parts."
        ],
        "precautions": [
            "Avoid touching wet plants.",
            "Disinfect tools regularly.",
            "Avoid overcrowding."
        ]
    }

}

# Home Page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']

    if file:

        # Open image
        img = Image.open(file).convert('RGB')

        # Resize image
        img = img.resize((128, 128))

        # Convert image to array
        img_array = image.img_to_array(img)

        # Expand dimensions
        img_array = np.expand_dims(img_array, axis=0)

        # Normalize image
        img_array = img_array / 255.0

        # Prediction
        prediction = model.predict(img_array)

        predicted_index = np.argmax(prediction)

        predicted_class = class_names[predicted_index]

        confidence = np.max(prediction) * 100

        # Healthy Plant
        if "healthy" in predicted_class.lower():

            suggestions = [
                "Maintain regular watering.",
                "Provide proper sunlight.",
                "Use nutrient-rich soil.",
                "Continue monitoring plant health."
            ]

            precautions = []

        else:

            if predicted_class in disease_info:

                suggestions = disease_info[predicted_class]["suggestions"]

                precautions = disease_info[predicted_class]["precautions"]

            else:

                suggestions = [
                    "Consult agricultural expert.",
                    "Monitor plant regularly."
                ]

                precautions = [
                    "Keep infected plants isolated."
                ]

        return render_template(
            'index.html',
            prediction=predicted_class,
            confidence=round(confidence, 2),
            suggestions=suggestions,
            precautions=precautions
        )

    return render_template('index.html')

# Run Flask App
if __name__ == "__main__":
    app.run(debug=True)
