import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load trained model
model = tf.keras.models.load_model("plant_disease_model.h5")

# Dataset path
dataset_path = "Dataset"

# Image preprocessing
test_datagen = ImageDataGenerator(rescale=1./255)

# Load validation/test data
test_data = test_datagen.flow_from_directory(
    dataset_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

# Evaluate model
loss, accuracy = model.evaluate(test_data)

# Print results
print("\n===== Model Evaluation =====")
print("Loss :", round(loss, 4))
print("Accuracy :", round(accuracy * 100, 2), "%")