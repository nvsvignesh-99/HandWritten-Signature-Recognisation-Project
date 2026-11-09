import cv2
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import sys

def load_image(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Image not found or cannot be read.")
    image = cv2.resize(image, (128, 128))
    image = image.reshape(1, 128, 128, 1) / 255.0
    return image

def validate_signature(image_path, person_label):
    # Load the model and label encoder
    model = load_model('signature_recognition_model.keras')
    label_encoder = joblib.load('label_encoder.pkl')
    
    image = load_image(image_path)
    prediction = model.predict(image)
    predicted_index = np.argmax(prediction)
    predicted_label = label_encoder.inverse_transform([predicted_index])[0]
    
    if predicted_label == person_label:
        print(f"The signature for {person_label} is valid.")
    else:
        print(f"The signature for {person_label} is invalid.")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python test_signature_model.py <path_to_image> <person_label>")
    else:
        image_path = sys.argv[1]
        person_label = sys.argv[2]
        validate_signature(image_path, person_label)
