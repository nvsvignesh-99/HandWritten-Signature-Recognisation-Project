import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import joblib

# Function to load and preprocess the uploaded image
def load_and_preprocess_image(image):
    file_bytes = np.asarray(bytearray(image.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if image is None:
        st.error("Invalid image file. Please upload a valid image.")
        return None
    resized_image = cv2.resize(image, (128, 128))
    preprocessed_image = resized_image.reshape((1, 128, 128, 1)) / 255.0
    return preprocessed_image

# Load the trained model and label encoder
def load_model_and_encoder():
    model = load_model('model/signature_recognition_model.keras')
    label_encoder = joblib.load('model/label_encoder.pkl')
    return model, label_encoder

# Function to make predictions
def predict_signature(image, model, label_encoder):
    preprocessed_image = load_and_preprocess_image(image)
    if preprocessed_image is None:
        return None
    
    prediction = model.predict(preprocessed_image)
    predicted_index = np.argmax(prediction)
    predicted_label = label_encoder.inverse_transform([predicted_index])[0]
    
    return predicted_label

# Main Streamlit app
def main():
    st.title('Handwritten Signature Recognition')

    uploaded_file = st.file_uploader("Upload a signature image...", type=['png', 'jpg', 'jpeg'])
    
    if uploaded_file is not None:
        # Display the uploaded image
        st.image(uploaded_file, caption='Uploaded Signature', use_column_width=True)

        # Load model and encoder
        model, label_encoder = load_model_and_encoder()

        if st.button('Recognize Signature'):
            with st.spinner('Recognizing...'):
                prediction = predict_signature(uploaded_file, model, label_encoder)
                if prediction is not None:
                    st.success(f"Predicted signature belongs to: {prediction}")
                else:
                    st.error("Failed to recognize the signature. Please try again.")

if __name__ == '__main__':
    main()
