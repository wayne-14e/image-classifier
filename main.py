# =============================================================================
# IMPORTS
# Core libraries needed for the app:
#   - cv2 (OpenCV): image resizing
#   - numpy: array manipulation (images are numerical arrays under the hood)
#   - streamlit: builds the interactive web UI
#   - MobileNetV2: a lightweight, pre-trained CNN from Keras trained on ImageNet
#   - preprocess_input: normalizes pixel values to what MobileNetV2 expects
#   - decode_predictions: converts raw model output into human-readable labels
#   - PIL (Pillow): opens uploaded image files into a usable Python object
# =============================================================================
import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions,
)
from PIL import Image


# =============================================================================
# MODEL LOADER
# Downloads (on first run) and returns the MobileNetV2 model pre-trained on
# ImageNet — a dataset of 1,000 object categories (cats, dogs, cars, etc.).
# Weights are cached locally by Keras after the first download.
# =============================================================================
def load_model():
    model = MobileNetV2(weights="imagenet")
    return model


# =============================================================================
# IMAGE PREPROCESSOR
# Converts the uploaded PIL image into the exact format MobileNetV2 expects:
#   1. Convert PIL image → NumPy array (h x w x 3 RGB values)
#   2. Resize to 224x224 px — the fixed input size MobileNetV2 was trained on
#   3. preprocess_input() — scales pixel values from [0,255] to [-1, 1]
#   4. np.expand_dims() — adds a batch dimension: shape becomes (1, 224, 224, 3)
#      because Keras models always expect a batch, even for a single image
# =============================================================================
def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img


# =============================================================================
# IMAGE CLASSIFIER
# Runs the preprocessed image through the model and returns the top 3 guesses:
#   - model.predict() → raw output: a 1x1000 array of confidence scores
#   - decode_predictions() → maps those scores to ImageNet class labels
#   - Returns a list of (class_id, label, confidence_score) tuples, e.g.:
#       [('n02124075', 'Egyptian_cat', 0.72), ...]
# Any exceptions (e.g. bad image format) are caught and shown as a UI error.
# =============================================================================
def classify_image(model, image):
    try:
        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)
        decoded_predictions = decode_predictions(predictions, top=3)[0]
        return decoded_predictions

    except Exception as e:
        st.error(f"Error classifying image: {str(e)}")
        return None


# =============================================================================
# MAIN — STREAMLIT UI ENTRY POINT
# Builds the entire web page layout and logic:
# =============================================================================
def main():
    # --- Page config: browser tab title, icon, and layout width ---
    st.set_page_config(
        page_title="AI Image Classifier", page_icon="🖼", layout="centered"
    )
    st.title("AI Image Classifier")
    st.write("Upload an image and let AI tell what is in it!")

    # --- Model loading (cached) ---
    # @st.cache_resource ensures the model is loaded only ONCE per session
    # and reused across reruns (Streamlit reruns the whole script on each
    # user interaction, so caching prevents re-downloading the model every time)
    @st.cache_resource
    def load_cached_model():
        return load_model()

    model = load_cached_model()

    # --- File uploader widget ---
    # Accepts JPG and PNG files; returns None if nothing is uploaded yet
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png"])

    # --- Conditional UI: only shown after a file is uploaded ---
    if uploaded_file is not None:
        # Display the uploaded image in the UI at full container width
        image = st.image(
            uploaded_file, caption="Uploaded Image", use_container_width=True
        )

        # Button that triggers classification when clicked
        btn = st.button("Classify Image")

        if btn:
            # Show a spinner while the model is doing inference
            with st.spinner("Analyzing Image..."):
                # Re-open file as a PIL Image (the uploader gives a BytesIO stream)
                image = Image.open(uploaded_file)
                predictions = classify_image(model, image)

                # --- Display results ---
                # predictions is a list of 3 tuples: (class_id, label, score)
                # We unpack with _ to ignore class_id, then format score as %
                if predictions:
                    st.subheader("Predictions")
                    for _, label, score in predictions:
                        st.write(f"**{label}**: {score:.2%}")


# =============================================================================
# SCRIPT ENTRY POINT
# Standard Python guard — runs main() only when the script is executed directly.
# Streamlit itself calls this file as a script, so main() is always invoked.
# =============================================================================
if __name__ == "__main__":
    main()
