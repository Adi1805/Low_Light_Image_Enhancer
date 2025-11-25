import streamlit as st
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
# Page Config
st.title("Low-Light Image Enhancer")
# Load the trained model
# Ensure 'enhancer_model.h5' is in the same directory as this script
@st.cache_resource  # Caching makes the app faster by not reloading the model on every interaction
def get_model():
    return load_model("enhancer_model.h5")
model = get_model()
INPUT_SIZE = 192
# File Uploader
uploaded_file = st.file_uploader("Upload a low-light image", type=["jpg", "jpeg", "png"])
if uploaded_file:
    # 1. Load and Display Original
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Original Image", use_column_width=True)
    # 2. Preprocessing
    img_array = np.array(image)
    input_img = cv2.resize(img_array, (INPUT_SIZE, INPUT_SIZE))
    input_img = input_img.astype('float32') / 255.0
    input_img = np.expand_dims(input_img, axis=0)  # Add batch dimension
    # 3. Prediction
    pred = model.predict(input_img)[0]
    pred = np.clip(pred, 0, 1)  # Clip values to avoid overexposure
    pred_img = (pred * 255).astype(np.uint8)
    # 4. Post-processing (Sharpening)
    # The original code had the variable merged with the comment. Fixed below:
    sharpen_kernel = np.array([[0, -1, 0],
                               [-1, 5, -1],
                               [0, -1, 0]])

    sharpened = cv2.filter2D(pred_img, -1, sharpen_kernel)
    # 5. Resize back to original dimensions
    # img_array.shape[:2][::-1] flips (Height, Width) to (Width, Height) for cv2
    original_dimensions = img_array.shape[:2][::-1]
    final_output = cv2.resize(sharpened, original_dimensions)
    # 6. Display Enhanced Output
    st.image(final_output, caption="Enhanced Color Image", use_column_width=True)
    # 7. Download Button
    img_download = Image.fromarray(final_output)
    # Save to a temporary buffer or file to allow download
    img_download.save("enhanced_output_color.png")
    with open("enhanced_output_color.png", "rb") as f:
        st.download_button(
            label="Download Enhanced Image",
            data=f,
            file_name="enhanced_output_color.png",
            mime="image/png"
        )