import os
import numpy as np
import cv2
from tqdm import tqdm
from sklearn.utils import shuffle
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
IMAGE_SIZE = 192  # Increased size for better detail
EPOCHS = 10  # More epochs for better learning
BATCH_SIZE = 4
MODEL_PATH = "enhancer_model.h5"
high_path = r"C:\Users\champ\PycharmProjects\ANN Miniproject-1\high"
low_path = r"C:\Users\champ\PycharmProjects\ANN Miniproject-1\low"
def load_images(folder):
    images = []
    # Loop through files in folder
    for file in tqdm(os.listdir(folder)):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            img = cv2.imread(os.path.join(folder, file))
            # Check if image loaded correctly
            if img is not None:
                img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
                images.append(img)
    return np.array(images)
print("Loading images...")
high_imgs = load_images(high_path)
low_imgs = load_images(low_path)
high_imgs, low_imgs = shuffle(high_imgs, low_imgs, random_state=42)
# Normalization
# As we know that every image is made up of pixels(smallest unit of an image)
# and each pixel has a range from 0 to 255.
# Now to train our model faster we have converted the range of pixel to 0 to 1 range.
# So to acheive this we convert the data type of pixel which is integer to float as
# we have to divide the pixel value by 255.0 which has float data type.
high_imgs = high_imgs.astype('float32') / 255.0
low_imgs = low_imgs.astype('float32') / 255.0
def build_model():
    inputs = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    # --- Encoder (Downsampling) ---
    # Applying first layer of CNN to the model
    # Conv2D is a layer that is used to extract features from the input features
    # by scanning and zooming in the image to see every minute feature.
    # 64 filters: Each filter detects different patterns (edges, brightness, etc.)
    # ReLU: Focuses on important features, ignores background/negative values.
    # Padding='same': Keeps output size same as input size.
    c1 = Conv2D(64, 3, activation='relu', padding='same')(inputs)
    # MaxPooling2D: Shrinks the image size to focus only on important features.
    p1 = MaxPooling2D(2)(c1)
    c2 = Conv2D(128, 3, activation='relu', padding='same')(p1)
    p2 = MaxPooling2D(2)(c2)
    # Bottleneck
    c3 = Conv2D(256, 3, activation='relu', padding='same')(p2)
    # Here image size is shrunk to learn complex patterns.
    # This ends the encoding part of the U-Net CNN Model.
    # --- Decoder (Upsampling) ---
    # Now decoding starts: we make the image original size again from compressed form.
    u1 = UpSampling2D(2)(c3)
    concat1 = concatenate([u1, c2])  # Skip connection
    c4 = Conv2D(128, 3, activation='relu', padding='same')(concat1)
    u2 = UpSampling2D(2)(c4)
    concat2 = concatenate([u2, c1])  # Skip connection
    c5 = Conv2D(64, 3, activation='relu', padding='same')(concat2)
    # Output layer
    output = Conv2D(3, 1, activation='sigmoid', padding='same')(c5)
    return Model(inputs, output)
# Build and Compile
model = build_model()
model.compile(optimizer=Adam(1e-3), loss='mse', metrics=['accuracy'])
model.summary()  # Optional: prints structure to console
print("Training...")
history = model.fit(
    low_imgs,
    high_imgs,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    verbose=1
)
# Save Model
model.save(MODEL_PATH)
print("Model saved.")
# Plotting
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title("Loss Curve")
plt.grid(True)
plt.show()