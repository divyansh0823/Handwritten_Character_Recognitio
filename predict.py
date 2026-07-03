import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from preprocess import preprocess_image

# ===============================
# Create output folder
# ===============================
os.makedirs("output", exist_ok=True)

# ===============================
# Load Trained Model
# ===============================
model = load_model("models/handwritten_model.keras")

# ===============================
# Image Path
# ===============================
image_path = r"C:\Users\User-1\Desktop\Handwritten_Character_Recognitio cda\test_images\digit1.png"
import os

print("Current Folder:", os.getcwd())
print("Image Exists:", os.path.exists("test_images/digit1.png"))
# ===============================
# Check Image Exists
# ===============================
if not os.path.exists(image_path):
    print("Image not found!")
    exit()

# ===============================
# Preprocess Image
# ===============================
image = preprocess_image(image_path)

# ===============================
# Predict
# ===============================
prediction = model.predict(image, verbose=0)

predicted_digit = np.argmax(prediction)
confidence = 
np.max(prediction) * 100

# ===============================
# Print Result
# ===============================
print("\n===============================")
print("Prediction Result")
print("===============================")
print(f"Predicted Digit : {predicted_digit}")
print(f"Confidence      : {confidence:.2f}%")

print("\nTop 3 Predictions")

top3 = prediction[0].argsort()[-3:][::-1]

for i in top3:
    print(f"Digit {i} : {prediction[0][i]*100:.2f}%")

# ===============================
# Display Image
# ===============================
original = cv2.imread(image_path)
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(5,5))
plt.imshow(original)
plt.axis("off")
plt.title(f"Prediction : {predicted_digit}\nConfidence : {confidence:.2f}%")

plt.savefig("output/prediction.png")
plt.show()