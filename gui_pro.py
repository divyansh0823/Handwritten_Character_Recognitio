import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model
from preprocess import preprocess_image

# ----------------------------
# Load Model
# ----------------------------
model = load_model("models/handwritten_model.keras")

# Theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Window
app = ctk.CTk()
app.title("Handwritten Character Recognition")
app.geometry("700x600")

image_path = ""

# ----------------------------
# Browse Image
# ----------------------------
def browse():
    global image_path

    file = filedialog.askopenfilename(
        filetypes=[("Image Files","*.png *.jpg *.jpeg")]
    )

    if file:
        image_path = file

        img = ctk.CTkImage(
            light_image=Image.open(file),
            dark_image=Image.open(file),
            size=(250,250)
        )

        image_label.configure(image=img,text="")


# ----------------------------
# Predict
# ----------------------------
def predict():

    if image_path == "":
        result.configure(text="Please Select Image")
        return

    img = preprocess_image(image_path)

    prediction = model.predict(img,verbose=0)

    digit = np.argmax(prediction)

    confidence = np.max(prediction)*100

    result.configure(
        text=f"Prediction : {digit}\nConfidence : {confidence:.2f}%"
    )

# ----------------------------
# Title
# ----------------------------
title = ctk.CTkLabel(
    app,
    text="Handwritten Character Recognition",
    font=("Arial",28,"bold")
)

title.pack(pady=20)

# ----------------------------
# Image Preview
# ----------------------------
image_label = ctk.CTkLabel(
    app,
    text="No Image Selected",
    width=250,
    height=250
)

image_label.pack()

# ----------------------------
# Buttons
# ----------------------------
browse_btn = ctk.CTkButton(
    app,
    text="Browse Image",
    command=browse
)

browse_btn.pack(pady=15)

predict_btn = ctk.CTkButton(
    app,
    text="Predict",
    command=predict
)

predict_btn.pack()

# ----------------------------
# Result
# ----------------------------
result = ctk.CTkLabel(
    app,
    text="Prediction",
    font=("Arial",22)
)

result.pack(pady=30)

app.mainloop()