import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw
import numpy as np
from tensorflow.keras.models import load_model
from preprocess import preprocess_image

# ==========================
# Load CNN Model
# ==========================
model = load_model("models/handwritten_model.keras")

# ==========================
# Main Window
# ==========================
root = tk.Tk()
root.title("Handwritten Character Recognition")
root.geometry("900x650")
root.configure(bg="#1E1E1E")
root.resizable(False, False)

# ==========================
# Variables
# ==========================
image_path = ""
last_x = None
last_y = None

# ==========================
# Canvas Image
# ==========================
canvas_image = Image.new("L", (280, 280), "white")
draw = ImageDraw.Draw(canvas_image)

# ==========================
# Title
# ==========================
title = tk.Label(
    root,
    text="Handwritten Character Recognition",
    font=("Arial", 22, "bold"),
    bg="#1E1E1E",
    fg="white"
)

title.pack(pady=15)

# ==========================
# Drawing Canvas
# ==========================
canvas = tk.Canvas(
    root,
    width=280,
    height=280,
    bg="white",
    cursor="cross"
)

canvas.pack()

# ==========================
# Result Label
# ==========================
result_label = tk.Label(
    root,
    text="Prediction : ",
    font=("Arial",18,"bold"),
    bg="#1E1E1E",
    fg="cyan"
)

result_label.pack(pady=10)

confidence_label = tk.Label(
    root,
    text="Confidence : ",
    font=("Arial",16),
    bg="#1E1E1E",
    fg="lightgreen"
)

confidence_label.pack()

# ==========================
# Button Frame
# ==========================
button_frame = tk.Frame(root,bg="#1E1E1E")
button_frame.pack(pady=20)
# ==========================
# Mouse Drawing Functions
# ==========================

def start_draw(event):
    global last_x, last_y
    last_x = event.x
    last_y = event.y


def draw_on_canvas(event):
    global last_x, last_y

    if last_x is not None and last_y is not None:
        canvas.create_line(
            last_x,
            last_y,
            event.x,
            event.y,
            width=15,
            fill="black",
            capstyle=tk.ROUND,
            smooth=True
        )

        draw.line(
            [last_x, last_y, event.x, event.y],
            fill="black",
            width=15
        )

    last_x = event.x
    last_y = event.y


def stop_draw(event):
    global last_x, last_y
    last_x = None
    last_y = None


# ==========================
# Clear Canvas
# ==========================

def clear_canvas():
    global canvas_image, draw

    canvas.delete("all")

    canvas_image = Image.new("L", (280, 280), "white")
    draw = ImageDraw.Draw(canvas_image)

    result_label.config(text="Prediction : ")
    confidence_label.config(text="Confidence : ")


# ==========================
# Browse Image
# ==========================

def browse_image():
    global image_path

    image_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[
            ("Image Files", "*.png *.jpg *.jpeg")
        ]
    )

    if image_path:
        messagebox.showinfo(
            "Image Selected",
            image_path
        )


# ==========================
# Save Canvas Drawing
# ==========================

def save_canvas():

    global image_path

    image_path = "test_images/drawn_digit.png"

    canvas_image.save(image_path)

    messagebox.showinfo(
        "Saved",
        "Drawing saved successfully."
    )


# ==========================
# Buttons
# ==========================

browse_btn = tk.Button(
    button_frame,
    text="Browse Image",
    width=15,
    font=("Arial",12),
    bg="#3498db",
    fg="white",
    command=browse_image
)

browse_btn.grid(row=0,column=0,padx=10)

save_btn = tk.Button(
    button_frame,
    text="Save Drawing",
    width=15,
    font=("Arial",12),
    bg="#2ecc71",
    fg="white",
    command=save_canvas
)

save_btn.grid(row=0,column=1,padx=10)

clear_btn = tk.Button(
    button_frame,
    text="Clear",
    width=15,
    font=("Arial",12),
    bg="#e74c3c",
    fg="white",
    command=clear_canvas
)

clear_btn.grid(row=0,column=2,padx=10)

# ==========================
# Mouse Binding
# ==========================

canvas.bind("<Button-1>", start_draw)
canvas.bind("<B1-Motion>", draw_on_canvas)
canvas.bind("<ButtonRelease-1>", stop_draw)

# ==========================
# Predict Function
# ==========================

def predict():

    global image_path

    if image_path == "":
        messagebox.showwarning(
            "Warning",
            "Please browse an image or save your drawing first."
        )
        return

    try:

        image = preprocess_image(image_path)

        prediction = model.predict(image, verbose=0)

        digit = np.argmax(prediction)

        confidence = np.max(prediction) * 100

        result_label.config(
            text=f"Prediction : {digit}",
            fg="cyan"
        )

        confidence_label.config(
            text=f"Confidence : {confidence:.2f} %",
            fg="lightgreen"
        )

    except Exception as e:
        messagebox.showerror("Error", str(e))


# ==========================
# Predict Button
# ==========================

predict_btn = tk.Button(
    root,
    text="Predict",
    width=20,
    font=("Arial", 14, "bold"),
    bg="#f39c12",
    fg="white",
    command=predict
)

predict_btn.pack(pady=15)


# ==========================
# Footer
# ==========================

footer = tk.Label(
    root,
    text="Developed using TensorFlow + OpenCV + Tkinter",
    font=("Arial", 10),
    bg="#1E1E1E",
    fg="gray"
)

footer.pack(side="bottom", pady=10)


# ==========================
# Start GUI
# ==========================

root.mainloop()

