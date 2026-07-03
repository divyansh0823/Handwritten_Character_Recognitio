import cv2
import numpy as np


def preprocess_image(image_path):
    """
    Professional image preprocessing for handwritten digit recognition.
    Returns image shape (1, 28, 28, 1)
    """

    # Read image
    img = cv2.imread(image_path)
    print("Image object:", img)

    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Remove noise
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Binary threshold
    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Find contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        raise Exception("No digit found in image.")

    # Largest contour (digit)
    contour = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(contour)

    digit = thresh[y:y+h, x:x+w]

    # Make square canvas
    size = max(w, h) + 20

    canvas = np.zeros((size, size), dtype=np.uint8)

    x_offset = (size - w) // 2
    y_offset = (size - h) // 2

    canvas[y_offset:y_offset+h, x_offset:x_offset+w] = digit

    # Resize
    canvas = cv2.resize(canvas, (28, 28))

    # Normalize
    canvas = canvas.astype("float32") / 255.0

    # Reshape
    canvas = canvas.reshape(1, 28, 28, 1)

    return canvas