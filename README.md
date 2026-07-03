# Handwritten Character Recognition Using CNN

## 📌 Project Description
This project recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN). The model is trained on the MNIST dataset and predicts handwritten digits from uploaded images.

## Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Tkinter
- Pillow

## Dataset
MNIST Dataset

- 60,000 Training Images
- 10,000 Testing Images

Image Size: 28 × 28 pixels

## Installation

```bash
pip install -r requirements.txt
```

## Train Model

```bash
python train.py
```

## Predict Digit

```bash
python predict.py
```

## Run GUI

```bash
python gui.py
```

## Accuracy

- Training Accuracy: ~99%
- Testing Accuracy: ~98–99%

## Project Structure

```
Handwritten_Character_Recognition/
│
├── saved_model/
├── output/
├── test_images/
├── train.py
├── preprocess.py
├── predict.py
├── gui.py
├── requirements.txt
└── README.md
```