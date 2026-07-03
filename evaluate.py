import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model

# Load Model
model = load_model("models/handwritten_model.keras")

# Load Dataset
(_, _), (x_test, y_test) = mnist.load_data()

x_test = x_test.astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

# Predict
predictions = model.predict(x_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")

plt.title("Confusion Matrix")
plt.savefig("output/confusion_matrix.png")
plt.show()

# Classification Report
print("\nClassification Report\n")
print(classification_report(y_test, y_pred))