import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Dense,
    Flatten,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

# -------------------------
# Create folders
# -------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("output", exist_ok=True)

# -------------------------
# Load Dataset
# -------------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training Images :", x_train.shape)
print("Testing Images :", x_test.shape)

# -------------------------
# Normalize
# -------------------------
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# -------------------------
# Reshape
# -------------------------
x_train = x_train.reshape(-1,28,28,1)
x_test = x_test.reshape(-1,28,28,1)

# -------------------------
# One Hot Encoding
# -------------------------
y_train = to_categorical(y_train,10)
y_test = to_categorical(y_test,10)

# -------------------------
# CNN Model
# -------------------------
model = Sequential()

model.add(Conv2D(32,(3,3),activation="relu",input_shape=(28,28,1)))
model.add(BatchNormalization())
model.add(MaxPooling2D())

model.add(Conv2D(64,(3,3),activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D())

model.add(Conv2D(128,(3,3),activation="relu"))
model.add(BatchNormalization())

model.add(Flatten())

model.add(Dense(256,activation="relu"))
model.add(Dropout(0.5))

model.add(Dense(128,activation="relu"))
model.add(Dropout(0.3))

model.add(Dense(10,activation="softmax"))

# -------------------------
# Compile
# -------------------------
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------
# Callbacks
# -------------------------
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/handwritten_model.keras",
    save_best_only=True
)

# -------------------------
# Train
# -------------------------
history = model.fit(
    x_train,
    y_train,
    validation_data=(x_test,y_test),
    epochs=15,
    batch_size=64,
    callbacks=[early_stop,checkpoint]
)

# -------------------------
# Evaluate
# -------------------------
loss,accuracy=model.evaluate(x_test,y_test)

print("\nTest Accuracy : {:.2f}%".format(accuracy*100))

# -------------------------
# Accuracy Graph
# -------------------------
plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"],label="Training Accuracy")
plt.plot(history.history["val_accuracy"],label="Validation Accuracy")

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("output/accuracy.png")

# -------------------------
# Loss Graph
# -------------------------
plt.figure(figsize=(8,5))

plt.plot(history.history["loss"],label="Training Loss")
plt.plot(history.history["val_loss"],label="Validation Loss")

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig("output/loss.png")

plt.show()

print("\nModel Saved Successfully!")