import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values (0-255) to range [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape data to include the channel dimension (1 for grayscale)
# Conv2D layers expect a 4D tensor: (samples, height, width, channels)
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

# Build a Convolutional Neural Network (CNN)
model = Sequential([
    # First convolutional block
    # 32 filters, 3x3 kernel, ReLU activation, input shape for 28x28x1 images
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    # Max pooling to reduce dimensionality (2x2 pool size)
    MaxPooling2D((2, 2)),

    # Second convolutional block
    # 64 filters, 3x3 kernel, ReLU activation
    Conv2D(64, (3, 3), activation='relu'),
    # Another max pooling layer
    MaxPooling2D((2, 2)),

    # Flatten the 3D output of the convolutional layers to a 1D vector
    Flatten(),

    # Fully connected dense layers for classification
    # This acts as the classification head after feature extraction by CNN
    Dense(64, activation='relu'),
    # Output layer with 10 classes (digits 0-9)
    Dense(10, activation='softmax')
])

# Print a summary of the new model architecture
model.summary()

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train the model on training data
print("\nTraining the model...")
model.fit(x_train, y_train, batch_size=128, epochs=10, verbose=2)

# Evaluate the model on the test data (optional)
# print("\nEvaluating the model...")
# test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
# print(f"\nTest accuracy: {test_acc:.4f}")
