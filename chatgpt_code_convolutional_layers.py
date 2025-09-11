import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.datasets import mnist # type: ignore
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense # type: ignore
from tensorflow.keras.utils import to_categorical # type: ignore
from tensorflow.keras.utils import plot_model  # type: ignore
import matplotlib.pyplot as plt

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
    Dense(32, activation='relu'),
    # Output layer with 10 classes (digits 0-9)
    Dense(10, activation='softmax')
])

# Print a summary of the new model architecture
model.summary()

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train the model on training data, using 20% of it for validation
print("\nTraining the model...")
# The validation_split parameter tells Keras to automatically split the data
# and use a portion for validation during training.
history = model.fit(x_train, y_train, batch_size=128, epochs=10, validation_split=0.2, verbose=2)

# Evaluate the model on the test data
print("\nEvaluating the model...")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest accuracy: {test_acc:.4f}")

# Plot the training and validation loss
print("\nPlotting training and validation loss...")
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()


# Plot 20 random images and their predictions
print("\nPlotting 20 random images and their predictions...")
# Get 20 random indices from the training set
random_indices = np.random.choice(len(x_train), 20, replace=False)

plt.figure(figsize=(15, 8))
for i, index in enumerate(random_indices):
    # Get the image and its true label
    image = x_train[index]
    true_label = y_train[index]

    # Make a prediction
    # model.predict() expects a batch of images, so we add a new dimension
    prediction_array = model.predict(image[tf.newaxis, ...], verbose=0)
    predicted_label = np.argmax(prediction_array)

    # Determine the color based on the prediction
    color = "green" if predicted_label == true_label else "red"

    # Create the subplot and plot the image
    ax = plt.subplot(4, 5, i + 1)
    ax.imshow(image.squeeze(), cmap='gray')
    ax.set_title(f"True: {true_label}\nPred: {predicted_label}", color=color)
    ax.axis("off")

plt.tight_layout()
plt.show()

# Plot the model structure and save it to a file
# to_file: Specifies the filename to save the plot to.
# show_shapes: Shows the output shape of each layer.
# show_layer_names: Shows the name of each layer.
print("\nPlotting the model structure...")
plot_model(model, to_file='model_structure.png', show_shapes=True, show_layer_names=True)

# You can now find a file named "model_structure.png" in your current directory.

# You can also display the image directly in a Jupyter Notebook or a script
# that supports image display.
try:
    from IPython.display import Image
    Image(filename='model_structure.png') 
except ImportError:
    print("IPython not found. Skipping image display.")

