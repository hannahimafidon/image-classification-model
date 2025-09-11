import numpy as np
import tensorflow as tf
import visualkeras
import seaborn as sns
from tensorflow import keras
from tensorflow.keras.datasets import mnist # type: ignore
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense # type: ignore
from tensorflow.keras.utils import to_categorical # type: ignore
from tensorflow.keras.utils import plot_model  # type: ignore
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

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

# Visualize the model architecture
print("\nPlotting the model structure...")
try:
    visualkeras.layered_view(model, to_file='model_structure_with_legend.png', legend=True)
    print("Model structure saved to model_structure_with_legend.png")
except ImportError:
    print("Visualkeras or its dependencies (Graphviz) not found. Skipping model visualization.")
    print("Please install Graphviz and ensure it's in your system's PATH.")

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
plt.savefig('training_validation_loss.png')

# Plot 20 random images and their predictions
print("\nPlotting 20 random images and their predictions...")
try: 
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
    plt.savefig('random_image_predictions.png')
    print("Random image predictions saved to random_image_predictions.png")
except Exception as e:
    print(f"An error occurred while plotting images: {e}")
    print("Skipping image plotting.")


# --- Code for Confusion Matrix ---
print("\nGenerating confusion matrix...")
# Get the model's predictions on the test data
y_pred_probs = model.predict(x_test, verbose=0)
# Convert predictions from probabilities to class labels
y_pred_classes = np.argmax(y_pred_probs, axis=1)

# Generate the confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred_classes)

# Plot the confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=np.arange(10), yticklabels=np.arange(10))
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig('confusion_matrix.png')
plt.close()
print("Confusion matrix saved to confusion_matrix.png")
