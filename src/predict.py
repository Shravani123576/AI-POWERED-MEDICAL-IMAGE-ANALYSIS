import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

# Load trained model
model = load_model("models/best_model.h5")

# Load image
image_path = "sample_images/test_xray.jpeg"

image = cv2.imread(
    image_path,
    cv2.IMREAD_GRAYSCALE
)

# Resize
image_resized = cv2.resize(
    image,
    (256,256)
)

# Normalize
image_normalized = image_resized / 255.0

# Reshape for CNN
image_input = image_normalized.reshape(
    1,
    256,
    256,
    1
)

# Prediction
print(image_path)
# Prediction
prediction = model.predict(image_input)

# Print raw model output
print("Raw Prediction:", prediction)

confidence = float(prediction[0][0])

print(f"Pneumonia Probability: {confidence*100:.2f}%")
print(f"Normal Probability: {(1-confidence)*100:.2f}%")

if confidence > 0.7:
    result = "PNEUMONIA"
else:
    result = "NORMAL"
# Display
plt.imshow(
    image_resized,
    cmap="gray"
)

plt.title(
    f"{result} | Confidence: {confidence:.4f}"
)

plt.axis("off")

plt.savefig(
    "outputs/prediction_result.png"
)

plt.show()

print("\nPrediction:", result)
print("Confidence:", confidence)