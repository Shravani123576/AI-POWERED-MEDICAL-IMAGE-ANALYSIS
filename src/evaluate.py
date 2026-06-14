from tensorflow.keras.models import load_model

from preprocessing import test_data

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

import numpy as np

# Load trained model
model = load_model("models/medical_model.h5")

# Predict on test dataset
predictions = model.predict(test_data)

# Convert probabilities into classes
predicted_classes = (predictions > 0.5).astype(int)

# True labels
true_classes = test_data.classes

# Accuracy
accuracy = accuracy_score(
    true_classes,
    predicted_classes
)

print("\nAccuracy:")
print(accuracy)

# Confusion Matrix
cm = confusion_matrix(
    true_classes,
    predicted_classes
)

print("\nConfusion Matrix:")
print(cm)

# Classification Report
report = classification_report(
    true_classes,
    predicted_classes
)

print("\nClassification Report:")
print(report)
with open(
    "outputs/classification_report.txt",
    "w"
) as f:

    f.write(report)