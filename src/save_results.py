from tensorflow.keras.models import load_model
from preprocessing import test_data

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

model = load_model("models/best_model.h5")

predictions = model.predict(test_data)

predicted_classes = (predictions > 0.5).astype(int)

true_classes = test_data.classes

accuracy = accuracy_score(
    true_classes,
    predicted_classes
)

cm = confusion_matrix(
    true_classes,
    predicted_classes
)

report = classification_report(
    true_classes,
    predicted_classes
)

with open(
    "outputs/evaluation_results.txt",
    "w"
) as f:

    f.write(f"Accuracy: {accuracy}\n\n")

    f.write("Confusion Matrix:\n")
    f.write(str(cm))

    f.write("\n\nClassification Report:\n")
    f.write(report)

print("Results saved successfully.")