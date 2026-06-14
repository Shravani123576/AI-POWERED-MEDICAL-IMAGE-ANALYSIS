from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import confusion_matrix

import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from preprocessing import test_data

import numpy as np

model = load_model(
    "models/medical_model.h5"
)

predictions = model.predict(test_data)

predicted_classes = (
    predictions > 0.5
).astype(int)

cm = confusion_matrix(
    test_data.classes,
    predicted_classes
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.savefig(
    "outputs/confusion_matrix.png"
)

plt.show()