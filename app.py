from flask import Flask
from flask import render_template
from flask import request
import os
import cv2
import numpy as np

from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model(
    "models/best_model.h5"
)

@app.route("/")
def home():
    return render_template(
        "index.html"
    )

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():
    file = request.files.get("file")

    if file is None or file.filename == "":
        return "No image selected."

    filename = file.filename
    upload_path = os.path.join(
        "static",
        "uploads",
        filename
    )

    file.save(upload_path)

    image = cv2.imread(
        upload_path,
        cv2.IMREAD_GRAYSCALE
    )

    image = cv2.resize(
        image,
        (256, 256)
    )

    image = image / 255.0

    image = image.reshape(
        1,
        256,
        256,
        1
    )

    prediction = model.predict(
        image
    )

    confidence = float(
        prediction[0][0]
    )
    pneumonia_probability = round(
    confidence * 100,
    2
)
    normal_probability = round(
    (1 - confidence) * 100,
    2
)

    if confidence > 0.5:
        result = "PNEUMONIA"
    else:
        result = "NORMAL"

    return render_template(
    "result.html",
    prediction=result,
    confidence=f"{confidence:.2f}",
    pneumonia=pneumonia_probability,
    normal=normal_probability,
    image_path=upload_path
)

if __name__ == "__main__":
    app.run(
        debug=True
    )