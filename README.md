# AI-Powered Medical Image Analysis System

## Overview

This project is an AI-powered medical image analysis system designed to assist in pneumonia detection from chest X-ray images using Deep Learning and Computer Vision techniques.

The system uses a Convolutional Neural Network (CNN) trained on publicly available chest X-ray datasets and provides predictions through a Flask-based web application.

The goal is to simulate a real-world healthcare AI workflow where medical images are analyzed automatically to support diagnostic decision-making.

---

## Problem Statement

Manual analysis of medical images can be time-consuming and may lead to delays in diagnosis.

Healthcare professionals often need support systems that can:

* Detect diseases faster
* Reduce workload
* Assist in image interpretation
* Improve screening efficiency

This project demonstrates how Artificial Intelligence can be used to analyze chest X-ray images and identify potential pneumonia cases.

---

## Industry Relevance

Medical image analysis is widely used in:

* Hospitals
* Diagnostic Centers
* Radiology Departments
* Healthcare Startups
* AI Healthcare Platforms

Applications include:

* Pneumonia Detection
* Tumor Detection
* Fracture Detection
* Disease Screening
* Computer-Aided Diagnosis (CAD)

---

## Features

* Medical image preprocessing
* CNN-based disease classification
* Pneumonia detection from X-rays
* Accuracy evaluation
* Confusion matrix generation
* Probability-based prediction
* Flask web application
* Image upload interface
* Visual prediction dashboard

---

## Technology Stack

### Programming Language

* Python

### Machine Learning

* TensorFlow
* Keras

### Computer Vision

* OpenCV

### Data Processing

* NumPy
* Pandas

### Visualization

* Matplotlib
* Scikit-Learn

### Web Application

* Flask

### Development Tools

* VS Code
* Git
* GitHub

---

## Dataset

Dataset Used:

Chest X-Ray Images (Pneumonia)

Dataset contains:

* NORMAL X-ray images
* PNEUMONIA X-ray images

Dataset Structure:

data/chest_xray/

├── train/

├── test/

└── val/

---

## System Architecture

Medical Image

↓

Preprocessing

↓

CNN Model

↓

Feature Extraction

↓

Disease Classification

↓

Prediction

↓

Visualization

↓

Web Application Output

---

## Model Architecture

Input Layer

↓

Conv2D

↓

MaxPooling

↓

Conv2D

↓

MaxPooling

↓

Flatten

↓

Dense

↓

Dropout

↓

Output Layer

---

## Installation

Clone Repository

git clone <repository-url>

Move into project directory

cd AI-Powered-Medical-Image-Analysis

Create Virtual Environment

python -m venv venv

Activate Environment

Windows:

venv\Scripts\activate

Install Dependencies

pip install -r requirements.txt

---

## Running the Project

Train Model

python src/train.py

Evaluate Model

python src/evaluate.py

Run Prediction Script

python src/predict.py

Run Flask Web Application

python app.py

Open Browser:

http://127.0.0.1:5000

---

## Results

Training Accuracy:

95.55%

Validation Accuracy:

93.75%

Testing Accuracy:

83.49%

Confusion Matrix and Classification Report generated successfully.

The model demonstrated strong performance in pneumonia detection and achieved high recall for positive disease cases.

---

## Screenshots

### Training Results

images/training_final_epoch.png

### Confusion Matrix

images/confusion_matrix.png

### Flask Homepage

images/homepage.png

### Prediction Result

images/prediction_result_page.png

### Probability Dashboard

images/probability_bars.png

---

## Learning Outcomes

Through this project I learned:

* Medical image preprocessing
* Deep Learning fundamentals
* CNN architecture design
* Model training and evaluation
* Computer Vision workflows
* Flask deployment
* GitHub project management
* AI healthcare applications

---

## Future Improvements

* MobileNetV2 Transfer Learning
* ResNet50 Integration
* Multi-disease Classification
* Cloud Deployment
* Docker Containerization
* User Authentication
* Prediction History Dashboard

---

## Author

Shravani

AI / Machine Learning / Product Management Enthusiast
