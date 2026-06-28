# ✋ Hand Gesture Recognition using Deep Learning

## 📌 Overview

This project was developed as **Task-04** of my **Machine Learning Internship at Prodigy InfoTech**.

The objective of this project is to build a **Hand Gesture Recognition System** capable of accurately identifying and classifying different hand gestures using a Convolutional Neural Network (CNN). The trained model is further integrated with a laptop webcam to perform **real-time gesture recognition**.

---

## 🚀 Features

* Real-time hand gesture recognition using a webcam
* Deep Learning based image classification
* CNN model trained on a large hand gesture dataset
* Supports **10 different hand gestures**
* Live prediction with confidence score
* TensorFlow/Keras model deployment in VS Code
* OpenCV integration for webcam input

---

## 🖐️ Supported Gestures

* Palm
* L
* Fist
* Fist Moved
* Thumb
* Index
* OK
* Palm Moved
* C
* Down

---

## 🛠️ Technologies Used

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Google Colab
* Visual Studio Code

---

## 📂 Dataset

The model was trained using the **LeapGestRecog** hand gesture dataset containing thousands of labeled gesture images collected from multiple participants.

Dataset Structure:

```text
leapGestRecog/
│
├── 00/
├── 01/
├── 02/
├── ...
└── 09/
```

Each participant folder contains images belonging to the following gesture classes:

* Palm
* L
* Fist
* Fist Moved
* Thumb
* Index
* OK
* Palm Moved
* C
* Down

---

## ⚙️ Project Workflow

1. Load and preprocess the gesture dataset.
2. Resize all images to a fixed resolution.
3. Normalize pixel values.
4. Encode gesture labels.
5. Split the dataset into training and testing sets.
6. Train a Convolutional Neural Network (CNN).
7. Evaluate the model on the test dataset.
8. Save the trained model (`hand_gesture_model.h5`).
9. Load the trained model in VS Code.
10. Capture live webcam frames using OpenCV.
11. Perform real-time gesture prediction.
12. Display the predicted gesture with confidence score.

---

## 📊 Model Performance

The trained CNN achieved high classification accuracy on the test dataset and successfully performs real-time gesture recognition using a laptop webcam.

---

## ▶️ How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/your-repository.git
```

### 2. Install Dependencies

```bash
pip install tensorflow
pip install opencv-python
pip install numpy
```

### 3. Run the Application

```bash
python gesture_live.py
```

The webcam will open and start recognizing supported hand gestures in real time.

---

## 📁 Project Structure

```text
HandGestureRecognition/
│
├── hand_gesture_model.h5
├── gesture_live.py
├── training_notebook.ipynb
├── README.md
└── dataset/
```

---

## 🎯 Learning Outcomes

* Image preprocessing
* CNN architecture design
* Deep Learning model training
* Computer Vision fundamentals
* TensorFlow and Keras
* Real-time inference using OpenCV
* Model deployment from Google Colab to VS Code

---

## 📸 Demo

A real-time demonstration video showcasing the hand gesture recognition system is included with this project.

---

## 🙏 Acknowledgement

This project was completed as part of my **Machine Learning Internship at Prodigy InfoTech**, where I gained practical experience in deep learning, computer vision, and real-time AI application development.
