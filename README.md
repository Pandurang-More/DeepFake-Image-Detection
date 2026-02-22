# 🧠 Deepfake Image Detection using CNN + Transfer Learning

## 📌 Project Overview

This project detects whether an uploaded human face image is **REAL** or **AI-generated (Deepfake)** using a Convolutional Neural Network with Transfer Learning.
A pretrained **ResNet18** model is fine-tuned on real vs fake face images and deployed with a **Streamlit web interface** for real-time prediction.

---

## 🚀 Features

* ✅ Detects Real vs Fake face images
* ✅ Transfer Learning using pretrained ResNet18
* ✅ PyTorch based training pipeline
* ✅ Image preprocessing and resizing
* ✅ Simple Streamlit web app for uploading images
* ✅ Beginner-friendly deep learning project

---

## 🛠 Tech Stack

* Python
* PyTorch
* Torchvision
* Streamlit
* PIL

---

## 📂 Project Structure

```
deepfake/
│── train.py          # model training script
│── predict.py        # single image prediction script
│── app.py            # Streamlit web app
│── reduce_dataset.py # dataset reduction helper
│── split.py          # dataset split helper
│── README.md

```

---

## ⚙️ Installation

### 1️⃣ Clone repository

```
git clone https://github.com/YOUR_USERNAME/DeepFake-Image-Detection.git
cd DeepFake-Image-Detection
```

### 2️⃣ Install dependencies

```
pip install torch torchvision streamlit pillow
```

---

## 🏋️ Train Model

Place dataset inside:

```
train/REAL
train/FAKE
```

Then run:

```
python train.py
```

This creates:

```
model.pth
```

---

## 🔍 Run Prediction

Place an image and run:

```
python predict.py
```

---

## 🌐 Run Web App

```
streamlit run app.py
```

Upload an image → get REAL / FAKE result.

---

## 🎯 Learning Outcomes

* Image classification using CNN
* Transfer Learning with pretrained models
* Dataset handling and preprocessing
* Model deployment with Streamlit

---

## 👤 Author

Pandurang More

---
