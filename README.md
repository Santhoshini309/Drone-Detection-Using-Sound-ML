# 🚁 Drone Detection Using Sound and Machine Learning

### An AI-Based Drone Detection System for Public Safety

## 📌 Project Overview

Drone Detection Using Sound and Machine Learning is an intelligent audio-based detection system designed to identify whether a recorded sound belongs to a drone or a non-drone source.

The system analyzes audio signals, extracts meaningful acoustic features, and uses Machine Learning and Deep Learning models to classify the input audio.

A Flask-based web application provides an interface where users can upload audio files and view prediction results.

## 🎯 Objectives

- Detect drones using audio signals.
- Extract meaningful audio features using MFCC and LPCC.
- Apply Machine Learning and Deep Learning techniques for classification.
- Combine predictions from multiple models.
- Provide a simple web interface for audio-based detection.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Flask |
| Audio Processing | Librosa, SoundFile |
| Feature Extraction | MFCC, LPCC |
| Machine Learning | SVM |
| Deep Learning | CNN, MLP |
| Libraries | NumPy, Scikit-learn, TensorFlow |
| Database | SQLite |
| Frontend | HTML, CSS |

## ⚙️ System Features

- Audio file upload.
- Audio preprocessing and feature extraction.
- MFCC and LPCC feature analysis.
- Drone and non-drone classification.
- Multiple model predictions.
- Combined prediction using an ensemble approach.
- Prediction history logging using SQLite.
- Web-based user interface.

## 🧠 Models Used

1. **Support Vector Machine (SVM):** Used for audio classification based on extracted features.
2. **Convolutional Neural Network (CNN):** Used for learning patterns from audio features.
3. **Multilayer Perceptron (MLP):** Used for classification through a neural network.

The application combines model predictions using a weighted ensemble approach.

## 📂 Project Structure

```text
Drone-Detection-Using-Sound-ML/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── config.py
│   ├── audio_utils.py
│   ├── data.py
│   ├── features.py
│   │
│   └── models/
│       ├── deep_models.py
│       ├── svm_pipeline.py
│       └── __init__.py
│
└── templates/
    └── index.html
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Santhoshini309/Drone-Detection-Using-Sound-ML.git
```

### 2. Navigate to the Project Directory

```bash
cd Drone-Detection-Using-Sound-ML
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 📊 Dataset Information

The system requires audio samples belonging to two categories:

- **Drone:** Audio recordings containing drone sounds.
- **No Drone:** Audio recordings containing non-drone sounds.

Place the audio files in the following directories:

```text
dataset/
├── drone/
│   ├── audio1.wav
│   └── audio2.wav
│
└── no_drone/
    ├── audio1.wav
    └── audio2.wav
```

**Note:** Audio dataset files are not included in this repository. Users must add their own suitable WAV audio samples to both folders before training the models.

## ▶️ How to Run

### 1. Train the Models

After adding audio samples to the dataset folders, execute:

```bash
python train.py
```

### 2. Start the Flask Application

```bash
python app.py
```

### 3. Open the Application

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## 🔮 Future Enhancements

- Real-time drone sound detection.
- Microphone-based audio monitoring.
- Improved classification accuracy.
- Larger and more diverse audio datasets.
- Deployment on cloud platforms.
- Integration with public safety monitoring systems.

## 👩‍💻 Developer

**Santhoshini Poladi**

- GitHub: https://github.com/Santhoshini309
- LinkedIn: https://www.linkedin.com/in/santhoshini-poladi/

---

⭐ If you find this project interesting, consider giving it a star!
