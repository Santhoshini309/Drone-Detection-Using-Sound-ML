<h1 align="center">Drone Detection Using Sound and Machine Learning</h1>

<h3 align="center">An AI-Based Audio Detection System for Public Safety</h3>

<p align="center">
  A machine learning and deep learning application that identifies drone and non-drone sounds through audio signal analysis.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-Programming-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/Framework-Flask-black?style=flat-square&logo=flask" />
  <img src="https://img.shields.io/badge/ML-Scikit--learn-orange?style=flat-square&logo=scikitlearn" />
  <img src="https://img.shields.io/badge/DL-TensorFlow-orange?style=flat-square&logo=tensorflow" />
  <img src="https://img.shields.io/badge/Database-SQLite-blue?style=flat-square&logo=sqlite" />
</p>

---

## Project Overview

Drone Detection Using Sound and Machine Learning is an intelligent audio-based detection system designed to identify whether an audio recording belongs to a drone or a non-drone source.

The system processes audio signals, extracts meaningful acoustic features, and applies Machine Learning and Deep Learning models to classify the input audio.

A Flask-based web application provides an interface for uploading audio files, viewing prediction results, and interacting with the detection system.

## Project Highlights

- Audio-based drone and non-drone sound classification.
- Audio feature extraction using MFCC and LPCC techniques.
- Implementation of SVM, CNN, and MLP classification models.
- Weighted ensemble approach for combining model predictions.
- Flask-based web application for audio classification.
- SQLite integration for storing prediction history.
- Microphone-based audio collection functionality.

## Project Objectives

- Detect drones using audio signals.
- Extract meaningful audio features using MFCC and LPCC techniques.
- Apply Machine Learning and Deep Learning algorithms for audio classification.
- Combine predictions from multiple models using an ensemble approach.
- Provide a user-friendly web interface for audio-based detection.
- Explore audio-based drone detection for public safety applications.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Flask |
| Audio Processing | Librosa, SoundFile |
| Feature Extraction | MFCC, LPCC |
| Machine Learning | Support Vector Machine (SVM) |
| Deep Learning | CNN, MLP |
| Libraries | NumPy, Scikit-learn, TensorFlow |
| Database | SQLite |
| Frontend | HTML, CSS |

## Key Features

- **Audio File Upload:** Upload audio recordings for drone detection.
- **Audio Preprocessing:** Process audio signals before classification.
- **Feature Extraction:** Extract MFCC and LPCC features from audio samples.
- **Multiple Classification Models:** Use SVM, CNN, and MLP models.
- **Drone Detection:** Classify audio into drone and non-drone categories.
- **Ensemble Prediction:** Combine predictions from multiple models using a weighted approach.
- **Prediction History:** Store prediction records using SQLite.
- **Web Interface:** Interact with the system through a Flask-based application.
- **Microphone Support:** Includes microphone-based audio collection functionality.

## Machine Learning Models

The project uses the following models for audio classification:

### 1. Support Vector Machine (SVM)

SVM is used to classify audio samples based on their extracted acoustic features.

### 2. Convolutional Neural Network (CNN)

CNN is used to learn patterns from audio features and perform classification.

### 3. Multilayer Perceptron (MLP)

MLP is a neural network model used to classify audio samples based on extracted features.

### Weighted Ensemble Approach

The application combines predictions from multiple models using a weighted ensemble approach to produce the final classification result.

## Audio Feature Extraction

The system uses two audio feature extraction techniques:

- **MFCC (Mel-Frequency Cepstral Coefficients):** Represents important characteristics of audio signals and helps identify sound patterns.
- **LPCC (Linear Predictive Cepstral Coefficients):** Represents the spectral characteristics of audio signals and provides additional information for classification.

These features help the classification models distinguish between drone and non-drone sounds.

## Project Structure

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

## Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Santhoshini309/Drone-Detection-Using-Sound-ML.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Drone-Detection-Using-Sound-ML
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

## Dataset Information

The system requires audio samples belonging to two categories:

| Category | Description |
|---|---|
| Drone | Audio recordings containing drone sounds |
| No Drone | Audio recordings containing non-drone sounds |

Organize the dataset using the following directory structure:

```text
dataset/
│
├── drone/
│   ├── audio1.wav
│   └── audio2.wav
│
└── no_drone/
    ├── audio1.wav
    └── audio2.wav
```

**Note:** The audio dataset is not included in this repository. Users must provide suitable WAV audio samples in the respective folders before training the models.

## How to Run the Project

### Step 1: Prepare the Dataset

Add suitable drone and non-drone audio samples to the dataset directories.

### Step 2: Train the Models

Run the training script:

```bash
python train.py
```

### Step 3: Start the Flask Application

```bash
python app.py
```

### Step 4: Open the Application

Open your web browser and visit:

```text
http://127.0.0.1:5000
```

You can now interact with the application and use its audio detection features.

## Testing

The application can be tested using different audio inputs and detection scenarios.

### Testing Scenarios

- Upload drone audio samples.
- Upload non-drone audio samples.
- Verify audio preprocessing and feature extraction.
- Test SVM, CNN, and MLP classification.
- Verify the final ensemble prediction.
- Test microphone-based audio collection.
- Verify prediction history storage.
- Test invalid or unsupported audio file handling.

## Model Evaluation

Model performance can be evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

These evaluation metrics help assess the classification performance of the implemented Machine Learning and Deep Learning models.

**Note:** Add actual model evaluation results here when available.

## Application Screenshots

The following screenshots demonstrate the application interface, audio selection, processing, classification results, and microphone-based functionality.

<p align="center">
  <img src="screenshots/01-screenshot.png" alt="Application Startup Console" width="85%">
  <br>
  <strong>Application Startup Console</strong>
</p>

<p align="center">
  <img src="screenshots/02-screenshot.png" alt="Application User Interface" width="85%">
  <br>
  <strong>Application User Interface</strong>
</p>

<p align="center">
  <img src="screenshots/03-screenshot.png" alt="Drone Audio Selection" width="85%">
  <br>
  <strong>Drone Audio Selection</strong>
</p>

<p align="center">
  <img src="screenshots/04-screenshot.png" alt="Audio Processing" width="85%">
  <br>
  <strong>Audio Processing</strong>
</p>

<p align="center">
  <img src="screenshots/05-screenshot.png" alt="Drone Audio Prediction" width="85%">
  <br>
  <strong>Drone Audio Prediction</strong>
</p>

<p align="center">
  <img src="screenshots/06-screenshot.png" alt="Non-Drone Audio Selection" width="85%">
  <br>
  <strong>Non-Drone Audio Selection</strong>
</p>

<p align="center">
  <img src="screenshots/07-screenshot.png" alt="Non-Drone Prediction" width="85%">
  <br>
  <strong>Non-Drone Prediction</strong>
</p>

<p align="center">
  <img src="screenshots/08-screenshot.png" alt="Microphone Access" width="85%">
  <br>
  <strong>Microphone Access</strong>
</p>

<p align="center">
  <img src="screenshots/09-screenshot.png" alt="Real-Time Audio Collection" width="85%">
  <br>
  <strong>Real-Time Audio Collection</strong>
</p>

<p align="center">
  <img src="screenshots/10-screenshot.png" alt="Real-Time Prediction" width="85%">
  <br>
  <strong>Real-Time Prediction</strong>
</p>

## Future Enhancements

- Improve classification accuracy using larger and more diverse audio datasets.
- Enhance real-time drone sound detection.
- Improve microphone-based audio monitoring.
- Explore additional Machine Learning and Deep Learning architectures.
- Deploy the application on cloud platforms.
- Explore integration with public safety monitoring systems.

## Learning Outcomes

Through this project, the following concepts were explored:

- Audio signal processing and preprocessing.
- MFCC and LPCC feature extraction.
- Machine Learning classification using SVM.
- Deep Learning using CNN and MLP.
- Ensemble learning techniques.
- Flask application development.
- SQLite database integration.
- Integration of Machine Learning models into a web application.

## Developer

**Santhoshini Poladi**

- GitHub: https://github.com/Santhoshini309
- LinkedIn: https://www.linkedin.com/in/santhoshini-poladi/

---

<p align="center">
  If you find this project interesting, consider giving the repository a star!
</p>
