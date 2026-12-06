# SignBridge AI 🖐️

**An open-source machine learning project exploring real-time hand sign recognition using computer vision.**

SignBridge AI aims to explore how computer vision and machine learning can recognize hand signs through a webcam, with the long-term goal of supporting communication through text and speech.

This project is being developed as a learning and research initiative, focusing on dataset creation, feature engineering, model evaluation, and real-time inference.

## Current Status

**Version 0.1 — Initial ML Baseline**

The current prototype performs single-hand classification for three experimental classes:

- Hello
- Yes
- No

This is an early hand-sign classification experiment, not a complete sign-language translation system.

## Machine Learning Pipeline

```text
Webcam
  ↓
OpenCV
  ↓
MediaPipe Hands
  ↓
21 Hand Landmarks
  ↓
63 Numerical Features
  ↓
Labeled Dataset
  ↓
Random Forest Classifier
  ↓
Real-Time Prediction
```

## Technical Approach

### 1. Hand Landmark Extraction

MediaPipe Hands detects 21 landmarks on the hand.

Each landmark contains three coordinates:

- X
- Y
- Z

This produces a 63-dimensional feature vector for each observation.

### 2. Dataset Creation

A custom dataset is collected through a webcam.

Each observation contains 63 numerical features and one corresponding class label.

The initial experiment uses three classes: Hello, Yes, and No.

### 3. Model Training

A Random Forest classifier from scikit-learn is used as the first baseline.

The dataset is divided into training and testing subsets using a stratified 80/20 split.

### 4. Evaluation and Visualization

The project includes exploratory data analysis and classification evaluation.

Planned and implemented analysis includes:

- Class distribution
- Hand landmark visualization
- Principal Component Analysis (PCA)
- Feature distributions
- Feature correlation
- Accuracy, precision, recall, and F1-score
- Confusion matrix

### 5. Real-Time Inference

The trained classifier is integrated with the webcam pipeline to predict signs from newly extracted hand landmarks.

## Project Structure

```text
signbridge-ai/
│
├── data/
│   └── visualizations/
│
├── models/
│
├── src/
│   ├── hand_tracking.py
│   ├── collect_data.py
│   ├── fix_dataset.py
│   ├── visualize_data.py
│   ├── train_model.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

The dataset and trained model are generated locally and are not currently included in the repository.

## Installation

Python 3.12 is recommended for the current dependency configuration.

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/signbridge-ai.git
cd signbridge-ai
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Hand Tracking

```bash
python src/hand_tracking.py
```

### 2. Collect Training Data

```bash
python src/collect_data.py
```

Collect examples for the available classes.

### 3. Visualize the Dataset

```bash
python src/visualize_data.py
```

### 4. Train the Model

```bash
python src/train_model.py
```

### 5. Run Real-Time Prediction

```bash
python src/predict.py
```

## Current Limitations

The initial prototype has several limitations:

- Only three experimental classes.
- Single-hand recognition.
- Data primarily collected from one participant.
- Limited variation in lighting, camera position, and signing style.
- No dynamic sign recognition yet.
- No demonstrated cross-person generalization.

The current evaluation should therefore be interpreted as an initial baseline, not as evidence of general sign-language recognition performance.

## Future Research Directions

The project will gradually explore:

1. More diverse datasets and multiple participants.
2. Landmark normalization and geometric feature engineering.
3. Comparison of classical ML algorithms.
4. Neural networks for landmark-based classification.
5. Dynamic sign recognition using LSTM, GRU, and Transformers.
6. Two-hand and body-pose information.
7. Model optimization and quantization.
8. Real-time inference on resource-constrained devices.

## Project Philosophy

Build a baseline. Measure its performance. Understand its weaknesses. Formulate experiments. Improve it step by step.

The objective is not just to build a working demo, but to develop a deeper understanding of machine learning and computer vision through practical experimentation.

**SignBridge AI is an ongoing open-source learning and research project.**

Contributions, feedback, and technical discussions are welcome.
