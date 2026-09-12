# ASL Vision — American Sign Language Recognition

A real-time American Sign Language (ASL) alphabet recognition system that uses computer vision and deep learning to translate webcam hand gestures into text.

## 🌟 Project Overview

This project implements a complete machine-learning pipeline for ASL recognition, packaged into a polished, interactive web dashboard. It captures video frames from a webcam, extracts 3D hand landmarks using MediaPipe, and classifies the gestures using a custom trained TensorFlow Neural Network.

## ✨ Features

- **Real-time Recognition**: Detects and classifies ASL alphabet gestures live from your webcam.
- **Local Privacy**: All processing (including video capture and model inference) happens locally on your machine.
- **Interactive Dashboard**: Modern dark/light theme dashboard with glassmorphism UI.
- **Sentence Builder**: Accumulate stable gesture predictions to form words and sentences.
- **Visual Pedagogy**: Interactive pipeline diagram explaining how the computer vision system works step-by-step.
- **Confidence Smoothing**: Employs a temporal sliding window to reduce flickering and ensure stable predictions.
- **Hardware Efficient**: Re-uses model instances and skips inference when no hand is present.

## 🏗 Architecture

The system utilizes a client-server architecture over WebSockets to ensure high performance and low latency.

1. **Frontend (Browser)**: Captures webcam video via `getUserMedia`, extracts frames as JPEG data URLs, and sends them over a WebSocket connection. It also renders the UI, draws hand landmark overlays, and handles the sentence-building logic.
2. **Backend (FastAPI)**: Receives frames, decodes them using OpenCV, and pushes them through the ML pipeline. Returns JSON payloads containing predictions, confidence scores, and landmark coordinates.
3. **ML Pipeline**: A composite pipeline of MediaPipe and TensorFlow.

## 🔬 Machine-Learning Pipeline

### 1. MediaPipe Landmark Extraction
The first stage of the ML pipeline is the **MediaPipe Hand Landmarker**, configured to detect exactly 1 hand with a minimum detection confidence of 0.5. 
It extracts 21 key landmarks representing the joints of the hand. Each landmark provides 3 coordinates (x, y, z), resulting in a fixed-size feature vector of 63 numerical values.

### 2. Dataset Preparation
The custom dataset was created by feeding thousands of ASL gesture images through MediaPipe. For each image, the 63 hand features were extracted and saved along with the target label. Images where MediaPipe failed to detect a hand were completely excluded from the dataset.

### 3. Model Architecture
The classifier is a Feedforward Neural Network built in TensorFlow/Keras.
- **Input Layer**: 63 features
- **Hidden Layer 1**: 128 units (ReLU) + Dropout(0.3)
- **Hidden Layer 2**: 64 units (ReLU) + Dropout(0.3)
- **Output Layer**: Softmax probabilities for each ASL class

### 4. Real-time Inference
During real-time inference, the models (MediaPipe and TensorFlow) are loaded exactly once at server startup.
For each frame:
- MediaPipe attempts to find a hand.
- If a hand is found, the 63 features are extracted in the exact order as training.
- The features are passed to the TensorFlow model to get Softmax probabilities.
- A rolling window tracks the last N predictions to compute a smoothed, highly stable final prediction.

## 💻 Web Dashboard Architecture

The dashboard is built with **FastAPI** on the backend and **Vanilla HTML/CSS/JS** on the frontend, avoiding heavy frameworks to maintain simplicity and ease of understanding for an internship demonstration.

- **`backend/app.py`**: The FastAPI server. Handles static file serving and the `/ws` WebSocket endpoint for real-time video processing.
- **`backend/predictor.py`**: A reusable class that wraps the TensorFlow model, handling label decoding and temporal smoothing.
- **`backend/hand_detector.py`**: A wrapper for the MediaPipe Hand Landmarker, translating OpenCV frames into the 63-feature arrays.
- **`frontend/script.js`**: Manages webcam permissions, WebSocket communication, canvas drawing (for landmarks), and UI state.
- **`frontend/style.css`**: Provides the responsive, modern UI design using CSS variables and a flexbox/grid layout.

## 🚀 Installation & Running

### Requirements
- Windows
- Python 3.12+
- A working webcam

### Setup Instructions

1. **Activate your virtual environment** (if not already active):
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```powershell
   python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
   ```

4. **Open the Dashboard**:
   Navigate your browser to: [http://127.0.0.1:8000](http://127.0.0.1:8000)

## 📁 Project Structure

```text
ASL_Project/
│
├── backend/
│   ├── __init__.py
│   ├── app.py             # FastAPI WebSocket Server
│   ├── config.py          # Shared Configuration Constants
│   ├── hand_detector.py   # MediaPipe Wrapper
│   └── predictor.py       # TensorFlow Model Wrapper
│
├── frontend/
│   ├── index.html         # Main Dashboard HTML
│   ├── style.css          # Styling & Themes
│   └── script.js          # Client-side Logic & WebSockets
│
├── models/
│   ├── hand_landmarker.task  # MediaPipe Hand Model
│   ├── model.keras           # Trained TF Neural Network
│   └── label_classes.npy     # Label Encoder Classes
│
├── requirements.txt       # Project Dependencies
├── webcam_predict.py      # Standalone OpenCV Fallback Demo
└── README.md              # Project Documentation
```

## 📸 Screenshots

*(Placeholder for future screenshots of the dashboard and landmark visualizations)*

## ⚠️ Limitations

- The model relies heavily on the accuracy of MediaPipe. If MediaPipe fails to detect a hand (e.g., due to extreme angles or poor lighting), no prediction can be made.
- The model expects the user's hand to occupy a reasonable portion of the frame.
- Current architecture processes frames sequentially without background threading in the FastAPI worker.

## 🔮 Future Improvements

While this dashboard is fully functional, it has been architected to allow future expansions:
- **ASL Word/Sentence Recognition**: Transitioning from static alphabet recognition to dynamic sign recognition using sequence models (LSTMs, GRUs, or Transformers).
- **Text-to-Speech**: Integrating a TTS engine to speak the recognized sentences out loud.
- **User Calibration**: Allowing users to fine-tune the model on their specific hand shapes and lighting conditions.
- **Mobile Deployment**: Adapting the frontend for PWA (Progressive Web App) deployment for use on mobile devices.
