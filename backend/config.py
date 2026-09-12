"""
Configuration constants for the ASL Recognition Dashboard.

This module centralizes all configurable parameters so both the web dashboard
and the standalone webcam_predict.py can share the same settings.
"""

import os

# =============================================================================
# Paths
# =============================================================================

# Base directory is the project root (one level above backend/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model files directory
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Paths to model artifacts
MODEL_PATH = os.path.join(MODELS_DIR, "model.keras")
LABEL_CLASSES_PATH = os.path.join(MODELS_DIR, "label_classes.npy")
HAND_LANDMARKER_PATH = os.path.join(MODELS_DIR, "hand_landmarker.task")

# Frontend directory (for static file serving)
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# =============================================================================
# MediaPipe Configuration
# =============================================================================

# Must match training configuration exactly
NUM_HANDS = 1
MIN_HAND_DETECTION_CONFIDENCE = 0.5

# Number of landmarks per hand (MediaPipe standard)
NUM_LANDMARKS = 21

# Coordinates per landmark (x, y, z)
COORDS_PER_LANDMARK = 3

# Total features = 21 landmarks × 3 coordinates
NUM_FEATURES = NUM_LANDMARKS * COORDS_PER_LANDMARK  # 63

# =============================================================================
# Prediction Configuration
# =============================================================================

# Minimum confidence to consider a prediction valid
CONFIDENCE_THRESHOLD = 0.80

# Number of recent predictions to consider for smoothing
SMOOTHING_WINDOW = 7

# Number of top predictions to return to the frontend
TOP_K_PREDICTIONS = 3

# =============================================================================
# Server Configuration
# =============================================================================

HOST = "127.0.0.1"
PORT = 8000

# =============================================================================
# Model Architecture Information (for the dashboard "About" section)
# =============================================================================

MODEL_INFO = {
    "model_type": "Feedforward Neural Network",
    "framework": "TensorFlow / Keras",
    "input_features": NUM_FEATURES,
    "num_landmarks": NUM_LANDMARKS,
    "coordinates": "x, y, z",
    "architecture": [
        {"layer": "Input", "units": NUM_FEATURES, "activation": None},
        {"layer": "Dense", "units": 128, "activation": "ReLU"},
        {"layer": "Dropout", "rate": 0.3, "activation": None},
        {"layer": "Dense", "units": 64, "activation": "ReLU"},
        {"layer": "Dropout", "rate": 0.3, "activation": None},
        {"layer": "Dense", "units": "num_classes", "activation": "Softmax"},
    ],
    "purpose": "ASL Alphabet Recognition",
    "detection_model": "MediaPipe Hand Landmarker",
}
