"""
Configuration constants for the ASL Recognition Dashboard.

Centralizes all configurable parameters for both single-letter (alphabet)
and dynamic sequence (word) recognition modes.
"""

import os

# =============================================================================
# Paths
# =============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Alphabet (Static Letter) Model Artifacts
MODEL_PATH = os.path.join(MODELS_DIR, "model.keras")
LABEL_CLASSES_PATH = os.path.join(MODELS_DIR, "label_classes.npy")

# Word (Dynamic Sequence) Model Artifacts
WORD_MODEL_PATH = os.path.join(MODELS_DIR, "word_model.keras")

WORD_CLASSES_PATH = os.path.join(MODELS_DIR, "word_classes.npy")

# Shared MediaPipe Hand Landmarker
HAND_LANDMARKER_PATH = os.path.join(MODELS_DIR, "hand_landmarker.task")

# Frontend directory
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# =============================================================================
# MediaPipe Configuration
# =============================================================================

NUM_HANDS = 2  # Detect up to 2 hands for dynamic word signs
MIN_HAND_DETECTION_CONFIDENCE = 0.4

NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
NUM_FEATURES = NUM_LANDMARKS * COORDS_PER_LANDMARK  # 63 (single hand)
NUM_TWO_HAND_FEATURES = NUM_FEATURES * 2  # 126 (two hands)

# =============================================================================
# Prediction Configuration
# =============================================================================

CONFIDENCE_THRESHOLD = 0.80
WORD_CONFIDENCE_THRESHOLD = 0.70
SMOOTHING_WINDOW = 7
WORD_SEQUENCE_LENGTH = 30
TOP_K_PREDICTIONS = 3

# =============================================================================
# Server Configuration
# =============================================================================

HOST = "127.0.0.1"
PORT = 8000

# =============================================================================
# Model Architecture Information
# =============================================================================

MODEL_INFO = {
    "model_type": "Hybrid Classifier (Dense NN + Conv1D-BiGRU Sequence Model)",
    "framework": "TensorFlow / Keras & TFLite",
    "input_features": NUM_FEATURES,
    "sequence_features": 258,
    "sequence_length": WORD_SEQUENCE_LENGTH,
    "num_landmarks": NUM_LANDMARKS,
    "coordinates": "x, y, z",
    "architecture": [
        {"layer": "Letter Model", "units": "63 -> 128 -> 64 -> 26", "activation": "ReLU / Softmax"},
        {"layer": "Word Conv1D", "units": 64, "activation": "ReLU"},
        {"layer": "Word Bi-GRU", "units": "48 x 2 (96)", "activation": "Tanh / Sigmoid"},
        {"layer": "Word Dense", "units": "48 -> 10 Words", "activation": "ReLU / Softmax"},
    ],
    "purpose": "Real-time ASL Alphabet & Word Communication",
    "detection_model": "MediaPipe Hand Landmarker",
}
