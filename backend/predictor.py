"""
ASL Predictor module.

Loads the trained TensorFlow model and label encoder classes once,
then provides prediction with temporal smoothing.

This module is designed to be importable by both:
  - backend/app.py (web dashboard)
  - webcam_predict.py (standalone OpenCV demo)

so both always use the same inference logic.
"""

import logging
from collections import deque, Counter
import numpy as np
import tensorflow as tf

from backend.config import (
    MODEL_PATH,
    LABEL_CLASSES_PATH,
    CONFIDENCE_THRESHOLD,
    SMOOTHING_WINDOW,
    TOP_K_PREDICTIONS,
    MODEL_INFO,
)

logger = logging.getLogger(__name__)


class ASLPredictor:
    """
    Runs TensorFlow inference on 63 hand-landmark features and returns
    the predicted ASL letter with confidence.

    Includes temporal smoothing: maintains a rolling window of recent
    predictions and returns the most frequent (mode) prediction with
    the highest average confidence, reducing frame-to-frame flickering.
    """

    def __init__(self):
        self._model = None
        self._labels = None
        self._num_classes = 0

        # Rolling window for prediction smoothing
        # Each entry is (predicted_letter, confidence)
        self._history = deque(maxlen=SMOOTHING_WINDOW)

        self._load_model()
        self._load_labels()

    # -----------------------------------------------------------------
    # Initialization
    # -----------------------------------------------------------------

    def _load_model(self):
        """Load the trained TensorFlow/Keras model (done once)."""
        try:
            self._model = tf.keras.models.load_model(MODEL_PATH)
            logger.info(f"TensorFlow model loaded from {MODEL_PATH}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _load_labels(self):
        """Load the label encoder classes (done once)."""
        try:
            self._labels = np.load(LABEL_CLASSES_PATH, allow_pickle=True)
            self._num_classes = len(self._labels)
            logger.info(
                f"Loaded {self._num_classes} label classes from {LABEL_CLASSES_PATH}"
            )
        except Exception as e:
            logger.error(f"Failed to load label classes: {e}")
            raise

    # -----------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._labels is not None

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def labels(self):
        return self._labels.tolist()

    # -----------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------

    def predict(self, features: np.ndarray) -> dict:
        """
        Run inference on a (1, 63) feature array.

        Args:
            features: numpy array of shape (1, 63).

        Returns:
            dict with:
                - "letter": the raw predicted letter (before smoothing)
                - "confidence": float confidence for the raw prediction
                - "smoothed_letter": temporally smoothed prediction
                - "smoothed_confidence": average confidence of the smoothed letter
                - "is_confident": whether smoothed confidence >= threshold
                - "top_predictions": list of (letter, confidence) top-K
        """
        if not self.is_ready:
            raise RuntimeError("Model or labels not loaded.")

        # Run TensorFlow inference (verbose=0 suppresses per-prediction logs)
        prediction = self._model.predict(features, verbose=0)

        # Raw prediction
        predicted_index = int(np.argmax(prediction))
        confidence = float(prediction[0][predicted_index])
        predicted_letter = str(self._labels[predicted_index])

        # Top-K predictions
        top_indices = np.argsort(prediction[0])[::-1][:TOP_K_PREDICTIONS]
        top_predictions = [
            {
                "letter": str(self._labels[i]),
                "confidence": round(float(prediction[0][i]), 4),
            }
            for i in top_indices
        ]

        # Add to smoothing history
        self._history.append((predicted_letter, confidence))

        # Compute smoothed prediction
        smoothed_letter, smoothed_confidence = self._get_smoothed_prediction()

        is_confident = smoothed_confidence >= CONFIDENCE_THRESHOLD

        return {
            "letter": predicted_letter,
            "confidence": round(confidence, 4),
            "smoothed_letter": smoothed_letter,
            "smoothed_confidence": round(smoothed_confidence, 4),
            "is_confident": is_confident,
            "top_predictions": top_predictions,
        }

    def _get_smoothed_prediction(self):
        """
        Temporal smoothing via rolling window mode.

        How it works:
        1. Look at the last SMOOTHING_WINDOW predictions.
        2. Find the most frequently predicted letter (mode).
        3. Calculate the average confidence for that letter.
        4. Return the mode letter and its average confidence.

        This reduces flickering: if 5 out of 7 recent frames predict "A",
        the display shows "A" even if 2 frames briefly predicted "B".
        """
        if not self._history:
            return ("", 0.0)

        # Count occurrences of each letter
        letters = [entry[0] for entry in self._history]
        letter_counts = Counter(letters)

        # Find the most common letter
        mode_letter = letter_counts.most_common(1)[0][0]

        # Calculate average confidence for the mode letter
        mode_confidences = [
            conf for letter, conf in self._history if letter == mode_letter
        ]
        avg_confidence = sum(mode_confidences) / len(mode_confidences)

        return (mode_letter, avg_confidence)

    def clear_history(self):
        """Reset the smoothing history (e.g., when camera restarts)."""
        self._history.clear()

    # -----------------------------------------------------------------
    # Model Information
    # -----------------------------------------------------------------

    def get_model_info(self) -> dict:
        """Return model architecture information for the dashboard."""
        info = dict(MODEL_INFO)
        info["num_classes"] = self._num_classes
        info["class_labels"] = self.labels
        info["confidence_threshold"] = CONFIDENCE_THRESHOLD
        info["smoothing_window"] = SMOOTHING_WINDOW
        return info
