"""
ASL Predictor module.

Supports both:
  1. Static Alphabet Recognition (model.keras on 63 features)
  2. Dynamic Word Sequence Recognition (word_model.tflite on 30x258 features)
"""

import logging
from collections import deque, Counter
import numpy as np
import tensorflow as tf

from backend.config import (
    MODEL_PATH,
    LABEL_CLASSES_PATH,
    WORD_MODEL_PATH,
    WORD_CLASSES_PATH,
    CONFIDENCE_THRESHOLD,
    WORD_CONFIDENCE_THRESHOLD,
    SMOOTHING_WINDOW,
    WORD_SEQUENCE_LENGTH,
    TOP_K_PREDICTIONS,
    MODEL_INFO,
)

logger = logging.getLogger(__name__)


class ASLPredictor:
    """
    Runs TensorFlow inference for both single-letter signs and
    30-frame dynamic word sequences with temporal smoothing.
    """

    def __init__(self):
        self._model = None
        self._labels = None
        self._num_classes = 0

        # Word sequence model (TFLite)
        self._word_interpreter = None
        self._word_input_details = None
        self._word_output_details = None
        self._word_labels = None

        # Rolling windows
        self._history = deque(maxlen=SMOOTHING_WINDOW)
        self._word_frame_buffer = deque(maxlen=WORD_SEQUENCE_LENGTH)
        self._word_history = deque(maxlen=5)

        self._load_model()
        self._load_labels()
        self._load_word_model()

    def _load_model(self):
        """Load the trained alphabet TensorFlow/Keras model."""
        try:
            self._model = tf.keras.models.load_model(MODEL_PATH)
            logger.info(f"Alphabet TensorFlow model loaded from {MODEL_PATH}")
        except Exception as e:
            logger.error(f"Failed to load alphabet model: {e}")
            raise

    def _load_labels(self):
        """Load the alphabet label classes."""
        try:
            self._labels = np.load(LABEL_CLASSES_PATH, allow_pickle=True)
            self._num_classes = len(self._labels)
            logger.info(f"Loaded {self._num_classes} alphabet classes.")
        except Exception as e:
            logger.error(f"Failed to load alphabet label classes: {e}")
            raise

    def _load_word_model(self):
        """Load the TFLite word sequence model and word labels."""
        try:
            self._word_interpreter = tf.lite.Interpreter(model_path=WORD_MODEL_PATH)
            self._word_interpreter.allocate_tensors()
            self._word_input_details = self._word_interpreter.get_input_details()
            self._word_output_details = self._word_interpreter.get_output_details()
            self._word_labels = np.load(WORD_CLASSES_PATH, allow_pickle=True)
            logger.info(
                f"Word TFLite model loaded ({len(self._word_labels)} words) from {WORD_MODEL_PATH}"
            )
        except Exception as e:
            logger.warning(f"Word sequence model not loaded: {e}")
            self._word_interpreter = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._labels is not None

    @property
    def word_model_ready(self) -> bool:
        return self._word_interpreter is not None and self._word_labels is not None

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def labels(self):
        return self._labels.tolist()

    @property
    def word_labels(self):
        return self._word_labels.tolist() if self._word_labels is not None else []

    def predict(self, features: np.ndarray) -> dict:
        """Run single-letter inference on a (1, 63) feature array."""
        if not self.is_ready:
            raise RuntimeError("Alphabet model or labels not loaded.")

        prediction = self._model.predict(features, verbose=0)

        predicted_index = int(np.argmax(prediction))
        confidence = float(prediction[0][predicted_index])
        predicted_letter = str(self._labels[predicted_index])

        top_indices = np.argsort(prediction[0])[::-1][:TOP_K_PREDICTIONS]
        top_predictions = [
            {
                "letter": str(self._labels[i]),
                "confidence": round(float(prediction[0][i]), 4),
            }
            for i in top_indices
        ]

        self._history.append((predicted_letter, confidence))
        smoothed_letter, smoothed_confidence = self._get_smoothed_prediction(self._history)
        is_confident = smoothed_confidence >= CONFIDENCE_THRESHOLD

        return {
            "letter": predicted_letter,
            "confidence": round(confidence, 4),
            "smoothed_letter": smoothed_letter,
            "smoothed_confidence": round(smoothed_confidence, 4),
            "is_confident": is_confident,
            "top_predictions": top_predictions,
        }

    def _extract_rich_features(self, seq_126: np.ndarray) -> np.ndarray:
        """
        Convert a (30, 126) landmark sequence into (1, 30, 258) features:
        wrist-centered finger shape (126) + hand velocity (126) + wrist position (6).
        Matches training preprocessing exactly.
        """
        T = seq_126.shape[0]
        velocity = np.zeros_like(seq_126)
        velocity[1:] = seq_126[1:] - seq_126[:-1]

        shape = seq_126.copy()
        wrists = np.zeros((T, 6), dtype=np.float32)

        for f in range(T):
            for hand in range(2):
                s = hand * 63
                pts = shape[f, s : s + 63].reshape(21, 3)
                if np.any(pts != 0):
                    wrists[f, hand * 3 : (hand + 1) * 3] = pts[0]
                    pts = pts - pts[0]
                    pts = pts / (np.max(np.linalg.norm(pts, axis=1)) + 1e-6)
                    shape[f, s : s + 63] = pts.flatten()

        combined = np.concatenate([shape, velocity * 5.0, wrists], axis=-1)
        return np.expand_dims(combined, axis=0).astype(np.float32)

    def predict_word(self, two_hand_features: np.ndarray) -> dict:
        """
        Append one frame of (126,) landmarks to the 30-frame buffer and run
        TFLite sequence inference once 30 frames have been collected.
        """
        if not self.word_model_ready:
            return {
                "letter": "",
                "confidence": 0.0,
                "smoothed_letter": "",
                "smoothed_confidence": 0.0,
                "is_confident": False,
                "top_predictions": [],
                "buffer_progress": 0,
            }

        self._word_frame_buffer.append(two_hand_features)
        buffered = len(self._word_frame_buffer)
        progress = round((buffered / WORD_SEQUENCE_LENGTH) * 100)

        if buffered < WORD_SEQUENCE_LENGTH:
            return {
                "letter": f"Collecting ({buffered}/{WORD_SEQUENCE_LENGTH})",
                "confidence": 0.0,
                "smoothed_letter": "",
                "smoothed_confidence": 0.0,
                "is_confident": False,
                "top_predictions": [],
                "buffer_progress": progress,
            }

        seq_array = np.array(self._word_frame_buffer, dtype=np.float32)
        input_tensor = self._extract_rich_features(seq_array)

        self._word_interpreter.set_tensor(
            self._word_input_details[0]["index"], input_tensor
        )
        self._word_interpreter.invoke()
        probs = self._word_interpreter.get_tensor(
            self._word_output_details[0]["index"]
        )[0]

        predicted_index = int(np.argmax(probs))
        confidence = float(probs[predicted_index])
        predicted_word = str(self._word_labels[predicted_index]).upper()

        top_indices = np.argsort(probs)[::-1][:TOP_K_PREDICTIONS]
        top_predictions = [
            {
                "letter": str(self._word_labels[i]).upper(),
                "confidence": round(float(probs[i]), 4),
            }
            for i in top_indices
        ]

        self._word_history.append((predicted_word, confidence))
        smoothed_word, smoothed_confidence = self._get_smoothed_prediction(self._word_history)
        is_confident = smoothed_confidence >= WORD_CONFIDENCE_THRESHOLD

        return {
            "letter": predicted_word,
            "confidence": round(confidence, 4),
            "smoothed_letter": smoothed_word,
            "smoothed_confidence": round(smoothed_confidence, 4),
            "is_confident": is_confident,
            "top_predictions": top_predictions,
            "buffer_progress": 100,
        }

    def _get_smoothed_prediction(self, history_deque):
        """Temporal smoothing via rolling window mode."""
        if not history_deque:
            return ("", 0.0)

        items = [entry[0] for entry in history_deque]
        counts = Counter(items)
        mode_item = counts.most_common(1)[0][0]
        mode_confidences = [conf for item, conf in history_deque if item == mode_item]
        avg_confidence = sum(mode_confidences) / len(mode_confidences)
        return (mode_item, avg_confidence)

    def clear_history(self):
        """Reset all smoothing histories and frame buffers."""
        self._history.clear()
        self._word_frame_buffer.clear()
        self._word_history.clear()

    def get_model_info(self) -> dict:
        """Return model architecture information for the dashboard."""
        info = dict(MODEL_INFO)
        info["num_classes"] = self._num_classes
        info["class_labels"] = self.labels
        info["word_classes"] = self.word_labels
        info["confidence_threshold"] = CONFIDENCE_THRESHOLD
        info["word_confidence_threshold"] = WORD_CONFIDENCE_THRESHOLD
        info["smoothing_window"] = SMOOTHING_WINDOW
        return info
