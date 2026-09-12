"""
Hand Detector module for ASL Recognition.

Wraps the MediaPipe Hand Landmarker to provide a simple interface for
detecting hands and extracting the 63 landmark features needed by the
TensorFlow model.

The detector is initialized once and reused for every frame to avoid
the overhead of re-creating the MediaPipe pipeline.
"""

import logging
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from backend.config import (
    HAND_LANDMARKER_PATH,
    NUM_HANDS,
    MIN_HAND_DETECTION_CONFIDENCE,
    NUM_LANDMARKS,
    NUM_FEATURES,
)

logger = logging.getLogger(__name__)


class HandDetector:
    """
    Detects a single hand using MediaPipe Hand Landmarker and extracts
    the 21 landmarks as 63 numerical features (x, y, z per landmark).
    """

    def __init__(self):
        """Initialize the MediaPipe Hand Landmarker (done once)."""
        self._detector = None
        self._initialize()

    def _initialize(self):
        """Create the MediaPipe Hand Landmarker with the same settings
        that were used during training data collection."""
        try:
            base_options = python.BaseOptions(
                model_asset_path=HAND_LANDMARKER_PATH
            )
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=NUM_HANDS,
                min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)
            logger.info("MediaPipe Hand Landmarker initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe Hand Landmarker: {e}")
            raise

    @property
    def is_ready(self) -> bool:
        """Check whether the detector is initialized."""
        return self._detector is not None

    def detect(self, image_rgb: np.ndarray):
        """
        Detect a hand in an RGB image and extract features.

        Args:
            image_rgb: numpy array of shape (H, W, 3) in RGB format.

        Returns:
            A dict with keys:
                - "hand_detected" (bool)
                - "features" (np.ndarray of shape (1, 63) or None)
                - "landmarks" (list of [x, y, z] for visualization, or None)
            Returns None features if no hand is detected — we never
            send zero-filled features to the model.
        """
        if self._detector is None:
            return {
                "hand_detected": False,
                "features": None,
                "landmarks": None,
            }

        # Create a MediaPipe Image from the RGB numpy array
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image_rgb,
        )

        # Run detection
        result = self._detector.detect(mp_image)

        # Check if a hand was found
        if not result.hand_landmarks:
            return {
                "hand_detected": False,
                "features": None,
                "landmarks": None,
            }

        # Get the first detected hand (we only use one)
        landmarks = result.hand_landmarks[0]

        # Extract 63 features in the EXACT order used during training:
        # x0, y0, z0, x1, y1, z1, ..., x20, y20, z20
        features = []
        landmarks_list = []  # For frontend visualization

        for lm in landmarks:
            features.extend([lm.x, lm.y, lm.z])
            landmarks_list.append([lm.x, lm.y, lm.z])

        features = np.array(features, dtype=np.float32).reshape(1, NUM_FEATURES)

        # Sanity check
        assert features.shape == (1, NUM_FEATURES), (
            f"Expected (1, {NUM_FEATURES}) features, got {features.shape}"
        )
        assert len(landmarks_list) == NUM_LANDMARKS, (
            f"Expected {NUM_LANDMARKS} landmarks, got {len(landmarks_list)}"
        )

        return {
            "hand_detected": True,
            "features": features,
            "landmarks": landmarks_list,
        }
