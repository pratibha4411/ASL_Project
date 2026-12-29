"""
Hand Detector module for ASL Recognition.

Wraps the MediaPipe Hand Landmarker to extract both:
  - 63 single-hand features (1, 63) for alphabet letter recognition
  - 126 two-hand features (126,) for dynamic word sequence recognition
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
    NUM_TWO_HAND_FEATURES,
)

logger = logging.getLogger(__name__)


class HandDetector:
    """
    Detects up to 2 hands using MediaPipe Hand Landmarker and extracts
    both single-hand (63) and two-hand (126) landmark feature vectors.
    """

    def __init__(self):
        self._detector = None
        self._initialize()

    def _initialize(self):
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
        return self._detector is not None

    def detect(self, image_rgb: np.ndarray):
        """
        Detect hands in an RGB image and extract features for both modes.

        Returns:
            A dict with keys:
                - "hand_detected" (bool)
                - "features" (np.ndarray of shape (1, 63) for alphabet mode, or None)
                - "two_hand_features" (np.ndarray of shape (126,) for word mode, or None)
                - "landmarks" (list of [x, y, z] for the primary hand, or None)
                - "all_landmarks" (list of hands, each a list of [x, y, z])
        """
        if self._detector is None:
            return {
                "hand_detected": False,
                "features": None,
                "two_hand_features": None,
                "landmarks": None,
                "all_landmarks": [],
            }

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image_rgb,
        )

        result = self._detector.detect(mp_image)

        if not result.hand_landmarks:
            return {
                "hand_detected": False,
                "features": None,
                "two_hand_features": None,
                "landmarks": None,
                "all_landmarks": [],
            }

        # Primary hand (63 features) for alphabet letter model
        primary_hand = result.hand_landmarks[0]
        single_features = []
        primary_landmarks_list = []

        for lm in primary_hand:
            single_features.extend([lm.x, lm.y, lm.z])
            primary_landmarks_list.append([lm.x, lm.y, lm.z])

        features = np.array(single_features, dtype=np.float32).reshape(1, NUM_FEATURES)

        # Two-hand vector (126 features) in exact training order for word sequence model
        two_hand_features = np.zeros(NUM_TWO_HAND_FEATURES, dtype=np.float32)
        all_landmarks_list = []

        for hand_idx, hand in enumerate(result.hand_landmarks[:2]):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
            two_hand_features[hand_idx * NUM_FEATURES : (hand_idx + 1) * NUM_FEATURES] = coords.flatten()
            all_landmarks_list.append(coords.tolist())

        return {
            "hand_detected": True,
            "features": features,
            "two_hand_features": two_hand_features,
            "landmarks": primary_landmarks_list,
            "all_landmarks": all_landmarks_list,
        }
