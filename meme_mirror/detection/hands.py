"""MediaPipe Hand Landmarker wrapper."""

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from typing import Optional, List, Dict, Any
import logging
from pathlib import Path
import urllib.request
import ssl

from ..config.settings import MEDIAPIPE_HAND_MODEL, BASE_DIR
from ..config.thresholds import HAND_DETECTION_CONFIDENCE, HAND_LANDMARK_CONFIDENCE

logger = logging.getLogger(__name__)

# Default MediaPipe hand landmarker model URL
# Note: MediaPipe models may need to be downloaded manually or through their official tools
# This URL format may need to be updated based on MediaPipe's current hosting
DEFAULT_HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def _get_default_hand_model_path() -> Path:
    """Get or download the default MediaPipe hand landmarker model.
    
    Returns:
        Path to the model file
    """
    model_dir = BASE_DIR / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "hand_landmarker.task"
    
    if not model_path.exists():
        logger.info("Downloading default MediaPipe hand landmarker model...")
        try:
            # Try with default SSL context first
            try:
                context = ssl.create_default_context()
                with urllib.request.urlopen(DEFAULT_HAND_MODEL_URL, context=context) as response:
                    with open(model_path, 'wb') as out_file:
                        out_file.write(response.read())
            except (ssl.SSLError, urllib.error.URLError) as ssl_error:
                # If SSL fails, try with unverified context (common on macOS)
                logger.warning(
                    f"SSL certificate verification failed ({ssl_error}). "
                    "Attempting download with unverified SSL context..."
                )
                unverified_context = ssl._create_unverified_context()
                with urllib.request.urlopen(DEFAULT_HAND_MODEL_URL, context=unverified_context) as response:
                    with open(model_path, 'wb') as out_file:
                        out_file.write(response.read())
                logger.warning("Downloaded with unverified SSL. Consider installing certificates for better security.")
            
            logger.info(f"Downloaded model to {model_path}")
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            raise RuntimeError(
                f"Could not download MediaPipe hand landmarker model automatically.\n"
                f"Please download the model manually:\n"
                f"1. Visit: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python\n"
                f"2. Download the hand_landmarker.task file\n"
                f"3. Place it at: {model_path}\n"
                f"Alternatively, you can set MEDIAPIPE_HAND_MODEL in config/settings.py to point to your model file."
            )
    
    return model_path


class HandDetector:
    """Wrapper for MediaPipe Hand Landmarker."""
    
    def __init__(self):
        """Initialize the hand detector."""
        # Get model path - use provided path or download default
        if MEDIAPIPE_HAND_MODEL:
            model_path = MEDIAPIPE_HAND_MODEL
        else:
            model_path = str(_get_default_hand_model_path())
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=HAND_LANDMARK_CONFIDENCE,
            min_tracking_confidence=HAND_LANDMARK_CONFIDENCE,
            running_mode=vision.RunningMode.VIDEO
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.timestamp_ms = 0
        
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect hand landmarks in a frame.
        
        Args:
            frame: BGR image array (numpy array)
            
        Returns:
            List of hand dictionaries, each with:
                - landmarks: List of normalized landmark coordinates
                - handedness: "Left" or "Right"
            Returns empty list if no hands detected
        """
        # Convert BGR to RGB
        import cv2
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Run detection
        result = self.detector.detect_for_video(mp_image, self.timestamp_ms)
        self.timestamp_ms += 33  # ~30 FPS
        
        hands = []
        if result.hand_landmarks:
            for i, hand_landmarks in enumerate(result.hand_landmarks):
                # Get handedness
                handedness = "Right"
                if result.handedness and result.handedness[i]:
                    handedness = result.handedness[i][0].category_name
                    
                # Convert landmarks to list of (x, y, z) tuples
                landmarks = [
                    (landmark.x, landmark.y, landmark.z)
                    for landmark in hand_landmarks
                ]
                
                hands.append({
                    "landmarks": landmarks,
                    "handedness": handedness
                })
                
        return hands


