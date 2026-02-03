"""MediaPipe Pose Landmarker wrapper for full-body landmarks (shoulders, elbows, wrists, etc.)."""

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from typing import Optional, List, Dict, Any
import logging
from pathlib import Path
import urllib.request
import ssl

from ..config.settings import MEDIAPIPE_POSE_MODEL, BASE_DIR
from ..config.thresholds import POSE_DETECTION_CONFIDENCE, POSE_LANDMARK_CONFIDENCE

logger = logging.getLogger(__name__)

# Default MediaPipe pose landmarker model URL (heavy model for better quality)
# See docs: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
DEFAULT_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)


def _get_default_pose_model_path() -> Path:
    """Get or download the default MediaPipe pose landmarker model.
    
    Returns:
        Path to the model file
    """
    model_dir = BASE_DIR / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "pose_landmarker.task"
    
    if not model_path.exists():
        logger.info("Downloading default MediaPipe pose landmarker model...")
        try:
            # Try with default SSL context first
            try:
                context = ssl.create_default_context()
                with urllib.request.urlopen(DEFAULT_POSE_MODEL_URL, context=context) as response:
                    with open(model_path, "wb") as out_file:
                        out_file.write(response.read())
            except (ssl.SSLError, urllib.error.URLError) as ssl_error:
                # If SSL fails, try with unverified context (common on macOS)
                logger.warning(
                    f"SSL certificate verification failed ({ssl_error}). "
                    "Attempting download with unverified SSL context..."
                )
                unverified_context = ssl._create_unverified_context()
                with urllib.request.urlopen(
                    DEFAULT_POSE_MODEL_URL, context=unverified_context
                ) as response:
                    with open(model_path, "wb") as out_file:
                        out_file.write(response.read())
                logger.warning(
                    "Downloaded with unverified SSL. Consider installing certificates "
                    "for better security."
                )
            
            logger.info(f"Downloaded pose model to {model_path}")
        except Exception as e:
            logger.error(f"Failed to download pose model: {e}")
            raise RuntimeError(
                "Could not download MediaPipe pose landmarker model automatically.\n"
                "Please download the model manually:\n"
                "1. Visit: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker\n"
                "2. Download a pose_landmarker_*.task file\n"
                f"3. Place it at: {model_path}\n"
                "Alternatively, set MEDIAPIPE_POSE_MODEL in config/settings.py to "
                "point to your model file."
            )
    
    return model_path


class PoseDetector:
    """Wrapper for MediaPipe Pose Landmarker."""
    
    def __init__(self):
        """Initialize the pose detector."""
        # Get model path - use provided path or download default
        if MEDIAPIPE_POSE_MODEL:
            model_path = MEDIAPIPE_POSE_MODEL
        else:
            model_path = str(_get_default_pose_model_path())
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            output_segmentation_masks=False,
            min_pose_detection_confidence=POSE_DETECTION_CONFIDENCE,
            min_pose_presence_confidence=POSE_LANDMARK_CONFIDENCE,
            min_tracking_confidence=POSE_LANDMARK_CONFIDENCE,
            num_poses=1,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)
        self.timestamp_ms = 0
    
    def detect(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """Detect full-body pose landmarks in a frame.
        
        Args:
            frame: BGR image array (numpy array)
            
        Returns:
            Dictionary with:
                - landmarks: List of normalized landmark coordinates
            Returns None if no pose detected.
        """
        import cv2
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        result = self.detector.detect_for_video(mp_image, self.timestamp_ms)
        self.timestamp_ms += 33  # ~30 FPS
        
        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None
        
        pose_landmarks = result.pose_landmarks[0]
        landmarks = [(lm.x, lm.y, lm.z) for lm in pose_landmarks]
        
        return {"landmarks": landmarks}


