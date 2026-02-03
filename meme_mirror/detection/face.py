"""MediaPipe Face Landmarker wrapper."""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from typing import Optional, List, Dict, Any
import logging
from pathlib import Path
import urllib.request
import ssl

from ..config.settings import MEDIAPIPE_FACE_MODEL, BASE_DIR
from ..config.thresholds import FACE_DETECTION_CONFIDENCE, FACE_LANDMARK_CONFIDENCE

logger = logging.getLogger(__name__)

# Default MediaPipe face landmarker model URL
# Note: MediaPipe models may need to be downloaded manually or through their official tools
# This URL format may need to be updated based on MediaPipe's current hosting
DEFAULT_FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def _get_default_model_path() -> Path:
    """Get or download the default MediaPipe face landmarker model.
    
    Returns:
        Path to the model file
    """
    model_dir = BASE_DIR / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "face_landmarker.task"
    
    if not model_path.exists():
        logger.info("Downloading default MediaPipe face landmarker model...")
        try:
            # Try with default SSL context first
            try:
                context = ssl.create_default_context()
                with urllib.request.urlopen(DEFAULT_FACE_MODEL_URL, context=context) as response:
                    with open(model_path, 'wb') as out_file:
                        out_file.write(response.read())
            except (ssl.SSLError, urllib.error.URLError) as ssl_error:
                # If SSL fails, try with unverified context (common on macOS)
                logger.warning(
                    f"SSL certificate verification failed ({ssl_error}). "
                    "Attempting download with unverified SSL context..."
                )
                unverified_context = ssl._create_unverified_context()
                with urllib.request.urlopen(DEFAULT_FACE_MODEL_URL, context=unverified_context) as response:
                    with open(model_path, 'wb') as out_file:
                        out_file.write(response.read())
                logger.warning("Downloaded with unverified SSL. Consider installing certificates for better security.")
            
            logger.info(f"Downloaded model to {model_path}")
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            raise RuntimeError(
                f"Could not download MediaPipe face landmarker model automatically.\n"
                f"Please download the model manually:\n"
                f"1. Visit: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python\n"
                f"2. Download the face_landmarker.task file\n"
                f"3. Place it at: {model_path}\n"
                f"Alternatively, you can set MEDIAPIPE_FACE_MODEL in config/settings.py to point to your model file."
            )
    
    return model_path


class FaceDetector:
    """Wrapper for MediaPipe Face Landmarker."""
    
    def __init__(self):
        """Initialize the face detector."""
        # Get model path - use provided path or download default
        if MEDIAPIPE_FACE_MODEL:
            model_path = MEDIAPIPE_FACE_MODEL
        else:
            model_path = str(_get_default_model_path())
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,  # Disabled: default model doesn't support blendshapes
            output_facial_transformation_matrixes=True,
            num_faces=1,  # Only detect largest face
            min_face_detection_confidence=FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=FACE_LANDMARK_CONFIDENCE,
            min_tracking_confidence=FACE_LANDMARK_CONFIDENCE,
            running_mode=vision.RunningMode.VIDEO
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.timestamp_ms = 0
        
    def detect(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """Detect face landmarks in a frame.
        
        Args:
            frame: BGR image array (numpy array)
            
        Returns:
            Dictionary with:
                - landmarks: List of normalized landmark coordinates
                - blendshapes: List of blendshape scores
                - transformation_matrix: 4x4 transformation matrix
            Returns None if no face detected
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Run detection
        result = self.detector.detect_for_video(mp_image, self.timestamp_ms)
        self.timestamp_ms += 33  # ~30 FPS
        
        if not result.face_landmarks or len(result.face_landmarks) == 0:
            return None
            
        # Get the first (largest) face
        face_landmarks = result.face_landmarks[0]
        blendshapes = result.face_blendshapes[0] if result.face_blendshapes else []
        transformation_matrix = (
            result.facial_transformation_matrixes[0]
            if result.facial_transformation_matrixes
            else None
        )
        
        # Convert landmarks to list of (x, y, z) tuples
        landmarks = [
            (landmark.x, landmark.y, landmark.z)
            for landmark in face_landmarks
        ]
        
        # Convert blendshapes to dictionary
        blendshape_dict = {}
        if blendshapes:
            for blendshape in blendshapes:
                blendshape_dict[blendshape.category_name] = blendshape.score
                
        return {
            "landmarks": landmarks,
            "blendshapes": blendshape_dict,
            "transformation_matrix": transformation_matrix
            }

