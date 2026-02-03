"""MediaPipe Gesture Recognizer wrapper (optional helper)."""

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from typing import Optional, List, Dict, Any
import logging

from ..config.settings import MEDIAPIPE_GESTURE_MODEL

logger = logging.getLogger(__name__)


class GestureRecognizer:
    """Wrapper for MediaPipe Gesture Recognizer (optional helper).
    
    This is an optional component that can help with gesture recognition,
    but the main pose detection should be rule-based using hand landmarks.
    """
    
    def __init__(self):
        """Initialize the gesture recognizer."""
        if MEDIAPIPE_GESTURE_MODEL is None:
            logger.warning("Gesture recognizer model not configured, skipping initialization")
            self.detector = None
            return
            
        try:
            base_options = python.BaseOptions(model_asset_path=MEDIAPIPE_GESTURE_MODEL)
            options = vision.GestureRecognizerOptions(
                base_options=base_options,
                num_hands=2,
                running_mode=vision.RunningMode.VIDEO
            )
            self.detector = vision.GestureRecognizer.create_from_options(options)
            self.timestamp_ms = 0
        except Exception as e:
            logger.warning(f"Failed to initialize gesture recognizer: {e}")
            self.detector = None
            
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect gestures in a frame.
        
        Args:
            frame: BGR image array (numpy array)
            
        Returns:
            List of gesture dictionaries, each with:
                - gesture: Gesture name
                - handedness: "Left" or "Right"
            Returns empty list if no gestures detected or recognizer not available
        """
        if self.detector is None:
            return []
            
        # Convert BGR to RGB
        import cv2
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Run detection
        result = self.detector.recognize_for_video(mp_image, self.timestamp_ms)
        self.timestamp_ms += 33  # ~30 FPS
        
        gestures = []
        if result.gestures:
            for i, gesture_list in enumerate(result.gestures):
                if gesture_list:
                    gesture = gesture_list[0]
                    handedness = "Right"
                    if result.handedness and result.handedness[i]:
                        handedness = result.handedness[i][0].category_name
                        
                    gestures.append({
                        "gesture": gesture.category_name,
                        "handedness": handedness,
                        "score": gesture.score
                    })
                    
        return gestures


