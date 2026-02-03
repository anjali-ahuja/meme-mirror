"""Webcam abstraction for capturing video frames."""

import cv2
from typing import Optional, Tuple
import logging
import time

from ..config.settings import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT

logger = logging.getLogger(__name__)


class Webcam:
    """Simple webcam wrapper using OpenCV."""
    
    def __init__(
        self,
        camera_index: int = CAMERA_INDEX,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT
    ):
        """Initialize webcam.
        
        Args:
            camera_index: Camera device index
            width: Desired frame width
            height: Desired frame height
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap: Optional[cv2.VideoCapture] = None
        
    def __enter__(self):
        """Context manager entry."""
        self.open()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        
    def open(self) -> bool:
        """Open the camera.
        
        On macOS, this may need to wait for camera permission dialog.
        Retries with delays to allow time for permission grant.
        
        Returns:
            True if camera opened successfully
        """
        max_retries = 5
        retry_delay = 1.0  # seconds
        
        for attempt in range(max_retries):
            if attempt == 0:
                # First attempt - give macOS a moment to show permission dialog
                logger.info("Requesting camera access...")
                logger.info("If prompted, please grant camera permission in the macOS dialog.")
                time.sleep(0.5)  # Small delay before first attempt
            else:
                logger.info(f"Retrying camera access (attempt {attempt + 1}/{max_retries})...")
                time.sleep(retry_delay)

            self.cap = cv2.VideoCapture(self.camera_index)

            # Give it a moment to initialize
            time.sleep(0.2)

            if self.cap.isOpened():
                # Try to read a frame to verify it's actually working
                ret, _ = self.cap.read()
                if ret:
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    logger.info(f"Camera opened successfully: {self.width}x{self.height}")
                    return True
                else:
                    # Camera opened but can't read frames - might be permission issue
                    self.cap.release()
                    self.cap = None
            else:
                if self.cap:
                    self.cap.release()
                    self.cap = None
        
        logger.error(f"Failed to open camera {self.camera_index} after {max_retries} attempts")
        logger.error("Please check:")
        logger.error("1. Camera permission is granted in System Settings > Privacy & Security > Camera")
        logger.error("2. No other application is using the camera")
        logger.error("3. Camera is connected and working")
        return False
        
    def close(self):
        """Close the camera."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("Camera closed")
            
    def read(self) -> Tuple[bool, Optional[bytes]]:
        """Read a frame from the camera.
        
        Returns:
            Tuple of (success, frame_data)
            frame_data is a numpy array (BGR format) or None on failure
        """
        if self.cap is None:
            return False, None
            
        ret, frame = self.cap.read()
        if not ret:
            return False, None
            
        return True, frame
        
    def is_opened(self) -> bool:
        """Check if camera is open."""
        return self.cap is not None and self.cap.isOpened()


