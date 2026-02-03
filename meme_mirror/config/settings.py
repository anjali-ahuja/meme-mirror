"""Application settings and configuration."""

import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent.parent.parent

# Meme packs directory
MEME_PACKS_DIR = BASE_DIR / "meme_mirror" / "memes" / "packs"

# Supported animals
SUPPORTED_ANIMALS = ["cat", "dog", "monkey", "horse"]

# Default animal mode
DEFAULT_ANIMAL_MODE = "cat"

# Camera settings
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Display settings
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
DISPLAY_FPS = 30

# MediaPipe model paths (will use default bundled models)
MEDIAPIPE_FACE_MODEL = None  # None = use default
MEDIAPIPE_HAND_MODEL = None  # None = use default
MEDIAPIPE_GESTURE_MODEL = None  # None = use default
MEDIAPIPE_POSE_MODEL = None  # None = use default pose landmarker model

# Fallback meme message
FALLBACK_MEME_MESSAGE = "sorry amigo you are too niche"

# Logging
LOG_POSE_CONFIDENCE = True
LOG_EMOTION_SCORES = False  # Disabled by default - too verbose
LOG_POSE_DETAILS = False  # Disabled by default - too verbose, enable for debugging
LOG_POSE_DETAILS_ONLY_CHANGES = True  # Only log pose details when pose changes

# Debug visualization
SHOW_LANDMARKS = True  # Set to True to show MediaPipe landmarks on webcam feed


