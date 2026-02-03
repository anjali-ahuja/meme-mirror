"""Thresholds and constants for pose and emotion detection.

All magic numbers live here. Adjust these values to tune detection sensitivity.
"""

# Face detection thresholds
FACE_DETECTION_CONFIDENCE = 0.5
FACE_LANDMARK_CONFIDENCE = 0.5

# Hand detection thresholds
HAND_DETECTION_CONFIDENCE = 0.5
HAND_LANDMARK_CONFIDENCE = 0.5

# Full-body pose detection thresholds
POSE_DETECTION_CONFIDENCE = 0.5
POSE_LANDMARK_CONFIDENCE = 0.5

# Pose stability (frames required before switching poses)
POSE_STABILITY_FRAMES = 3  # Require a few consecutive frames to avoid flicker
POSE_CONFIDENCE_THRESHOLD = 0.3  # Lowered for better detection sensitivity

# Face feature thresholds
EYE_OPEN_THRESHOLD = 0.3  # Eye aspect ratio threshold
MOUTH_OPEN_THRESHOLD = 0.4  # Mouth aspect ratio threshold
BROW_RAISE_THRESHOLD = 0.3  # Brow raise blendshape threshold
BROW_LOWER_THRESHOLD = 0.2  # Brow lower blendshape threshold
SMILE_THRESHOLD = 0.3  # Smile blendshape threshold
JAW_OPEN_THRESHOLD = 0.5  # Jaw open blendshape threshold

# Head pose thresholds (normalized by face size)
HEAD_TILT_THRESHOLD = 0.15  # Normalized vertical offset
HEAD_TURN_THRESHOLD = 0.2  # Normalized horizontal offset
HEAD_FORWARD_THRESHOLD = 0.1  # Normalized forward lean

# Eye gaze thresholds
EYE_ROTATION_THRESHOLD = 0.3  # Normalized eye rotation

# Hand-to-face proximity thresholds (normalized by face size)
HAND_NEAR_FACE_THRESHOLD = 0.5  # Distance threshold for "near face"
HAND_NEAR_CHIN_THRESHOLD = 0.4
HAND_NEAR_FOREHEAD_THRESHOLD = 0.6  # Increased for facepalm detection - hand can cover forehead
HAND_NEAR_CHEEK_THRESHOLD = 0.4

# Hand gesture thresholds
HAND_CLASPED_DISTANCE = 0.3  # Normalized distance between hands

# Emotion thresholds (blendshape values)
EMOTION_HAPPY_THRESHOLD = 0.3
EMOTION_SAD_THRESHOLD = 0.2
EMOTION_SURPRISED_THRESHOLD = 0.3
EMOTION_ANGRY_THRESHOLD = 0.2
EMOTION_DISGUSTED_THRESHOLD = 0.2

# Smoothing parameters
SMOOTHING_ALPHA = 0.7  # Exponential moving average factor
EMOTION_SMOOTHING_ALPHA = 0.8


