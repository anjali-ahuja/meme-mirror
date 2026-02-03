"""Rule-based emotion detection using MediaPipe blendshapes or face landmarks."""

from typing import Dict, Tuple, List, Optional
import logging
import numpy as np

from ..config.thresholds import (
    EMOTION_HAPPY_THRESHOLD,
    EMOTION_SAD_THRESHOLD,
    EMOTION_SURPRISED_THRESHOLD,
    EMOTION_ANGRY_THRESHOLD,
    EMOTION_DISGUSTED_THRESHOLD,
    SMILE_THRESHOLD,
    MOUTH_OPEN_THRESHOLD,
    EYE_OPEN_THRESHOLD
)

logger = logging.getLogger(__name__)


def detect_emotion(
    blendshapes: Dict[str, float],
    landmarks: Optional[List[Tuple[float, float, float]]] = None
) -> Tuple[str, float]:
    """Detect emotion from MediaPipe blendshapes or landmarks.
    
    Uses rule-based logic to bucket emotions into:
    - happy
    - sad
    - surprised
    - angry
    - disgusted
    - neutral
    
    Args:
        blendshapes: Dictionary of blendshape scores (may be empty if disabled)
        landmarks: Face landmark coordinates (used as fallback if blendshapes unavailable)
        
    Returns:
        Tuple of (emotion_name, confidence_score)
    """
    # Initialize emotion scores
    emotion_scores = {
        "happy": 0.0,
        "sad": 0.0,
        "surprised": 0.0,
        "angry": 0.0,
        "disgusted": 0.0,
        "neutral": 0.3  # Default neutral
    }
    
    # Check if blendshapes are available
    has_blendshapes = bool(blendshapes and any(v > 0 for v in blendshapes.values()))
    
    if has_blendshapes:
        # Use blendshapes if available
        # Happy: smile blendshapes
        smile_left = blendshapes.get("mouthSmileLeft", 0.0)
        smile_right = blendshapes.get("mouthSmileRight", 0.0)
        smile_avg = (smile_left + smile_right) / 2.0
        if smile_avg > EMOTION_HAPPY_THRESHOLD:
            emotion_scores["happy"] = smile_avg
        
        # Sad: mouth frown, inner brow raise
        mouthFrown = blendshapes.get("mouthFrownLeft", 0.0) + blendshapes.get("mouthFrownRight", 0.0)
        innerBrowRaise = blendshapes.get("browInnerUp", 0.0)
        sad_score = (mouthFrown + innerBrowRaise) / 2.0
        if sad_score > EMOTION_SAD_THRESHOLD:
            emotion_scores["sad"] = sad_score
        
        # Surprised: jaw open, brow raise, eye wide
        jaw_open = blendshapes.get("jawOpen", 0.0)
        brow_raise = blendshapes.get("browInnerUp", 0.0)
        eye_wide = blendshapes.get("eyeWideLeft", 0.0) + blendshapes.get("eyeWideRight", 0.0)
        surprised_score = (jaw_open + brow_raise + eye_wide / 2.0) / 3.0
        if surprised_score > EMOTION_SURPRISED_THRESHOLD:
            emotion_scores["surprised"] = surprised_score
        
        # Angry: brow down, mouth press
        brow_down = blendshapes.get("browDownLeft", 0.0) + blendshapes.get("browDownRight", 0.0)
        mouth_press = blendshapes.get("mouthPressLeft", 0.0) + blendshapes.get("mouthPressRight", 0.0)
        angry_score = (brow_down + mouth_press) / 2.0
        if angry_score > EMOTION_ANGRY_THRESHOLD:
            emotion_scores["angry"] = angry_score
        
        # Disgusted: nose scrunch, upper lip raise
        nose_scrunch = blendshapes.get("noseSneerLeft", 0.0) + blendshapes.get("noseSneerRight", 0.0)
        upper_lip_raise = blendshapes.get("mouthUpperUpLeft", 0.0) + blendshapes.get("mouthUpperUpRight", 0.0)
        disgusted_score = (nose_scrunch + upper_lip_raise) / 2.0
        if disgusted_score > EMOTION_DISGUSTED_THRESHOLD:
            emotion_scores["disgusted"] = disgusted_score
    else:
        # Fallback: use landmarks to detect emotions
        if landmarks and len(landmarks) >= 468:  # MediaPipe face mesh has 468 landmarks
            # Happy: mouth corners raised (smile)
            # Landmarks: 61, 291 (mouth corners)
            try:
                left_corner = np.array(landmarks[61][:2])
                right_corner = np.array(landmarks[291][:2])
                mouth_center = np.array(landmarks[13][:2])  # Mouth center
                
                # Check if corners are above center (smile)
                left_raised = left_corner[1] < mouth_center[1]
                right_raised = right_corner[1] < mouth_center[1]
                if left_raised and right_raised:
                    # Calculate smile intensity
                    left_dist = abs(left_corner[1] - mouth_center[1])
                    right_dist = abs(right_corner[1] - mouth_center[1])
                    smile_intensity = min((left_dist + right_dist) * 10, 1.0)  # Scale to 0-1
                    if smile_intensity > SMILE_THRESHOLD:
                        emotion_scores["happy"] = smile_intensity
            except (IndexError, KeyError):
                pass
            
            # Surprised: mouth open wide, eyes wide
            try:
                # Mouth open: distance between upper and lower lip
                upper_lip = np.array(landmarks[13][:2])
                lower_lip = np.array(landmarks[14][:2])
                mouth_open = np.linalg.norm(upper_lip - lower_lip)
                
                # Eye aspect ratio (wider = more open)
                # Left eye: 33, 7, 163, 144, 145, 153
                # Right eye: 362, 382, 381, 380, 374, 373
                left_eye_top = np.array(landmarks[159][:2])
                left_eye_bottom = np.array(landmarks[145][:2])
                right_eye_top = np.array(landmarks[386][:2])
                right_eye_bottom = np.array(landmarks[374][:2])
                
                left_eye_height = np.linalg.norm(left_eye_top - left_eye_bottom)
                right_eye_height = np.linalg.norm(right_eye_top - right_eye_bottom)
                avg_eye_height = (left_eye_height + right_eye_height) / 2.0
                
                # Normalize by face size
                face_size = np.linalg.norm(np.array(landmarks[10][:2]) - np.array(landmarks[152][:2]))
                if face_size > 0:
                    mouth_open_norm = mouth_open / face_size
                    eye_open_norm = avg_eye_height / face_size
                    
                    if mouth_open_norm > MOUTH_OPEN_THRESHOLD * 1.5 and eye_open_norm > EYE_OPEN_THRESHOLD * 1.2:
                        emotion_scores["surprised"] = min(mouth_open_norm * 2, 1.0)
            except (IndexError, KeyError):
                pass
            
            # Angry: brows lowered, mouth compressed
            try:
                # Brow position: 9, 10 (left), 107, 336 (right)
                left_brow = np.array(landmarks[9][:2])
                right_brow = np.array(landmarks[107][:2])
                eye_center = (np.array(landmarks[33][:2]) + np.array(landmarks[263][:2])) / 2.0
                
                # Check if brows are lowered
                brow_lowered = (left_brow[1] > eye_center[1] and right_brow[1] > eye_center[1])
                if brow_lowered:
                    emotion_scores["angry"] = 0.4
            except (IndexError, KeyError):
                pass
        
    # Neutral: if no strong emotion detected, increase neutral score
    max_emotion_score = max(
        emotion_scores["happy"],
        emotion_scores["sad"],
        emotion_scores["surprised"],
        emotion_scores["angry"],
        emotion_scores["disgusted"]
    )
    if max_emotion_score < 0.3:
        emotion_scores["neutral"] = 0.7
    else:
        emotion_scores["neutral"] = 0.2
        
    # Find the emotion with highest score
    best_emotion = max(emotion_scores.items(), key=lambda x: x[1])
        
    return best_emotion[0], best_emotion[1]


