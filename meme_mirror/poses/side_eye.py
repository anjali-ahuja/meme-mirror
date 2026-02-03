"""Side eye pose: head forward, eyes rotated strongly left or right."""

from .base import PoseRule
from .registry import register_pose
from ..config.thresholds import EYE_ROTATION_THRESHOLD, HEAD_TURN_THRESHOLD


class SideEyePose(PoseRule):
    """Skeptical / suspicious pose."""
    
    name = "side_eye"
    priority = 6
    
    def matches(self, face_features, hand_features) -> float:
        """Check for side eye pose.
        
        Requirements:
        - Head forward
        - Eyes rotated strongly left or right
        - Mouth neutral
        """
        confidence = 0.0
        
        # Head forward (not tilted much)
        if abs(face_features.head_tilt) < HEAD_TURN_THRESHOLD * 0.5:
            confidence += 0.3
            
        # Eyes rotated strongly
        if face_features.eye_rotation > EYE_ROTATION_THRESHOLD:
            confidence += 0.5
            
        # Mouth neutral (not smiling, not open)
        if not face_features.is_smiling and face_features.mouth_open < 0.3:
            confidence += 0.2
        else:
            confidence -= 0.2
            
        return min(max(confidence, 0.0), 1.0)


register_pose(SideEyePose)

