"""Delighted pose: symmetrical smile, eyes wide or softly squinted, relaxed brows."""

from .base import PoseRule
from .registry import register_pose


class DelightedPose(PoseRule):
    """Innocent joy pose."""
    
    name = "delighted"
    priority = 6
    
    def matches(self, face_features, hand_features) -> float:
        """Check for delighted pose.
        
        Requirements:
        - Symmetrical smile
        - Eyes wide or softly squinted
        - Relaxed brows
        """
        confidence = 0.0
        
        # Symmetrical smile
        if face_features.is_symmetrical_smile:
            confidence += 0.5
        else:
            confidence -= 0.2
            
        # Eyes wide or softly squinted
        if face_features.eyes_wide:
            confidence += 0.3
        elif not face_features.eyes_closed and face_features.eye_aspect_ratio > 0.3:
            confidence += 0.2  # Softly squinted
            
        # Relaxed brows (not raised, not lowered)
        if not face_features.is_brow_raised and not face_features.is_brow_lowered:
            confidence += 0.2
        elif face_features.is_brow_lowered:
            confidence -= 0.2  # Too intense
            
        return min(max(confidence, 0.0), 1.0)


register_pose(DelightedPose)

