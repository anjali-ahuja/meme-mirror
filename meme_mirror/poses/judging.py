"""Judging pose: head slightly turned, eyes locked sideways, mouth compressed, brow slightly lowered."""

from .base import PoseRule
from .registry import register_pose
from ..config.thresholds import HEAD_TURN_THRESHOLD, EYE_ROTATION_THRESHOLD


class JudgingPose(PoseRule):
    """Silent condemnation pose."""
    
    name = "judging"
    priority = 6
    
    def matches(self, face_features, hand_features) -> float:
        """Check for judging pose.
        
        Requirements:
        - Head slightly turned
        - Eyes locked sideways
        - Mouth compressed
        - Brow slightly lowered
        """
        confidence = 0.0
        
        # Head slightly turned
        if abs(face_features.head_turned) > HEAD_TURN_THRESHOLD * 0.5:
            confidence += 0.3
        else:
            confidence -= 0.1
            
        # Eyes locked sideways
        if face_features.eye_rotation > EYE_ROTATION_THRESHOLD * 0.7:
            confidence += 0.3
        else:
            confidence -= 0.1
            
        # Mouth compressed
        if face_features.mouth_compressed:
            confidence += 0.2
        elif face_features.is_smiling:
            confidence -= 0.2
            
        # Brow slightly lowered
        if face_features.is_brow_lowered:
            confidence += 0.2
        elif face_features.is_brow_raised:
            confidence -= 0.1
            
        return min(max(confidence, 0.0), 1.0)


register_pose(JudgingPose)

