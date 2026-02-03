"""Smug pose: asymmetrical smile, slight head tilt, eyes narrowed or brow relaxed."""

from .base import PoseRule
from .registry import register_pose
from ..config.thresholds import HEAD_TILT_THRESHOLD


class SmugPose(PoseRule):
    """Self-satisfied pose."""
    
    name = "smug"
    priority = 7
    
    def matches(self, face_features, hand_features) -> float:
        """Check for smug pose.
        
        Requirements:
        - REQUIRED: Asymmetrical smile (smirk) - must be present
        - Slight head tilt
        - Eyes narrowed OR brow relaxed
        - Optional hands clasped
        - NOT index finger pointing up (that's nerd)
        - NOT crossed arms (that's unimpressed)
        """
        # If index finger is pointing up, this is nerd pose, not smug
        if hand_features.index_finger_pointing_up():
            return 0.0
        
        # REQUIRED: Must have asymmetrical smile (smirk)
        if not face_features.is_asymmetrical_smile:
            return 0.0  # No smirk = not smug
        
        # Exclude crossed arms - that's unimpressed, not smug
        if hand_features.arms_crossed():
            return 0.0
        
        confidence = 0.0
        
        # Base confidence for having asymmetrical smile
        confidence += 0.5
        
        # Slight head tilt
        if abs(face_features.head_tilt) > HEAD_TILT_THRESHOLD * 0.5:
            confidence += 0.2
            
        # Eyes narrowed or brow relaxed
        if face_features.eye_aspect_ratio < 0.4:  # Eyes narrowed
            confidence += 0.2
        elif not face_features.is_brow_lowered:  # Brow relaxed
            confidence += 0.1
            
        # Optional hands clasped
        if hand_features.hands_clasped():
            confidence += 0.1
            
        return min(max(confidence, 0.0), 1.0)


register_pose(SmugPose)

