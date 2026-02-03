"""Confused pose: head tilt left or right, uneven brow raise, mouth slightly open or pursed."""

from .base import PoseRule
from .registry import register_pose
from ..config.thresholds import HEAD_TILT_THRESHOLD


class ConfusedPose(PoseRule):
    """'???' pose."""
    
    name = "confused"
    priority = 5
    
    def matches(self, face_features, hand_features) -> float:
        """Check for confused pose.
        
        Requirements:
        - Head tilt left or right
        - Uneven brow raise
        - Mouth slightly open or pursed
        - NOT index finger pointing up (that's nerd pose)
        """
        confidence = 0.0
        
        # If index finger is pointing up, this is nerd pose, not confused
        if hand_features.index_finger_pointing_up():
            return 0.0

        # If arms are crossed, this is likely unimpressed, not confused
        if hand_features.arms_crossed():
            return 0.0
        
        # Head tilt left or right
        if abs(face_features.head_tilt) > HEAD_TILT_THRESHOLD * 0.7:
            confidence += 0.4
        else:
            confidence -= 0.1
            
        # Uneven brow raise (one brow more raised than the other)
        # Simplified: check if brow is raised but not symmetrically
        if face_features.is_brow_raised:
            # Check for asymmetry in brow blendshapes
            left_brow = face_features.blendshapes.get("browOuterUpLeft", 0.0)
            right_brow = face_features.blendshapes.get("browOuterUpRight", 0.0)
            if abs(left_brow - right_brow) > 0.1:
                confidence += 0.3
            else:
                confidence += 0.1  # Still raised, but less confident
                
        # Mouth slightly open or pursed
        if face_features.mouth_slightly_open:
            confidence += 0.2
        elif face_features.mouth_compressed:
            confidence += 0.1
            
        return min(max(confidence, 0.0), 1.0)


register_pose(ConfusedPose)

