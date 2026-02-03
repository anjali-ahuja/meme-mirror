"""Nerd pose: index finger pointing up (idea/aha moment gesture)."""

from .base import PoseRule
from .registry import register_pose


class NerdPose(PoseRule):
    """Idea / aha moment / nerd pose - finger pointing up."""
    
    name = "nerd"
    priority = 10  # Highest priority - very specific gesture, should override others
    
    def matches(self, face_features, hand_features) -> float:
        """Check for nerd pose.
        
        Requirements:
        - Index finger pointing up
        - Optional: eyes wide or focused expression
        - Optional: slight smile or neutral expression
        """
        confidence = 0.0
        
        # Index finger pointing up (primary requirement)
        if hand_features.index_finger_pointing_up():
            confidence += 0.7
        else:
            return 0.0  # Must have finger pointing up
            
        # Optional: eyes wide or focused (excited about idea)
        if face_features.eyes_wide:
            confidence += 0.2
        elif not face_features.eyes_closed:
            confidence += 0.1  # Eyes open is good
            
        # Optional: neutral or slight smile (not too intense)
        if not face_features.is_smiling or face_features.smile_intensity < 0.5:
            confidence += 0.1
        elif face_features.smile_intensity > 0.7:
            confidence -= 0.1  # Too happy might be different pose
            
        return min(max(confidence, 0.0), 1.0)


# Auto-register this pose
register_pose(NerdPose)


