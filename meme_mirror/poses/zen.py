"""Zen pose: eyes closed, relaxed facial muscles, minimal movement."""

from .base import PoseRule
from .registry import register_pose


class ZenPose(PoseRule):
    """Calm / enlightenment pose."""
    
    name = "zen"
    priority = 8  # High priority - very specific state
    
    def matches(self, face_features, hand_features) -> float:
        """Check for zen pose.
        
        Requirements (ALL must be true for high confidence):
        - Eyes closed (required)
        - Relaxed facial muscles (no smile, no frown)
        - Neutral brows
        - Mouth closed
        - NO hand near forehead (facepalm would have hand on forehead)
        """
        confidence = 0.0
        
        # If hand is near forehead, this is likely facepalm, not zen
        if hand_features.hand_near_forehead():
            return 0.0

        # If arms are crossed, this is likely unimpressed, not zen
        if hand_features.arms_crossed():
            return 0.0
        
        # If two hands are clasped/touching, this is likely scheming, not zen
        if len(hand_features.hands) >= 2:
            if hand_features.hands_clasped() or hand_features.fingertips_close_together():
                return 0.0
        
        # Eyes closed - REQUIRED
        eyes_closed = face_features.eyes_closed
        eye_ratio = face_features.eye_aspect_ratio
        if not eyes_closed:
            # If eyes aren't closed, zen pose is very unlikely
            return 0.0
        confidence += 0.3  # Base score for eyes closed
            
        # Relaxed facial muscles (no strong expressions) - REQUIRED
        smile_intensity = face_features.smile_intensity
        is_smiling = face_features.is_smiling
        if is_smiling or smile_intensity > 0.15:
            # If smiling, not zen
            return 0.0
        confidence += 0.3
        
        # Neutral brows - REQUIRED
        brow_raised = face_features.is_brow_raised
        brow_lowered = face_features.is_brow_lowered
        if brow_raised or brow_lowered:
            # If brows are raised or lowered, not zen
            return 0.0
            confidence += 0.2
            
        # Mouth neutral/closed - REQUIRED
        mouth_open = face_features.mouth_open
        if mouth_open > 0.15:
            # If mouth is open, not zen
            return 0.0
            confidence += 0.2
            
        final_confidence = min(max(confidence, 0.0), 1.0)
        from ..config.settings import LOG_POSE_DETAILS
        if LOG_POSE_DETAILS:
            from .base import logger
            logger.debug(f"[{self.name}] Final confidence: {final_confidence:.2f}")
        return final_confidence


register_pose(ZenPose)

