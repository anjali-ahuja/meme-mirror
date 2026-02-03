"""Facepalm pose: palm or fingers near forehead or eyes, head angled down, eyes closed or squinting."""

from .base import PoseRule
from .registry import register_pose


class FacepalmPose(PoseRule):
    """Embarrassment / cringe pose."""
    
    name = "facepalm"
    priority = 10  # High priority - very specific gesture
    
    def matches(self, face_features, hand_features) -> float:
        """Check for facepalm pose.
        
        Primary requirement: Hand near forehead or eyes
        Secondary (bonus): Head angled down, eyes closed/squinting
        """
        confidence = 0.0
        
        # Hand near forehead or eyes - PRIMARY REQUIREMENT
        hand_near_forehead = hand_features.hand_near_forehead()
        if not hand_near_forehead:
            # Without hand near forehead, it's not a facepalm
            return 0.0
        confidence += 0.6  # High base score for hand position
        
        # Head angled down - BONUS (not required)
        head_tilt = face_features.head_tilt
        if head_tilt > 0.05:  # Lowered threshold from 0.1
            confidence += 0.2
            self._log_check("head_down", head_tilt, True, 0.2, confidence)
        elif head_tilt > -0.05:  # Neutral is okay
            confidence += 0.1
            self._log_check("head_neutral", head_tilt, True, 0.1, confidence)
        # Don't penalize if head isn't down - it's optional
            
        # Eyes closed or squinting - BONUS (not required)
        eyes_closed = face_features.eyes_closed
        eye_ratio = face_features.eye_aspect_ratio
        if eyes_closed:
            confidence += 0.2
            self._log_check(f"eyes_closed (ratio:{eye_ratio:.3f})", eye_ratio, True, 0.2, confidence)
        elif eye_ratio < 0.4:  # Squinting (lowered threshold from 0.35)
            confidence += 0.1
            self._log_check(f"eyes_squinting (ratio:{eye_ratio:.3f})", eye_ratio, True, 0.1, confidence)
        # Don't penalize if eyes are open - it's optional
            
        final_confidence = min(max(confidence, 0.0), 1.0)
        from ..config.settings import LOG_POSE_DETAILS
        if LOG_POSE_DETAILS:
            from .base import logger
            logger.debug(f"[{self.name}] Final confidence: {final_confidence:.2f}")
        return final_confidence


register_pose(FacepalmPose)

