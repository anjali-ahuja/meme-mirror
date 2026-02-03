"""Thinking pose: finger or knuckle near chin or lips, optional head tilt back."""

from .base import PoseRule
from .registry import register_pose
from ..config.thresholds import HEAD_TILT_THRESHOLD


class ThinkingPose(PoseRule):
    """Contemplative / plotting pose."""
    
    name = "thinking"
    priority = 5
    
    def matches(self, face_features, hand_features) -> float:
        """Check for thinking pose.
        
        Requirements:
        - EXACTLY ONE hand in frame (pondering gesture)
        - Hand near chin or lips
        - NOT two hands (that's scheming or other poses)
        - Optional head tilt back
        - Neutral or slight smile
        """
        confidence = 0.0
        
        # PRIMARY REQUIREMENT: EXACTLY ONE hand (not two hands)
        if len(hand_features.hands) != 1:
            return 0.0  # Must have exactly one hand
        
        # Check for hand near chin/lips
        finger_near_lips = hand_features.finger_near_lips()
        hand_near_chin = hand_features.hand_near_chin()
        hand_check = finger_near_lips or hand_near_chin
        if hand_check:
            confidence += 0.6
            self._log_check(
                f"hand_near_face (lips:{finger_near_lips}, chin:{hand_near_chin})",
                float(hand_check),
                True, 0.6, confidence
            )
        else:
            self._log_check(
                f"hand_near_face (lips:{finger_near_lips}, chin:{hand_near_chin})",
                float(hand_check),
                False, 0.0, confidence
            )
            return 0.0  # Must have hand near chin/lips
            
        # Optional head tilt back (negative tilt)
        head_tilt = face_features.head_tilt
        tilt_threshold = -HEAD_TILT_THRESHOLD * 0.5
        if head_tilt < tilt_threshold:
            confidence += 0.2
            self._log_check(f"head_tilt_back", head_tilt, True, 0.2, confidence)
        else:
            self._log_check(f"head_tilt_back", head_tilt, False, 0.0, confidence)
            
        # Neutral or slight smile (not too happy, not sad)
        smile_intensity = face_features.smile_intensity
        is_smiling = face_features.is_smiling
        if not is_smiling or smile_intensity < 0.4:
            confidence += 0.2
            self._log_check(f"neutral_smile (intensity:{smile_intensity:.2f})", smile_intensity, True, 0.2, confidence)
        elif smile_intensity > 0.6:
            confidence -= 0.2  # Too happy, not thinking
            self._log_check(f"neutral_smile (intensity:{smile_intensity:.2f})", smile_intensity, False, -0.2, confidence)
        else:
            self._log_check(f"neutral_smile (intensity:{smile_intensity:.2f})", smile_intensity, False, 0.0, confidence)
            
        final_confidence = min(confidence, 1.0)
        from ..config.settings import LOG_POSE_DETAILS
        if LOG_POSE_DETAILS:
            from .base import logger
            logger.debug(f"[{self.name}] Final confidence: {final_confidence:.2f}")
        return final_confidence


# Auto-register this pose
register_pose(ThinkingPose)

