"""Shocked pose: big vertical mouth opening (primary), plus optional wide eyes / raised brows / hands at cheeks."""

import logging

from .base import PoseRule
from .registry import register_pose
from ..config.thresholds import JAW_OPEN_THRESHOLD


logger = logging.getLogger(__name__)


class ShockedPose(PoseRule):
    """Disbelief / jumpscare pose (\":O\" face)."""

    name = "shocked"
    priority = 9

    def matches(self, face_features, hand_features) -> float:
        """Check for shocked pose.

        Primary cue:
        - Mouth open vertically beyond a strong threshold (big \"O\" shape)

        Supporting cues (boost confidence but not strictly required):
        - Eyes wide
        - Brows raised
        - Hands near cheeks
        """
        mouth_open = face_features.mouth_open

        # Hard gate: require a clearly open mouth; otherwise not shocked.
        # Use a threshold slightly ABOVE neutral, but not too strict so real :O faces pass.
        strong_mouth_threshold = max(JAW_OPEN_THRESHOLD * 0.9, 0.35)
        if mouth_open <= strong_mouth_threshold:
            logger.debug(
                "Shocked: reject - mouth_open too small "
                f"(mouth_open={mouth_open:.2f}, threshold={strong_mouth_threshold:.2f})."
            )
            return 0.0

        logger.debug(
            "Shocked: mouth gate passed "
            f"(mouth_open={mouth_open:.2f}, threshold={strong_mouth_threshold:.2f})."
        )

        # Start with a high base confidence once the mouth is clearly open.
        confidence = 0.6

        # Eyes wide increase the "shocked" impression.
        if face_features.eyes_wide:
            confidence += 0.2

        # Raised brows help but are optional (sometimes people open mouth without brows).
        if face_features.is_brow_raised:
            confidence += 0.1

        # Classic "Home Alone" pose: hands at cheeks give a small extra bump.
        if hand_features.hand_near_cheeks():
            confidence += 0.1

        return min(confidence, 1.0)


register_pose(ShockedPose)

