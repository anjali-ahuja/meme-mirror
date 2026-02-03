"""Unimpressed pose: crossed arms + deadpan expression."""

import logging

from .base import PoseRule
from .registry import register_pose


logger = logging.getLogger(__name__)


class UnimpressedPose(PoseRule):
    """Deadpan / disappointed pose with crossed arms."""
    
    name = "unimpressed"
    priority = 9  # Higher than zen - very specific crossed-arms gesture
    
    def matches(self, face_features, hand_features) -> float:
        """Check for unimpressed pose.
        
        Requirements:
        - Arms crossed (two hands, separated, below face), OR a strong deadpan facial expression
        - NOT happy emotion (can't be unimpressed if happy)
        - Minimal facial movement
        - Mouth flat or slightly down
        """
        confidence = 0.0

        # Primary signal: crossed arms (if hands/body are reliably detected)
        arms_crossed = hand_features.arms_crossed()

        # EXCLUDE if hands are touching/clasped (that's scheming, not unimpressed)
        # Only apply this exclusion when we actually see 2+ hands in frame.
        if len(hand_features.hands) >= 2:
            if hand_features.hands_clasped() or hand_features.fingertips_close_together():
                logger.debug("Unimpressed: reject - hands clasped / fingertips close (scheming).")
                return 0.0  # Hands touching = scheming, not unimpressed

        # EXCLUDE any smile - can't be unimpressed if smiling (including asymmetrical/smirk)
        # Use a lower threshold to catch slight smiles
        if face_features.is_smiling or face_features.smile_intensity > 0.15:
            logger.debug(
                "Unimpressed: reject - smiling "
                f"(is_smiling={face_features.is_smiling}, "
                f"smile_intensity={face_features.smile_intensity:.2f})."
            )
            return 0.0
        # Also explicitly exclude asymmetrical smiles (smirks) - that's smug
        if face_features.is_asymmetrical_smile:
            logger.debug("Unimpressed: reject - asymmetrical smile (smug).")
            return 0.0

        # If arms ARE crossed, we now treat that as a definitive unimpressed cue
        # (as long as it's not scheming/smug/happy, which we've already excluded above).
        if arms_crossed:
            confidence = 0.9
            logger.debug(
                "Unimpressed: arms_crossed=True -> forcing unimpressed "
                f"(confidence={confidence:.2f})."
            )
            return confidence

        # If arms are NOT crossed, we now treat unimpressed as not active.
        # This makes exiting unimpressed immediate once forearms/hands leave frame.
        logger.debug("Unimpressed: reject - arms_crossed=False (exiting unimpressed).")
        return 0.0


register_pose(UnimpressedPose)

