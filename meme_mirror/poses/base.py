"""Base class for pose rules."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
import logging

if TYPE_CHECKING:
    from ..features.face_features import FaceFeatures
    from ..features.hand_features import HandFeatures

logger = logging.getLogger(__name__)


class PoseRule(ABC):
    """Base class for pose detection rules.
    
    Each pose is a semantic "meme pose" detected using rule-based logic.
    Poses are orthogonal to emotions.
    """
    
    name: str
    priority: int = 0  # Higher priority poses are evaluated first
    
    def _log_check(self, check_name: str, value, condition: bool, confidence_delta: float, current_confidence: float):
        """Helper method to log pose detection checks.
        
        Args:
            check_name: Name of the check being performed
            value: The value being checked
            condition: Whether the condition passed
            confidence_delta: How much confidence changed
            current_confidence: Current total confidence
        """
        from ..config.settings import LOG_POSE_DETAILS, LOG_POSE_DETAILS_ONLY_CHANGES
        # Only log if details are enabled, and either always log or only when pose is changing
        if LOG_POSE_DETAILS and not LOG_POSE_DETAILS_ONLY_CHANGES:
            status = "✓" if condition else "✗"
            sign = "+" if confidence_delta >= 0 else ""
            logger.debug(
                f"[{self.name}] {status} {check_name}: {value:.3f} → {sign}{confidence_delta:.2f} "
                f"(total: {current_confidence:.2f})"
            )
    
    @abstractmethod
    def matches(
        self,
        face_features: "FaceFeatures",
        hand_features: "HandFeatures"
    ) -> float:
        """Check if this pose matches the current features.
        
        Args:
            face_features: Extracted face features
            hand_features: Extracted hand features
            
        Returns:
            Confidence score in [0, 1]. 0 = no match, 1 = perfect match.
        """
        pass


