"""Temporal smoothing and debouncing utilities."""

from typing import Dict, Optional, Any, Tuple
from collections import deque, Counter
import logging

from ..config.thresholds import (
    SMOOTHING_ALPHA,
    EMOTION_SMOOTHING_ALPHA,
    POSE_STABILITY_FRAMES,
    POSE_CONFIDENCE_THRESHOLD,
)

logger = logging.getLogger(__name__)


class ExponentialMovingAverage:
    """Exponential moving average for smoothing values."""
    
    def __init__(self, alpha: float = SMOOTHING_ALPHA, initial_value: Optional[float] = None):
        """Initialize EMA.
        
        Args:
            alpha: Smoothing factor (0-1), higher = less smoothing
            initial_value: Initial value
        """
        self.alpha = alpha
        self.value = initial_value
        
    def update(self, new_value: float) -> float:
        """Update with new value and return smoothed value.
        
        Args:
            new_value: New value to incorporate
            
        Returns:
            Smoothed value
        """
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value
        
    def get(self) -> Optional[float]:
        """Get current smoothed value."""
        return self.value
        
    def reset(self):
        """Reset to uninitialized state."""
        self.value = None


class PoseStabilizer:
    """Stabilize pose detection to avoid flicker.
    
    Requires a pose to be detected for N consecutive frames before switching.
    """
    
    def __init__(self, stability_frames: int = POSE_STABILITY_FRAMES):
        """Initialize pose stabilizer.
        
        Args:
            stability_frames: Number of frames required for stability
        """
        self.stability_frames = stability_frames
        self.current_pose: Optional[str] = None
        self.pose_history: deque = deque(maxlen=stability_frames)
        self.pose_confidences: Dict[str, float] = {}
        
    def update(self, pose_name: str, confidence: float) -> Optional[str]:
        """Update with new pose detection.
        
        Requires the same pose to be detected for N consecutive frames before switching.
        
        Args:
            pose_name: Detected pose name (or None)
            confidence: Confidence score
            
        Returns:
            Stable pose name or None
        """
        if pose_name is None:
            # Only clear if we have no history
            if len(self.pose_history) == 0:
                self.current_pose = None
                return None
            # Keep current pose if we have history
            return self.current_pose
            
        # Add to history for tracking
        self.pose_history.append(pose_name)
        self.pose_confidences[pose_name] = max(self.pose_confidences.get(pose_name, 0.0), confidence)

        # If we don't yet have a pose, allow the first confident pose to set immediately
        if self.current_pose is None and confidence >= POSE_CONFIDENCE_THRESHOLD:
            logger.info(f"Pose changed: {self.current_pose} -> {pose_name} (conf: {confidence:.2f})")
            self.current_pose = pose_name
            return self.current_pose

        # Strong override for very specific poses:
        # 1) Enter unimpressed quickly when confident (crossed arms + deadpan)
        # 2) Exit unimpressed quickly once another pose is detected with enough confidence
        #    (e.g., when forearms/hands leave the frame).
        if pose_name == "unimpressed" and confidence >= 0.4:
            if pose_name != self.current_pose:
                logger.info(
                    f"Pose changed (override): {self.current_pose} -> {pose_name} "
                    f"(conf: {confidence:.2f})"
                )
                self.current_pose = pose_name
            return self.current_pose

        if self.current_pose == "unimpressed" and pose_name != "unimpressed" and confidence >= POSE_CONFIDENCE_THRESHOLD:
            logger.info(
                f"Pose changed (exit unimpressed): {self.current_pose} -> {pose_name} "
                f"(conf: {confidence:.2f})"
            )
            self.current_pose = pose_name
            self.pose_history.clear()
            self.pose_confidences.clear()
            return self.current_pose

        # If same pose, keep it
        if pose_name == self.current_pose:
            return self.current_pose

        # Require N consecutive frames of the new pose to switch
        if len(self.pose_history) == self.stability_frames:
            if all(p == pose_name for p in self.pose_history) and confidence >= POSE_CONFIDENCE_THRESHOLD:
                logger.info(f"Pose changed: {self.current_pose} -> {pose_name} (conf: {confidence:.2f})")
                self.current_pose = pose_name
                return self.current_pose

        return self.current_pose
            
    def reset(self):
        """Reset stabilizer."""
        self.current_pose = None
        self.pose_history.clear()
        self.pose_confidences.clear()


class EmotionSmoother:
    """Smooth emotion detection over time."""
    
    def __init__(self, alpha: float = EMOTION_SMOOTHING_ALPHA):
        """Initialize emotion smoother.
        
        Args:
            alpha: Smoothing factor
        """
        self.alpha = alpha
        self.emotion_scores: Dict[str, ExponentialMovingAverage] = {}
        
    def update(self, emotion_name: str, confidence: float) -> Tuple[str, float]:
        """Update emotion and return smoothed result.
        
        Args:
            emotion_name: Detected emotion
            confidence: Confidence score
            
        Returns:
            Tuple of (smoothed_emotion_name, smoothed_confidence)
        """
        # Update all emotion scores
        for emotion in ["happy", "sad", "surprised", "angry", "disgusted", "neutral"]:
            if emotion not in self.emotion_scores:
                self.emotion_scores[emotion] = ExponentialMovingAverage(self.alpha, 0.0)
                
            if emotion == emotion_name:
                self.emotion_scores[emotion].update(confidence)
            else:
                # Decay other emotions
                self.emotion_scores[emotion].update(0.0)
                
        # Find emotion with highest smoothed score
        best_emotion = max(
            self.emotion_scores.items(),
            key=lambda x: x[1].get() or 0.0
        )
        
        return best_emotion[0], best_emotion[1].get() or 0.0
        
    def reset(self):
        """Reset smoother."""
        self.emotion_scores.clear()

