"""Main application entry point for MemeMirror."""

import cv2
import logging
import sys
from typing import Optional, Tuple, Dict, List

from .camera.webcam import Webcam
from .detection.face import FaceDetector
from .detection.hands import HandDetector
from .detection.pose import PoseDetector
from .features.face_features import FaceFeatures
from .features.hand_features import HandFeatures
from .poses.registry import get_all_poses
from .emotions.simple_emotions import detect_emotion
from .memes.selector import MemeSelector
from .ui.display import Display
from .utils.smoothing import PoseStabilizer, EmotionSmoother
from .config.thresholds import POSE_CONFIDENCE_THRESHOLD
from .config.settings import DEFAULT_ANIMAL_MODE, LOG_POSE_CONFIDENCE, LOG_EMOTION_SCORES, LOG_POSE_DETAILS

# Configure logging
log_level = logging.DEBUG if LOG_POSE_DETAILS else logging.INFO
logging.basicConfig(
    level=log_level,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
# Set specific logger levels
if LOG_POSE_DETAILS:
    logging.getLogger('meme_mirror.poses').setLevel(logging.DEBUG)
logger = logging.getLogger(__name__)


class MemeMirrorApp:
    """Main application class."""
    
    def __init__(self, animal_mode: str = DEFAULT_ANIMAL_MODE):
        """Initialize the application.
        
        Args:
            animal_mode: Animal mode (cat, dog, monkey, horse)
        """
        self.animal_mode = animal_mode
        
        # Initialize components
        logger.info("Initializing MemeMirror...")
        self.camera = Webcam()
        self.face_detector = FaceDetector()
        self.hand_detector = HandDetector()
        self.pose_detector = PoseDetector()
        self.meme_selector = MemeSelector()
        self.meme_selector.set_animal_mode(animal_mode)
        self.display = Display()
        
        # Load pose rules
        self.pose_rules = get_all_poses()
        logger.info(f"Loaded {len(self.pose_rules)} pose rules")
        
        # Initialize smoothers
        self.pose_stabilizer = PoseStabilizer()
        self.emotion_smoother = EmotionSmoother()
        
        # State
        self.current_pose: Optional[str] = None
        self.current_emotion: str = "neutral"
        self.running = False
        
    def run(self):
        """Run the main application loop."""
        logger.info("Starting MemeMirror...")
        
        try:
            with self.camera:
                if not self.camera.is_opened():
                    logger.error("Failed to open camera")
                    return
                    
                self.running = True
                logger.info("Press 'q' to quit, 'c' to cycle animals")
                
                while self.running:
                    # Read frame
                    success, frame = self.camera.read()
                    if not success:
                        logger.warning("Failed to read frame")
                        continue
                        
                    # Process frame
                    pose, emotion, face_result, hands, pose_result = self._process_frame(frame)
                    
                    # Select meme (use current stabilized pose)
                    meme_path = self.meme_selector.select_meme(
                        pose=self.current_pose,
                        emotion=self.current_emotion,
                        animal=self.animal_mode
                    )
                    
                    # Extract landmarks for visualization
                    face_landmarks = face_result.get("landmarks") if face_result else None
                    hand_landmarks = hands if hands else None
                    body_landmarks = pose_result.get("landmarks") if pose_result else None
                    
                    # Update display - always show current_pose (which is updated by stabilizer)
                    self.display.update(
                        frame,
                        meme_path,
                        pose=self.current_pose,  # This should be updated by the stabilizer
                        emotion=self.current_emotion,
                        face_landmarks=face_landmarks,
                        hand_landmarks=hand_landmarks,
                        body_landmarks=body_landmarks,
                    )
                    
                    # Handle keyboard input
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        logger.info("Quitting...")
                        break
                    elif key == ord('c'):
                        self._cycle_animal_mode()
                        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Error in main loop: {e}", exc_info=True)
        finally:
            self.cleanup()
            
    def _process_frame(self, frame) -> Tuple[Optional[str], str, Optional[Dict], List, Optional[Dict]]:
        """Process a single frame and detect pose/emotion.
        
        Args:
            frame: Webcam frame
            
        Returns:
            Tuple of (pose_name, emotion_name, face_result, hands)
        """
        # Detect face
        face_result = self.face_detector.detect(frame)
        if not face_result:
            # No face detected
            self.pose_stabilizer.update(None, 0.0)
            return None, "neutral", None, [], None
            
        # Detect hands
        hands = self.hand_detector.detect(frame)

        # Detect full-body pose (shoulders, elbows, wrists, etc.)
        pose_result = self.pose_detector.detect(frame)
        
        # Extract features
        face_features = FaceFeatures(
            face_result["landmarks"],
            face_result["blendshapes"]
        )
        
        hand_features = HandFeatures(
            hands,
            face_result["landmarks"],
            face_features.face_size,
            body_landmarks=pose_result["landmarks"] if pose_result else None,
        )
        
        # Detect pose
        best_pose = None
        best_confidence = 0.0
        pose_scores = {}  # Track all pose scores for debugging
        
        for pose_rule_class in self.pose_rules:
            pose_rule = pose_rule_class()
            confidence = pose_rule.matches(face_features, hand_features)
            pose_scores[pose_rule.name] = confidence
            
            if confidence > best_confidence and confidence >= POSE_CONFIDENCE_THRESHOLD:
                best_confidence = confidence
                best_pose = pose_rule.name
                
        # Stabilize pose
        old_pose = self.current_pose
        stable_pose = self.pose_stabilizer.update(best_pose, best_confidence)
        self.current_pose = stable_pose
        
        # Log pose detection info only when pose changes
        if LOG_POSE_CONFIDENCE:
            # Only log if pose changed or if it's the first detection
            if stable_pose != getattr(self, '_last_logged_pose', None):
                if best_pose:
                    # Show top 3 poses for debugging
                    sorted_poses = sorted(pose_scores.items(), key=lambda x: x[1], reverse=True)
                    top_poses = sorted_poses[:3]
                    top_str = ", ".join([f"{name}:{conf:.2f}" for name, conf in top_poses])
                    logger.info(f"Pose: {stable_pose} (detected: {best_pose}, conf: {best_confidence:.2f}) | Top: {top_str}")
                else:
                    # Show why no pose was detected
                    top_poses = sorted(pose_scores.items(), key=lambda x: x[1], reverse=True)[:3]
                    top_str = ", ".join([f"{name}:{conf:.2f}" for name, conf in top_poses])
                    logger.info(f"No pose detected (threshold: {POSE_CONFIDENCE_THRESHOLD}). Top: {top_str}")
                self._last_logged_pose = stable_pose
                
        # Debug: Log if detected pose differs from displayed
        if best_pose and best_pose != stable_pose and best_confidence >= POSE_CONFIDENCE_THRESHOLD:
            logger.warning(f"Detected pose '{best_pose}' (conf: {best_confidence:.2f}) but displaying '{stable_pose}' - stabilizer may be blocking")
            
        # Detect emotion (pass landmarks as fallback since blendshapes are disabled)
        emotion_name, emotion_confidence = detect_emotion(
            face_result["blendshapes"],
            face_result["landmarks"]
        )
        smoothed_emotion, smoothed_confidence = self.emotion_smoother.update(
            emotion_name, emotion_confidence
        )
        self.current_emotion = smoothed_emotion
        
        if LOG_EMOTION_SCORES:
            logger.debug(f"Emotion: {smoothed_emotion} (confidence: {smoothed_confidence:.2f})")
            
        return stable_pose, smoothed_emotion, face_result, hands, pose_result
        
    def _cycle_animal_mode(self):
        """Cycle through available animal modes."""
        animals = ["cat", "dog", "monkey", "horse"]
        current_idx = animals.index(self.animal_mode) if self.animal_mode in animals else 0
        next_idx = (current_idx + 1) % len(animals)
        self.animal_mode = animals[next_idx]
        self.meme_selector.set_animal_mode(self.animal_mode)
        logger.info(f"Switched to {self.animal_mode} mode")
        
    def cleanup(self):
        """Clean up resources."""
        logger.info("Cleaning up...")
        self.display.close()
        self.camera.close()
        logger.info("Cleanup complete")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="MemeMirror: Webcam meme matching app")
    parser.add_argument(
        "--animal",
        choices=["cat", "dog", "monkey", "horse"],
        default=DEFAULT_ANIMAL_MODE,
        help="Animal mode (default: cat)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )
    
    args = parser.parse_args()
    
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        
    app = MemeMirrorApp(animal_mode=args.animal)
    app.run()


if __name__ == "__main__":
    main()

