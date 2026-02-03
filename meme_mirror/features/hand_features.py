"""Hand feature extraction and hand-to-face geometry."""

from typing import List, Tuple, Dict, Optional
import logging
import numpy as np

from .normalization import compute_face_size, normalize_distance, euclidean_distance
from ..config.thresholds import (
    HAND_NEAR_FACE_THRESHOLD,
    HAND_NEAR_CHIN_THRESHOLD,
    HAND_NEAR_FOREHEAD_THRESHOLD,
    HAND_NEAR_CHEEK_THRESHOLD,
    HAND_CLASPED_DISTANCE
)

logger = logging.getLogger(__name__)


class HandFeatures:
    """Extracted hand features for pose detection."""
    
    def __init__(
        self,
        hands: List[Dict],
        face_landmarks: List[Tuple[float, float, float]],
        face_size: float,
        body_landmarks: Optional[List[Tuple[float, float, float]]] = None,
    ):
        """Initialize hand features.
        
        Args:
            hands: List of hand dictionaries from HandDetector
            face_landmarks: Face landmark coordinates
            face_size: Face size metric for normalization
        """
        self.hands = hands
        self.face_landmarks = face_landmarks
        self.face_size = face_size
        # Optional full-body pose landmarks (from MediaPipe Pose Landmarker)
        # Used for better arm/crossed-arms detection when available.
        self.body_landmarks = body_landmarks
        
    def get_closest_hand_to_face(self) -> Optional[Dict]:
        """Get the hand closest to the face.
        
        Returns:
            Hand dictionary or None if no hands
        """
        if not self.hands:
            return None
            
        if len(self.hands) == 1:
            return self.hands[0]
            
        # Find hand closest to face center
        face_center = self._get_face_center()
        if face_center is None:
            return self.hands[0]
            
        min_dist = float('inf')
        closest_hand = None
        
        for hand in self.hands:
            hand_center = self._get_hand_center(hand["landmarks"])
            if hand_center is None:
                continue
            dist = euclidean_distance(face_center, hand_center)
            if dist < min_dist:
                min_dist = dist
                closest_hand = hand
                
        return closest_hand or self.hands[0]
        
    def hand_near_face(self, hand: Optional[Dict] = None) -> bool:
        """Check if hand is near the face.
        
        Args:
            hand: Hand dictionary (uses closest if None)
            
        Returns:
            True if hand is near face
        """
        if not self.hands:
            return False
            
        hand = hand or self.get_closest_hand_to_face()
        if hand is None:
            return False
            
        hand_center = self._get_hand_center(hand["landmarks"])
        face_center = self._get_face_center()
        
        if hand_center is None or face_center is None:
            return False
            
        dist = euclidean_distance(hand_center, face_center)
        normalized = normalize_distance(dist, self.face_size)
        return normalized < HAND_NEAR_FACE_THRESHOLD
        
    def hand_near_chin(self, hand: Optional[Dict] = None) -> bool:
        """Check if hand is near chin.
        
        Args:
            hand: Hand dictionary (uses closest if None)
            
        Returns:
            True if hand is near chin
        """
        if not self.hands:
            return False
            
        hand = hand or self.get_closest_hand_to_face()
        if hand is None:
            return False
            
        chin = self._get_chin_position()
        if chin is None:
            return False
            
        # Check distance from hand landmarks to chin
        min_dist = float('inf')
        for landmark in hand["landmarks"]:
            dist = euclidean_distance(chin, landmark)
            normalized = normalize_distance(dist, self.face_size)
            min_dist = min(min_dist, normalized)
            
        return min_dist < HAND_NEAR_CHIN_THRESHOLD
        
    def hand_near_forehead(self, hand: Optional[Dict] = None) -> bool:
        """Check if hand is near forehead.
        
        Checks multiple forehead points to handle cases where hand covers forehead.
        
        Args:
            hand: Hand dictionary (uses closest if None)
            
        Returns:
            True if hand is near forehead
        """
        if not self.hands:
            return False
            
        hand = hand or self.get_closest_hand_to_face()
        if hand is None:
            return False
            
        # Get multiple forehead points (not just one)
        forehead_points = self._get_forehead_region()
        if not forehead_points:
            return False
            
        # Check distance from hand landmarks to ANY forehead point
        min_dist = float('inf')
        for hand_landmark in hand["landmarks"]:
            for forehead_point in forehead_points:
                dist = euclidean_distance(forehead_point, hand_landmark)
                normalized = normalize_distance(dist, self.face_size)
                min_dist = min(min_dist, normalized)
            
        # More lenient threshold - if hand is anywhere near forehead region
        return min_dist < HAND_NEAR_FOREHEAD_THRESHOLD
        
    def hand_near_cheeks(self, hand: Optional[Dict] = None) -> bool:
        """Check if hand is near cheeks.
        
        Args:
            hand: Hand dictionary (uses closest if None)
            
        Returns:
            True if hand is near cheeks
        """
        if not self.hands:
            return False
            
        hand = hand or self.get_closest_hand_to_face()
        if hand is None:
            return False
            
        left_cheek = self._get_left_cheek_position()
        right_cheek = self._get_right_cheek_position()
        
        if left_cheek is None or right_cheek is None:
            return False
            
        # Check distance to either cheek
        min_dist = float('inf')
        for landmark in hand["landmarks"]:
            dist_left = euclidean_distance(left_cheek, landmark)
            dist_right = euclidean_distance(right_cheek, landmark)
            normalized_left = normalize_distance(dist_left, self.face_size)
            normalized_right = normalize_distance(dist_right, self.face_size)
            min_dist = min(min_dist, normalized_left, normalized_right)
            
        return min_dist < HAND_NEAR_CHEEK_THRESHOLD
        
    def finger_near_lips(self, hand: Optional[Dict] = None) -> bool:
        """Check if finger or knuckle is near lips.
        
        Args:
            hand: Hand dictionary (uses closest if None)
            
        Returns:
            True if finger/knuckle is near lips
        """
        if not self.hands:
            return False
            
        hand = hand or self.get_closest_hand_to_face()
        if hand is None:
            return False
            
        lips = self._get_lips_position()
        if lips is None:
            return False
            
        # Check fingertips and knuckles (indices 4, 8, 12, 16, 20 for fingertips)
        # and (3, 7, 11, 15, 19 for knuckles)
        finger_indices = [4, 8, 12, 16, 20, 3, 7, 11, 15, 19]
        
        min_dist = float('inf')
        for idx in finger_indices:
            if idx < len(hand["landmarks"]):
                landmark = hand["landmarks"][idx]
                dist = euclidean_distance(lips, landmark)
                normalized = normalize_distance(dist, self.face_size)
                min_dist = min(min_dist, normalized)
                
        return min_dist < HAND_NEAR_CHIN_THRESHOLD  # Use same threshold as chin
        
    def hands_clasped(self) -> bool:
        """Check if hands are clasped or close together.
        
        Returns:
            True if hands are clasped
        """
        if len(self.hands) < 2:
            return False
            
        hand1_center = self._get_hand_center(self.hands[0]["landmarks"])
        hand2_center = self._get_hand_center(self.hands[1]["landmarks"])
        
        if hand1_center is None or hand2_center is None:
            return False
            
        dist = euclidean_distance(hand1_center, hand2_center)
        normalized = normalize_distance(dist, self.face_size)
        return normalized < HAND_CLASPED_DISTANCE
    
    def fingertips_close_together(self) -> bool:
        """Check if fingertips from both hands are very close together.
        
        This is a more specific check than hands_clasped - it checks if
        fingertips are touching/interlacing (like in scheming/plotting pose).
        
        Returns:
            True if fingertips from both hands are close together
        """
        if len(self.hands) < 2:
            return False
        
        # Fingertip landmarks: 4 (thumb), 8 (index), 12 (middle), 16 (ring), 20 (pinky)
        fingertip_indices = [4, 8, 12, 16, 20]
        
        hand1_landmarks = self.hands[0]["landmarks"]
        hand2_landmarks = self.hands[1]["landmarks"]
        
        # Check if any fingertip from hand1 is close to any fingertip from hand2
        min_fingertip_dist = float('inf')
        for idx1 in fingertip_indices:
            if idx1 >= len(hand1_landmarks):
                continue
            fingertip1 = hand1_landmarks[idx1]
            
            for idx2 in fingertip_indices:
                if idx2 >= len(hand2_landmarks):
                    continue
                fingertip2 = hand2_landmarks[idx2]
                
                dist = euclidean_distance(fingertip1, fingertip2)
                normalized = normalize_distance(dist, self.face_size)
                min_fingertip_dist = min(min_fingertip_dist, normalized)
        
        # Fingertips should be very close (touching/interlacing)
        # Use a tighter threshold than HAND_CLASPED_DISTANCE
        return min_fingertip_dist < 0.2  # Very close - fingertips touching
    
    def arms_crossed(self) -> bool:
        """Check if arms are crossed using pose landmarks.
        
        Based on the screenshot: crossed arms form a clear X pattern where:
        - Left wrist is to the RIGHT of torso center
        - Right wrist is to the LEFT of torso center
        - Wrists are at similar vertical height (chest level)
        - Wrists are below shoulders (arms down, not raised)
        
        Returns:
            True if arms appear to be crossed
        """
        # Use full-body pose landmarks if available (most reliable)
        if self.body_landmarks and len(self.body_landmarks) > 16:
            # MediaPipe Pose indices:
            # 11: left_shoulder,  12: right_shoulder
            # 13: left_elbow,     14: right_elbow
            # 15: left_wrist,     16: right_wrist
            left_sh = self.body_landmarks[11]
            right_sh = self.body_landmarks[12]
            left_wr = self.body_landmarks[15]
            right_wr = self.body_landmarks[16]
            
            # Calculate torso center
            torso_center_x = (left_sh[0] + right_sh[0]) / 2.0
            
            # Log all key values for debugging
            logger.debug(
                f"arms_crossed check: "
                f"left_sh=({left_sh[0]:.3f},{left_sh[1]:.3f}) "
                f"right_sh=({right_sh[0]:.3f},{right_sh[1]:.3f}) "
                f"torso_center_x={torso_center_x:.3f} "
                f"left_wr=({left_wr[0]:.3f},{left_wr[1]:.3f}) "
                f"right_wr=({right_wr[0]:.3f},{right_wr[1]:.3f})"
            )

            # If wrists are far outside the normalized [0, 1] range vertically,
            # we treat forearms as out of frame and therefore NOT crossed.
            if left_wr[1] < -0.05 or right_wr[1] < -0.05 or left_wr[1] > 1.1 or right_wr[1] > 1.1:
                logger.debug(
                    "arms_crossed: FAIL - wrists outside vertical frame bounds "
                    f"(left_y={left_wr[1]:.3f}, right_y={right_wr[1]:.3f})."
                )
                return False
            
            # 1. Wrists must be below shoulders (arms down, not raised)
            left_wr_below = left_wr[1] > left_sh[1]
            right_wr_below = right_wr[1] > right_sh[1]
            if not left_wr_below or not right_wr_below:
                logger.debug(
                    f"arms_crossed: FAIL - wrists not below shoulders "
                    f"(left: {left_wr_below}, right: {right_wr_below})"
                )
                return False
            
            # 2. Wrists must be at similar vertical height (chest level)
            wr_height_diff = abs(left_wr[1] - right_wr[1])
            if wr_height_diff > 0.20:  # Slightly more lenient: 20% of frame height
                logger.debug(
                    f"arms_crossed: FAIL - wrists at different heights "
                    f"(diff={wr_height_diff:.3f} > 0.20)"
                )
                return False
            
            # 3. Crossed configuration:
            # For wide "X" poses, wrists clearly cross torso center.
            # For more compact square-ish crosses, wrists may sit close to center
            # without fully crossing, so we also accept a small overlap region.
            left_crosses = left_wr[0] > torso_center_x
            right_crosses = right_wr[0] < torso_center_x

            # Distance of each wrist from torso center (horizontal)
            dist_left = abs(left_wr[0] - torso_center_x)
            dist_right = abs(right_wr[0] - torso_center_x)

            # Accept as crossed if:
            # - both wrists cross the center line, OR
            # - wrists are on opposite sides OR very close to the center (within ~5% of width)
            margin = 0.08
            left_on_or_right = left_wr[0] >= torso_center_x - margin
            right_on_or_left = right_wr[0] <= torso_center_x + margin

            crossed_loose = left_on_or_right and right_on_or_left and (dist_left + dist_right) > 0.02

            if left_crosses and right_crosses or crossed_loose:
                logger.debug(
                    "arms_crossed: SUCCESS - wrists form crossed/compact pattern "
                    f"(left_crosses={left_crosses}, right_crosses={right_crosses}, "
                    f"dist_left={dist_left:.3f}, dist_right={dist_right:.3f})"
                )
                return True

            logger.debug(
                "arms_crossed: FAIL - wrists not clearly crossed "
                f"(left_crosses={left_crosses}, right_crosses={right_crosses}, "
                f"dist_left={dist_left:.3f}, dist_right={dist_right:.3f})"
            )
            return False
        
        # Fallback: use hand landmarks if pose landmarks not available
        logger.debug("arms_crossed: Using hand landmarks fallback (no body landmarks)")
        
        if len(self.hands) < 2:
            logger.debug("arms_crossed: FAIL - less than 2 hands detected")
            return False
        
        # Exclude if hands are touching/clasped (that's scheming, not crossed arms)
        if self.hands_clasped() or self.fingertips_close_together():
            logger.debug("arms_crossed: FAIL - hands are touching/clasped")
            return False
        
        face_center = self._get_face_center()
        if face_center is None:
            logger.debug("arms_crossed: FAIL - no face center")
            return False
        
        hand1_center = self._get_hand_center(self.hands[0]["landmarks"])
        hand2_center = self._get_hand_center(self.hands[1]["landmarks"])
        
        if hand1_center is None or hand2_center is None:
            logger.debug("arms_crossed: FAIL - could not get hand centers")
            return False
        
        # Hands must be below face
        if hand1_center[1] < face_center[1] or hand2_center[1] < face_center[1]:
            logger.debug("arms_crossed: FAIL - hands not below face")
            return False
        
        # Check if hands are on opposite sides of face center
        hand1_on_right = hand1_center[0] > face_center[0]
        hand2_on_left = hand2_center[0] < face_center[0]
        
        result = hand1_on_right and hand2_on_left
        logger.debug(
            f"arms_crossed (hand fallback): {result} "
            f"(hand1_on_right={hand1_on_right}, hand2_on_left={hand2_on_left})"
        )
        return result

    def hands_low_in_frame(self, threshold: float = 0.7) -> bool:
        """Check if both hands are near the bottom of the image frame.
        
        Uses normalized y-coordinates of the wrist landmarks (0 = top, 1 = bottom).
        This is useful for detecting poses where arms are resting low (e.g., crossed
        on a desk) even if the detailed crossed-arms heuristic fails.
        """
        if len(self.hands) < 2:
            return False
        
        wrist_ys = []
        for hand in self.hands:
            landmarks = hand.get("landmarks") or []
            if not landmarks:
                continue
            # Wrist is landmark 0; y increases downward in normalized coords
            wrist_ys.append(landmarks[0][1])
        
        if len(wrist_ys) < 2:
            return False
        
        return all(y > threshold for y in wrist_ys)
        
    def index_finger_pointing_up(self, hand: Optional[Dict] = None) -> bool:
        """Check if index finger is pointing up (nerd/idea gesture).
        
        MediaPipe hand landmarks:
        - 5: Index finger MCP (base)
        - 6: Index finger PIP
        - 7: Index finger DIP
        - 8: Index finger tip
        
        Args:
            hand: Hand dictionary (uses closest if None)
            
        Returns:
            True if index finger is pointing up
        """
        if not self.hands:
            return False
            
        hand = hand or self.get_closest_hand_to_face()
        if hand is None or len(hand["landmarks"]) < 9:
            return False
            
        landmarks = hand["landmarks"]
        
        # Get key points
        index_mcp = np.array(landmarks[5][:2])  # Base of index finger
        index_tip = np.array(landmarks[8][:2])  # Tip of index finger
        
        # Check if index finger is extended upward
        # Tip should be significantly above MCP (pointing up)
        vertical_diff = index_mcp[1] - index_tip[1]  # Y decreases upward
        horizontal_diff = abs(index_tip[0] - index_mcp[0])
        
        # Finger should be pointing up (tip above base)
        # More lenient thresholds
        is_pointing_up = vertical_diff > 0.03  # Lowered from 0.05 - tip is above base
        is_vertical = vertical_diff > horizontal_diff * 1.2  # Lowered from 1.5 - more lenient
        
        # Check that index finger is extended (tip is far from base)
        finger_length = np.linalg.norm(index_tip - index_mcp)
        is_extended = finger_length > 0.02  # Lowered from 0.03 - finger is extended
        
        # Optional: check that other fingers are curled (not extended)
        # Middle finger tip (12) should be close to middle finger MCP (9)
        # But be lenient - if index is clearly up, allow it even if middle is slightly extended
        if len(landmarks) > 12:
            middle_mcp = np.array(landmarks[9][:2])
            middle_tip = np.array(landmarks[12][:2])
            middle_extended = np.linalg.norm(middle_tip - middle_mcp) > 0.04  # Slightly more lenient
            # Only reject if middle finger is ALSO pointing up (not just extended)
            middle_vertical = (middle_mcp[1] - middle_tip[1]) > 0.03  # Middle also pointing up
            if middle_extended and middle_vertical and is_extended:
                return False  # Both pointing up, not just index finger
        
        # All three conditions must be true
        return is_pointing_up and is_vertical and is_extended
        
    def _get_face_center(self) -> Optional[Tuple[float, float, float]]:
        """Get face center position."""
        if not self.face_landmarks:
            return None
        # Use nose tip as face center approximation
        if len(self.face_landmarks) > 4:
            return self.face_landmarks[4]
        return self.face_landmarks[len(self.face_landmarks) // 2]
        
    def _get_hand_center(self, landmarks: List[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        """Get hand center position (wrist or palm)."""
        if not landmarks:
            return None
        # Use wrist (landmark 0) as hand center
        return landmarks[0]
        
    def _get_chin_position(self) -> Optional[Tuple[float, float, float]]:
        """Get chin position."""
        if not self.face_landmarks:
            return None
        # MediaPipe chin landmark index 152
        if len(self.face_landmarks) > 152:
            return self.face_landmarks[152]
        return self.face_landmarks[-1]
        
    def _get_forehead_position(self) -> Optional[Tuple[float, float, float]]:
        """Get forehead position (single point, for backward compatibility)."""
        if not self.face_landmarks:
            return None
        # MediaPipe forehead landmark index 10
        if len(self.face_landmarks) > 10:
            return self.face_landmarks[10]
        return self.face_landmarks[0]
    
    def _get_forehead_region(self) -> List[Tuple[float, float, float]]:
        """Get multiple forehead points to define forehead region.
        
        Returns:
            List of forehead landmark coordinates
        """
        if not self.face_landmarks:
            return []
        
        # MediaPipe forehead landmarks: 10 (top center), 151 (top), 9 (left), 107 (right)
        # Also include eyebrow points that are on forehead: 9, 10, 107, 336
        forehead_indices = [10, 151, 9, 107]
        if len(self.face_landmarks) > 336:
            forehead_indices.append(336)
        
        forehead_points = []
        for idx in forehead_indices:
            if idx < len(self.face_landmarks):
                forehead_points.append(self.face_landmarks[idx])
        
        return forehead_points if forehead_points else [self.face_landmarks[0]]
        
    def _get_left_cheek_position(self) -> Optional[Tuple[float, float, float]]:
        """Get left cheek position."""
        if not self.face_landmarks:
            return None
        # MediaPipe left cheek landmark index 234
        if len(self.face_landmarks) > 234:
            return self.face_landmarks[234]
        return None
        
    def _get_right_cheek_position(self) -> Optional[Tuple[float, float, float]]:
        """Get right cheek position."""
        if not self.face_landmarks:
            return None
        # MediaPipe right cheek landmark index 454
        if len(self.face_landmarks) > 454:
            return self.face_landmarks[454]
        return None
        
    def _get_lips_position(self) -> Optional[Tuple[float, float, float]]:
        """Get lips center position."""
        if not self.face_landmarks:
            return None
        # Use mouth center (landmark 13 or 14)
        if len(self.face_landmarks) > 14:
            # Average of top and bottom lip
            top = np.array(self.face_landmarks[13])
            bottom = np.array(self.face_landmarks[14])
            center = (top + bottom) / 2.0
            return tuple(center)
        return None

