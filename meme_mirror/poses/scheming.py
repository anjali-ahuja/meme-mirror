"""Scheming pose: two hands touching in front of face (below face), plotting gesture."""

from .base import PoseRule
from .registry import register_pose


class SchemingPose(PoseRule):
    """Villain energy pose - plotting with hands together."""
    
    name = "scheming"
    priority = 9  # Higher priority than zen - very specific gesture
    
    def matches(self, face_features, hand_features) -> float:
        """Check for scheming pose.
        
        Requirements:
        - TWO hands touching/clasped in front of face (below face)
        - Hands are close together (plotting gesture)
        - Optional: wide grin + brow lowered
        """
        confidence = 0.0
        
        # PRIMARY REQUIREMENT: Two hands touching/clasped in front of face
        if len(hand_features.hands) < 2:
            return 0.0  # Must have two hands
        
        # Check if fingertips are close together (more specific than hands_clasped)
        # This catches the "plotting" gesture where fingertips touch/interlace
        fingertips_close = hand_features.fingertips_close_together()
        hands_clasped = hand_features.hands_clasped()
        
        if not fingertips_close and not hands_clasped:
            return 0.0  # Hands must be touching
        
        # Check that hands are in front of face (below face, not on forehead)
        # Get face center and check if hands are below it
        face_center = hand_features._get_face_center()
        if face_center is None:
            return 0.0
        
        # Check both hands are below the face (Y coordinate increases downward)
        hands_below_face = True
        for hand in hand_features.hands:
            hand_center = hand_features._get_hand_center(hand["landmarks"])
            if hand_center is None:
                return 0.0
            # Hand should be below face center (higher Y value)
            if hand_center[1] < face_center[1]:
                hands_below_face = False
                break
        
        if not hands_below_face:
            return 0.0  # Hands must be below face
        
        # Base confidence for having two hands touching below face
        confidence += 0.6
        
        # Check hands are in front of face (not too far away)
        hand1_center = hand_features._get_hand_center(hand_features.hands[0]["landmarks"])
        hand2_center = hand_features._get_hand_center(hand_features.hands[1]["landmarks"])
        if hand1_center and hand2_center:
            # Check if hands are reasonably close to face (in front)
            avg_hand_y = (hand1_center[1] + hand2_center[1]) / 2
            avg_hand_x = (hand1_center[0] + hand2_center[0]) / 2
            
            # Hands should be near face horizontally (not too far left/right)
            # Use the same methods that HandFeatures uses
            from ..features.normalization import euclidean_distance, normalize_distance
            face_center_2d = (face_center[0], face_center[1])
            hand_center_2d = (avg_hand_x, avg_hand_y)
            dist = euclidean_distance(face_center_2d, hand_center_2d)
            normalized = normalize_distance(dist, hand_features.face_size)
            
            if normalized < 0.6:  # Hands are reasonably close to face
                confidence += 0.2
            else:
                confidence -= 0.1  # Hands too far from face
        
        # Optional: wide grin + brow lowered (villain energy)
        if face_features.smile_intensity > 0.5:
            confidence += 0.1
        if face_features.is_brow_lowered:
            confidence += 0.1
            
        return min(max(confidence, 0.0), 1.0)


register_pose(SchemingPose)

