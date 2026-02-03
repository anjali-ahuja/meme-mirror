"""Face feature extraction from MediaPipe face landmarks and blendshapes."""

from typing import List, Tuple, Dict, Optional
import numpy as np

from .normalization import compute_face_size, normalize_distance, euclidean_distance_2d
from ..config.thresholds import (
    EYE_OPEN_THRESHOLD,
    MOUTH_OPEN_THRESHOLD,
    BROW_RAISE_THRESHOLD,
    BROW_LOWER_THRESHOLD,
    SMILE_THRESHOLD,
    JAW_OPEN_THRESHOLD,
    HEAD_TILT_THRESHOLD,
    HEAD_TURN_THRESHOLD,
    HEAD_FORWARD_THRESHOLD,
    EYE_ROTATION_THRESHOLD
)


class FaceFeatures:
    """Extracted face features for pose and emotion detection."""
    
    def __init__(
        self,
        landmarks: List[Tuple[float, float, float]],
        blendshapes: Dict[str, float]
    ):
        """Initialize face features.
        
        Args:
            landmarks: Face landmark coordinates
            blendshapes: Blendshape scores dictionary
        """
        self.landmarks = landmarks
        self.blendshapes = blendshapes
        self.face_size = compute_face_size(landmarks)
        
    @property
    def eye_aspect_ratio(self) -> float:
        """Compute eye aspect ratio (lower = more closed)."""
        # MediaPipe face landmark indices for eyes (approximate)
        # Left eye: 33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
        # Right eye: 362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
        
        if len(self.landmarks) < 400:
            return 0.5  # Default neutral
            
        # Use vertical eye opening (simplified)
        # Left eye vertical: landmarks 159 (top) and 145 (bottom)
        # Right eye vertical: landmarks 386 (top) and 374 (bottom)
        
        try:
            left_eye_top = np.array(self.landmarks[159][:2])
            left_eye_bottom = np.array(self.landmarks[145][:2])
            right_eye_top = np.array(self.landmarks[386][:2])
            right_eye_bottom = np.array(self.landmarks[374][:2])
            
            left_eye_height = np.linalg.norm(left_eye_top - left_eye_bottom)
            right_eye_height = np.linalg.norm(right_eye_top - right_eye_bottom)
            
            # Normalize by face size
            avg_eye_height = (left_eye_height + right_eye_height) / 2.0
            return normalize_distance(avg_eye_height, self.face_size)
        except (IndexError, KeyError):
            return 0.5
            
    @property
    def eyes_closed(self) -> bool:
        """Check if eyes are closed."""
        return self.eye_aspect_ratio < EYE_OPEN_THRESHOLD
        
    @property
    def eyes_wide(self) -> bool:
        """Check if eyes are wide open."""
        return self.eye_aspect_ratio > (EYE_OPEN_THRESHOLD * 1.5)
        
    @property
    def mouth_open(self) -> float:
        """Compute mouth openness (0-1)."""
        # Use jaw open blendshape if available
        jaw_open = self.blendshapes.get("jawOpen", 0.0)
        if jaw_open > JAW_OPEN_THRESHOLD:
            return jaw_open
            
        # Fallback: use landmark distance
        if len(self.landmarks) < 20:
            return 0.0
            
        # Mouth landmarks: 13 (top), 14 (bottom)
        try:
            mouth_top = np.array(self.landmarks[13][:2])
            mouth_bottom = np.array(self.landmarks[14][:2])
            mouth_height = np.linalg.norm(mouth_top - mouth_bottom)
            normalized = normalize_distance(mouth_height, self.face_size)
            return min(normalized / MOUTH_OPEN_THRESHOLD, 1.0)
        except (IndexError, KeyError):
            return 0.0
            
    @property
    def smile_intensity(self) -> float:
        """Get smile intensity (0-1)."""
        return self.blendshapes.get("mouthSmileLeft", 0.0) + \
               self.blendshapes.get("mouthSmileRight", 0.0)
               
    @property
    def is_smiling(self) -> bool:
        """Check if smiling."""
        return self.smile_intensity > SMILE_THRESHOLD
        
    @property
    def is_symmetrical_smile(self) -> bool:
        """Check if smile is symmetrical."""
        left_smile = self.blendshapes.get("mouthSmileLeft", 0.0)
        right_smile = self.blendshapes.get("mouthSmileRight", 0.0)
        if left_smile < SMILE_THRESHOLD or right_smile < SMILE_THRESHOLD:
            return False
        # Check symmetry (within 30% difference)
        diff = abs(left_smile - right_smile) / max(left_smile, right_smile, 0.01)
        return diff < 0.3
        
    @property
    def is_asymmetrical_smile(self) -> bool:
        """Check if smile is asymmetrical."""
        left_smile = self.blendshapes.get("mouthSmileLeft", 0.0)
        right_smile = self.blendshapes.get("mouthSmileRight", 0.0)
        # One side significantly stronger than the other
        if left_smile > SMILE_THRESHOLD and right_smile < SMILE_THRESHOLD * 0.5:
            return True
        if right_smile > SMILE_THRESHOLD and left_smile < SMILE_THRESHOLD * 0.5:
            return True
        return False
        
    @property
    def brow_raise(self) -> float:
        """Get brow raise intensity (0-1)."""
        return max(
            self.blendshapes.get("browInnerUp", 0.0),
            self.blendshapes.get("browOuterUpLeft", 0.0),
            self.blendshapes.get("browOuterUpRight", 0.0)
        )
        
    @property
    def brow_lowered(self) -> float:
        """Get brow lower intensity (0-1)."""
        return max(
            self.blendshapes.get("browDownLeft", 0.0),
            self.blendshapes.get("browDownRight", 0.0)
        )
        
    @property
    def is_brow_raised(self) -> bool:
        """Check if brows are raised."""
        return self.brow_raise > BROW_RAISE_THRESHOLD
        
    @property
    def is_brow_lowered(self) -> bool:
        """Check if brows are lowered."""
        return self.brow_lowered > BROW_LOWER_THRESHOLD
        
    @property
    def head_tilt(self) -> float:
        """Compute head tilt (left/right, normalized)."""
        if len(self.landmarks) < 20:
            return 0.0
            
        # Use nose tip and chin to compute tilt
        try:
            nose_tip = np.array(self.landmarks[4][:2])  # Nose tip
            chin = np.array(self.landmarks[152][:2] if len(self.landmarks) > 152 else self.landmarks[-1][:2])
            
            # Compute angle
            vec = nose_tip - chin
            angle = np.arctan2(vec[1], vec[0])
            # Normalize to [-1, 1] range
            normalized = angle / (np.pi / 2)
            return normalized
        except (IndexError, KeyError):
            return 0.0
            
    @property
    def head_turned(self) -> float:
        """Compute head turn (left/right, normalized)."""
        if len(self.landmarks) < 400:
            return 0.0
            
        # Use left and right cheek positions
        try:
            left_cheek = np.array(self.landmarks[234][:2])
            right_cheek = np.array(self.landmarks[454][:2])
            
            # Compute horizontal offset
            center_x = (left_cheek[0] + right_cheek[0]) / 2.0
            offset = (right_cheek[0] - left_cheek[0]) / 2.0
            
            # Normalize by face size
            normalized = normalize_distance(offset, self.face_size)
            return normalized
        except (IndexError, KeyError):
            return 0.0
            
    @property
    def head_forward(self) -> float:
        """Compute head forward lean (normalized)."""
        # Use nose tip z-coordinate relative to face center
        if len(self.landmarks) < 10:
            return 0.0
            
        try:
            nose_tip = self.landmarks[4]
            face_center_z = np.mean([lm[2] for lm in self.landmarks[:10]])
            forward = nose_tip[2] - face_center_z
            normalized = normalize_distance(abs(forward), self.face_size)
            return normalized
        except (IndexError, KeyError):
            return 0.0
            
    @property
    def eye_rotation(self) -> float:
        """Compute eye rotation (gaze direction, normalized)."""
        # Use eye landmark positions to estimate gaze
        if len(self.landmarks) < 400:
            return 0.0
            
        try:
            # Left eye center vs right eye center
            left_eye_center = np.array(self.landmarks[33][:2])
            right_eye_center = np.array(self.landmarks[263][:2])
            
            # Compare to face center
            face_center_x = (left_eye_center[0] + right_eye_center[0]) / 2.0
            
            # Use iris positions if available, otherwise use eye corners
            # Simplified: use eye center offset
            left_iris = np.array(self.landmarks[468][:2] if len(self.landmarks) > 468 else left_eye_center)
            right_iris = np.array(self.landmarks[473][:2] if len(self.landmarks) > 473 else right_eye_center)
            
            # Compute average horizontal offset
            left_offset = left_iris[0] - left_eye_center[0]
            right_offset = right_iris[0] - right_eye_center[0]
            avg_offset = (left_offset + right_offset) / 2.0
            
            normalized = normalize_distance(abs(avg_offset), self.face_size)
            return normalized
        except (IndexError, KeyError):
            return 0.0
            
    @property
    def mouth_compressed(self) -> bool:
        """Check if mouth is compressed (pursed lips)."""
        mouth_pucker = self.blendshapes.get("mouthPucker", 0.0)
        mouth_funnel = self.blendshapes.get("mouthFunnel", 0.0)
        return (mouth_pucker + mouth_funnel) > 0.3
        
    @property
    def mouth_slightly_open(self) -> bool:
        """Check if mouth is slightly open."""
        return 0.1 < self.mouth_open < 0.4


