"""Normalization helpers for scale-invariant feature extraction."""

from typing import List, Tuple
import numpy as np


def compute_face_size(landmarks: List[Tuple[float, float, float]]) -> float:
    """Compute face size as a normalization factor.
    
    Uses the distance between key facial landmarks to estimate face size.
    This makes features scale-invariant across camera distances.
    
    Args:
        landmarks: List of (x, y, z) landmark coordinates
        
    Returns:
        Face size metric (normalized distance)
    """
    if len(landmarks) < 10:
        return 1.0
        
    # Use face width (ear to ear approximation) and height (forehead to chin)
    # MediaPipe face landmarks indices (approximate):
    # 10: forehead top
    # 152: chin bottom
    # 234: left cheek
    # 454: right cheek
    
    # For robustness, use multiple landmark pairs
    # Face width: use outer eye corners or cheek points
    left_cheek = np.array(landmarks[234] if len(landmarks) > 234 else landmarks[0])
    right_cheek = np.array(landmarks[454] if len(landmarks) > 454 else landmarks[0])
    
    # Face height: use forehead to chin
    forehead = np.array(landmarks[10] if len(landmarks) > 10 else landmarks[0])
    chin = np.array(landmarks[152] if len(landmarks) > 152 else landmarks[-1])
    
    width = np.linalg.norm(left_cheek[:2] - right_cheek[:2])
    height = np.linalg.norm(forehead[:2] - chin[:2])
    
    # Return average of width and height as face size
    return (width + height) / 2.0


def normalize_distance(
    distance: float,
    face_size: float,
    min_size: float = 0.01
) -> float:
    """Normalize a distance by face size.
    
    Args:
        distance: Raw distance
        face_size: Face size metric from compute_face_size
        min_size: Minimum face size to avoid division by zero
        
    Returns:
        Normalized distance
    """
    if face_size < min_size:
        return distance
    return distance / face_size


def euclidean_distance(
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float]
) -> float:
    """Compute Euclidean distance between two 3D points.
    
    Args:
        p1: First point (x, y, z)
        p2: Second point (x, y, z)
        
    Returns:
        Euclidean distance
    """
    return np.linalg.norm(np.array(p1) - np.array(p2))


def euclidean_distance_2d(
    p1: Tuple[float, float],
    p2: Tuple[float, float]
) -> float:
    """Compute Euclidean distance between two 2D points.
    
    Args:
        p1: First point (x, y)
        p2: Second point (x, y)
        
    Returns:
        Euclidean distance
    """
    return np.linalg.norm(np.array(p1[:2]) - np.array(p2[:2]))


