"""Pose detection system with rule-based pose rules."""

# Import registry to trigger pose discovery
from .registry import get_all_poses, register_pose

# Import all pose modules to trigger registration
from . import thinking, side_eye, unimpressed, smug, delighted
from . import confused, shocked, facepalm, judging, scheming, zen, nerd

__all__ = ['get_all_poses', 'register_pose']

