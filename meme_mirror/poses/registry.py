"""Auto-registration system for pose rules."""

from typing import List, Type, Dict
import importlib
import pkgutil
import logging

from .base import PoseRule

logger = logging.getLogger(__name__)

# Global registry
_pose_registry: List[Type[PoseRule]] = []


def register_pose(pose_class: Type[PoseRule]):
    """Register a pose rule class.
    
    Args:
        pose_class: PoseRule subclass to register
    """
    if pose_class not in _pose_registry:
        _pose_registry.append(pose_class)
        logger.debug(f"Registered pose: {pose_class.name}")


def get_all_poses() -> List[Type[PoseRule]]:
    """Get all registered pose rules, sorted by priority (highest first).
    
    Returns:
        List of PoseRule classes
    """
    return sorted(_pose_registry, key=lambda p: p.priority, reverse=True)


def _discover_poses():
    """Internal function to discover poses."""
    import os
    import importlib.util
    
    poses_dir = os.path.dirname(__file__)
    
    for filename in os.listdir(poses_dir):
        if filename.endswith(".py") and filename not in ["__init__.py", "base.py", "registry.py"]:
            module_name = filename[:-3]
            try:
                spec = importlib.util.spec_from_file_location(
                    f"meme_mirror.poses.{module_name}",
                    os.path.join(poses_dir, filename)
                )
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    # Find PoseRule subclasses
                    for attr_name in dir(module):
                        attr = getattr(module, attr_name)
                        if (isinstance(attr, type) and
                            issubclass(attr, PoseRule) and
                            attr != PoseRule):
                            register_pose(attr)
            except Exception as e:
                logger.warning(f"Failed to load pose from {filename}: {e}")


# Explicitly import all pose modules to trigger registration
def _import_all_poses():
    """Import all pose modules to trigger auto-registration."""
    try:
        from . import thinking, side_eye, unimpressed, smug, delighted
        from . import confused, shocked, facepalm, judging, scheming, zen, nerd
    except ImportError as e:
        logger.warning(f"Failed to import some pose modules: {e}")


# Auto-discover on import
try:
    _discover_poses()
    _import_all_poses()
except Exception as e:
    logger.warning(f"Failed to auto-discover poses: {e}")

