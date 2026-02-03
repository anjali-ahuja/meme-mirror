"""Load meme packs from local directories."""

from pathlib import Path
from typing import Dict, List, Optional
import logging
import random

from ..config.settings import MEME_PACKS_DIR, SUPPORTED_ANIMALS, FALLBACK_MEME_MESSAGE

logger = logging.getLogger(__name__)


class MemeLoader:
    """Load and manage meme images from local packs."""
    
    def __init__(self, packs_dir: Path = MEME_PACKS_DIR):
        """Initialize meme loader.
        
        Args:
            packs_dir: Directory containing meme packs
        """
        self.packs_dir = Path(packs_dir)
        self.meme_cache: Dict[str, Dict[str, List[Path]]] = {}
        self._load_all_packs()
        
    def _load_all_packs(self):
        """Load all meme packs from the packs directory."""
        if not self.packs_dir.exists():
            logger.warning(f"Meme packs directory does not exist: {self.packs_dir}")
            logger.info("Creating meme packs directory structure...")
            self._create_default_structure()
            return
            
        # Load memes for each animal
        for animal in SUPPORTED_ANIMALS:
            animal_dir = self.packs_dir / animal
            if not animal_dir.exists():
                logger.warning(f"Animal directory not found: {animal_dir}")
                continue
                
            self.meme_cache[animal] = {}
            
            # Load memes for each pose
            for pose_dir in animal_dir.iterdir():
                if pose_dir.is_dir():
                    pose_name = pose_dir.name
                    meme_files = list(pose_dir.glob("*.png")) + list(pose_dir.glob("*.jpg")) + \
                                list(pose_dir.glob("*.jpeg"))
                    
                    if meme_files:
                        self.meme_cache[animal][pose_name] = meme_files
                        logger.info(f"Loaded {len(meme_files)} memes for {animal}/{pose_name}")
                    else:
                        logger.warning(f"No meme files found in {pose_dir}")
                        
    def _create_default_structure(self):
        """Create default meme pack directory structure."""
        self.packs_dir.mkdir(parents=True, exist_ok=True)
        
        # Create directories for each animal and pose
        poses = [
            "thinking", "side_eye", "unimpressed", "smug", "delighted",
            "confused", "shocked", "facepalm", "judging",
            "scheming", "zen"
        ]
        
        for animal in SUPPORTED_ANIMALS:
            for pose in poses:
                pose_dir = self.packs_dir / animal / pose
                pose_dir.mkdir(parents=True, exist_ok=True)
                
        logger.info(f"Created default meme pack structure at {self.packs_dir}")
        logger.info("Please add meme images to the appropriate directories")
        
    def get_meme(
        self,
        animal: str,
        pose: Optional[str] = None,
        emotion: Optional[str] = None
    ) -> Optional[Path]:
        """Get a meme image path.
        
        Priority: pose > emotion > default
        
        Args:
            animal: Animal type (cat, dog, monkey, horse)
            pose: Pose name (optional)
            emotion: Emotion name (optional)
            
        Returns:
            Path to meme image, or None if not found
        """
        if animal not in self.meme_cache:
            logger.warning(f"Animal not found in cache: {animal}")
            return None
            
        # Try pose first
        if pose and pose in self.meme_cache[animal]:
            memes = self.meme_cache[animal][pose]
            if memes:
                selected = random.choice(memes)
                logger.info(f"Selected meme from {animal}/{pose}: {selected.name}")
                return selected
                
        # Try emotion as fallback
        if emotion and emotion in self.meme_cache[animal]:
            memes = self.meme_cache[animal][emotion]
            if memes:
                selected = random.choice(memes)
                logger.info(f"Selected meme from {animal}/{emotion} (emotion fallback): {selected.name}")
                return selected
                
        # Try default/neutral only if no specific pose was requested
        # (Don't fall back to neutral if a specific pose was requested but has no memes)
        if not pose and "neutral" in self.meme_cache[animal]:
            memes = self.meme_cache[animal]["neutral"]
            if memes:
                selected = random.choice(memes)
                logger.info(f"Selected meme from {animal}/neutral (default fallback): {selected.name}")
                return selected
                
        # Don't fall back to random poses - return None so fallback message is shown
        # Only log once when pose changes, not every frame
        return None
        
    def has_meme(self, animal: str, pose: Optional[str] = None) -> bool:
        """Check if a meme exists for the given animal and pose.
        
        Args:
            animal: Animal type
            pose: Pose name (optional)
            
        Returns:
            True if meme exists
        """
        if animal not in self.meme_cache:
            return False
            
        if pose:
            return pose in self.meme_cache[animal] and len(self.meme_cache[animal][pose]) > 0
            
        # Check if any memes exist for this animal
        return any(len(memes) > 0 for memes in self.meme_cache[animal].values())


