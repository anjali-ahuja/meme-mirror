"""Select memes based on pose and emotion."""

from typing import Optional
import logging

from .loader import MemeLoader
from ..config.settings import DEFAULT_ANIMAL_MODE, FALLBACK_MEME_MESSAGE

logger = logging.getLogger(__name__)


class MemeSelector:
    """Select appropriate memes based on detected pose and emotion."""
    
    def __init__(self, loader: Optional[MemeLoader] = None):
        """Initialize meme selector.
        
        Args:
            loader: MemeLoader instance (creates new one if None)
        """
        self.loader = loader or MemeLoader()
        self.current_animal = DEFAULT_ANIMAL_MODE
        
    def select_meme(
        self,
        pose: Optional[str] = None,
        emotion: Optional[str] = None,
        animal: Optional[str] = None
    ) -> Optional[str]:
        """Select a meme based on pose and emotion.
        
        Priority: pose > emotion
        
        Args:
            pose: Detected pose name
            emotion: Detected emotion name
            animal: Animal mode (uses current if None)
            
        Returns:
            Path to meme image, or fallback message if no meme found
        """
        animal = animal or self.current_animal
        
        # Try to get meme
        meme_path = self.loader.get_meme(animal, pose, emotion)
        
        if meme_path:
            return str(meme_path)
        else:
            # Only log warning when pose/emotion changes, not every frame
            current_key = f"{animal}/{pose}/{emotion}"
            if not hasattr(self, '_last_meme_warning') or self._last_meme_warning != current_key:
                logger.warning(f"No meme found for {animal}/{pose}/{emotion}")
                self._last_meme_warning = current_key
                return FALLBACK_MEME_MESSAGE
            
    def set_animal_mode(self, animal: str):
        """Set the current animal mode.
        
        Args:
            animal: Animal type (cat, dog, monkey, horse)
        """
        if animal in self.loader.meme_cache:
            self.current_animal = animal
            logger.info(f"Animal mode set to: {animal}")
        else:
            logger.warning(f"Animal not available: {animal}")


