#!/usr/bin/env python3
"""Helper script to organize example images into meme pack directories.

This script attempts to categorize images based on filename patterns,
image analysis, or manual mapping.
"""

import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import re

# Define the structure
ANIMALS = ["cat", "dog", "monkey", "horse"]
POSES = [
    "thinking", "side_eye", "unimpressed", "smug", "delighted",
    "confused", "shocked", "facepalm", "judging",
    "scheming", "zen"
]

EXAMPLES_DIR = Path("examples")
PACKS_DIR = Path("meme_mirror/memes/packs")


def create_directory_structure():
    """Create all necessary directories."""
    for animal in ANIMALS:
        for pose in POSES:
            dir_path = PACKS_DIR / animal / pose
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"Created: {dir_path}")


def get_image_files() -> List[Path]:
    """Get all image files from examples directory."""
    if not EXAMPLES_DIR.exists():
        print(f"Examples directory not found: {EXAMPLES_DIR}")
        return []
    
    image_files = []
    for ext in ["*.png", "*.jpg", "*.jpeg"]:
        image_files.extend(EXAMPLES_DIR.glob(ext))
        image_files.extend(EXAMPLES_DIR.glob(ext.upper()))
    
    # Remove duplicates (files with (1) suffix)
    filtered = []
    seen_bases = set()
    for img in sorted(image_files):
        base_name = img.stem
        # Remove (1) suffix if present
        base_name = re.sub(r'\s*\(1\)$', '', base_name)
        if base_name not in seen_bases:
            seen_bases.add(base_name)
            filtered.append(img)
        else:
            print(f"Skipping duplicate: {img.name}")
    
    return filtered


def organize_images_interactive():
    """Organize images with user interaction."""
    images = get_image_files()
    
    if not images:
        print("No images found to organize.")
        return
    
    print(f"\nFound {len(images)} images to organize.")
    print("\nFor each image, specify:")
    print("  - Animal: cat, dog, monkey, or horse")
    print("  - Pose: thinking, side_eye, unimpressed, smug, delighted, confused, shocked, facepalm, judging, scheming, zen")
    print("  - Or press Enter to skip an image\n")
    
    for img in images:
        print(f"\nImage: {img.name}")
        animal = input("  Animal (cat/dog/monkey/horse) or skip: ").strip().lower()
        if not animal or animal not in ANIMALS:
            print(f"  Skipping {img.name}")
            continue
            
        pose = input("  Pose (or skip): ").strip().lower()
        if not pose or pose not in POSES:
            print(f"  Skipping {img.name}")
            continue
        
        dest_dir = PACKS_DIR / animal / pose
        dest_path = dest_dir / img.name
        
        shutil.copy2(img, dest_path)
        print(f"  ✓ Copied to {dest_path}")


def organize_images_auto():
    """Auto-organize images - distributes evenly as a starting point.
    
    This is a placeholder - in a real scenario, you might use:
    - Image classification models
    - Filename pattern matching
    - Manual mapping file
    """
    images = get_image_files()
    
    if not images:
        print("No images found to organize.")
        return
    
    print(f"\nFound {len(images)} images.")
    print("Auto-organizing by distributing evenly...")
    print("(You can manually reorganize later)\n")
    
    # Simple distribution: round-robin across animals and poses
    animal_idx = 0
    pose_idx = 0
    
    for img in images:
        animal = ANIMALS[animal_idx % len(ANIMALS)]
        pose = POSES[pose_idx % len(POSES)]
        
        dest_dir = PACKS_DIR / animal / pose
        dest_path = dest_dir / img.name
        
        shutil.copy2(img, dest_path)
        print(f"  {img.name} → {animal}/{pose}/")
        
        # Alternate between poses and animals for variety
        if len(images) > len(POSES):
            pose_idx += 1
        else:
            animal_idx += 1
            pose_idx += 1


if __name__ == "__main__":
    import sys
    
    print("Creating directory structure...")
    create_directory_structure()
    
    if "--interactive" in sys.argv or "-i" in sys.argv:
        organize_images_interactive()
    else:
        print("\nRunning in auto mode (even distribution).")
        print("Use --interactive flag for manual organization.\n")
        organize_images_auto()
    
    print("\n✓ Done!")


