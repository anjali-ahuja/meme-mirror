# MemeMirror

A playful webcam app that detects your facial expressions and hand/face poses using MediaPipe, then displays matching animal memes (cat, dog, monkey, horse).

## Features

- **Real-time pose detection**: Detects 12 different meme poses including thinking, side-eye, facepalm, and more
- **Emotion recognition**: Detects 6 emotions (happy, sad, surprised, angry, disgusted, neutral) using MediaPipe blendshapes
- **Local meme selection**: Selects memes from local folders based on pose and emotion
- **Clean architecture**: Modular, extensible codebase with strict separation of concerns
- **No training required**: Uses pre-trained MediaPipe models

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd MemeMirror
```

2. Install dependencies:
```bash
pip3 install -r requirements.txt
```

3. Add meme images to the meme packs directory:
```
meme_mirror/memes/packs/
├── cat/
│   ├── thinking/
│   ├── side_eye/
│   ├── unimpressed/
│   └── ...
├── dog/
│   └── ...
└── ...
```

The directory structure will be created automatically on first run if it doesn't exist.

## First Run

On the first run, the application will automatically:

1. **Download MediaPipe models**: The required face and hand landmarker models will be downloaded from Google's CDN and saved to a `models/` directory in the project root:
   - `models/face_landmarker.task` - Face detection model
   - `models/hand_landmarker.task` - Hand detection model
   
   These models are cached locally for future runs, so you only need to download them once.

2. **Create meme packs directory structure**: If the meme packs directory doesn't exist, it will be created with the proper folder structure.

3. **Initialize the webcam**: The app will attempt to access your default webcam (camera index 0).

**Note**: Make sure you have an active internet connection on the first run to download the MediaPipe models. The download typically takes a few seconds depending on your connection speed.

## Usage

Run the application:
```bash
python3 -m meme_mirror.app
```

Or with options:
```bash
python3 -m meme_mirror.app --animal dog --debug
```

### Controls

- **'q'**: Quit the application
- **'c'**: Cycle through animal modes (cat → dog → monkey → horse)

## Supported Poses

1. **thinking** - Finger or knuckle near chin/lips, contemplative
2. **side_eye** - Eyes rotated sideways, skeptical
3. **unimpressed** - Deadpan, minimal expression
4. **smug** - Asymmetrical smile, self-satisfied
5. **delighted** - Symmetrical smile, innocent joy
6. **confused** - Head tilt, uneven brows, "???"
7. **shocked** - Jaw open, brows raised, eyes wide
8. **facepalm** - Hand near forehead, head down
9. **judging** - Head turned, eyes sideways, silent condemnation
10. **scheming** - Two hands touching/clasped in front of face, plotting gesture
11. **zen** - Eyes closed, relaxed, calm

## Architecture

The codebase follows a clean, modular architecture:

```
meme_mirror/
├── app.py              # Entry point
├── camera/             # Camera abstraction
├── detection/          # MediaPipe wrappers
├── features/           # Feature extraction
├── poses/              # Pose detection rules
├── emotions/           # Emotion detection
├── memes/              # Meme loading/selection
├── ui/                 # Display components
├── config/             # Configuration
└── utils/              # Utilities
```

### Adding a New Pose

To add a new pose, simply create a new file in `meme_mirror/poses/`:

```python
from .base import PoseRule

class MyNewPose(PoseRule):
    name = "my_new_pose"
    priority = 5
    
    def matches(self, face_features, hand_features) -> float:
        # Your detection logic here
        return confidence_score  # 0.0 to 1.0
```

The pose will be automatically discovered and registered!

## Configuration

Adjust detection thresholds in `meme_mirror/config/thresholds.py`:
- `POSE_CONFIDENCE_THRESHOLD`: Minimum confidence for pose detection
- `POSE_STABILITY_FRAMES`: Frames required before switching poses
- `SMOOTHING_ALPHA`: Temporal smoothing factor

## Requirements

- Python 3.8+
- Webcam
- OpenCV
- MediaPipe

## License

[Your License Here]

## Contributing

[Contributing Guidelines Here]


