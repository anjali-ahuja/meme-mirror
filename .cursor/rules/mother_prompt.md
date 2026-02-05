You are a senior software engineer.

GOAL
Build a clean, local webcam app that detects my facial expression and hand/face pose using MediaPipe, then displays a matching animal meme (cat / dog / monkey / horse).

This is a playful app, but the codebase must be senior-engineer clean, modular, and easy to extend.

The app must:
- Run locally
- Use webcam input
- Require no model training
- Select memes from local folders (no internet)
- Be easy to extend with new poses, animals, or detection backends

---

TECH STACK
- Python
- MediaPipe:
  - Face Landmarker
  - Hand Landmarker
  - Pose Landmarker
  - Gesture Recognizer (optional helper)
- OpenCV (or equivalent) for camera + display
- Numpy for pose calculation from landmarks

---

ARCHITECTURE RULES (VERY IMPORTANT)
- Strict separation of concerns:
  - detection ≠ features ≠ pose logic ≠ meme selection ≠ UI
- No MediaPipe logic inside UI code
- No hardcoded magic numbers
- All thresholds must live in config files
- Pose logic must be declarative and rule-based
- Adding a new pose should require:
  - 1 new file
  - 0 changes elsewhere

---

PROJECT STRUCTURE (REQUIRED)
meme_mirror/
├── app.py                     # entry point
├── camera/
│   └── webcam.py              # camera abstraction
├── detection/
│   ├── face.py                # Face Landmarker wrapper
│   ├── hands.py               # Hand Landmarker wrapper
│   └── gestures.py            # Gesture Recognizer wrapper (optional)
├── features/
│   ├── face_features.py       # expression + head pose features
│   ├── hand_features.py       # hand-to-face geometry
│   └── normalization.py       # scale-invariant helpers
├── poses/
│   ├── base.py                # PoseRule interface
│   ├── registry.py            # auto-register pose rules
│   └── *.py                   # one file per pose
├── emotions/
│   └── simple_emotions.py     # rule-based emotion buckets
├── memes/
│   ├── loader.py              # load meme packs
│   ├── selector.py            # pose + emotion → meme
│   └── packs/
│       └── <animal>/<pose>/
├── ui/
│   └── display.py             # render webcam + meme
├── config/
│   ├── thresholds.py
│   └── settings.py
└── utils/
    └── smoothing.py           # temporal smoothing / debouncing

---

POSE SYSTEM DESIGN

Each pose is a semantic “meme pose”, not a skeletal pose.
Poses are orthogonal to emotions.
Pose detection is rule-based and interpretable.

Pose interface:
class PoseRule:
    name: str
    priority: int

    def matches(self, face_features, hand_features) -> float:
        """
        Returns confidence in [0, 1]
        """

Only one pose may be active at a time.
Highest confidence pose wins.
Pose must be stable for N frames before switching.

---

Example POSE SET

Implement the following poses as first-class PoseRule objects.

Each pose must:
- Normalize distances by face size
- Work across camera distance
- Tolerate partial occlusion
- Degrade gracefully

1) thinking
- Finger or knuckle near chin or lips
- Optional head tilt back
- Neutral or slight smile
Vibe: contemplative / plotting

2) side_eye
- Head forward
- Eyes rotated strongly left or right
- Mouth neutral
Vibe: skeptical / suspicious

3) unimpressed
- Minimal facial movement
- Mouth flat or slightly down
- Eyelids partially lowered
Vibe: deadpan / disappointed

4) smug
- Asymmetrical smile
- Slight head tilt
- Eyes narrowed OR brow relaxed
- Optional hands clasped
Vibe: self-satisfied

5) delighted
- Symmetrical smile
- Eyes wide or softly squinted
- Relaxed brows
Vibe: innocent joy

6) nerd
- Slight forward head posture
- Focused or wide-eyed gaze
- Small, eager smile
Vibe: dorky / over-eager

7) confused
- Head tilt left or right
- Uneven brow raise
- Mouth slightly open or pursed
Vibe: “???”

8) shocked
- Jaw open beyond threshold
- Brows raised
- Eyes wide
- Optional hands near cheeks
Vibe: disbelief / jumpscare

9) facepalm
- Palm or fingers near forehead or eyes
- Head angled down
- Eyes closed or squinting
Vibe: embarrassment / cringe

10) judging
- Head slightly turned
- Eyes locked sideways
- Mouth compressed
- Brow slightly lowered
Vibe: silent condemnation

11) scheming
- Hands clasped or close together
- Grin + brow lowered
- Head slightly forward
Vibe: plotting / mischief

12) zen
- Eyes closed
- Relaxed facial muscles
- Minimal movement
Vibe: calm / enlightenment

Please refer to the `examples` directory for required pose set + emotion support required.

---

EMOTION SYSTEM
- Use Face Landmarker blendshapes only (no external ML)
- Bucket emotions into:
  - happy
  - sad
  - surprised
  - angry
  - disgusted
  - neutral
- Emotion logic must be separate from pose logic

---

MEME SELECTION RULE
Final meme selection:
animal_mode + pose + emotion → meme

Pose has higher priority than emotion.
If no pose matches, fall back to "sorry amigo you are too niche"

---

RUNTIME BEHAVIOR
- Use MediaPipe VIDEO mode
- Smooth pose/emotion signals over time
- Avoid meme flicker
- Always pick the largest detected face
- Prefer the hand closest to the face

---

CODE QUALITY REQUIREMENTS
- Clear docstrings
- Small, testable functions
- Logging hooks for pose confidence and emotion scores
- Prefer readability over cleverness
- No premature optimization

---

DO NOT IMPLEMENT YET
- CLIP retrieval
- Internet meme search
- Multi-face support
- Model training

---

DELIVERABLE
A clean, runnable MVP with:
- Correct architecture
- Well-factored pose rules
- Easy extension points

Prioritize clarity, correctness, and maintainability.
