"""Display webcam feed and memes."""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional
import logging

from ..config.settings import DISPLAY_WIDTH, DISPLAY_HEIGHT, FALLBACK_MEME_MESSAGE, SHOW_LANDMARKS

logger = logging.getLogger(__name__)


class Display:
    """Display webcam feed and selected memes."""
    
    def __init__(
        self,
        width: int = DISPLAY_WIDTH,
        height: int = DISPLAY_HEIGHT,
        window_name: str = "MemeMirror"
    ):
        """Initialize display.
        
        Args:
            width: Display width
            height: Display height
            window_name: OpenCV window name
        """
        self.width = width
        self.height = height
        self.window_name = window_name
        self.current_meme: Optional[np.ndarray] = None
        self.current_meme_path: Optional[str] = None
        
    def update(
        self,
        frame: np.ndarray,
        meme_path: Optional[str] = None,
        pose: Optional[str] = None,
        emotion: Optional[str] = None,
        face_landmarks: Optional[list] = None,
        hand_landmarks: Optional[list] = None,
        body_landmarks: Optional[list] = None,
    ):
        """Update display with new frame and meme.
        
        Args:
            frame: Webcam frame (BGR)
            meme_path: Path to meme image or fallback message
            pose: Detected pose name
            emotion: Detected emotion name
            face_landmarks: Face landmark coordinates (normalized 0-1)
            hand_landmarks: List of hand landmark dicts with 'landmarks' and 'handedness'
            body_landmarks: Full-body pose landmarks (normalized 0-1), as list of (x, y, z)
        """
        # Load meme if path changed
        if meme_path and meme_path != self.current_meme_path:
            if meme_path == FALLBACK_MEME_MESSAGE:
                # Create text image for fallback
                self.current_meme = self._create_text_image(meme_path)
            else:
                # Load image
                meme_img = cv2.imread(meme_path)
                if meme_img is not None:
                    # Resize to fit display
                    meme_height = self.height // 2
                    meme_width = int(meme_img.shape[1] * meme_height / meme_img.shape[0])
                    self.current_meme = cv2.resize(meme_img, (meme_width, meme_height))
                else:
                    logger.warning(f"Failed to load meme: {meme_path}")
                    self.current_meme = self._create_text_image(FALLBACK_MEME_MESSAGE)
                    
            self.current_meme_path = meme_path
            
        # Create composite display
        display_frame = self._create_display(
            frame, pose, emotion, face_landmarks, hand_landmarks, body_landmarks
        )
        
        # Show frame
        cv2.imshow(self.window_name, display_frame)
        
    def _create_display(
        self,
        webcam_frame: np.ndarray,
        pose: Optional[str] = None,
        emotion: Optional[str] = None,
        face_landmarks: Optional[list] = None,
        hand_landmarks: Optional[list] = None,
        body_landmarks: Optional[list] = None,
    ) -> np.ndarray:
        """Create composite display with webcam and meme.
        
        Args:
            webcam_frame: Webcam frame
            pose: Detected pose name
            emotion: Detected emotion name
            face_landmarks: Face landmark coordinates (normalized 0-1)
            hand_landmarks: List of hand landmark dicts
            body_landmarks: Full-body pose landmarks, if available
            
        Returns:
            Composite display frame
        """
        # Draw landmarks on webcam frame before resizing (only in debug mode)
        if SHOW_LANDMARKS and (face_landmarks or hand_landmarks or body_landmarks):
            webcam_frame = self._draw_landmarks(
                webcam_frame, face_landmarks, hand_landmarks, body_landmarks
            )
        
        # Resize webcam frame to fit left half
        webcam_height = self.height
        webcam_width = self.width // 2
        webcam_resized = cv2.resize(webcam_frame, (webcam_width, webcam_height))
        
        # Create display canvas
        display = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Place webcam on left
        display[:, :webcam_width] = webcam_resized
        
        # Place meme on right (if available)
        if self.current_meme is not None:
            meme_h, meme_w = self.current_meme.shape[:2]
            # Center the meme vertically
            y_offset = (self.height - meme_h) // 2
            x_offset = webcam_width + (self.width - webcam_width - meme_w) // 2
            
            # Make sure meme fits
            if y_offset >= 0 and x_offset >= webcam_width and \
               y_offset + meme_h <= self.height and x_offset + meme_w <= self.width:
                display[y_offset:y_offset+meme_h, x_offset:x_offset+meme_w] = self.current_meme
            else:
                # Resize meme to fit if needed
                max_w = self.width - webcam_width - 20
                max_h = self.height - 20
                scale = min(max_w / meme_w, max_h / meme_h, 1.0)
                new_w = int(meme_w * scale)
                new_h = int(meme_h * scale)
                meme_resized = cv2.resize(self.current_meme, (new_w, new_h))
                y_offset = (self.height - new_h) // 2
                x_offset = webcam_width + (self.width - webcam_width - new_w) // 2
                display[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = meme_resized
        else:
            # Show placeholder text
            text = "No meme selected"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            text_x = webcam_width + (self.width - webcam_width - text_size[0]) // 2
            text_y = self.height // 2
            cv2.putText(
                display, text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
            )
        
        # Add pose and emotion overlay in top-right corner of full display
        self._draw_detection_overlay(display, pose, emotion)
            
        return display
    
    def _draw_detection_overlay(
        self,
        frame: np.ndarray,
        pose: Optional[str],
        emotion: Optional[str]
    ):
        """Draw pose and emotion detection info in top-right corner.
        
        Args:
            frame: Display frame to draw on
            pose: Detected pose name
            emotion: Detected emotion name
        """
        # Position in top-right corner with padding
        padding = 15
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        line_spacing = 30
        
        # Prepare text
        pose_text = f"Pose: {pose if pose else 'None'}"
        emotion_text = f"Emotion: {emotion if emotion else 'neutral'}"
        
        # Calculate text sizes
        (pose_w, pose_h), _ = cv2.getTextSize(pose_text, font, font_scale, thickness)
        (emotion_w, emotion_h), _ = cv2.getTextSize(emotion_text, font, font_scale, thickness)
        
        # Box dimensions
        box_width = max(pose_w, emotion_w) + 20
        box_height = pose_h + emotion_h + line_spacing + 20
        x = self.width - box_width - padding
        y = padding
        
        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x, y),
            (x + box_width, y + box_height),
            (0, 0, 0),
            -1
        )
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        
        # Draw border
        cv2.rectangle(
            frame,
            (x, y),
            (x + box_width, y + box_height),
            (255, 255, 255),
            2
        )
        
        # Draw pose text
        pose_color = (0, 255, 0) if pose else (128, 128, 128)
        text_y = y + pose_h + 15
        cv2.putText(
            frame, pose_text,
            (x + 10, text_y),
            font, font_scale, pose_color, thickness
        )
        
        # Draw emotion text
        emotion_color = (255, 200, 0)  # Orange/yellow
        text_y += line_spacing
        cv2.putText(
            frame, emotion_text,
        (x + 10, text_y),
            font, font_scale, emotion_color, thickness
        )
        
    def _create_text_image(self, text: str) -> np.ndarray:
        """Create an image with text.
        
        Args:
            text: Text to display
            
        Returns:
            Image array
        """
        # Create a simple text image
        img = np.zeros((200, 600, 3), dtype=np.uint8)
        
        # Split text into lines if needed
        words = text.split()
        lines = []
        current_line = []
        for word in words:
            test_line = " ".join(current_line + [word])
            text_size = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            if text_size[0] < 580:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(" ".join(current_line))
                current_line = [word]
        if current_line:
            lines.append(" ".join(current_line))
            
        # Draw text
        y_offset = 50
        for line in lines:
            text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            x = (600 - text_size[0]) // 2
            cv2.putText(
                img, line,
                (x, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )
            y_offset += 40
            
        return img
        
    def _draw_landmarks(
        self,
        frame: np.ndarray,
        face_landmarks: Optional[list],
        hand_landmarks: Optional[list],
        body_landmarks: Optional[list],
    ) -> np.ndarray:
        """Draw MediaPipe landmarks on frame.
        
        Args:
            frame: Webcam frame (BGR)
            face_landmarks: Face landmark coordinates (normalized 0-1)
            hand_landmarks: List of hand dicts with 'landmarks' and 'handedness'
            body_landmarks: Full-body pose landmarks (e.g., shoulders, elbows, wrists)
            
        Returns:
            Frame with landmarks drawn
        """
        h, w = frame.shape[:2]
        frame_copy = frame.copy()
        
        # Draw face landmarks
        if face_landmarks:
            # Draw key face landmarks (forehead, eyes, nose, mouth)
            key_face_indices = [
                10, 151,  # Forehead points
                33, 7, 163, 144, 145, 153,  # Left eye
                362, 382, 381, 380, 374, 373,  # Right eye
                1, 2, 5, 4,  # Nose
                13, 14,  # Mouth center
                61, 291,  # Mouth corners
            ]
            
            for idx in key_face_indices:
                if idx < len(face_landmarks):
                    x, y, z = face_landmarks[idx]
                    px, py = int(x * w), int(y * h)
                    cv2.circle(frame_copy, (px, py), 5, (0, 255, 255), -1)  # Yellow, larger
                    cv2.circle(frame_copy, (px, py), 5, (0, 0, 0), 1)  # Black border
            
            # Highlight forehead region (for facepalm detection)
            if len(face_landmarks) > 10:
                # Forehead points: 10, 151, 9, 107
                forehead_points = []
                for idx in [10, 151, 9, 107]:
                    if idx < len(face_landmarks):
                        x, y, z = face_landmarks[idx]
                        px, py = int(x * w), int(y * h)
                        forehead_points.append((px, py))
                
                if len(forehead_points) >= 3:
                    # Draw semi-transparent polygon
                    overlay = frame_copy.copy()
                    cv2.fillPoly(overlay, [np.array(forehead_points)], (255, 0, 255))  # Magenta
                    cv2.addWeighted(overlay, 0.3, frame_copy, 0.7, 0, frame_copy)  # More visible
                    # Also draw border
                    cv2.polylines(frame_copy, [np.array(forehead_points)], True, (255, 0, 255), 2)
        
        # Draw hand landmarks
        if hand_landmarks:
            # Hand landmark connections (MediaPipe hand structure)
            HAND_CONNECTIONS = [
                # Thumb
                (0, 1), (1, 2), (2, 3), (3, 4),
                # Index finger
                (0, 5), (5, 6), (6, 7), (7, 8),
                # Middle finger
                (0, 9), (9, 10), (10, 11), (11, 12),
                # Ring finger
                (0, 13), (13, 14), (14, 15), (15, 16),
                # Pinky
                (0, 17), (17, 18), (18, 19), (19, 20),
                # Palm
                (5, 9), (9, 13), (13, 17)
            ]
            
            for hand in hand_landmarks:
                landmarks = hand.get("landmarks", [])
                handedness = hand.get("handedness", "Unknown")
                
                if not landmarks:
                    continue
                
                # Color based on handedness
                if "Left" in handedness:
                    color = (0, 255, 0)  # Green for left
                else:
                    color = (255, 0, 0)  # Blue for right
                
                # Draw connections
                for start_idx, end_idx in HAND_CONNECTIONS:
                    if start_idx < len(landmarks) and end_idx < len(landmarks):
                        x1, y1, z1 = landmarks[start_idx]
                        x2, y2, z2 = landmarks[end_idx]
                        pt1 = (int(x1 * w), int(y1 * h))
                        pt2 = (int(x2 * w), int(y2 * h))
                        cv2.line(frame_copy, pt1, pt2, color, 3)  # Thicker lines
                
                # Draw landmarks as circles
                for i, (x, y, z) in enumerate(landmarks):
                    px, py = int(x * w), int(y * h)
                    # Make wrist (0) and fingertips (4, 8, 12, 16, 20) larger
                    radius = 8 if i in [0, 4, 8, 12, 16, 20] else 5
                    cv2.circle(frame_copy, (px, py), radius, color, -1)
                    cv2.circle(frame_copy, (px, py), radius, (255, 255, 255), 1)  # White border
                    
                    # Label fingertips
                    if i in [4, 8, 12, 16, 20]:
                        finger_names = {4: "T", 8: "I", 12: "M", 16: "R", 20: "P"}
                        cv2.putText(frame_copy, finger_names.get(i, ""), 
                                  (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 
                                  0.5, (255, 255, 255), 2)  # Larger, white text
        # Draw body pose landmarks (shoulders, elbows, wrists, etc.)
        if body_landmarks:
            # Simple skeleton using key joints from MediaPipe Pose:
            # 11: left_shoulder, 12: right_shoulder
            # 13: left_elbow,    14: right_elbow
            # 15: left_wrist,    16: right_wrist
            # 23: left_hip,      24: right_hip
            BODY_CONNECTIONS = [
                (11, 12),  # shoulders
                (11, 13), (13, 15),  # left arm
                (12, 14), (14, 16),  # right arm
                (11, 23), (12, 24),  # torso sides
                (23, 24),  # hips
            ]
            body_color = (255, 255, 0)  # Cyan-yellowish for body
            
            # Draw connections
            for start_idx, end_idx in BODY_CONNECTIONS:
                if start_idx < len(body_landmarks) and end_idx < len(body_landmarks):
                    x1, y1, _ = body_landmarks[start_idx]
                    x2, y2, _ = body_landmarks[end_idx]
                    pt1 = (int(x1 * w), int(y1 * h))
                    pt2 = (int(x2 * w), int(y2 * h))
                    cv2.line(frame_copy, pt1, pt2, body_color, 3)
            
            # Draw joints as circles (a subset to reduce clutter)
            key_body_indices = [11, 12, 13, 14, 15, 16, 23, 24]
            for idx in key_body_indices:
                if idx < len(body_landmarks):
                    x, y, _ = body_landmarks[idx]
                    px, py = int(x * w), int(y * h)
                    cv2.circle(frame_copy, (px, py), 6, body_color, -1)
                    cv2.circle(frame_copy, (px, py), 6, (0, 0, 0), 1)
        
        return frame_copy
        
    def close(self):
        """Close display window."""
        cv2.destroyAllWindows()


