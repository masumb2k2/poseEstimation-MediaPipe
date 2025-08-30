# Pose Detection & Video Saving with OpenCV + MediaPipe

Detect human poses in a video, display in real-time, and save the annotated output as an MP4.

---

##  Features
- Real-time pose detection with **MediaPipe Pose** (BlazePose).
- Landmark visualization using **OpenCV** drawing utilities.
- Display annotated frames with FPS counter in a window.
- Save annotated video using **MP4** format (`mp4v` codec), preserving input resolution and frame rate.

---

##  Getting Started

### Prerequisites

Install the required Python libraries:

```bash
pip install opencv-python mediapipe
