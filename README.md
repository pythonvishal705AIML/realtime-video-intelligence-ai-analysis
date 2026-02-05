# realtime-video-intelligence-ai-analysis

AI-powered video analytics system for real-time person detection, tracking, and demographic analysis (age, gender, emotion) using YOLO, DeepFace, and OpenCV.

## Features

- **Person Detection & Tracking** - Using YOLOv8 models
- **Age Detection** - Using Caffe deep learning models
- **Gender Classification** - Using custom YOLO models
- **Emotion Recognition** - Using DeepFace
- **Multi-Camera Support** - Process multiple RTSP streams simultaneously
- **Line Crossing Detection** - Track people entering/exiting zones
- **Demographics Export** - Save data to CSV files

## Tech Stack

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- DeepFace
- PyTorch

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python for_video.py
```

## License

MIT License
