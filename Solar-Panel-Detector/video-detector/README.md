# Solar Panel Webcam Detector

Real-time solar panel detection from webcam feed using YOLOv8.

## Quick Start

### 1. Setup Environment
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1  # Windows
source venv/bin/activate      # Linux/Mac
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Detector
```bash
# Basic usage (default camera, confidence 0.45)
python webcam_detect.py

# Custom confidence threshold
python webcam_detect.py --confidence 0.50

# Use different camera (if multiple available)
python webcam_detect.py --camera 1

# All options
python webcam_detect.py --confidence 0.50 --camera 0 --model ./detector.pt
```

## Controls
- **Q** - Quit application
- **S** - Save current frame with detections

## Features
✅ Real-time webcam processing  
✅ YOLOv8 solar panel detection  
✅ Confidence threshold adjustment  
✅ Bounding box visualization  
✅ Frame capture capability  
✅ Detection statistics display  

## Options
```
--confidence, -c    Confidence threshold (0-1, default 0.45)
--camera           Camera index (default 0)
--model            Path to model weights (default ./detector.pt)
```
