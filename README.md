# Speed Detection using YOLOv8

This project detects and tracks vehicles in a video to estimate their speed.

## Requirements

- Python 3.8+
- Install dependencies: `pip install -r requirements.txt`

## Usage

1. Place your input video in the project directory (e.g., `highway.mp4`).
2. Run the script: `python speed_detection.py`
3. The output video with speed annotations will be saved as `speed_estimated_output.mp4`.

## Model

The project uses YOLOv8s model (`yolov8s.pt`) for object detection. If the model file is missing, it will be downloaded automatically by ultralytics.

## Notes

- Ensure the video is in the correct path as specified in the script.
- Adjust parameters in the script for different videos or accuracy.