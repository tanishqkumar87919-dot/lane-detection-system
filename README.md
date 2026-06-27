# Autonomous Vehicle Lane Detection System

A computer vision pipeline built with Python and OpenCV to detect and highlight road lane lines from video feeds. This project serves as a foundational component for autonomous vehicle navigation.

## Features

- **Robust Edge Detection**: Utilizes Gaussian Blur and Canny Edge Detection to filter noise and isolate sharp gradients.
- **Region of Interest Masking**: Intelligently crops the field of view to focus only on the road ahead.
- **Hough Line Transform**: Extracts mathematical line segments from the edge-detected imagery.
- **Lane Extrapolation**: Averages and extrapolates the detected segments to draw solid, continuous left and right lane boundaries.
- **Multi-Panel Visualization**: Includes a diagnostic mode (`--multi-panel`) that splits the video into a 2x2 grid showing the intermediate steps of the pipeline (Original, Edges, ROI + Hough, Final Result).

## Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd "lane detection system"
   ```
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

You can run the pipeline on either a video or a static image. 

**Standard Video Processing:**
```bash
python main.py --video solidWhiteRight.mp4 --output output.mp4
```

**Diagnostic Multi-Panel Processing:**
```bash
python main.py --video solidWhiteRight.mp4 --output output_diagnostic.mp4 --multi-panel
```

**Single Image Processing:**
```bash
python main.py --image test_image.jpg --output output.jpg
```

## Exploration

The project includes an `exploration.ipynb` Jupyter notebook that allows you to step through the pipeline visually frame-by-frame. 
```bash
jupyter notebook exploration.ipynb
```
