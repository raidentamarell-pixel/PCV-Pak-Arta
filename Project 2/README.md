# Stereo Camera Manual Point Measurement

This project calibrates a stereo camera pair, records side-by-side video, and
calculates 3D distances between manually selected points in recorded video. It
uses Python, OpenCV, and NumPy.

## Setup

Open the project folder in VS Code. In its PowerShell terminal, install the
dependencies:

```powershell
py -m pip install opencv-python numpy
```

Run the commands below from the `Stereo-cam` folder. Replace camera indices
with the indices for the lab cameras.

To identify indices visually, preview cameras one at a time:

```powershell
py "project 2\Stereo cam" camera-test --start-index 0 --end-index 5
```

Press any key to preview the next available index, or **Q** to exit. Note which
index shows the left view and which shows the right view.

## 1. Calibrate the stereo cameras

```powershell
py "project 2\Stereo cam" live-calibrate --left-index 1 --right-index 2 --width 640 --height 480 --pattern-cols 9 --pattern-rows 6 --square-size-cm 2.5
```

`pattern-cols` and `pattern-rows` are the numbers of inner chessboard corners.
Set `square-size-cm` to the measured side length of one chessboard square.
Both cameras are requested at `width` x `height` (default 640 x 480); use a
resolution supported by both cameras.
Capture at least eight varied chessboard poses with **Space**, then press
**Enter**. The command saves `stereo_calibration.npz` and
`rectification_check.png`.

The `calibrate` command can alternatively calibrate from paired chessboard
images in separate left and right folders. See
`py "project 2\Stereo cam" calibrate --help` for its arguments.

## 2. Record a side-by-side stereo video

```powershell
py "project 2\Stereo cam" record --calibration stereo_calibration.npz --left-index 1 --right-index 2 --output stereo_recording.mp4
```

The camera pair is requested at the calibrated resolution. The saved video
contains the left image followed by the right image. Press **Q** or **Esc** in
the preview window to stop. If a camera cannot provide the calibrated
resolution, configure the cameras to use matching calibrated resolutions.

## 3. Measure a recorded video

```powershell
py "project 2\Stereo cam" measure --calibration stereo_calibration.npz --video stereo_recording.mp4 --points-csv point_distances.csv
```

Video must be side-by-side and have the same camera resolution used during
calibration. Playback starts immediately. Press **Space** to pause, then
left-click points on the left image; each consecutive pair shows its 3D
distance in centimeters. Use **Right-click** or **U** to undo the last point,
**C** to clear all points, and **S** to append the distances to the CSV.
Press **Space** again to resume; selected points are cleared when playback
resumes so measurements stay tied to a single frame. **Q** or **Esc** exits.
The disparity window uses OpenCV's thermal-style **HOT** color map.

## Report and experimental results

Complete this section with results from your own lab recording before
submitting the repository. Do not use the example camera indices, resolution,
square size, or manual measurements as experimental results.

### Setup and calibration

- Camera model / lab setup:
- Left and right camera indices:
- Captured image resolution:
- Chessboard inner-corner pattern (columns x rows):
- Measured chessboard square size (cm):
- Number of valid stereo pairs:
- Left, right, and stereo calibration RMS (px):
- Estimated baseline (cm):

Describe how the chessboard was moved through different positions and angles.
Include `rectification_check.png`. Explain whether corresponding chessboard
corners lie on the same image rows; use the reported mean and maximum vertical
corner errors as evidence.

### Method

Each camera is calibrated for its intrinsic matrix and lens distortion. Stereo
calibration estimates the rotation and translation between cameras, then
rectification aligns corresponding points horizontally. The program computes
disparity with StereoSGBM and reprojects it to 3D using the rectification
matrix `Q`. With the chessboard square size entered in centimeters, the
reconstructed coordinates and point-to-point distances are in centimeters. For a
rectified stereo pair, depth follows the relationship `Z = f * B / d`, where
`f` is focal length, `B` is baseline, and `d` is disparity.

Describe the video frames selected for measurement and how points were placed.
Each consecutive point pair is reprojected to 3D and its distance is reported
in centimeters. Invalid stereo depth near a selected point can make that
segment unavailable.

### Manual comparison

Compare measured point-pair distances with a ruler or another manual method,
and attach `point_distances.csv`.

| Segment | Manual distance (cm) | Program distance (cm) | Absolute error (cm) |
| --- | ---: | ---: | ---: |
| P1-P2 | | | |
| P2-P3 | | | |

Discuss likely causes of error, such as calibration quality, camera
synchronization, texture, occlusion, point placement, and disparity noise.
Include the recorded side-by-side video and `rectification_check.png` with the
repository. If the video exceeds GitHub's file-size limit, use Git LFS.
