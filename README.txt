TWO-VIEW CAMERA POSE ESTIMATION

Advanced Robotics project using Python, NumPy and OpenCV.
Inputs: two overlapping images and camera intrinsics in an NPZ file.
Output: relative rotation and translation direction, up to unknown scale.

Install: python -m pip install -r requirements.txt
Run: python poseEstimation.py image1.jpg image2.jpg calibration/calibration_filtered_iphone.npz

Use calibration from the camera that captured the images.
The final entry point is poseEstimation.py in the repository root.
Reports: docs/. Calibration files: calibration/.
Earlier scripts: experiments/ and archive/. Evaluation evidence: results/.
See README.md for the complete file guide and limitations.
