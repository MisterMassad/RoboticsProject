# Two-View Camera Pose Estimation

Estimate the relative rotation and translation direction between two images of the same scene using camera calibration and classical computer vision. Developed as an Advanced Robotics course project.

## Pipeline

1. Resize images and scale the camera intrinsics.
2. Extract SIFT features and match descriptors with an adaptive ratio test and mutual-match checks.
3. Estimate an essential matrix with USAC_MAGSAC.
4. Recover relative camera pose and reject estimates with too few inliers.

The output is a 3 × 3 rotation matrix and a translation direction. Absolute distance cannot be recovered from these two monocular views alone. Distortion correction is not applied by the final script.

## Run the final submission

Use Python 3.10 or later in a virtual environment:

```bash
python -m pip install -r requirements.txt
python poseEstimation.py path/to/image1.jpg path/to/image2.jpg calibration/calibration_filtered_iphone.npz
```

Use calibration from the camera that captured your images. The NPZ file must contain a 3 × 3 matrix under `K`, or another detectable 3 × 3 entry. Supply your own image pair; the repository does not include a complete input dataset.

## Files

| Path | Purpose |
| --- | --- |
| `poseEstimation.py` | Final submitted SIFT pipeline and command-line entry point |
| `calibration/` | Original calibration files, including distinct camera variants |
| `docs/Robotics_Report.pdf` | Project report |
| `docs/Robotics_Presentation.pdf` | Project presentation |
| `docs/aruco-markers/` | Printable markers used for evaluation |
| `experiments/` | Earlier ORB/SIFT, calibration, video and evaluation scripts |
| `experiments/code-snapshot/` | Original separate Code snapshot |
| `results/` | Preserved CSV and spreadsheet evaluation evidence |
| `archive/` | Distinct legacy implementations and development backups |

Install `requirements-experiments.txt` for the optional plotting and spreadsheet tools. Experimental scripts retain their original assumptions and may require local paths or missing development modules; use the root entry point for the final submission.

## Scope and limitations

Matching depends on texture, overlap, lighting and camera motion. Low parallax, repeated patterns and blur can produce weak estimates. ArUco tools provide comparison measurements; markers are not required by the final pose-estimation pipeline.

The cleanup preserves distinct source versions, calibration data, reports and evaluation results. Identical copies, Python bytecode and an empty accidental file were removed.
