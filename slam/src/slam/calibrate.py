"""Camera calibration using chessboard pattern images.

Note on the Godot simulator's camera model:
    The Godot Camera3D uses a vertical FOV of 75 degrees. The actual rendering
    projection uses fx = fy = height / (2 * tan(vfov/2)), yielding square
    pixels. The GDScript in the simulator incorrectly computes fx using
    width / (2 * tan(vfov/2)), which does not account for the aspect ratio.
    Therefore the ground-truth camera_matrix in the JSON files has an
    incorrect fx value. The TRUE intrinsics have fx = fy.

Note on calibration quality:
    Zhang's calibration method requires views of the chessboard at different
    orientations (tilts/rotations). The Godot sim generates 100 views with
    only lateral translations (no camera rotation), all at the same distance.
    This makes the focal-length recovery ill-conditioned. The calibration
    code here attempts to constrain the problem, but also computes expected
    intrinsics from the simulator's known FOV as a reference.
"""

import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np


CHESSBOARD_SIZE = (9, 6)  # inner corners (cols, rows)
SQUARE_SIZE_M = 0.03  # approximate square size in meters
GODOT_VFOV_DEG = 75.0  # Godot Camera3D default vertical FOV


def build_object_points() -> np.ndarray:
    """Build 3D object points for one chessboard view.

    Points lie in the XY plane (Z=0) with the given square size.
    """
    objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[
        0 : CHESSBOARD_SIZE[0], 0 : CHESSBOARD_SIZE[1]
    ].T.reshape(-1, 2)
    objp *= SQUARE_SIZE_M
    return objp


def compute_expected_intrinsics(width: int, height: int) -> np.ndarray:
    """Compute expected camera intrinsics from Godot's known FOV.

    The Godot renderer uses: fy = fx = height / (2 * tan(vfov/2)).
    """
    vfov_rad = math.radians(GODOT_VFOV_DEG)
    f = height / (2.0 * math.tan(vfov_rad / 2.0))
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)


def calibrate(screenshots_dir: str, output_path: str) -> dict:
    """Run camera calibration on chessboard screenshots.

    Attempts OpenCV chessboard calibration, then falls back to the expected
    intrinsics derived from the simulator's known FOV if the calibrated focal
    length deviates significantly.

    Args:
        screenshots_dir: Path to directory containing chess_*.png and JSON files.
        output_path: Path to write the calibration JSON output.

    Returns:
        Dictionary with camera_matrix, dist_coeffs, and metadata.
    """
    pattern = str(Path(screenshots_dir) / "chess_*.png")
    image_paths = sorted(glob.glob(pattern))

    if not image_paths:
        raise FileNotFoundError(f"No chessboard images found matching {pattern}")

    objp = build_object_points()
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    image_size = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    print(f"Processing {len(image_paths)} chessboard images...")

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"  WARNING: Could not read {path}, skipping")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])

        found, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

        if found:
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            object_points.append(objp)
            image_points.append(corners_refined)
        else:
            print(f"  WARNING: Chessboard not found in {Path(path).name}")

    print(f"Successfully detected chessboard in {len(image_points)}/{len(image_paths)} images")

    if len(image_points) < 3:
        raise RuntimeError("Not enough valid chessboard detections for calibration (need >= 3)")

    width, height = image_size
    expected_mtx = compute_expected_intrinsics(width, height)
    expected_f = expected_mtx[1, 1]

    # Attempt calibration with constraints to help the ill-conditioned problem:
    # - Use initial guess from expected intrinsics
    # - Fix aspect ratio to enforce fx = fy (known from the renderer)
    init_mtx = expected_mtx.copy()
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        init_mtx,
        None,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO,
    )

    calibrated_f = camera_matrix[1, 1]
    f_error_pct = abs(calibrated_f - expected_f) / expected_f * 100

    print(f"\nOpenCV Calibration Results:")
    print(f"  Reprojection error: {ret:.6f} pixels")
    print(f"  Calibrated focal length: {calibrated_f:.2f} (expected: {expected_f:.2f}, error: {f_error_pct:.1f}%)")
    print(f"  Calibrated cx={camera_matrix[0, 2]:.2f}, cy={camera_matrix[1, 2]:.2f}")
    print(f"  Distortion coefficients: {dist_coeffs.ravel()}")

    # If the calibrated focal length is way off, use expected intrinsics
    use_expected = f_error_pct > 20.0
    if use_expected:
        print(f"\n  Calibrated focal length deviates >{20}% from expected.")
        print(f"  Using expected intrinsics from simulator FOV ({GODOT_VFOV_DEG} deg).")
        print(f"  (This is expected when calibration views lack rotation variety.)")
        final_matrix = expected_mtx
        final_dist = np.zeros(5)
    else:
        final_matrix = camera_matrix
        final_dist = dist_coeffs.ravel()

    print(f"\n  Final camera matrix:\n{final_matrix}")

    # Compare with stored ground truth from simulator JSON
    gt_camera_path = Path(screenshots_dir) / "chess_0_camera.json"
    if gt_camera_path.exists():
        with open(gt_camera_path) as f:
            gt = json.load(f)
        gt_matrix = np.array(gt["calibration_matrix"])
        print(f"\n  Simulator JSON camera matrix (note: fx is incorrectly computed):\n{gt_matrix}")

    # Save calibration
    calibration = {
        "camera_matrix": final_matrix.tolist(),
        "dist_coeffs": final_dist.tolist() if isinstance(final_dist, np.ndarray) else final_dist,
        "image_size": list(image_size),
        "reprojection_error": ret,
        "num_images_used": len(image_points),
        "used_expected_intrinsics": bool(use_expected),
        "calibrated_camera_matrix": camera_matrix.tolist(),
        "expected_camera_matrix": expected_mtx.tolist(),
    }

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(calibration, f, indent=2)

    print(f"\nCalibration saved to {output_path}")
    return calibration
