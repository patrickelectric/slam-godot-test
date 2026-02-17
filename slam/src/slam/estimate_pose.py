"""ArUco marker detection and camera pose estimation."""

import glob
import json
from pathlib import Path

import cv2
import numpy as np


ARUCO_DICT_TYPE = cv2.aruco.DICT_ARUCO_ORIGINAL


def load_calibration(calibration_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load camera matrix and distortion coefficients from calibration file."""
    with open(calibration_path) as f:
        cal = json.load(f)
    camera_matrix = np.array(cal["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(cal["dist_coeffs"], dtype=np.float64)
    return camera_matrix, dist_coeffs


def get_marker_corners_3d(center: dict, size_m: float) -> np.ndarray:
    """Compute 4 corner 3D points for an ArUco marker in world coordinates.

    The markers in the Godot scene are QuadMeshes in the XY plane facing +Z.
    OpenCV ArUco corner order: top-left, top-right, bottom-right, bottom-left
    when viewed from the front (+Z direction).

    In Godot world (Y-up), looking from +Z toward the marker:
      - top-left:     (cx - s/2, cy + s/2, cz)
      - top-right:    (cx + s/2, cy + s/2, cz)
      - bottom-right: (cx + s/2, cy - s/2, cz)
      - bottom-left:  (cx - s/2, cy - s/2, cz)
    """
    cx, cy, cz = center["x"], center["y"], center["z"]
    s = size_m / 2.0
    corners = np.array([
        [cx - s, cy + s, cz],
        [cx + s, cy + s, cz],
        [cx + s, cy - s, cz],
        [cx - s, cy - s, cz],
    ], dtype=np.float64)
    return corners


def estimate_camera_pose(
    corners_2d: np.ndarray,
    corners_3d: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate camera pose from 3D-2D correspondences.

    Returns:
        rvec: Rotation vector (world-to-camera).
        tvec: Translation vector (world-to-camera).
        cam_pos_world: Camera position in world coordinates.
    """
    success, rvec, tvec = cv2.solvePnP(
        corners_3d, corners_2d, camera_matrix, dist_coeffs
    )
    if not success:
        raise RuntimeError("solvePnP failed")

    R, _ = cv2.Rodrigues(rvec)
    cam_pos_world = (-R.T @ tvec).ravel()
    return rvec, tvec, cam_pos_world


def estimate_poses(
    screenshots_dir: str,
    calibration_path: str,
    error_threshold: float = 0.5,
) -> list[dict]:
    """Run pose estimation on all world screenshots.

    Args:
        screenshots_dir: Path to directory containing world_*.png and JSON files.
        calibration_path: Path to calibration JSON file.
        error_threshold: Maximum acceptable position error in meters.

    Returns:
        List of per-image result dictionaries.
    """
    camera_matrix, dist_coeffs = load_calibration(calibration_path)

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    pattern = str(Path(screenshots_dir) / "world_*.png")
    image_paths = sorted(glob.glob(pattern))

    if not image_paths:
        raise FileNotFoundError(f"No world images found matching {pattern}")

    print(f"\nProcessing {len(image_paths)} world images for pose estimation...")
    print(f"  Error threshold: {error_threshold:.3f} m")
    print()

    results = []

    for path in image_paths:
        stem = Path(path).stem
        img = cv2.imread(path)
        if img is None:
            print(f"  WARNING: Could not read {path}, skipping")
            continue

        # Detect ArUco markers
        corners, ids, _ = detector.detectMarkers(img)

        if ids is None or len(ids) == 0:
            print(f"  {stem}: No ArUco markers detected")
            results.append({"image": stem, "markers_detected": 0, "error": None, "passed": False})
            continue

        # Load tag positions from JSON
        tags_path = Path(screenshots_dir) / f"{stem}_tags.json"
        with open(tags_path) as f:
            tags_data = json.load(f)

        tag_lookup = {t["id"]: t for t in tags_data["tags"]}

        # Collect 3D-2D correspondences from all detected markers
        all_corners_2d = []
        all_corners_3d = []
        detected_ids = []

        for i, marker_id in enumerate(ids.ravel()):
            marker_id = int(marker_id)
            if marker_id not in tag_lookup:
                print(f"    WARNING: Detected marker ID {marker_id} not in tags.json, skipping")
                continue

            tag = tag_lookup[marker_id]
            corners_3d = get_marker_corners_3d(tag["position"], tag["size_m"])
            corners_2d = corners[i].reshape(-1, 2)

            all_corners_3d.append(corners_3d)
            all_corners_2d.append(corners_2d)
            detected_ids.append(marker_id)

        if not detected_ids:
            print(f"  {stem}: Detected markers not in tags.json")
            results.append({"image": stem, "markers_detected": 0, "error": None, "passed": False})
            continue

        all_corners_3d = np.vstack(all_corners_3d)
        all_corners_2d = np.vstack(all_corners_2d)

        # Estimate camera pose
        rvec, tvec, cam_pos_world = estimate_camera_pose(
            all_corners_2d, all_corners_3d, camera_matrix, dist_coeffs
        )

        # The solvePnP result gives camera position in the object frame.
        # The object frame uses Godot world coordinates (Y-up, -Z forward).
        # solvePnP's camera frame is OpenCV convention (Y-down, Z-forward).
        # cam_pos_world = -R^T * t gives the camera origin in object/world frame,
        # but the axes are in the Godot world frame already.
        # However, because the OpenCV camera convention flips Y and Z relative
        # to Godot's camera, the recovered position needs axis correction.
        #
        # Godot camera at identity: looks -Z, Y-up
        # OpenCV camera at identity: looks +Z, Y-down
        # So: cv_cam = diag(1,-1,-1) * godot_cam
        #
        # The recovered cam_pos_world is already in the world frame (Godot),
        # so no further conversion needed for the position vector.

        # Load ground truth
        source_path = Path(screenshots_dir) / f"{stem}_source.json"
        with open(source_path) as f:
            source = json.load(f)

        gt_pos = np.array([
            source["position"]["x"],
            source["position"]["y"],
            source["position"]["z"],
        ])

        error = float(np.linalg.norm(cam_pos_world - gt_pos))
        passed = error <= error_threshold

        result = {
            "image": stem,
            "markers_detected": len(detected_ids),
            "marker_ids": detected_ids,
            "estimated_position": cam_pos_world.tolist(),
            "ground_truth_position": gt_pos.tolist(),
            "error_m": error,
            "passed": passed,
        }
        results.append(result)

        status = "PASS" if passed else "FAIL"
        print(f"  {stem}: [{status}]")
        print(f"    Markers detected: {detected_ids}")
        print(f"    Estimated:    ({cam_pos_world[0]:+.4f}, {cam_pos_world[1]:+.4f}, {cam_pos_world[2]:+.4f})")
        print(f"    Ground truth: ({gt_pos[0]:+.4f}, {gt_pos[1]:+.4f}, {gt_pos[2]:+.4f})")
        print(f"    Error: {error:.4f} m")
        print()

    return results
