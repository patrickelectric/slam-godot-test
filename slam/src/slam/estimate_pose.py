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


def draw_result_image(
    img: np.ndarray,
    corners,
    ids: np.ndarray,
    rvec: np.ndarray,
    cam_pos_world: np.ndarray,
    gt_pos: np.ndarray,
    error: float,
    passed: bool,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    output_path: str,
) -> None:
    """Draw detected markers and pose info on the image, then save it."""
    vis = img.copy()

    # Draw detected marker boundaries
    cv2.aruco.drawDetectedMarkers(vis, corners, ids)

    # Convert rvec to Euler angles (degrees)
    R, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        rx = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        ry = np.degrees(np.arctan2(-R[2, 0], sy))
        rz = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    else:
        rx = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
        ry = np.degrees(np.arctan2(-R[2, 0], sy))
        rz = 0.0

    # Build text lines
    status = "PASS" if passed else "FAIL"
    lines = [
        f"[{status}]  error: {error:.4f} m",
        f"pos:  ({cam_pos_world[0]:+.3f}, {cam_pos_world[1]:+.3f}, {cam_pos_world[2]:+.3f})",
        f"gt:   ({gt_pos[0]:+.3f}, {gt_pos[1]:+.3f}, {gt_pos[2]:+.3f})",
        f"rot:  ({rx:+.1f}, {ry:+.1f}, {rz:+.1f}) deg",
    ]

    # Draw text in the bottom-right corner
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    color = (0, 255, 0) if passed else (0, 0, 255)
    margin = 10
    line_height = 22
    h, w = vis.shape[:2]

    # Background rectangle
    max_text_w = max(cv2.getTextSize(l, font, scale, thickness)[0][0] for l in lines)
    rect_h = line_height * len(lines) + margin
    rect_w = max_text_w + 2 * margin
    cv2.rectangle(
        vis,
        (w - rect_w - margin, h - rect_h - margin),
        (w - margin, h - margin),
        (0, 0, 0),
        cv2.FILLED,
    )

    for i, line in enumerate(lines):
        y = h - rect_h - margin + margin + (i + 1) * line_height - 4
        x = w - rect_w - margin + margin
        cv2.putText(vis, line, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    cv2.imwrite(output_path, vis)


def estimate_poses(
    screenshots_dir: str,
    calibration_path: str,
    error_threshold: float = 0.5,
    generate_png: bool = False,
    png_output_dir: str | None = None,
) -> list[dict]:
    """Run pose estimation on all world screenshots.

    Args:
        screenshots_dir: Path to directory containing world_*.png and JSON files.
        calibration_path: Path to calibration JSON file.
        error_threshold: Maximum acceptable position error in meters.
        generate_png: If True, save annotated result images.
        png_output_dir: Directory for result PNGs (defaults to screenshots_dir).

    Returns:
        List of per-image result dictionaries.
    """
    camera_matrix, dist_coeffs = load_calibration(calibration_path)

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    pattern = str(Path(screenshots_dir) / "world_*.png")
    image_paths = sorted(
        p for p in glob.glob(pattern) if not p.endswith("_result.png")
    )

    if not image_paths:
        raise FileNotFoundError(f"No world images found matching {pattern}")

    if png_output_dir is None:
        png_output_dir = screenshots_dir
    Path(png_output_dir).mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing {len(image_paths)} world images for pose estimation...")
    print(f"  Error threshold: {error_threshold:.3f} m")
    if generate_png:
        print(f"  Saving result PNGs to: {png_output_dir}")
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

        if generate_png:
            out_path = str(Path(png_output_dir) / f"{stem}_result.png")
            draw_result_image(
                img, corners, ids, rvec, cam_pos_world, gt_pos,
                error, passed, camera_matrix, dist_coeffs, out_path,
            )
            print(f"    Saved: {out_path}")

        print()

    return results
