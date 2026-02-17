"""Main entry point: runs calibration then ArUco pose estimation."""

import argparse
import sys
from pathlib import Path

from slam.calibrate import calibrate
from slam.estimate_pose import estimate_poses


def main():
    parser = argparse.ArgumentParser(
        description="Camera calibration and ArUco-based pose estimation"
    )
    parser.add_argument(
        "--screenshots-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[3] / "sim" / "simple" / "screenshots"),
        help="Path to the screenshots directory (default: auto-detected from project layout)",
    )
    parser.add_argument(
        "--calibration-output",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "calibration.json"),
        help="Path for the calibration output file (default: slam/calibration.json)",
    )
    parser.add_argument(
        "--error-threshold",
        type=float,
        default=0.15,
        help="Maximum acceptable position error in meters (default: 0.15)",
    )
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help="Skip calibration step and use existing calibration file",
    )
    parser.add_argument(
        "--generate-png",
        action="store_true",
        help="Save annotated result images with pose estimation overlay",
    )
    args = parser.parse_args()

    screenshots_dir = args.screenshots_dir
    calibration_path = args.calibration_output
    error_threshold = args.error_threshold

    print("=" * 60)
    print("SLAM Pipeline: Calibration + Pose Estimation")
    print("=" * 60)
    print(f"  Screenshots dir:    {screenshots_dir}")
    print(f"  Calibration output: {calibration_path}")
    print(f"  Error threshold:    {error_threshold} m")
    print()

    # Step 1: Camera Calibration
    if not args.skip_calibration:
        print("-" * 60)
        print("Step 1: Camera Calibration (chessboard)")
        print("-" * 60)
        calibrate(screenshots_dir, calibration_path)
    else:
        if not Path(calibration_path).exists():
            print(f"ERROR: Calibration file not found at {calibration_path}")
            print("Run without --skip-calibration first.")
            sys.exit(1)
        print("Skipping calibration (using existing file)")

    # Step 2: Pose Estimation
    print()
    print("-" * 60)
    print("Step 2: ArUco Pose Estimation")
    print("-" * 60)
    results = estimate_poses(
        screenshots_dir, calibration_path, error_threshold,
        generate_png=args.generate_png,
    )

    # Summary
    print("=" * 60)
    print("Summary")
    print("=" * 60)

    total = len(results)
    passed = sum(1 for r in results if r.get("passed", False))
    failed = total - passed
    errors = [r["error_m"] for r in results if r.get("error_m") is not None]

    if errors:
        avg_error = sum(errors) / len(errors)
        max_error = max(errors)
        print(f"  Images processed: {total}")
        print(f"  Passed: {passed}/{total}")
        print(f"  Failed: {failed}/{total}")
        print(f"  Average error: {avg_error:.4f} m")
        print(f"  Max error:     {max_error:.4f} m")
    else:
        print(f"  Images processed: {total}")
        print(f"  No pose estimates were produced.")

    print()
    if failed > 0:
        print("RESULT: FAIL")
        sys.exit(1)
    else:
        print("RESULT: PASS")
        sys.exit(0)


if __name__ == "__main__":
    main()
