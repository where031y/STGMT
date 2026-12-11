"""Estimate a candidate MDMT homography from automatically matched road features."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys

import cv2
import numpy as np


DEFAULT_DATASET_ROOT = Path(r"F:\datasets new multi-object\MDMT")
DEFAULT_WORK_DIR = Path(__file__).resolve().parent / "mdmt_dataset_calibration"
RANSAC_THRESHOLD_PX = 3.0
RANSAC_MAX_ITERS = 5000
RANSAC_CONFIDENCE = 0.999
RANSAC_SEED = 0
SIFT_RATIO = 0.78
DEDUPLICATION_DISTANCE_PX = 4.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def make_mask(image: np.ndarray, polygons: list[list[list[int]]]) -> np.ndarray:
    if not polygons:
        raise ValueError("Each camera needs at least one road-region polygon.")
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.int32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError("Each ROI polygon must contain at least three [x, y] points.")
        height, width = mask.shape
        if (np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width)
                or np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height)):
            raise ValueError("An ROI polygon lies outside the image bounds.")
        cv2.fillPoly(mask, [points], 255)
    return mask


def detect_matches(
        image0: np.ndarray,
        image1: np.ndarray,
        roi0: list[list[list[int]]],
        roi1: list[list[list[int]]],
) -> tuple[list[cv2.KeyPoint], list[cv2.KeyPoint], list[cv2.DMatch], np.ndarray]:
    gray0 = cv2.cvtColor(image0, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray0, gray1 = clahe.apply(gray0), clahe.apply(gray1)
    mask0, mask1 = make_mask(image0, roi0), make_mask(image1, roi1)
    detector = cv2.SIFT_create(
        nfeatures=30000, contrastThreshold=0.008, edgeThreshold=10
    )
    keypoints0, descriptors0 = detector.detectAndCompute(gray0, mask0)
    keypoints1, descriptors1 = detector.detectAndCompute(gray1, mask1)
    if descriptors0 is None or descriptors1 is None:
        raise RuntimeError("SIFT found no usable features inside the road ROIs.")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptors1, descriptors0, k=2)
    matches = [first for first, second in pairs
               if first.distance < SIFT_RATIO * second.distance]
    if len(matches) < 8:
        raise RuntimeError(f"Only {len(matches)} candidate matches were found.")
    source = np.float32([keypoints1[item.queryIdx].pt for item in matches])
    target = np.float32([keypoints0[item.trainIdx].pt for item in matches])
    cv2.setRNGSeed(RANSAC_SEED)
    _, inlier_mask = cv2.findHomography(
        source.reshape(-1, 1, 2), target.reshape(-1, 1, 2),
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD_PX,
        maxIters=RANSAC_MAX_ITERS,
        confidence=RANSAC_CONFIDENCE,
    )
    if inlier_mask is None:
        raise RuntimeError("RANSAC did not produce a homography consensus.")
    return keypoints0, keypoints1, matches, inlier_mask.reshape(-1).astype(bool)


def select_distinct_inliers(
        keypoints0: list[cv2.KeyPoint],
        keypoints1: list[cv2.KeyPoint],
        matches: list[cv2.DMatch],
        inliers: np.ndarray,
) -> list[int]:
    candidates = np.flatnonzero(inliers).tolist()
    candidates.sort(key=lambda index: matches[index].distance)
    selected: list[int] = []
    for index in candidates:
        match = matches[index]
        source = np.asarray(keypoints1[match.queryIdx].pt)
        target = np.asarray(keypoints0[match.trainIdx].pt)
        duplicate = False
        for selected_index in selected:
            selected_match = matches[selected_index]
            selected_source = np.asarray(keypoints1[selected_match.queryIdx].pt)
            selected_target = np.asarray(keypoints0[selected_match.trainIdx].pt)
            if (np.linalg.norm(source - selected_source) < DEDUPLICATION_DISTANCE_PX
                    and np.linalg.norm(target - selected_target) < DEDUPLICATION_DISTANCE_PX):
                duplicate = True
                break
        if not duplicate:
            selected.append(index)
    return selected


def estimate_from_inliers(
        keypoints0: list[cv2.KeyPoint],
        keypoints1: list[cv2.KeyPoint],
        matches: list[cv2.DMatch],
        selected: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    if len(selected) < 8:
        raise RuntimeError(
            f"Only {len(selected)} distinct RANSAC inliers remain after deduplication."
        )
    source = np.float64([keypoints1[matches[index].queryIdx].pt for index in selected])
    target = np.float64([keypoints0[matches[index].trainIdx].pt for index in selected])
    matrix, _ = cv2.findHomography(
        source.reshape(-1, 1, 2), target.reshape(-1, 1, 2), method=0
    )
    if matrix is None or abs(matrix[2, 2]) < 1e-12:
        raise RuntimeError("Could not refine the camera-1-to-camera-0 matrix.")
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix /= matrix[2, 2]
    if not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix)) < 1e-12:
        raise RuntimeError("The estimated homography is singular or non-finite.")
    projected = cv2.perspectiveTransform(
        source.astype(np.float32).reshape(-1, 1, 2), matrix
    ).reshape(-1, 2)
    errors = np.linalg.norm(projected - target, axis=1)
    hull0 = cv2.contourArea(cv2.convexHull(target.astype(np.float32)))
    hull1 = cv2.contourArea(cv2.convexHull(source.astype(np.float32)))
    report = {
        "distinct_consensus_match_count": len(selected),
        "camera0_consensus_hull_area_px2": float(hull0),
        "camera1_consensus_hull_area_px2": float(hull1),
        "ransac_inlier_fit_residual_px": {
            "mean": float(errors.mean()),
            "median": float(np.median(errors)),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "max": float(errors.max()),
        },
        "independent_held_out_validation_performed": False,
        "status": "candidate_unvalidated",
    }
    return matrix, source, target, report


def write_visualizations(
        image0: np.ndarray,
        image1: np.ndarray,
        keypoints0: list[cv2.KeyPoint],
        keypoints1: list[cv2.KeyPoint],
        matches: list[cv2.DMatch],
        selected: list[int],
        matrix: np.ndarray,
        output_dir: Path,
) -> None:
    selected_matches = [matches[index] for index in selected]
    visualization = cv2.drawMatches(
        image1, keypoints1, image0, keypoints0, selected_matches, None,
        matchColor=(30, 220, 30),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    scale = min(1.0, 1920 / visualization.shape[1], 1080 / visualization.shape[0])
    if scale < 1.0:
        visualization = cv2.resize(
            visualization, None, fx=scale, fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    cv2.imwrite(str(output_dir / "automatic_feature_matches.png"), visualization)

    warped = cv2.warpPerspective(
        image1, matrix, (image0.shape[1], image0.shape[0])
    )
    overlay = cv2.addWeighted(image0, 0.5, warped, 0.5, 0.0)
    cv2.imwrite(str(output_dir / "warped_ground_overlay.png"), overlay)


def calibrate(args: argparse.Namespace) -> None:
    dataset_root = args.dataset_root.expanduser().resolve()
    work_dir = args.work_dir.expanduser().resolve()
    output_dir = work_dir / args.split / args.sequence / "auto_feature_calibration"
    output_dir.mkdir(parents=True, exist_ok=True)
    sequence_id = args.sequence[len("sequence"):]
    image0_path = dataset_root / args.split / "1" / f"{sequence_id}-1" / args.frame_name
    image1_path = dataset_root / args.split / "2" / f"{sequence_id}-2" / args.frame_name
    image0, image1 = read_image(image0_path), read_image(image1_path)
    if image0.shape != image1.shape:
        raise ValueError("Synchronized camera images must have the same dimensions.")

    roi_path = args.roi_json.expanduser().resolve()
    roi_data = json.loads(roi_path.read_text(encoding="utf-8"))
    roi0, roi1 = roi_data["camera0_road_polygons"], roi_data["camera1_road_polygons"]
    keypoints0, keypoints1, matches, inliers = detect_matches(
        image0, image1, roi0, roi1
    )
    selected = select_distinct_inliers(keypoints0, keypoints1, matches, inliers)
    matrix, source, target, report = estimate_from_inliers(
        keypoints0, keypoints1, matches, selected
    )

    match_rows = []
    selected_set = set(selected)
    for index, match in enumerate(matches):
        point0 = keypoints0[match.trainIdx].pt
        point1 = keypoints1[match.queryIdx].pt
        match_rows.append({
            "match_id": f"M{index + 1:04d}",
            "camera0_x": f"{point0[0]:.3f}",
            "camera0_y": f"{point0[1]:.3f}",
            "camera1_x": f"{point1[0]:.3f}",
            "camera1_y": f"{point1[1]:.3f}",
            "descriptor_distance": f"{match.distance:.6f}",
            "ransac_inlier": str(bool(inliers[index])).lower(),
            "used_in_final_matrix": str(index in selected_set).lower(),
        })
    csv_path = output_dir / "automatic_feature_matches.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(match_rows[0]))
        writer.writeheader()
        writer.writerows(match_rows)

    correspondence_path = output_dir / "selected_consensus_correspondences.csv"
    with correspondence_path.open("w", newline="", encoding="utf-8") as stream:
        fields = (
            "point_id", "camera0_x", "camera0_y", "camera1_x", "camera1_y",
            "descriptor_distance", "selection",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for point_number, match_index in enumerate(selected, start=1):
            match = matches[match_index]
            point0 = keypoints0[match.trainIdx].pt
            point1 = keypoints1[match.queryIdx].pt
            writer.writerow({
                "point_id": f"M{point_number:03d}",
                "camera0_x": f"{point0[0]:.3f}",
                "camera0_y": f"{point0[1]:.3f}",
                "camera1_x": f"{point1[0]:.3f}",
                "camera1_y": f"{point1[1]:.3f}",
                "descriptor_distance": f"{match.distance:.6f}",
                "selection": "automatic RANSAC consensus, not independent validation",
            })

    report.update({
        "protocol": "MDMT automatic road-feature homography candidate 1.0",
        "sequence": args.sequence,
        "split": args.split,
        "frame_name": args.frame_name,
        "matrix_name": "H_1to0",
        "direction": "camera 1 source pixels to camera 0 reference pixels",
        "matrix": matrix.tolist(),
        "normalization": "H[2,2] = 1",
        "method": {
            "feature_detector": "SIFT",
            "contrast_enhancement": "CLAHE, clipLimit=2.0, tileGridSize=8x8",
            "descriptor_matcher": "Brute-force L2, one-way Lowe ratio test",
            "lowe_ratio": SIFT_RATIO,
            "ransac_threshold_px": RANSAC_THRESHOLD_PX,
            "ransac_max_iterations": RANSAC_MAX_ITERS,
            "ransac_confidence": RANSAC_CONFIDENCE,
            "opencv_rng_seed": RANSAC_SEED,
            "deduplication_distance_px": DEDUPLICATION_DISTANCE_PX,
        },
        "feature_counts": {
            "camera0_keypoints": len(keypoints0),
            "camera1_keypoints": len(keypoints1),
            "ratio_test_matches": len(matches),
            "ransac_inliers_before_deduplication": int(inliers.sum()),
        },
        "region_of_interest": roi_data,
        "inputs": {
            "camera0_image": str(image0_path.relative_to(dataset_root)),
            "camera1_image": str(image1_path.relative_to(dataset_root)),
            "camera0_image_sha256": sha256(image0_path),
            "camera1_image_sha256": sha256(image1_path),
            "roi_json": str(roi_path),
            "roi_json_sha256": sha256(roi_path),
            "match_csv": csv_path.name,
            "match_csv_sha256": sha256(csv_path),
            "selected_correspondences_csv": correspondence_path.name,
            "selected_correspondences_csv_sha256": sha256(correspondence_path),
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
        "limitations": [
            "The reported reprojection residual is measured on RANSAC consensus matches used to fit the matrix.",
            "No independent held-out validation was performed.",
            "The ROI polygons are sequence-specific and should be checked against the road surface.",
            "This frame-pair candidate does not establish temporal validity across the sequence.",
        ],
    })
    matrix_path = output_dir / "H_1to0.npy"
    np.save(matrix_path, matrix)
    (output_dir / "H_1to0.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    fragment = {
        args.sequence: {"homography": [np.eye(3).tolist(), matrix.tolist()]}
    }
    (output_dir / "candidate_metainfo_fragment.json").write_text(
        json.dumps(fragment, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_visualizations(
        image0, image1, keypoints0, keypoints1, matches, selected, matrix,
        output_dir,
    )
    print(f"Candidate matrix: {output_dir / 'H_1to0.json'}")
    print(f"Distinct feature matches used: {len(selected)}")
    print(f"RANSAC inliers before deduplication: {int(inliers.sum())}")
    print(
        "Fit residual mean/median/max: "
        f"{report['ransac_inlier_fit_residual_px']['mean']:.3f}/"
        f"{report['ransac_inlier_fit_residual_px']['median']:.3f}/"
        f"{report['ransac_inlier_fit_residual_px']['max']:.3f} px"
    )
    print("Status: candidate only, independent validation not performed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--split", required=True, choices=("train", "test", "val"))
    parser.add_argument("--sequence", required=True,
                        help="For example, sequence23")
    parser.add_argument("--frame-name", required=True,
                        help="Synchronized filename present in both camera folders")
    parser.add_argument("--roi-json", required=True, type=Path,
                        help="Camera road-region polygons in original-image pixels")
    args = parser.parse_args()
    if not args.sequence.startswith("sequence"):
        parser.error("--sequence must use a name such as sequence23.")
    if Path(args.frame_name).name != args.frame_name:
        parser.error("--frame-name must be a filename, not a path.")
    calibrate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
