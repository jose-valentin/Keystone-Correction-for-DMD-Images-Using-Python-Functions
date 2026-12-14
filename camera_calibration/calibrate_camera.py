"""Camera lens calibration from photos of a ChArUco board shown on a screen.

Step 1: make_board_image() writes charuco_board.png. Show it fullscreen on a monitor.
Step 2: take 15 to 25 photos of the screen from different angles and distances.
Step 3: calibrate_from_folder("folder_with_photos") finds the board in each photo and
        solves for the camera matrix and lens distortion.

The physical size of the squares does not matter for the camera matrix, only that the
screen is flat and the pattern is sharp. All photos must come from the same camera at
the same zoom, resolution and focus mode.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

SQUARES_X = 12
SQUARES_Y = 7
SQUARE_PX = 140
MARKER_PX = 105
DICTIONARY = cv2.aruco.DICT_4X4_50


def make_board():
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), float(SQUARE_PX), float(MARKER_PX), dictionary)


def make_board_image(width=1920, height=1080):
    """White screen with the board centered. Use your monitor's real resolution if it differs."""
    board = make_board()
    board_w = SQUARES_X * SQUARE_PX
    board_h = SQUARES_Y * SQUARE_PX
    board_image = board.generateImage((board_w, board_h), marginSize=0, borderBits=1)
    canvas = np.full((height, width), 255, dtype=np.uint8)
    x = (width - board_w) // 2
    y = (height - board_h) // 2
    canvas[y:y + board_h, x:x + board_w] = board_image
    return canvas


def find_board_in_photo(photo, detector):
    """Find the markers first and throw away false ones (ids the board does not have, or an
    id seen twice), because a couple of false markers make the board detection fail."""
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) if photo.ndim == 3 else photo
    marker_count = (SQUARES_X * SQUARES_Y) // 2
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    marker_detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    marker_corners, marker_ids, trash = marker_detector.detectMarkers(gray)
    if marker_ids is None:
        return None, None
    ids = marker_ids.flatten()
    kept_corners = []
    kept_ids = []
    for corners, marker_id in zip(marker_corners, ids):
        if marker_id >= marker_count:
            continue
        if int((ids == marker_id).sum()) > 1:
            continue
        kept_corners.append(corners)
        kept_ids.append([marker_id])
    if len(kept_ids) < 4:
        return None, None
    charuco_corners, charuco_ids, trash1, trash2 = detector.detectBoard(
        gray, markerCorners=kept_corners, markerIds=np.array(kept_ids, dtype=np.int32))
    return charuco_corners, charuco_ids


def calibrate_from_folder(folder, max_side=4000):
    board = make_board()
    detector = cv2.aruco.CharucoDetector(board)
    paths = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        paths.extend(glob.glob(os.path.join(folder, pattern)))
    paths = sorted(set(paths))

    object_points = []
    image_points = []
    used = []
    skipped = []
    image_size = None
    scale = 1.0
    for path in paths:
        photo = cv2.imread(path)
        if photo is None:
            skipped.append((os.path.basename(path), "could not read"))
            continue
        height, width = photo.shape[:2]
        if image_size is None:
            scale = min(1.0, max_side / max(height, width))
            image_size = (int(round(width * scale)), int(round(height * scale)))
        if scale < 1.0:
            photo = cv2.resize(photo, image_size, interpolation=cv2.INTER_AREA)
        if (photo.shape[1], photo.shape[0]) != image_size:
            skipped.append((os.path.basename(path), "different size from the first photo"))
            continue
        corners, ids = find_board_in_photo(photo, detector)
        if ids is None or len(ids) < 12:
            skipped.append((os.path.basename(path), "board not found well enough"))
            continue
        obj, img = board.matchImagePoints(corners, ids)
        object_points.append(obj)
        image_points.append(img)
        used.append(os.path.basename(path))

    if len(used) < 8:
        return {"ok": False, "used": used, "skipped": skipped,
                "message": "only %d usable photos, need at least 8 (15 to 25 is better)" % len(used)}

    # Two radial distortion terms only. On 27 real phone photos the full model (adding k3 and
    # tangential terms) was no better (0.74 vs 0.75 px) and gave a wild k3, so the simpler one is used.
    flags = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    error, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None, flags=flags)

    # Per-photo error, so one bad photo can be spotted and removed.
    per_photo = []
    for i in range(len(used)):
        projected, trash = cv2.projectPoints(object_points[i], rvecs[i], tvecs[i], matrix, distortion)
        diff = projected.reshape(-1, 2) - image_points[i].reshape(-1, 2)
        per_photo.append(float(np.sqrt((diff ** 2).sum(axis=1)).mean()))

    full_size_matrix = matrix.copy()
    if scale < 1.0:
        full_size_matrix[0, :] = full_size_matrix[0, :] / scale
        full_size_matrix[1, :] = full_size_matrix[1, :] / scale
        full_size_matrix[2, 2] = 1.0
    return {
        "ok": True,
        "photos_used": len(used),
        "reprojection_error_px": float(error),
        "camera_matrix_at_calibration_size": matrix.tolist(),
        "camera_matrix_full_size": full_size_matrix.tolist(),
        "calibration_image_size": list(image_size),
        "distortion": distortion.flatten().tolist(),
        "per_photo_error_px": dict(zip(used, per_photo)),
        "skipped": skipped,
    }


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "board":
        cv2.imwrite("charuco_board.png", make_board_image())
        print("wrote charuco_board.png")
    elif len(sys.argv) >= 3 and sys.argv[1] == "calibrate":
        result = calibrate_from_folder(sys.argv[2])
        with open("camera_calibration.json", "w") as handle:
            json.dump(result, handle, indent=2)
        print(json.dumps({key: value for key, value in result.items() if key != "per_photo_error_px"}, indent=2))
    else:
        print("usage: python calibrate_camera.py board")
        print("       python calibrate_camera.py calibrate <photo_folder>")
