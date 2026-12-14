"""Projection corner detection, two modes.

1. MARKER MODE (most reliable): project make_marker_frame(), photograph it, and
   detect_markers() finds the 4 ArUco markers. Each marker has a known position in the
   projected image, so a homography from the marker corners gives the frame corners exactly,
   even if one marker is hidden, and with no guessing about which corner is which.

2. BLIND MODE (for photos of arbitrary content, no markers): find_screen_blind().
   Many candidate quads are generated (brightness sweeps + Canny edges, on gray and each
   color channel). Each candidate is scored by how strong the brightness step is along ALL
   FOUR of its sides (inside brighter than outside), and the weakest side decides. A quad
   that cuts through screen content has a weak side and loses. The winner is refined to
   sub-pixel accuracy by fitting a line to each side and intersecting the lines.

find_projection_corners() tries marker mode first and falls back to blind mode.
Corners are always returned top-left, top-right, bottom-right, bottom-left.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_PX = 252
MIN_AREA_FRACTION = 0.005
EDGE_RULE = True
EDGE_MARGIN = 0.012
MARKER_SCALES = (1.0, 2.0, 3.0)
ARUCO_TUNED = True
MIN_MARKERS = 3
MARKER_MARGIN = 80


@dataclass
class Detection:
    corners: object        # 4x2 float32 array (TL, TR, BR, BL) or None
    confidence: float      # 0 to 1, rough. Below about 0.25 means do not trust it.
    method: str            # "markers" or "blind"
    note: str = ""


def order_clockwise(points):
    pts = np.asarray(points, dtype=float).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]            # clockwise on screen (y points down)
    start = int(np.argmin(pts.sum(axis=1)))  # top-left has the smallest x + y
    return np.roll(pts, -start, axis=0).astype("float32")


# ---------------------------------------------------------------- marker mode

def marker_positions(width, height):
    s, m = MARKER_PX, MARKER_MARGIN
    return [(m, m), (width - m - s, m), (width - m - s, height - m - s), (m, height - m - s)]


def make_marker_frame(width=1920, height=1080):
    """White frame with one ArUco marker (ids 0 to 3) inset at each corner. Project this."""
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    gray = np.full((height, width), 255, dtype=np.uint8)
    for marker_id, (x, y) in enumerate(marker_positions(width, height)):
        gray[y:y + MARKER_PX, x:x + MARKER_PX] = cv2.aruco.generateImageMarker(dictionary, marker_id, MARKER_PX)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _detect_once(gray, scale):
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if ARUCO_TUNED:
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 43
        params.adaptiveThreshWinSizeStep = 8
        params.polygonalApproxAccuracyRate = 0.05
        params.minMarkerPerimeterRate = 0.01
        params.perspectiveRemovePixelPerCell = 8
        params.cornerRefinementWinSize = 3
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    found = {}
    for attempt in (gray, cv2.createCLAHE(3.0, (8, 8)).apply(gray)):
        found_corners, ids, trash = detector.detectMarkers(attempt)
        if ids is not None:
            for marker_corners, marker_id in zip(found_corners, ids.flatten()):
                if 0 <= marker_id <= 3 and marker_id not in found:
                    found[int(marker_id)] = marker_corners.reshape(4, 2) / scale
        if len(found) >= 3:
            break
    return found


def detect_markers(photo, width=1920, height=1080):
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) if photo.ndim == 3 else photo
    found = {}
    for scale in MARKER_SCALES:
        attempt = _detect_once(gray, scale)
        if len(attempt) > len(found):
            found = attempt
        if len(found) >= 4:
            break
    if len(found) < MIN_MARKERS:
        return Detection(None, 0.0, "markers", "found %d of 4 markers" % len(found))

    positions = marker_positions(width, height)
    pattern_points = []
    photo_points = []
    for marker_id, marker_corners in found.items():
        x, y = positions[marker_id]
        pattern_points.extend([(x, y), (x + MARKER_PX, y), (x + MARKER_PX, y + MARKER_PX), (x, y + MARKER_PX)])
        photo_points.extend(marker_corners.tolist())
    pattern_points = np.array(pattern_points, dtype="float32")
    photo_points = np.array(photo_points, dtype="float32")
    homography, trash = cv2.findHomography(pattern_points, photo_points, cv2.RANSAC, 3.0)
    if homography is None:
        return Detection(None, 0.0, "markers", "homography failed")

    frame = np.array([[[0, 0], [width, 0], [width, height], [0, height]]], dtype="float32")
    corners = cv2.perspectiveTransform(frame, homography).reshape(4, 2)
    projected = cv2.perspectiveTransform(pattern_points.reshape(1, -1, 2), homography).reshape(-1, 2)
    residual = float(np.sqrt(((projected - photo_points) ** 2).sum(axis=1)).mean())
    confidence = {2: 0.5, 3: 0.85, 4: 1.0}[len(found)]
    if residual > 2.0:
        confidence *= 0.5
    return Detection(corners.astype("float32"), confidence, "markers",
                     "%d markers, residual %.2f px" % (len(found), residual))


# ----------------------------------------------------------------- blind mode

def _contour_to_quad(contour, min_area):
    if cv2.contourArea(contour) < min_area:
        return None
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for epsilon in (0.01, 0.015, 0.02, 0.03, 0.045, 0.06):
        approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(float)
        if len(approx) < 4:
            return None
    return None


def _touches_border(quad, width, height):
    return bool((quad[:, 0] <= 0).any() or (quad[:, 1] <= 0).any()
                or (quad[:, 0] >= width - 1).any() or (quad[:, 1] >= height - 1).any())


def _quad_ok(quad, width, height):
    quad = order_clockwise(quad).astype(float)
    area = cv2.contourArea(quad.astype("float32"))
    if area > 0.95 * width * height:
        return False
    diag = np.hypot(width, height)
    for i in range(4):
        side = np.linalg.norm(quad[(i + 1) % 4] - quad[i])
        if side < 0.08 * diag:
            return False
        v1 = quad[i] - quad[(i + 1) % 4]
        v2 = quad[(i + 2) % 4] - quad[(i + 1) % 4]
        cosine = abs(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        if cosine > 0.6:
            return False
    return True


def _generate_candidates(small, gray):
    height, width = gray.shape
    min_area = MIN_AREA_FRACTION * width * height
    # Dark-room photos: also look at a brightened copy (gamma 0.4) so edges between a dark
    # screen and a darker bezel stand out as much as edges in bright regions.
    lifted = (255.0 * (gray / 255.0) ** 0.4).astype(np.uint8)
    channels = [gray, lifted] + list(cv2.split(small))
    kernel = np.ones((3, 3), np.uint8)
    quads = {}
    cut_off = []     # big bright shapes that touch the image edge: the screen may be cut off
    for channel in channels:
        blurred = cv2.GaussianBlur(channel, (5, 5), 0)
        binaries = []
        for threshold in range(15, 250, 10):
            binaries.append(((blurred > threshold) * 255).astype(np.uint8))
        trash, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binaries.append(otsu)
        for low in (8, 15, 25, 40, 60):
            edges = cv2.Canny(blurred, low, 3 * low)
            binaries.append(cv2.dilate(edges, kernel))
        for binary in binaries:
            contours, trash = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                quad = _contour_to_quad(contour, min_area)
                if quad is None or not _quad_ok(quad, width, height):
                    continue
                if _touches_border(quad, width, height):
                    cut_off.append(order_clockwise(quad))
                    continue
                key = tuple(np.round(order_clockwise(quad).flatten() / 6).astype(int))
                if key not in quads:
                    quads[key] = order_clockwise(quad).astype(float)
    return list(quads.values()), cut_off


def _side_contrasts(gray_f, quad, offset):
    """Median (inside minus outside) brightness along each side. Quad is clockwise."""
    contrasts = []
    ts = np.linspace(0.1, 0.9, 40)
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        direction = b - a
        length = np.linalg.norm(direction)
        normal = np.array([direction[1], -direction[0]]) / (length + 1e-9)   # points outward
        points = a[None, :] + ts[:, None] * direction[None, :]
        inside = 0
        outside = 0
        for k in (1.0, 2.0):
            inner = points - normal[None, :] * offset * k
            outer = points + normal[None, :] * offset * k
            inside = inside + map_coordinates(gray_f, [inner[:, 1], inner[:, 0]], order=1, mode="nearest")
            outside = outside + map_coordinates(gray_f, [outer[:, 1], outer[:, 0]], order=1, mode="nearest")
        contrasts.append(float(np.median((inside - outside) / 2.0)))
    return contrasts


def _refine(gray_full, quad):
    """Fit a line to each side using the strongest edge along its normals, then intersect."""
    height, width = gray_full.shape
    blurred = cv2.GaussianBlur(gray_full, (0, 0), 1.2).astype(np.float32)
    radius = max(6.0, 0.012 * np.hypot(width, height))
    offsets = np.arange(-radius, radius + 1.0, 1.0)
    ts = np.linspace(0.08, 0.92, 60)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        direction = b - a
        length = np.linalg.norm(direction)
        normal = np.array([direction[1], -direction[0]]) / length
        base = a[None, :] + ts[:, None] * direction[None, :]
        xs = base[:, 0:1] + normal[0] * offsets[None, :]
        ys = base[:, 1:2] + normal[1] * offsets[None, :]
        samples = map_coordinates(blurred, [ys, xs], order=1, mode="nearest")
        derivative = (samples[:, 2:] - samples[:, :-2]) / 2.0
        best = np.argmin(derivative, axis=1)
        strength = -derivative[np.arange(len(ts)), best]
        keep = strength > max(1.0, 0.5 * np.median(strength))
        if keep.sum() < 10:
            lines.append((a, direction / length))
            continue
        edge_points = base[keep] + normal[None, :] * offsets[best[keep] + 1][:, None]
        vx, vy, x0, y0 = cv2.fitLine(edge_points.astype("float32"), cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    refined = []
    for i in range(4):
        p1, d1 = lines[(i - 1) % 4]
        p2, d2 = lines[i]
        matrix = np.array([d1, -d2]).T
        if abs(np.linalg.det(matrix)) < 1e-6:
            refined.append(quad[i])
            continue
        t = np.linalg.solve(matrix, p2 - p1)
        point = p1 + t[0] * d1
        if np.linalg.norm(point - quad[i]) > 3 * radius:
            point = quad[i]
        refined.append(point)
    return np.array(refined, dtype="float32")


def _mean_inside(gray, quad):
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
    return float(cv2.mean(gray, mask)[0])


def _screen_may_be_cut_off(gray, best, cut_off_quads):
    """True if a much larger shape that is as bright as the chosen one touches the image edge."""
    best_area = cv2.contourArea(best.astype("float32"))
    best_brightness = _mean_inside(gray, best)
    best_mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(best_mask, [np.round(best).astype(np.int32)], 255)
    for quad in cut_off_quads:
        if cv2.contourArea(quad.astype("float32")) <= 1.5 * best_area:
            continue
        if _mean_inside(gray, quad) <= 0.7 * best_brightness:
            continue
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
        overlap = cv2.countNonZero(cv2.bitwise_and(mask, best_mask)) / max(best_area, 1.0)
        if overlap < 0.5:          # a separate bright shape, not just the glow around the chosen one
            return True
    return False


def find_screen_blind(photo, refine=True):
    height, width = photo.shape[:2]
    scale = min(1.0, 800.0 / max(height, width))
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else photo
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray_f = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    lifted_f = 255.0 * (gray_f / 255.0) ** 0.4      # contrast is measured on the brightened copy

    candidates, cut_off_quads = _generate_candidates(small, gray)
    if not candidates:
        note = "no candidate quads"
        if cut_off_quads:
            note = "a large bright shape touches the image edge, the screen may be cut off"
        return Detection(None, 0.0, "blind", note)

    small_area = float(gray.shape[0] * gray.shape[1])
    best = None
    best_score = -1e9
    best_min = 0.0
    for quad in candidates:
        contrasts = _side_contrasts(lifted_f, quad, offset=3.0)
        weakest = max(min(contrasts), 0.0)
        area_fraction = cv2.contourArea(quad.astype("float32")) / small_area
        score = min(weakest, 100.0) * area_fraction ** 0.5
        if score > best_score:
            best_score = score
            best = quad
            best_min = weakest
    if best is None or best_min <= 0:
        return Detection(None, 0.0, "blind", "no candidate had an edge on all four sides")

    if EDGE_RULE:
        sh, sw = gray.shape
        m = EDGE_MARGIN * max(sh, sw)
        near = [(best[:, 0] <= m), (best[:, 0] >= sw - 1 - m), (best[:, 1] <= m), (best[:, 1] >= sh - 1 - m)]
        if any(int(n.sum()) >= 1 for n in near):
            return Detection(None, 0.0, "blind", "the shape runs along the photo edge, the screen may be cut off")
    corners_full = order_clockwise(best / scale)
    gray_full = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    refined = _refine(gray_full, corners_full.astype(float)) if refine else corners_full
    confidence = float(np.clip(best_min / 40.0, 0.0, 1.0))
    note = "weakest side contrast %.1f gray levels" % best_min
    if _screen_may_be_cut_off(gray, best, cut_off_quads):
        return Detection(None, 0.0, "blind",
                         "a larger bright shape touches the image edge, the screen may be cut off. "
                         "Retake with the whole screen in view.")
    return Detection(order_clockwise(refined), confidence, "blind", note)


def find_projection_corners(photo, pattern_size=(1920, 1080), refine=True):
    result = detect_markers(photo, pattern_size[0], pattern_size[1])
    if result.corners is not None:
        return result
    return find_screen_blind(photo, refine)
