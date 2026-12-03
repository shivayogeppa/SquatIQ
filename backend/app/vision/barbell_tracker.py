from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.models.schemas import BarbellPoint, RepetitionMetrics


# ============================================================
# CONFIGURATION (all original values unchanged)
# ============================================================

# Initial and recovery detection
HOUGH_DP = 1.2
HOUGH_PARAM1 = 80
HOUGH_PARAM2 = 22

MIN_PLATE_RADIUS_RATIO = 0.024
MAX_PLATE_RADIUS_RATIO = 0.13

INITIAL_SHOULDER_SEARCH_RATIO = 0.24
RECOVERY_SEARCH_RATIO = 0.10

# Optical flow
LK_WINDOW = (21, 21)
LK_MAX_LEVEL = 3

MIN_FEATURES = 4
MAX_FEATURES = 60
FEATURE_QUALITY = 0.008
FEATURE_MIN_DISTANCE = 3

FORWARD_BACKWARD_ERROR = 2.0

# Tracking quality
MIN_TRACKING_COVERAGE = 0.45
MIN_REP_COVERAGE = 0.50
MIN_MEAN_CONFIDENCE = 0.40

MAX_FRAME_JUMP_RATIO = 0.09
MAX_SHOULDER_BAR_DRIFT_RATIO = 0.22
MAX_INTERPOLATION_GAP = 3

# Template verification (prevents optical flow drift onto rack/torso)
TEMPLATE_NCC_MIN = 0.42
TEMPLATE_RADIUS_MIN = 10
TEMPLATE_RADIUS_MAX = 28

# ------------------------------------------------------------
# NEW constants (additive only; nothing above was changed)
# ------------------------------------------------------------
# Frames are downscaled for tracking only; all outputs stay normalised 0-1.
TRACKING_MAX_HEIGHT = 720
# Shoulder landmark jitter above this per-frame shift is not used as a motion prior.
MAX_SHOULDER_PRIOR_SHIFT_RATIO = 0.03
# Local template search radius (px) used to remove optical-flow drift.
TEMPLATE_REFINE_RADIUS = 6
# Minimum NCC for template-only recovery (stricter than the per-frame gate).
TEMPLATE_FALLBACK_NCC = 0.60
# Number of different initialisations tried before giving up.
INIT_CANDIDATE_ATTEMPTS = 3
# Shoulder speed (fraction of frame height per frame) treated as "fully moving".
INIT_MOTION_REF_RATIO = 0.02
# Bar vertical motion must correlate with shoulder vertical motion (bar rides on the back).
MIN_BAR_SHOULDER_CORRELATION = 0.5


# ============================================================
# LANDMARK HELPERS
# ============================================================

def _get_landmark(
    frame_record: Dict,
    landmark_name: str,
):
    side = frame_record.get("visible_side", "left")

    return frame_record.get("landmarks", {}).get(
        f"{side}_{landmark_name}"
    )


def _landmark_is_observed(landmark) -> bool:
    return (
        landmark is not None
        and getattr(landmark, "is_observed", False)
    )


def _landmark_pixel(
    landmark,
    width: int,
    height: int,
) -> Optional[Tuple[int, int]]:
    if not _landmark_is_observed(landmark):
        return None

    return (
        int(float(landmark.x) * width),
        int(float(landmark.y) * height),
    )


def _get_shoulder_pixel(
    frame_record: Dict,
    width: int,
    height: int,
) -> Optional[Tuple[int, int]]:
    shoulder = _get_landmark(frame_record, "shoulder")
    return _landmark_pixel(shoulder, width, height)


def _get_hip_pixel(
    frame_record: Dict,
    width: int,
    height: int,
) -> Optional[Tuple[int, int]]:
    hip = _get_landmark(frame_record, "hip")
    return _landmark_pixel(hip, width, height)


def _torso_angle(
    frame_record: Dict,
    width: int,
    height: int,
) -> Optional[float]:
    """Angle (radians, image coords) of the hip->shoulder vector, or None if unreliable."""
    shoulder = _get_shoulder_pixel(frame_record, width, height)
    hip = _get_hip_pixel(frame_record, width, height)
    if shoulder is None or hip is None:
        return None
    dx = float(shoulder[0] - hip[0])
    dy = float(shoulder[1] - hip[1])
    if np.hypot(dx, dy) < 0.05 * height:
        return None
    return float(np.arctan2(dy, dx))


def _predict_bar_from_shoulder(
    shoulder_px: Tuple[int, int],
    offset: np.ndarray,
    ref_angle: Optional[float],
    frame_record: Dict,
    width: int,
    height: int,
) -> Tuple[int, int]:
    """
    Predict plate centre from the shoulder. The bar rides on the upper back, so the
    bar-to-shoulder offset rotates with the torso (back angle changes from near
    vertical at lockout to roughly 45 degrees at the bottom, Ref p. 22).
    A fixed offset from the first frame is wrong at the bottom position.
    """
    ox, oy = float(offset[0]), float(offset[1])
    if ref_angle is not None:
        current = _torso_angle(frame_record, width, height)
        if current is not None:
            delta = (current - ref_angle + np.pi) % (2 * np.pi) - np.pi
            c, s = float(np.cos(delta)), float(np.sin(delta))
            ox, oy = c * ox - s * oy, s * ox + c * oy
    px = int(np.clip(shoulder_px[0] + ox, 0, width - 1))
    py = int(np.clip(shoulder_px[1] + oy, 0, height - 1))
    return px, py


def _shoulder_speed_px(
    frame_records: List[Dict],
    idx: int,
    valid_count: int,
    width: int,
    height: int,
) -> Optional[float]:
    current = _get_shoulder_pixel(frame_records[idx], width, height)
    if current is None:
        return None
    for j in (idx + 1, idx - 1):
        if 0 <= j < valid_count:
            other = _get_shoulder_pixel(frame_records[j], width, height)
            if other is not None:
                return float(np.hypot(current[0] - other[0], current[1] - other[1]))
    return None


def _is_on_head_or_face(
    cx: int,
    cy: int,
    frame_record: Optional[Dict],
    width: int,
    height: int,
) -> bool:
    """Reject candidates on the lifter's head/face/headband (barbell rests on upper back, Ref p. 29-31)."""
    if frame_record is None:
        return False
    nose_px = _landmark_pixel(_get_landmark(frame_record, "nose"), width, height)
    ear_px = _landmark_pixel(_get_landmark(frame_record, "ear"), width, height)
    sh_px = _get_shoulder_pixel(frame_record, width, height)

    if nose_px is not None:
        if np.hypot(cx - nose_px[0], cy - nose_px[1]) < 0.075 * height:
            return True
    if ear_px is not None and sh_px is not None:
        # If ear is clearly above shoulder, reject circles centered above the ear line
        if ear_px[1] < sh_px[1] - 0.04 * height and cy < ear_px[1] - 0.01 * height:
            return True
        if np.hypot(cx - ear_px[0], cy - ear_px[1]) < 0.045 * height:
            return True
    return False


# ============================================================
# PREPROCESSING & TEMPLATE HELPERS
# ============================================================

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def _enhance_gray(gray: np.ndarray) -> np.ndarray:
    """Enhance local contrast so dark bumper plates and hubs stand out."""
    return _CLAHE.apply(gray)


def _extract_hub_template(
    gray: np.ndarray,
    center: Tuple[int, int],
    radius: int,
) -> Optional[np.ndarray]:
    """Extract a square patch around the plate hub for NCC drift checks."""
    h, w = gray.shape
    cx, cy = int(center[0]), int(center[1])
    patch_r = int(np.clip(radius * 0.8, TEMPLATE_RADIUS_MIN, TEMPLATE_RADIUS_MAX))
    if (
        cx - patch_r < 0
        or cy - patch_r < 0
        or cx + patch_r + 1 > w
        or cy + patch_r + 1 > h
    ):
        return None
    return gray[cy - patch_r:cy + patch_r + 1, cx - patch_r:cx + patch_r + 1].copy()


def _template_similarity(
    gray: np.ndarray,
    center: Tuple[int, int],
    template: Optional[np.ndarray],
) -> float:
    """Compute normalized cross-correlation [-1, 1] at candidate center."""
    if template is None:
        return 1.0
    th, tw = template.shape
    pr_y, pr_x = th // 2, tw // 2
    h, w = gray.shape
    cx, cy = int(center[0]), int(center[1])
    if (
        cx - pr_x < 0
        or cy - pr_y < 0
        or cx + pr_x + 1 > w
        or cy + pr_y + 1 > h
    ):
        return 0.0
    patch = gray[cy - pr_y:cy + pr_y + 1, cx - pr_x:cx + pr_x + 1]
    if patch.shape != template.shape:
        return 0.0
    res = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
    value = float(res[0, 0])
    return value if np.isfinite(value) else 0.0


def _refine_center_with_template(
    gray: np.ndarray,
    center: np.ndarray,
    template: Optional[np.ndarray],
    search: int = TEMPLATE_REFINE_RADIUS,
) -> Tuple[np.ndarray, float]:
    """
    Snap an optical-flow estimate to the best template match within +/-search px.
    Optical flow integrates error frame by frame; this removes the accumulated drift
    so the drawn bar path stays on the plate. The refined point is used only if it
    is clearly better than the unrefined one (avoids adding jitter).
    """
    cx, cy = int(round(float(center[0]))), int(round(float(center[1])))
    base_ncc = _template_similarity(gray, (cx, cy), template)
    if template is None:
        return center, base_ncc

    th, tw = template.shape
    pr_y, pr_x = th // 2, tw // 2
    h, w = gray.shape
    x1 = cx - pr_x - search
    y1 = cy - pr_y - search
    x2 = cx + pr_x + search + 1
    y2 = cy + pr_y + search + 1
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return center, base_ncc

    window = gray[y1:y2, x1:x2]
    if window.shape[0] < th or window.shape[1] < tw:
        return center, base_ncc

    res = np.nan_to_num(cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED))
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) > base_ncc + 0.05:
        refined = np.array(
            [x1 + max_loc[0] + pr_x, y1 + max_loc[1] + pr_y], dtype=np.float32
        )
        return refined, float(max_val)
    return center, base_ncc


# ============================================================
# PLATE HUB DETECTION
# ============================================================

def _circle_edge_score(
    edges: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
) -> float:
    """
    Measure edge support around a candidate circle using a precomputed edge map.
    Checks a 1px radial band around the circumference for robustness.
    """
    h, w = edges.shape
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    support = 0
    valid = 0

    for ca, sa in zip(cos_a, sin_a):
        x = int(cx + radius * ca)
        y = int(cy + radius * sa)
        if 1 <= x < w - 1 and 1 <= y < h - 1:
            valid += 1
            if np.any(edges[y - 1:y + 2, x - 1:x + 2] > 0):
                support += 1

    if valid == 0:
        return 0.0

    return support / valid


def _circle_contrast_score(
    gray: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
) -> float:
    """
    A plate is a disc that differs in brightness from the ring of background just
    outside it. Skin/clothing circles (shoulder, knee, head) mostly do not.
    """
    h, w = gray.shape
    r_in = max(2, int(radius * 0.8))
    r_ring_in = int(radius * 1.1) + 1
    r_ring_out = int(radius * 1.45) + 2

    x1 = max(0, cx - r_ring_out)
    y1 = max(0, cy - r_ring_out)
    x2 = min(w, cx + r_ring_out + 1)
    y2 = min(h, cy + r_ring_out + 1)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return 0.0

    patch = gray[y1:y2, x1:x2]
    yy, xx = np.ogrid[y1:y2, x1:x2]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2

    inside = patch[d2 <= r_in * r_in]
    ring = patch[(d2 >= r_ring_in * r_ring_in) & (d2 <= r_ring_out * r_ring_out)]
    if inside.size < 10 or ring.size < 10:
        return 0.0

    return float(min(abs(float(inside.mean()) - float(ring.mean())) / 64.0, 1.0))


def _find_initial_plate_center(
    gray: np.ndarray,
    shoulder_px: Tuple[int, int],
    frame_w: int,
    frame_h: int,
    frame_record: Optional[Dict] = None,
) -> Optional[Tuple[int, int, int, float]]:
    """
    Detect a circular plate hub near the shoulder/upper-back (low-bar shelf).

    Returns:
        (center_x, center_y, radius, score)
    """
    sx, sy = shoulder_px
    search_radius = int(INITIAL_SHOULDER_SEARCH_RATIO * frame_h)

    x1 = max(0, sx - search_radius)
    y1 = max(0, sy - search_radius)
    x2 = min(frame_w, sx + search_radius)
    y2 = min(frame_h, sy + search_radius)

    if x2 - x1 < 30 or y2 - y1 < 30:
        return None

    roi = gray[y1:y2, x1:x2]
    blurred = cv2.GaussianBlur(roi, (5, 5), 1.3)
    roi_edges = cv2.Canny(blurred, 45, 125)

    min_radius = max(8, int(MIN_PLATE_RADIUS_RATIO * frame_h))
    max_radius = max(min_radius + 8, int(MAX_PLATE_RADIUS_RATIO * frame_h))

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=HOUGH_DP,
        minDist=max(16, min_radius * 2),
        param1=HOUGH_PARAM1,
        param2=HOUGH_PARAM2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return None

    candidates = []

    # Hough returns circles sorted by accumulator votes; the strongest are enough.
    for circle in circles[0][:15]:
        rx = int(circle[0])
        ry = int(circle[1])
        cx = int(x1 + rx)
        cy = int(y1 + ry)
        radius = int(circle[2])

        distance = float(np.hypot(cx - sx, cy - sy))
        if distance > search_radius:
            continue

        if _is_on_head_or_face(cx, cy, frame_record, frame_w, frame_h):
            continue

        edge_score = _circle_edge_score(roi_edges, rx, ry, radius)
        distance_score = 1.0 - min(distance / max(search_radius, 1), 1.0)
        # Prefer circles closer to shoulder vertical level (bar sits on upper back, not high above head)
        vert_align = 1.0 - min(abs(cy - sy) / max(search_radius, 1), 1.0)
        contrast_score = _circle_contrast_score(gray, cx, cy, radius)
        total_score = (
            0.45 * edge_score
            + 0.20 * distance_score
            + 0.15 * vert_align
            + 0.20 * contrast_score
        )
        candidates.append((total_score, cx, cy, radius))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, cx, cy, radius = candidates[0]

    if best_score < 0.18:
        return None

    return cx, cy, radius, best_score


# ============================================================
# OPTICAL FLOW FEATURE INITIALIZATION
# ============================================================

def _create_feature_mask(
    shape: Tuple[int, int],
    center: Tuple[int, int],
    radius: int,
) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = center
    feature_radius = max(10, min(int(radius * 0.55), int(0.055 * h)))
    cv2.circle(mask, (int(cx), int(cy)), feature_radius, 255, -1)
    return mask


def _detect_features(
    gray: np.ndarray,
    center: Tuple[int, int],
    radius: int,
) -> Optional[np.ndarray]:
    mask = _create_feature_mask(gray.shape, center, radius)

    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_FEATURES,
        qualityLevel=FEATURE_QUALITY,
        minDistance=FEATURE_MIN_DISTANCE,
        mask=mask,
        blockSize=7,
        useHarrisDetector=False,
    )

    if points is None or len(points) < MIN_FEATURES:
        return None

    return points.astype(np.float32)


# ============================================================
# FORWARD-BACKWARD OPTICAL FLOW
# ============================================================

def _calculate_optical_flow(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
    previous_points: np.ndarray,
    initial_shift: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[float],
]:
    if previous_points is None or len(previous_points) < MIN_FEATURES:
        return None, None, None

    sx, sy = initial_shift
    init_next = previous_points.copy()
    init_next[:, 0, 0] += sx
    init_next[:, 0, 1] += sy

    next_points, status_forward, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        previous_points,
        init_next,
        winSize=LK_WINDOW,
        maxLevel=LK_MAX_LEVEL,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01,
        ),
    )

    if next_points is None or status_forward is None:
        return None, None, None

    backward_points, status_backward, _ = cv2.calcOpticalFlowPyrLK(
        current_gray,
        previous_gray,
        next_points,
        None,
        winSize=LK_WINDOW,
        maxLevel=LK_MAX_LEVEL,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01,
        ),
    )

    if backward_points is None or status_backward is None:
        return None, None, None

    old = previous_points.reshape(-1, 2)
    new = next_points.reshape(-1, 2)
    back = backward_points.reshape(-1, 2)

    sf = status_forward.reshape(-1) == 1
    sb = status_backward.reshape(-1) == 1
    fb_error = np.linalg.norm(old - back, axis=1)

    valid = sf & sb & (fb_error < FORWARD_BACKWARD_ERROR)
    valid_old = old[valid]
    valid_new = new[valid]

    if len(valid_new) < MIN_FEATURES:
        return None, None, None

    mean_fb_error = float(np.mean(fb_error[valid]))
    return (
        valid_old.reshape(-1, 1, 2).astype(np.float32),
        valid_new.reshape(-1, 1, 2).astype(np.float32),
        mean_fb_error,
    )


# ============================================================
# OPTICAL FLOW TRACKING
# ============================================================

def _track_one_direction(
    frames_gray: List[np.ndarray],
    frame_records: List[Dict],
    start_idx: int,
    end_idx: int,
    direction: int,
    initial_center: Tuple[int, int],
    initial_radius: int,
    width: int,
    height: int,
) -> None:
    """
    Track plate movement in one direction using:
    1. Shoulder/velocity-predicted Lucas-Kanade optical flow
    2. Forward-backward consistency
    3. Median displacement + template refinement + hub template NCC anti-drift check
    4. Torso-rotation-aware local plate re-detection (Hough, then template) when lost
    """
    if start_idx < 0 or start_idx >= len(frames_gray):
        return

    previous_gray = frames_gray[start_idx]
    center_x, center_y = initial_center
    radius = initial_radius

    anchor_template = _extract_hub_template(previous_gray, initial_center, radius)
    points = _detect_features(previous_gray, initial_center, radius)
    if points is None and anchor_template is None:
        return

    previous_center = np.array([center_x, center_y], dtype=np.float32)
    prev_shoulder = _get_shoulder_pixel(frame_records[start_idx], width, height)
    bar_shoulder_offset = (
        np.array([center_x - prev_shoulder[0], center_y - prev_shoulder[1]], dtype=np.float32)
        if prev_shoulder is not None
        else np.array([0.0, 0.0], dtype=np.float32)
    )
    ref_torso_angle = _torso_angle(frame_records[start_idx], width, height)
    plate_velocity = np.zeros(2, dtype=np.float32)

    frame_idx = start_idx + direction

    while (
        frame_idx != end_idx
        and 0 <= frame_idx < len(frames_gray)
        and 0 <= frame_idx < len(frame_records)
    ):
        current_gray = frames_gray[frame_idx]
        curr_record = frame_records[frame_idx]
        curr_shoulder = _get_shoulder_pixel(curr_record, width, height)

        # Motion prior: shoulder shift if plausible, otherwise the plate's own last velocity.
        # (Pose landmarks jump when the plate/arms occlude the shoulder; a jumped prior
        # would pull optical flow off the plate.)
        sh_dx, sh_dy = float(plate_velocity[0]), float(plate_velocity[1])
        if prev_shoulder is not None and curr_shoulder is not None:
            dx = float(curr_shoulder[0] - prev_shoulder[0])
            dy = float(curr_shoulder[1] - prev_shoulder[1])
            if np.hypot(dx, dy) <= MAX_SHOULDER_PRIOR_SHIFT_RATIO * height:
                sh_dx, sh_dy = dx, dy

        flow_result = _calculate_optical_flow(
            previous_gray,
            current_gray,
            points,
            initial_shift=(sh_dx, sh_dy),
        )

        tracked = False
        confidence = 0.0

        if flow_result[0] is not None:
            old_points, new_points, fb_error = flow_result
            old_xy = old_points.reshape(-1, 2)
            new_xy = new_points.reshape(-1, 2)
            displacement = new_xy - old_xy

            median_dx = float(np.median(displacement[:, 0]))
            median_dy = float(np.median(displacement[:, 1]))

            candidate_center = previous_center + np.array([median_dx, median_dy], dtype=np.float32)
            jump = float(np.linalg.norm(candidate_center - previous_center))

            within_shoulder = True
            if curr_shoulder is not None:
                sh_dist = float(np.hypot(candidate_center[0] - curr_shoulder[0], candidate_center[1] - curr_shoulder[1]))
                if sh_dist > MAX_SHOULDER_BAR_DRIFT_RATIO * height:
                    within_shoulder = False

            # Barbell rests on the upper back; relative frame-to-frame shift vs shoulder must be smooth
            rel_shift = float(np.hypot((candidate_center[0] - previous_center[0]) - sh_dx,
                                       (candidate_center[1] - previous_center[1]) - sh_dy))
            if jump <= MAX_FRAME_JUMP_RATIO * height and within_shoulder and rel_shift <= 0.045 * height:
                # Remove accumulated optical-flow drift by snapping to the hub template.
                candidate_center, ncc_score = _refine_center_with_template(
                    current_gray, candidate_center, anchor_template
                )

                residuals = np.linalg.norm(
                    displacement - np.array([median_dx, median_dy]),
                    axis=1,
                )
                consistency = float(np.mean(residuals < max(3.0, 0.025 * height)))
                feature_score = min(len(new_xy) / 20.0, 1.0)
                fb_score = max(0.0, 1.0 - float(fb_error) / FORWARD_BACKWARD_ERROR)

                confidence = (
                    0.45 * consistency
                    + 0.25 * feature_score
                    + 0.15 * fb_score
                    + 0.15 * max(0.0, ncc_score)
                )

                if (
                    len(new_xy) >= MIN_FEATURES
                    and consistency >= 0.35
                    and confidence >= 0.32
                    and ncc_score >= TEMPLATE_NCC_MIN
                ):
                    plate_velocity = (candidate_center - previous_center).astype(np.float32)
                    center_x = int(candidate_center[0])
                    center_y = int(candidate_center[1])
                    previous_center = candidate_center.astype(np.float32)
                    points = new_points
                    tracked = True

        predicted_px: Tuple[int, int]
        if curr_shoulder is not None:
            predicted_px = _predict_bar_from_shoulder(
                curr_shoulder,
                bar_shoulder_offset,
                ref_torso_angle,
                curr_record,
                width,
                height,
            )
        else:
            predicted_px = (
                int(np.clip(previous_center[0] + sh_dx, 0, width - 1)),
                int(np.clip(previous_center[1] + sh_dy, 0, height - 1)),
            )

        if not tracked:
            recovery = _recover_plate(
                current_gray,
                predicted_px,
                radius,
                curr_shoulder,
                width,
                height,
                anchor_template,
            )

            if recovery is not None:
                center_x, center_y, new_radius = recovery
                # Hub and outer rim are concentric; damp radius changes between them.
                radius = max(5, int(round(0.7 * radius + 0.3 * new_radius)))
                previous_center = np.array([center_x, center_y], dtype=np.float32)
                plate_velocity = np.zeros(2, dtype=np.float32)
                # Features may be absent on a flat plate; template recovery still tracks it.
                points = _detect_features(current_gray, (center_x, center_y), radius)
                confidence = 0.52
                tracked = True

        if tracked:
            frame_records[frame_idx]["barbell"] = BarbellPoint(
                x=round(float(np.clip(previous_center[0] / width, 0.0, 1.0)), 5),
                y=round(float(np.clip(previous_center[1] / height, 0.0, 1.0)), 5),
                confidence=round(float(np.clip(confidence, 0.0, 1.0)), 3),
                method="lucas_kanade_optical_flow",
                is_observed=True,
            )

            if points is None or len(points) < MIN_FEATURES * 2:
                refreshed = _detect_features(
                    current_gray,
                    (int(previous_center[0]), int(previous_center[1])),
                    radius,
                )
                if refreshed is not None:
                    points = refreshed

            previous_gray = current_gray
        else:
            # Keep predicted centre tethered to the (torso-rotated) shoulder offset without
            # fabricating an observation.
            previous_center = np.array(predicted_px, dtype=np.float32)
            plate_velocity = (plate_velocity * 0.5).astype(np.float32)

            # Only seed new features if the predicted spot actually looks like the plate;
            # otherwise features would latch onto torso/rack and drag the track away.
            ncc_at_prediction = _template_similarity(current_gray, predicted_px, anchor_template)
            if anchor_template is None or ncc_at_prediction >= TEMPLATE_NCC_MIN:
                points = _detect_features(current_gray, predicted_px, radius)
            else:
                points = None
            previous_gray = current_gray

        if curr_shoulder is not None:
            prev_shoulder = curr_shoulder
        frame_idx += direction


# ============================================================
# LOCAL RECOVERY
# ============================================================

def _recover_plate_by_template(
    gray: np.ndarray,
    predicted_center: Tuple[int, int],
    previous_radius: int,
    shoulder_px: Optional[Tuple[int, int]],
    anchor_template: Optional[np.ndarray],
    search_radius: int,
) -> Optional[Tuple[int, int, int]]:
    """
    Fallback when Hough finds nothing (plain plates, motion blur): search the local
    window for the anchor hub template. Strict NCC so it never invents a position.
    """
    if anchor_template is None:
        return None

    h, w = gray.shape
    th, tw = anchor_template.shape
    px, py = int(predicted_center[0]), int(predicted_center[1])

    x1 = max(0, px - search_radius - tw // 2)
    y1 = max(0, py - search_radius - th // 2)
    x2 = min(w, px + search_radius + tw // 2 + 1)
    y2 = min(h, py + search_radius + th // 2 + 1)

    window = gray[y1:y2, x1:x2]
    if window.shape[0] < th or window.shape[1] < tw:
        return None

    res = np.nan_to_num(cv2.matchTemplate(window, anchor_template, cv2.TM_CCOEFF_NORMED))
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < TEMPLATE_FALLBACK_NCC:
        return None

    cx = int(x1 + max_loc[0] + tw // 2)
    cy = int(y1 + max_loc[1] + th // 2)

    if shoulder_px is not None:
        if np.hypot(cx - shoulder_px[0], cy - shoulder_px[1]) > MAX_SHOULDER_BAR_DRIFT_RATIO * h:
            return None

    return cx, cy, int(previous_radius)


def _recover_plate(
    gray: np.ndarray,
    predicted_center: Tuple[int, int],
    previous_radius: int,
    shoulder_px: Optional[Tuple[int, int]],
    width: int,
    height: int,
    anchor_template: Optional[np.ndarray] = None,
) -> Optional[Tuple[int, int, int]]:
    px, py = predicted_center
    search_radius = max(25, int(RECOVERY_SEARCH_RATIO * height))

    x1 = max(0, px - search_radius)
    y1 = max(0, py - search_radius)
    x2 = min(width, px + search_radius)
    y2 = min(height, py + search_radius)

    roi = gray[y1:y2, x1:x2]
    if roi.shape[0] < 24 or roi.shape[1] < 24:
        return None

    blurred = cv2.GaussianBlur(roi, (5, 5), 1.2)
    roi_edges = cv2.Canny(blurred, 45, 125)

    # Range widened so the outer plate rim and the inner hub (concentric) both match.
    min_radius = max(5, int(previous_radius * 0.55))
    max_radius = max(min_radius + 5, int(previous_radius * 1.80))

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=HOUGH_DP,
        minDist=max(10, min_radius),
        param1=HOUGH_PARAM1,
        param2=HOUGH_PARAM2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    candidates = []

    if circles is not None:
        for circle in circles[0]:
            rx = int(circle[0])
            ry = int(circle[1])
            cx = int(x1 + rx)
            cy = int(y1 + ry)
            radius = int(circle[2])

            distance = float(np.hypot(cx - px, cy - py))
            if distance > search_radius:
                continue

            if shoulder_px is not None:
                shoulder_distance = float(np.hypot(cx - shoulder_px[0], cy - shoulder_px[1]))
                if shoulder_distance > MAX_SHOULDER_BAR_DRIFT_RATIO * height:
                    continue

            edge_score = _circle_edge_score(roi_edges, rx, ry, radius)
            movement_score = 1.0 - min(distance / max(search_radius, 1), 1.0)
            radius_score = 1.0 - min(abs(radius - previous_radius) / max(previous_radius, 1), 1.0)
            ncc_score = max(0.0, _template_similarity(gray, (cx, cy), anchor_template))

            score = (
                0.40 * movement_score
                + 0.25 * edge_score
                + 0.15 * radius_score
                + 0.20 * ncc_score
            )
            candidates.append((score, cx, cy, radius))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        score, cx, cy, radius = candidates[0]
        if score >= 0.45:
            return cx, cy, radius

    return _recover_plate_by_template(
        gray,
        (px, py),
        previous_radius,
        shoulder_px,
        anchor_template,
        search_radius,
    )


# ============================================================
# SHORT GAP INTERPOLATION
# ============================================================

def _interpolate_short_gaps(
    frame_records: List[Dict],
    valid_count: int,
) -> None:
    observed_indices = [
        i
        for i in range(valid_count)
        if frame_records[i].get("barbell") is not None
        and frame_records[i]["barbell"].is_observed
    ]

    for k in range(len(observed_indices) - 1):
        a = observed_indices[k]
        b = observed_indices[k + 1]
        gap = b - a - 1

        if gap < 1 or gap > MAX_INTERPOLATION_GAP:
            continue

        point_a = frame_records[a]["barbell"]
        point_b = frame_records[b]["barbell"]

        for g in range(1, gap + 1):
            t = g / (gap + 1)
            x = point_a.x + t * (point_b.x - point_a.x)
            y = point_a.y + t * (point_b.y - point_a.y)

            frame_records[a + g]["barbell"] = BarbellPoint(
                x=round(x, 5),
                y=round(y, 5),
                confidence=round(min(point_a.confidence, point_b.confidence) * 0.70, 3),
                method="interpolated_occlusion_gap",
                is_observed=False,
            )


# ============================================================
# TRAJECTORY SMOOTHING & MIDFOOT REFERENCE
# ============================================================

def _smooth_observed_trajectory(
    frame_records: List[Dict],
    valid_count: int,
) -> None:
    """
    Apply a 5-point weighted zero-phase smoother to consecutive observed barbell points
    to eliminate sub-pixel/frame optical flow jitter while preserving real bar drift.
    Never smooths across occluded/missing gaps (the window stops at the first gap).
    """
    weights = np.array([1.0, 2.0, 4.0, 2.0, 1.0], dtype=np.float64)
    xs: List[Optional[float]] = [None] * valid_count
    ys: List[Optional[float]] = [None] * valid_count

    for i in range(valid_count):
        b = frame_records[i].get("barbell")
        if b is not None and b.is_observed:
            xs[i] = float(b.x)
            ys[i] = float(b.y)

    for i in range(valid_count):
        b = frame_records[i].get("barbell")
        if b is None or not b.is_observed:
            continue

        wx = weights[2] * xs[i]
        wy = weights[2] * ys[i]
        wsum = weights[2]

        for sign in (-1, 1):
            for step in (1, 2):
                j = i + sign * step
                if j < 0 or j >= valid_count or xs[j] is None:
                    break
                w = weights[2 + sign * step]
                wx += w * xs[j]
                wy += w * ys[j]
                wsum += w

        b.x = round(wx / wsum, 5)
        b.y = round(wy / wsum, 5)


def _calculate_midfoot_reference(
    frame_records: List[Dict],
) -> Optional[float]:
    """
    Midfoot = halfway between heel and toe of the sole (Ref p. 11: 'exactly halfway
    between either end of the sole of the shoe'). Feet stay planted during the set,
    so a median over frames is a stable reference.
    """
    samples = []

    for record in frame_records:
        heel = _get_landmark(record, "heel")
        toe = _get_landmark(record, "foot_index")
        if (
            _landmark_is_observed(heel)
            and _landmark_is_observed(toe)
            and 0.0 <= float(heel.y) <= 0.98
            and 0.0 <= float(toe.y) <= 0.98
            and abs(float(toe.x) - float(heel.x)) >= 0.01
        ):
            samples.append(
                ((float(heel.x) + float(toe.x)) / 2.0, abs(float(toe.x) - float(heel.x)))
            )

    if not samples:
        return None

    # Drop frames with implausible foot length (landmark glitches, foot lifted/rotated).
    median_len = float(np.median([s[1] for s in samples]))
    kept = [s[0] for s in samples if 0.5 * median_len <= s[1] <= 1.5 * median_len]
    if not kept:
        kept = [s[0] for s in samples]

    return round(float(np.median(kept)), 5)


# ============================================================
# TRACKING ATTEMPT + QUALITY EVALUATION (new internal helpers)
# ============================================================

def _run_tracking_attempt(
    frames_gray: List[np.ndarray],
    frame_records: List[Dict],
    valid_count: int,
    init_frame_idx: int,
    init_center: Tuple[int, int],
    init_radius: int,
    width: int,
    height: int,
) -> None:
    for record in frame_records:
        record["barbell"] = None

    frame_records[init_frame_idx]["barbell"] = BarbellPoint(
        x=round(init_center[0] / width, 5),
        y=round(init_center[1] / height, 5),
        confidence=0.90,
        method="initial_plate_detection",
        is_observed=True,
    )

    _track_one_direction(
        frames_gray=frames_gray,
        frame_records=frame_records,
        start_idx=init_frame_idx,
        end_idx=valid_count,
        direction=1,
        initial_center=init_center,
        initial_radius=init_radius,
        width=width,
        height=height,
    )

    _track_one_direction(
        frames_gray=frames_gray,
        frame_records=frame_records,
        start_idx=init_frame_idx,
        end_idx=-1,
        direction=-1,
        initial_center=init_center,
        initial_radius=init_radius,
        width=width,
        height=height,
    )


def _evaluate_barbell_track(
    frame_records: List[Dict],
    valid_count: int,
) -> Tuple[bool, str, float, float]:
    """Returns (ok, failure_message, coverage, mean_confidence)."""
    observed_indices = [
        i
        for i in range(valid_count)
        if frame_records[i].get("barbell") is not None
        and frame_records[i]["barbell"].is_observed
    ]

    observed_count = len(observed_indices)
    coverage = observed_count / max(valid_count, 1)

    if observed_count == 0:
        return (False, "Optical flow could not maintain barbell tracking.", 0.0, 0.0)

    mean_confidence = float(
        np.mean([frame_records[i]["barbell"].confidence for i in observed_indices])
    )

    paired_bar_y = []
    paired_shoulder_y = []
    for i in observed_indices:
        record = frame_records[i]
        bar = record.get("barbell")
        shoulder = _get_landmark(record, "shoulder")
        if bar is not None and _landmark_is_observed(shoulder):
            paired_bar_y.append(float(bar.y))
            paired_shoulder_y.append(float(shoulder.y))

    if len(paired_bar_y) >= 8:
        bar_arr = np.array(paired_bar_y, dtype=np.float64)
        sh_arr = np.array(paired_shoulder_y, dtype=np.float64)
        bar_range = float(np.percentile(bar_arr, 95) - np.percentile(bar_arr, 5))
        shoulder_range = float(np.percentile(sh_arr, 95) - np.percentile(sh_arr, 5))

        # A squat barbell moves vertically in lockstep with the shoulders
        if shoulder_range > 0.04:
            if bar_range < 0.25 * shoulder_range:
                return (
                    False,
                    "The tracked object did not move sufficiently with the lifter "
                    "(likely locked onto background equipment). Barbell tracking was rejected.",
                    coverage,
                    mean_confidence,
                )
            if np.std(bar_arr) > 1e-6 and np.std(sh_arr) > 1e-6:
                corr = float(np.corrcoef(bar_arr, sh_arr)[0, 1])
                if np.isfinite(corr) and corr < MIN_BAR_SHOULDER_CORRELATION:
                    return (
                        False,
                        "The tracked object's vertical motion did not follow the lifter's "
                        "shoulders (likely not the barbell plate). Barbell tracking was rejected.",
                        coverage,
                        mean_confidence,
                    )

    if coverage < MIN_TRACKING_COVERAGE or mean_confidence < MIN_MEAN_CONFIDENCE:
        return (
            False,
            f"Barbell tracking quality is insufficient. "
            f"Observed coverage: {coverage * 100:.1f}%, "
            f"mean confidence: {mean_confidence:.2f}. "
            f"Trajectory analysis is unavailable.",
            coverage,
            mean_confidence,
        )

    return (True, "", coverage, mean_confidence)


# ============================================================
# MAIN TRACKING FUNCTION
# PUBLIC INTERFACE PRESERVED
# ============================================================

def track_barbell_in_video(
    video_path: str,
    frame_records: List[Dict],
    width: int,
    height: int,
) -> Tuple[bool, str, Optional[float]]:
    """
    Track the visible barbell plate hub across the video.

    Primary tracker:
        Shoulder-guided Lucas-Kanade optical flow with template NCC verification
        and template drift refinement.

    Detection:
        CLAHE-enhanced Hough circles for initialization and local recovery, with a
        strict template-matching fallback. Up to INIT_CANDIDATE_ATTEMPTS different
        initialisations are tried; the first that passes the lifter-coupling and
        coverage checks is used.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return (False, "Unable to open video for barbell tracking.", None)

    frames_gray: List[np.ndarray] = []
    work_size: Optional[Tuple[int, int]] = None

    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None:
                break

            frame_h, frame_w = frame.shape[:2]
            if work_size is None:
                # Track at <= TRACKING_MAX_HEIGHT to bound memory (all frames are held in RAM).
                # Outputs are normalised, so downscaling does not change reported coordinates.
                scale = min(1.0, TRACKING_MAX_HEIGHT / float(frame_h))
                work_size = (
                    max(2, int(round(frame_w * scale))),
                    max(2, int(round(frame_h * scale))),
                )

            if (frame_w, frame_h) != work_size:
                interp = cv2.INTER_AREA if frame_w * frame_h > work_size[0] * work_size[1] else cv2.INTER_LINEAR
                frame = cv2.resize(frame, work_size, interpolation=interp)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames_gray.append(_enhance_gray(gray))
    finally:
        cap.release()

    for record in frame_records:
        record["barbell"] = None

    valid_count = min(len(frames_gray), len(frame_records))
    if valid_count == 0 or work_size is None:
        return (False, "No usable video frames were found.", None)

    width, height = work_size

    # Pixel aspect ratio, needed so horizontal/vertical bar-path ratios are computed in
    # equal units (normalised x and y are scaled by different axes).
    aspect = round(width / float(height), 5)
    for record in frame_records:
        record["frame_aspect"] = aspect

    midfoot_x_ref = _calculate_midfoot_reference(frame_records[:valid_count])

    # --------------------------------------------------------
    # INITIAL DETECTION: collect candidates across the video
    # --------------------------------------------------------
    candidates = []
    step_scan = max(1, valid_count // 25)

    for idx in range(0, valid_count, step_scan):
        shoulder_px = _get_shoulder_pixel(frame_records[idx], width, height)
        if shoulder_px is None:
            continue

        detection = _find_initial_plate_center(
            frames_gray[idx], shoulder_px, width, height, frame_records[idx]
        )
        if detection is None:
            continue

        cx, cy, radius, det_score = detection
        features = _detect_features(frames_gray[idx], (cx, cy), radius)
        template = _extract_hub_template(frames_gray[idx], (cx, cy), radius)
        if features is None and template is None:
            continue

        # Prefer sharp, near-static frames (lifter at lockout): the plate is unambiguous there.
        speed = _shoulder_speed_px(frame_records, idx, valid_count, width, height)
        if speed is None:
            stability = 0.5
        else:
            stability = 1.0 - min(speed / (INIT_MOTION_REF_RATIO * height), 1.0)
        adjusted_score = det_score * (0.7 + 0.3 * stability)

        candidates.append((adjusted_score, idx, (cx, cy), radius, shoulder_px))

    if not candidates:
        return (
            False,
            "Unable to initialize reliable barbell plate tracking. "
            "Ensure the weight plate hub is visible in the video. "
            "Barbell trajectory is unavailable.",
            midfoot_x_ref,
        )

    candidates.sort(key=lambda item: item[0], reverse=True)

    # Different frames that agree on the same plate-to-shoulder offset are redundant.
    attempts = []
    for cand in candidates:
        _, _, (cx, cy), _, (sx, sy) = cand
        offset = np.array([cx - sx, cy - sy], dtype=np.float32)
        if any(
            float(np.linalg.norm(offset - prior)) < 0.04 * height
            for prior in [a[1] for a in attempts]
        ):
            continue
        attempts.append((cand, offset))
        if len(attempts) >= INIT_CANDIDATE_ATTEMPTS:
            break

    # --------------------------------------------------------
    # TRACK (forward & backward) AND VALIDATE; try next init on failure
    # --------------------------------------------------------
    last_failure = "Optical flow could not maintain barbell tracking."
    accepted = False
    coverage = 0.0
    mean_confidence = 0.0

    for cand, _offset in attempts:
        _, init_frame_idx, init_center, init_radius, _ = cand

        _run_tracking_attempt(
            frames_gray,
            frame_records,
            valid_count,
            init_frame_idx,
            init_center,
            init_radius,
            width,
            height,
        )

        ok, message, coverage, mean_confidence = _evaluate_barbell_track(
            frame_records, valid_count
        )
        if ok:
            accepted = True
            break
        last_failure = message

    if not accepted:
        for record in frame_records:
            record["barbell"] = None
        return (False, last_failure, midfoot_x_ref)

    _smooth_observed_trajectory(frame_records, valid_count)
    _interpolate_short_gaps(frame_records, valid_count)

    return (
        True,
        f"Barbell plate tracked using optical flow. "
        f"Observed coverage: {coverage * 100:.1f}%, "
        f"mean confidence: {mean_confidence:.2f}.",
        midfoot_x_ref,
    )


# ============================================================
# PER-REPETITION BARBELL METRICS
# PUBLIC INTERFACE PRESERVED
# ============================================================

def _rep_foot_reference(
    rep_frames: List[Dict],
) -> Optional[Tuple[float, float, float]]:
    """
    Stable per-rep foot reference: (midfoot_x, foot_length, facing).
    The feet stay flat and planted during a squat rep (Ref p. 22), so the median over
    the rep is more reliable than per-frame heel/toe landmarks, which jitter and are
    often occluded by the plate at the bottom.
    """
    heel_xs, toe_xs = [], []
    for record in rep_frames:
        heel = _get_landmark(record, "heel")
        toe = _get_landmark(record, "foot_index")
        if _landmark_is_observed(heel) and _landmark_is_observed(toe):
            heel_xs.append(float(heel.x))
            toe_xs.append(float(toe.x))

    if len(heel_xs) < 3:
        return None

    heel_x = float(np.median(heel_xs))
    toe_x = float(np.median(toe_xs))
    foot_length = abs(toe_x - heel_x)
    if foot_length < 0.01:
        return None

    facing = 1.0 if toe_x >= heel_x else -1.0
    return (heel_x + toe_x) / 2.0, foot_length, facing


def enrich_reps_with_barbell_metrics(
    frame_records: List[Dict],
    reps: List[RepetitionMetrics],
) -> None:
    """
    Calculate PDF-grounded barbell path and midfoot alignment per repetition.
    (Reference PDF: Loaded Human Movement p. 6-11; Fig 2-5, 2-22 p. 32).

    Uses observed points only; interpolated points are excluded from metric math.
    """
    for rep in reps:
        rep_frames = frame_records[rep.start_frame:rep.end_frame + 1]
        if not rep_frames:
            continue

        observed_points = [
            record["barbell"]
            for record in rep_frames
            if record.get("barbell") is not None and record["barbell"].is_observed
        ]

        coverage = len(observed_points) / max(len(rep_frames), 1)
        rep.bar_tracking_coverage = round(coverage, 3)

        if coverage < MIN_REP_COVERAGE or len(observed_points) < 5:
            continue

        xs = np.array([point.x for point in observed_points], dtype=np.float64)
        ys = np.array([point.y for point in observed_points], dtype=np.float64)

        # x is normalised by width and y by height; convert to equal (pixel) units so the
        # ratio of horizontal drift to vertical travel is not distorted by aspect ratio.
        aspect = float(rep_frames[0].get("frame_aspect", 1.0) or 1.0)

        x_range = float(np.percentile(xs, 95) - np.percentile(xs, 5)) * aspect
        y_range = float(np.percentile(ys, 95) - np.percentile(ys, 5))

        if y_range > 0.005:
            rep.bar_horizontal_deviation_ratio = round(x_range / y_range, 3)

        foot_ref = _rep_foot_reference(rep_frames)
        if foot_ref is None:
            continue

        midfoot_x, foot_length, facing = foot_ref

        offsets = []
        signed_offsets = []

        for record in rep_frames:
            bar = record.get("barbell")
            if bar is None or not bar.is_observed:
                continue

            signed_offset = ((bar.x - midfoot_x) * facing) / foot_length
            signed_offsets.append(signed_offset)
            offsets.append(abs(signed_offset))

        if offsets:
            median_offset = float(np.median(offsets))
            median_signed = float(np.median(signed_offsets))
            direction_note = (
                "forward toward toes"
                if median_signed > 0.10
                else ("behind midfoot toward heels" if median_signed < -0.10 else "centered over midfoot")
            )

            # Check bottom-to-ascent forward drift ("flopping forward", Ref p. 32 / Fig. 2-22)
            ascent_note = ""
            bottom_idx = getattr(rep, "bottom_frame", None)
            if bottom_idx is not None and rep.start_frame <= bottom_idx < rep.end_frame:
                bot_bar = frame_records[bottom_idx].get("barbell")
                if bot_bar is not None and bot_bar.is_observed:
                    bot_signed = ((bot_bar.x - midfoot_x) * facing) / foot_length
                    ascent_note = f" Bottom-frame offset: {bot_signed:+.2f}x foot length (Ref p. 11, 32)."

            rep.bar_midfoot_offset_ratio = round(median_offset, 3)
            rep.observations.append(
                f"Barbell horizontal/vertical path ratio: "
                f"{rep.bar_horizontal_deviation_ratio or 0:.2f}; "
                f"median barbell-to-midfoot offset: "
                f"{median_offset:.2f}x foot length ({direction_note}).{ascent_note} "
                f"Observed tracking coverage: {coverage:.0%} (Ref p. 6-11)."
            )