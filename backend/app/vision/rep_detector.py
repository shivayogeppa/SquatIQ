from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from app.models.schemas import RepetitionMetrics, SquatPhase


def _smooth_series(values: List[Optional[float]], window: int = 5) -> List[Optional[float]]:
    """Interpolate small gaps (<= 6 frames) and apply a centered moving average for phase detection."""
    n = len(values)
    if n == 0:
        return []
    arr = np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)
    valid_idx = np.where(~np.isnan(arr))[0]
    if len(valid_idx) < 3:
        return list(values)
    interp = np.interp(np.arange(n), valid_idx, arr[valid_idx])
    half = window // 2
    smoothed = np.copy(interp)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        smoothed[i] = float(np.mean(interp[lo:hi]))
    result: List[Optional[float]] = []
    for i in range(n):
        nearest = np.min(np.abs(valid_idx - i))
        result.append(None if nearest > 6 else float(smoothed[i]))
    return result


def estimate_patella_top_y(
    hip_y: float,
    knee_y: float,
    ankle_y: float,
) -> float:
    """Estimate the vertical image y-coordinate of the superior border (top) of the patella.
    In side-view anatomy, the top of the patella sits slightly above (smaller y) the knee joint center,
    scaled by ~10% of the visible shank vertical span.
    """
    shank_dy = max(0.02, abs(ankle_y - knee_y))
    return float(knee_y - 0.10 * shank_dy)


def detect_repetitions(
    frame_records: List[Dict],
    fps: float,
    min_excursion_norm: float = 0.06,
    min_rep_duration_sec: float = 0.7,
) -> List[RepetitionMetrics]:
    """Detect squat repetitions and phases using a hysteresis state machine:
    STANDING -> DESCENDING -> BOTTOM -> ASCENDING -> STANDING.

    Supports pauses at the bottom, variable squat speed, and rejects incomplete dips
    or videos ending mid-descent.
    """
    n = len(frame_records)
    if n < 10:
        for r in frame_records:
            r["phase"] = SquatPhase.STANDING.value
            r["rep_number"] = None
        return []

    raw_hip_y: List[Optional[float]] = []
    for r in frame_records:
        side = r.get("visible_side", "left")
        lm = r.get("landmarks", {})
        hip = lm.get(f"{side}_hip")
        raw_hip_y.append(hip.y if (hip and hip.is_observed) else None)

    smooth_hip_y = _smooth_series(raw_hip_y, window=max(3, int(round(fps * 0.15)) | 1))
    valid_hips = [y for y in smooth_hip_y if y is not None]
    if len(valid_hips) < 10:
        for r in frame_records:
            r["phase"] = SquatPhase.STANDING.value
            r["rep_number"] = None
        return []

    standing_hip_y = float(np.percentile(valid_hips, 15))
    max_hip_y = float(np.percentile(valid_hips, 98))
    total_range = max_hip_y - standing_hip_y

    if total_range < min_excursion_norm:
        for r in frame_records:
            r["phase"] = SquatPhase.STANDING.value
            r["rep_number"] = None
        return []

    descent_start_thresh = standing_hip_y + max(0.025, 0.18 * total_range)
    min_bottom_thresh = standing_hip_y + max(min_excursion_norm, 0.45 * total_range)
    stand_return_thresh = standing_hip_y + max(0.03, 0.22 * total_range)

    state = SquatPhase.STANDING
    rep_candidates: List[Tuple[int, int, int, float]] = []  # (start_f, bottom_f, end_f, dwell_sec)
    current_start = 0
    current_bottom_frame = 0
    current_bottom_y = -1.0

    vel = [0.0] * n
    for i in range(1, n):
        if smooth_hip_y[i] is not None and smooth_hip_y[i - 1] is not None:
            vel[i] = smooth_hip_y[i] - smooth_hip_y[i - 1]

    for i in range(n):
        y = smooth_hip_y[i]
        if y is None:
            frame_records[i]["phase"] = state.value
            frame_records[i]["rep_number"] = None
            continue

        if state == SquatPhase.STANDING:
            if y > descent_start_thresh and vel[i] > 0.0003:
                state = SquatPhase.DESCENDING
                start_f = i
                for j in range(i, max(0, i - int(fps * 0.9)), -1):
                    if smooth_hip_y[j] is not None and smooth_hip_y[j] <= standing_hip_y + 0.015:
                        start_f = j
                        break
                current_start = start_f
                current_bottom_frame = i
                current_bottom_y = y

        elif state == SquatPhase.DESCENDING:
            if y > current_bottom_y:
                current_bottom_y = y
                current_bottom_frame = i
            if current_bottom_y >= min_bottom_thresh and (current_bottom_y - y) > max(0.012, 0.08 * total_range):
                state = SquatPhase.ASCENDING
            elif y < standing_hip_y + 0.015 and current_bottom_y < min_bottom_thresh:
                # Incomplete / aborted dip: reset without counting
                state = SquatPhase.STANDING

        elif state == SquatPhase.ASCENDING:
            if y <= stand_return_thresh:
                end_f = i
                duration = (end_f - current_start) / fps
                if duration >= min_rep_duration_sec:
                    # Refine bottom frame using raw observed hip_y near current_bottom_frame and compute pause dwell
                    win_lo = max(current_start, current_bottom_frame - int(fps * 0.5))
                    win_hi = min(end_f, current_bottom_frame + int(fps * 0.5))
                    best_f = current_bottom_frame
                    best_raw_y = -1.0
                    for f in range(win_lo, win_hi + 1):
                        ry = raw_hip_y[f]
                        if ry is not None and ry > best_raw_y:
                            best_raw_y = ry
                            best_f = f
                    # Dwell time: frames within 0.015 norm of bottom y
                    dwell_frames = sum(
                        1
                        for f in range(current_start, end_f + 1)
                        if smooth_hip_y[f] is not None and (current_bottom_y - smooth_hip_y[f]) <= 0.015
                    )
                    dwell_sec = round(dwell_frames / fps, 2)
                    rep_candidates.append((current_start, best_f, end_f, dwell_sec))
                state = SquatPhase.STANDING
            elif y > current_bottom_y:
                current_bottom_y = y
                current_bottom_frame = i
                state = SquatPhase.DESCENDING

        frame_records[i]["phase"] = state.value
        frame_records[i]["rep_number"] = None

    # Only count a final rep if it nearly returned to standing (within 30% of range)
    if state == SquatPhase.ASCENDING and (n - 1 - current_start) / fps >= min_rep_duration_sec:
        last_y = smooth_hip_y[-1]
        if last_y is not None and last_y <= standing_hip_y + 0.30 * total_range:
            dwell_frames = sum(
                1
                for f in range(current_start, n)
                if smooth_hip_y[f] is not None and (current_bottom_y - smooth_hip_y[f]) <= 0.015
            )
            rep_candidates.append((current_start, current_bottom_frame, n - 1, round(dwell_frames / fps, 2)))

    reps: List[RepetitionMetrics] = []
    for idx, (sf, bf, ef, dwell_sec) in enumerate(rep_candidates, start=1):
        for f in range(sf, ef + 1):
            frame_records[f]["rep_number"] = idx
            if abs(f - bf) <= 2:
                frame_records[f]["phase"] = SquatPhase.BOTTOM.value
            elif f < bf:
                frame_records[f]["phase"] = SquatPhase.DESCENDING.value
            else:
                frame_records[f]["phase"] = SquatPhase.ASCENDING.value

        rep_frames = frame_records[sf : ef + 1]
        b_rec = frame_records[bf]
        side = b_rec.get("visible_side", "left")
        b_lm = b_rec.get("landmarks", {})

        hip_lm = b_lm.get(f"{side}_hip")
        knee_lm = b_lm.get(f"{side}_knee")
        shoulder_lm = b_lm.get(f"{side}_shoulder")
        ankle_lm = b_lm.get(f"{side}_ankle")
        heel_lm = b_lm.get(f"{side}_heel")
        toe_lm = b_lm.get(f"{side}_foot_index")

        hip_y_b = hip_lm.y if (hip_lm and hip_lm.is_observed) else None
        knee_y_b = knee_lm.y if (knee_lm and knee_lm.is_observed) else None
        ankle_y_b = ankle_lm.y if (ankle_lm and ankle_lm.is_observed) else None

        depth_margin_knee = (
            round(hip_y_b - knee_y_b, 4)
            if (hip_y_b is not None and knee_y_b is not None)
            else None
        )

        patella_top_y = None
        depth_margin_patella = None
        if hip_y_b is not None and knee_y_b is not None and ankle_y_b is not None:
            patella_top_y = round(estimate_patella_top_y(hip_y_b, knee_y_b, ankle_y_b), 4)
            depth_margin_patella = round(hip_y_b - patella_top_y, 4)

        midfoot_x_b = None
        if heel_lm and toe_lm and heel_lm.is_observed and toe_lm.is_observed:
            midfoot_x_b = round((heel_lm.x + toe_lm.x) / 2.0, 4)

        back_angles = [r["back_angle_deg"] for r in rep_frames if r.get("back_angle_deg") is not None]
        min_back = round(min(back_angles), 2) if back_angles else None
        max_back = round(max(back_angles), 2) if back_angles else None

        early_end = min(ef, bf + max(3, int(round(fps * 0.4))))
        e_rec = frame_records[early_end]
        e_lm = e_rec.get("landmarks", {})
        e_hip = e_lm.get(f"{side}_hip")
        e_shoulder = e_lm.get(f"{side}_shoulder")

        hip_rise = None
        shoulder_rise = None
        back_change_early = None
        if hip_lm and hip_lm.is_observed and e_hip and e_hip.is_observed:
            hip_rise = round(hip_lm.y - e_hip.y, 4)
        if shoulder_lm and shoulder_lm.is_observed and e_shoulder and e_shoulder.is_observed:
            shoulder_rise = round(shoulder_lm.y - e_shoulder.y, 4)
        if b_rec.get("back_angle_deg") is not None and e_rec.get("back_angle_deg") is not None:
            back_change_early = round(e_rec["back_angle_deg"] - b_rec["back_angle_deg"], 2)

        confs = []
        for r in rep_frames:
            lm = r.get("landmarks", {})
            pts = [lm.get(f"{side}_{j}") for j in ("shoulder", "hip", "knee", "ankle")]
            valid_pts = [p.visibility for p in pts if p is not None]
            if valid_pts:
                confs.append(sum(valid_pts) / len(valid_pts))
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0

        b_pts = [b_lm.get(f"{side}_{j}") for j in ("shoulder", "hip", "knee", "ankle")]
        b_valid = [p.visibility for p in b_pts if p is not None]
        bottom_conf = round(sum(b_valid) / len(b_valid), 3) if b_valid else 0.0

        if bottom_conf >= 0.80 and avg_conf >= 0.75:
            quality = "HIGH"
        elif bottom_conf >= 0.50 and avg_conf >= 0.50:
            quality = "MODERATE"
        else:
            quality = "LOW"

        obs = []
        if depth_margin_patella is not None:
            if depth_margin_patella > 0:
                obs.append(f"Hip landmark descended below estimated top of patella (margin +{depth_margin_patella:.3f} norm).")
            else:
                obs.append(f"Hip landmark remained at or above estimated top of patella (margin {depth_margin_patella:.3f} norm).")
        if b_rec.get("back_angle_deg") is not None:
            obs.append(f"Bottom back angle: {b_rec['back_angle_deg']:.1f}° from horizontal.")

        reps.append(
            RepetitionMetrics(
                rep_number=idx,
                start_frame=sf,
                bottom_frame=bf,
                end_frame=ef,
                start_timestamp=round(frame_records[sf]["timestamp"], 2),
                bottom_timestamp=round(b_rec["timestamp"], 2),
                end_timestamp=round(frame_records[ef]["timestamp"], 2),
                bottom_hip_angle_deg=b_rec.get("hip_angle_deg"),
                bottom_knee_angle_deg=b_rec.get("knee_angle_deg"),
                bottom_back_angle_deg=b_rec.get("back_angle_deg"),
                min_back_angle_deg=min_back,
                max_back_angle_deg=max_back,
                hip_y_at_bottom=round(hip_y_b, 4) if hip_y_b is not None else None,
                knee_y_at_bottom=round(knee_y_b, 4) if knee_y_b is not None else None,
                patella_top_y_at_bottom=patella_top_y,
                hip_below_knee_margin=depth_margin_knee,
                hip_below_patella_margin=depth_margin_patella,
                bottom_dwell_sec=dwell_sec,
                measurement_quality=quality,
                midfoot_x_at_bottom=midfoot_x_b,
                hip_rise_early_ascent=hip_rise,
                shoulder_rise_early_ascent=shoulder_rise,
                back_angle_change_early_ascent_deg=back_change_early,
                avg_landmark_confidence=avg_conf,
                bottom_landmark_confidence=bottom_conf,
                head_pitch_at_bottom_deg=b_rec.get("head_pitch_deg"),
                observations=obs,
            )
        )

    return reps
