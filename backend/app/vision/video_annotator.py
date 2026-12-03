from __future__ import annotations

import math
import os
import subprocess
from typing import Dict, List, Optional, Tuple

import cv2
import imageio_ffmpeg

from app.vision.pose_estimator import LM_INDICES

# Exact BGR color constants matching specification:
# Hip = Cyan, Knee = Green, Back = Yellow, Barbell = Magenta
COLOR_HIP_CYAN = (255, 255, 0)       # BGR Cyan
COLOR_KNEE_GREEN = (0, 255, 0)       # BGR Green
COLOR_BACK_YELLOW = (0, 255, 255)    # BGR Yellow
COLOR_SKELETON = (220, 230, 240)     # Clean light neutral for non-angle limbs
COLOR_BARBELL = (255, 60, 220)       # BGR Magenta (distinct from body skeleton)
COLOR_BARBELL_EST = (0, 180, 255)    # BGR Amber for interpolated occlusion gap


def _to_px(x: float, y: float, w: int, h: int) -> Tuple[int, int]:
    return int(round(x * w)), int(round(y * h))


def _draw_angle_arc(
    frame,
    vertex_px: Tuple[int, int],
    p1_px: Tuple[int, int],
    p2_px: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 28,
) -> None:
    """Draw the interior angle arc at vertex_px between rays vertex->p1 and vertex->p2."""
    vx, vy = vertex_px
    a1 = math.degrees(math.atan2(p1_px[1] - vy, p1_px[0] - vx))
    a2 = math.degrees(math.atan2(p2_px[1] - vy, p2_px[0] - vx))
    diff = (a2 - a1 + 360.0) % 360.0
    if diff > 180.0:
        a1, a2 = a2, a1
        diff = 360.0 - diff
    cv2.ellipse(frame, (vx, vy), (radius, radius), 0.0, a1, a1 + diff, color, 2, cv2.LINE_AA)


def draw_skeleton(
    frame,
    lm: Dict,
    side: str,
    width: int,
    height: int,
) -> None:
    """Single clearly defined skeleton drawing function.
    Draws only valid anatomical connections on the selected visible side (`left` or `right`)
    after checking landmark visibility (`is_observed`). Never mixes left and right landmarks.
    """
    connections = [
        (f"{side}_ear", f"{side}_shoulder", COLOR_SKELETON, 2),
        (f"{side}_shoulder", f"{side}_elbow", COLOR_SKELETON, 2),
        (f"{side}_elbow", f"{side}_wrist", COLOR_SKELETON, 2),
        (f"{side}_shoulder", f"{side}_hip", COLOR_BACK_YELLOW, 3),   # Torso
        (f"{side}_hip", f"{side}_knee", COLOR_KNEE_GREEN, 3),      # Femur
        (f"{side}_knee", f"{side}_ankle", COLOR_KNEE_GREEN, 3),    # Tibia
        (f"{side}_ankle", f"{side}_heel", COLOR_SKELETON, 2),
        (f"{side}_heel", f"{side}_foot_index", COLOR_SKELETON, 2),
    ]

    for k1, k2, col, lw in connections:
        p1 = lm.get(k1)
        p2 = lm.get(k2)
        if p1 and p2 and p1.is_observed and p2.is_observed:
            cv2.line(
                frame,
                _to_px(p1.x, p1.y, width, height),
                _to_px(p2.x, p2.y, width, height),
                col,
                lw,
                cv2.LINE_AA,
            )

    joint_colors = [
        (f"{side}_shoulder", COLOR_BACK_YELLOW),
        (f"{side}_hip", COLOR_HIP_CYAN),
        (f"{side}_knee", COLOR_KNEE_GREEN),
        (f"{side}_ankle", COLOR_SKELETON),
        (f"{side}_heel", COLOR_SKELETON),
        (f"{side}_foot_index", COLOR_SKELETON),
    ]
    for k, col in joint_colors:
        pt = lm.get(k)
        if pt and pt.is_observed:
            px, py = _to_px(pt.x, pt.y, width, height)
            cv2.circle(frame, (px, py), 5, col, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 6, (15, 15, 15), 1, cv2.LINE_AA)


def _draw_angles_and_depth(
    frame,
    rec: Dict,
    lm: Dict,
    side: str,
    phase: str,
    width: int,
    height: int,
    font: int,
    scale: float,
) -> None:
    """Draw angle arcs + numerical labels next to each joint and the anatomical depth comparison."""
    s = lm.get(f"{side}_shoulder")
    h_pt = lm.get(f"{side}_hip")
    k = lm.get(f"{side}_knee")
    a = lm.get(f"{side}_ankle")

    arc_r = max(20, int(0.035 * height))

    # Hip angle: Shoulder -> Hip -> Knee (Cyan)
    hip_a = rec.get("hip_angle_deg")
    if hip_a is not None and s and h_pt and k and s.is_observed and h_pt.is_observed and k.is_observed:
        s_px = _to_px(s.x, s.y, width, height)
        h_px = _to_px(h_pt.x, h_pt.y, width, height)
        k_px = _to_px(k.x, k.y, width, height)
        _draw_angle_arc(frame, h_px, s_px, k_px, COLOR_HIP_CYAN, radius=arc_r)
        cv2.putText(
            frame,
            f"Hip {hip_a:.0f}deg",
            (min(width - 130, h_px[0] + 16), max(20, h_px[1] - 18)),
            font,
            scale * 0.65,
            COLOR_HIP_CYAN,
            2,
            cv2.LINE_AA,
        )

    # Knee angle: Hip -> Knee -> Ankle (Green)
    knee_a = rec.get("knee_angle_deg")
    if knee_a is not None and h_pt and k and a and h_pt.is_observed and k.is_observed and a.is_observed:
        h_px = _to_px(h_pt.x, h_pt.y, width, height)
        k_px = _to_px(k.x, k.y, width, height)
        a_px = _to_px(a.x, a.y, width, height)
        _draw_angle_arc(frame, k_px, h_px, a_px, COLOR_KNEE_GREEN, radius=arc_r)
        cv2.putText(
            frame,
            f"Knee {knee_a:.0f}deg",
            (min(width - 120, k_px[0] + 14), max(20, k_px[1] + 5)),
            font,
            scale * 0.65,
            COLOR_KNEE_GREEN,
            2,
            cv2.LINE_AA,
        )

    # Back angle: Torso relative to horizontal floor at hip (Yellow)
    back_a = rec.get("back_angle_deg")
    if back_a is not None and s and h_pt and s.is_observed and h_pt.is_observed:
        s_px = _to_px(s.x, s.y, width, height)
        h_px = _to_px(h_pt.x, h_pt.y, width, height)
        horiz_dir = 1 if s_px[0] >= h_px[0] else -1
        horiz_px = (max(0, min(width - 1, h_px[0] + horiz_dir * int(arc_r * 2.2))), h_px[1])
        cv2.line(frame, h_px, horiz_px, COLOR_BACK_YELLOW, 2, cv2.LINE_AA)
        _draw_angle_arc(frame, h_px, s_px, horiz_px, COLOR_BACK_YELLOW, radius=int(arc_r * 1.35))
        mid_torso = ((s_px[0] + h_px[0]) // 2, (s_px[1] + h_px[1]) // 2)
        cv2.putText(
            frame,
            f"Back {back_a:.0f}deg",
            (max(8, mid_torso[0] - 85), max(20, mid_torso[1])),
            font,
            scale * 0.65,
            COLOR_BACK_YELLOW,
            2,
            cv2.LINE_AA,
        )

    # Squat-depth comparison: Hip landmark vs Estimated Top of Patella (Ref pp. 2, 15)
    if (
        h_pt
        and k
        and a
        and h_pt.is_observed
        and k.is_observed
        and a.is_observed
        and phase in ("DESCENDING", "BOTTOM", "ASCENDING")
    ):
        hx, hy = _to_px(h_pt.x, h_pt.y, width, height)
        kx, ky = _to_px(k.x, k.y, width, height)
        shank_dy = max(0.02, abs(a.y - k.y))
        patella_top_y = k.y - 0.10 * shank_dy
        _, py_pat = _to_px(k.x, patella_top_y, width, height)

        below_patella = hy > py_pat
        comp_col = (0, 230, 100) if below_patella else (0, 120, 255)

        # Horizontal reference at estimated top of patella
        cv2.line(frame, (max(0, kx - 80), py_pat), (min(width, kx + 80), py_pat), (0, 215, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, (kx, py_pat), 4, (0, 215, 255), -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            "PATELLA TOP (EST)",
            (min(width - 170, kx + 10), max(16, py_pat - 8)),
            font,
            scale * 0.5,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )

        # Vertical comparison line from hip y to patella_top y at hip x
        cv2.line(frame, (hx, hy), (hx, py_pat), comp_col, 2, cv2.LINE_AA)
        cv2.line(frame, (max(0, hx - 16), hy), (min(width, hx + 16), hy), comp_col, 2, cv2.LINE_AA)


def _draw_debug_overlay(
    frame,
    rec: Dict,
    lm: Dict,
    side: str,
    width: int,
    height: int,
    font: int,
) -> None:
    """Technical debugging overlay showing all raw MediaPipe landmarks, indices,
    visibility/presence scores, selected side, and missing/occluded landmarks.
    """
    missing = []
    for name, idx in LM_INDICES.items():
        pt = lm.get(name)
        if pt is None:
            missing.append(f"{idx}:{name}")
            continue
        px, py = _to_px(pt.x, pt.y, width, height)
        col = (0, 255, 0) if pt.is_observed else (0, 0, 255)
        cv2.circle(frame, (px, py), 3, col, -1)
        if name.startswith(side) or name == "nose":
            label = f"{idx}:{name.replace(side + '_', '')[0:4]} v={pt.visibility:.2f} p={pt.presence:.2f}"
            cv2.putText(frame, label, (min(width - 140, px + 5), max(12, py)), font, 0.35, col, 1, cv2.LINE_AA)
        if not pt.is_observed and name.startswith(side):
            missing.append(f"{idx}:{name}(v={pt.visibility:.2f})")

    dbg_text = f"DEBUG | Side={side.upper()} | Missing/LowVis: {', '.join(missing) if missing else 'None'}"
    cv2.rectangle(frame, (8, height - 28), (width - 8, height - 6), (10, 10, 15), -1)
    cv2.putText(frame, dbg_text[:110], (14, height - 12), font, 0.42, (180, 240, 255), 1, cv2.LINE_AA)


def render_annotated_video(
    input_video_path: str,
    output_video_path: str,
    frame_records: List[Dict],
    width: int,
    height: int,
    fps: float,
    debug: bool = False,
) -> str:
    """Render an annotated video with anatomically consistent skeleton, joint angle arcs,
    patella-top depth reference, separate barbell trajectory, and H.264 encoding.
    """
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    raw_tmp_path = output_video_path + ".raw.mp4"

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video for annotation: {input_video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_tmp_path, fourcc, fps, (width, height))

    bar_trail: List[Tuple[int, int]] = []
    last_rep_num = None
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(1.0, height / 720.0 * 0.7))
    thickness = max(1, int(round(scale * 2.2)))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        rec = frame_records[frame_idx] if frame_idx < len(frame_records) else {}
        side = rec.get("visible_side", "left")
        lm = rec.get("landmarks", {})
        phase = rec.get("phase", "STANDING")
        rep_num = rec.get("rep_number")

        if rep_num != last_rep_num:
            bar_trail = []
            last_rep_num = rep_num

        # 1. Skeleton (single consistent side, observed landmarks only)
        draw_skeleton(frame, lm, side, width, height)

        # 2. Angle arcs + labels + patella-top depth comparison
        _draw_angles_and_depth(frame, rec, lm, side, phase, width, height, font, scale)

        # 3. Separate Barbell Annotation (never drawn from body landmarks)
        bar = rec.get("barbell")
        bar_status = "BAR: OCCLUDED"
        if bar is not None:
            bx, by = _to_px(bar.x, bar.y, width, height)
            is_obs = getattr(bar, "is_observed", True)
            bar_trail.append((bx, by))
            if len(bar_trail) > 120:
                bar_trail.pop(0)
            for i in range(1, len(bar_trail)):
                cv2.line(frame, bar_trail[i - 1], bar_trail[i], COLOR_BARBELL, 2, cv2.LINE_AA)
            if is_obs:
                cv2.circle(frame, (bx, by), 7, COLOR_BARBELL, -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, "BAR", (bx + 10, by - 8), font, scale * 0.55, COLOR_BARBELL, 1, cv2.LINE_AA)
                bar_status = f"BAR: {bar.confidence:.2f}"
            else:
                cv2.circle(frame, (bx, by), 8, COLOR_BARBELL_EST, 2, cv2.LINE_AA)
                cv2.putText(frame, "BAR (EST)", (bx + 10, by - 8), font, scale * 0.55, COLOR_BARBELL_EST, 1, cv2.LINE_AA)
                bar_status = "BAR: EST (GAP)"

        # 4. Top-left HUD
        hud_w = min(width - 20, int(310 * max(0.8, scale / 0.7)))
        hud_h = int(146 * max(0.8, scale / 0.7))
        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (12 + hud_w, 12 + hud_h), (15, 20, 30), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        rep_txt = f"REP {rep_num}" if rep_num is not None else "PREP / STAND"
        phase_col = (0, 220, 255) if phase == "BOTTOM" else (255, 255, 255)
        cv2.putText(frame, f"{rep_txt} | {phase} ({side.upper()})", (22, 36), font, scale * 0.85, phase_col, thickness, cv2.LINE_AA)

        hip_a = rec.get("hip_angle_deg")
        knee_a = rec.get("knee_angle_deg")
        back_a = rec.get("back_angle_deg")
        cv2.putText(frame, f"Hip: {hip_a:.0f} deg" if hip_a is not None else "Hip: --", (22, 64), font, scale * 0.78, COLOR_HIP_CYAN, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Knee: {knee_a:.0f} deg" if knee_a is not None else "Knee: --", (22, 88), font, scale * 0.78, COLOR_KNEE_GREEN, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Back: {back_a:.0f} deg" if back_a is not None else "Back: --", (22, 112), font, scale * 0.78, COLOR_BACK_YELLOW, 1, cv2.LINE_AA)
        cv2.putText(frame, bar_status, (22, 136), font, scale * 0.72, COLOR_BARBELL if bar is not None else (160, 170, 185), 1, cv2.LINE_AA)

        if debug:
            _draw_debug_overlay(frame, rec, lm, side, width, height, font)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        raw_tmp_path,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        output_video_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0 and os.path.exists(output_video_path):
        try:
            os.remove(raw_tmp_path)
        except OSError:
            pass
        return output_video_path

    os.replace(raw_tmp_path, output_video_path)
    return output_video_path
