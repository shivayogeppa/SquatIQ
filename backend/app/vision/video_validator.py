from __future__ import annotations

import os
from typing import Tuple
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

from app.models.schemas import VideoValidationReport

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
    "data",
    "models",
    "pose_landmarker_full.task",
)


def classify_frame_camera_view(
    lm,
    width: int,
    height: int,
) -> Tuple[str, float]:
    """Classify a single frame's pose as 'side', 'front', or 'uncertain' using
    aspect-ratio-corrected shoulder and hip horizontal separation relative to torso height.
    """
    l_sh, r_sh = lm[11], lm[12]
    l_hip, r_hip = lm[23], lm[24]

    # Require both shoulders and both hips to have at least minimal detection confidence
    if min(l_sh.visibility, r_sh.visibility, l_hip.visibility, r_hip.visibility) < 0.3:
        # If one side is strongly visible and the other is occluded, it may be a side profile
        left_side_vis = min(l_sh.visibility, l_hip.visibility, lm[25].visibility)
        right_side_vis = min(r_sh.visibility, r_hip.visibility, lm[26].visibility)
        if max(left_side_vis, right_side_vis) >= 0.6 and min(left_side_vis, right_side_vis) < 0.25:
            return "side", 0.7
        return "uncertain", 0.0

    shoulder_dx = abs(l_sh.x - r_sh.x) * width
    hip_dx = abs(l_hip.x - r_hip.x) * width
    torso_dy = abs(((l_sh.y + r_sh.y) / 2.0) - ((l_hip.y + r_hip.y) / 2.0)) * height

    if torso_dy < max(10.0, 0.05 * height):
        return "uncertain", 0.0

    shoulder_ratio = shoulder_dx / torso_dy
    hip_ratio = hip_dx / torso_dy

    if shoulder_ratio < 0.48 and hip_ratio < 0.42:
        conf = max(0.55, min(1.0, 1.0 - shoulder_ratio))
        return "side", round(conf, 3)

    if shoulder_ratio >= 0.62 or (shoulder_ratio >= 0.52 and hip_ratio >= 0.45):
        conf = max(0.55, min(1.0, shoulder_ratio))
        return "front", round(conf, 3)

    return "uncertain", 0.4


def validate_video(
    video_path: str,
    max_duration_sec: float = 90.0,
    min_duration_sec: float = 1.5,
    model_path: str = DEFAULT_MODEL_PATH,
) -> VideoValidationReport:
    """Validate video readability, metadata, subject visibility, and camera-view suitability.
    Rejects front-facing and uncertain camera angles before any squat analysis runs.
    """
    errors = []
    warnings = []

    if not os.path.exists(video_path):
        return VideoValidationReport(is_valid=False, errors=["Video file does not exist."])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return VideoValidationReport(
            is_valid=False,
            errors=["Unable to open video file. Unsupported or corrupted video format."],
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if width <= 0 or height <= 0 or frame_count <= 0:
        cap.release()
        return VideoValidationReport(
            is_valid=False,
            errors=["Video has invalid dimensions or zero frames."],
        )

    if fps <= 0:
        fps = 30.0
        warnings.append("Video FPS metadata missing; defaulting to 30.0 FPS.")

    duration_sec = frame_count / fps
    orientation = "landscape" if width >= height else "portrait"

    if duration_sec < min_duration_sec:
        errors.append(f"Video is too short ({duration_sec:.1f}s). Minimum duration is {min_duration_sec:.1f}s.")
    if duration_sec > max_duration_sec:
        errors.append(f"Video is too long ({duration_sec:.1f}s). Maximum duration is {max_duration_sec:.0f}s.")
    if min(width, height) < 240:
        errors.append(f"Resolution ({width}x{height}) is too low for reliable pose estimation (min 240p).")
    if fps < 10.0:
        warnings.append(f"Low frame rate ({fps:.1f} FPS) may reduce bottom-position precision.")
    if orientation == "portrait":
        warnings.append("Portrait orientation detected; ensure full body and barbell fit within the horizontal frame.")

    # Sample up to 12 evenly spaced frames to verify subject visibility and camera view
    sample_indices = [int(i * (frame_count - 1) / 11) for i in range(min(12, frame_count))]
    visible_frames = 0
    side_votes = 0
    front_votes = 0
    uncertain_votes = 0
    view_confs = []

    if os.path.exists(model_path):
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.4,
            min_pose_presence_confidence=0.4,
        )
        with PoseLandmarker.create_from_options(options) as landmarker:
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect(mp_image)
                if not res.pose_landmarks:
                    continue
                lm = res.pose_landmarks[0]
                left_vis = min(lm[11].visibility, lm[23].visibility, lm[25].visibility)
                right_vis = min(lm[12].visibility, lm[24].visibility, lm[26].visibility)
                if max(left_vis, right_vis) >= 0.4:
                    visible_frames += 1
                    view_label, conf = classify_frame_camera_view(lm, width, height)
                    view_confs.append(conf)
                    if view_label == "side":
                        side_votes += 1
                    elif view_label == "front":
                        front_votes += 1
                    else:
                        uncertain_votes += 1
    else:
        warnings.append("Pose model file missing during pre-validation; skipping subject pre-check.")
        visible_frames = len(sample_indices)
        side_votes = len(sample_indices)

    cap.release()

    subject_visibility_ratio = visible_frames / max(1, len(sample_indices))
    camera_view = "unknown"
    camera_view_confidence = 0.0
    side_view_suitable = False

    if subject_visibility_ratio < 0.25 or visible_frames < 2:
        errors.append(
            f"No clear human subject detected in video (visible in {subject_visibility_ratio*100:.0f}% of sampled frames)."
        )
    else:
        side_frac = side_votes / visible_frames
        front_frac = front_votes / visible_frames
        avg_conf = sum(view_confs) / max(1, len(view_confs))

        if side_frac >= 0.65:
            camera_view = "side"
            camera_view_confidence = round(side_frac * avg_conf, 3)
            side_view_suitable = True
        elif front_frac >= 0.5 or (front_frac > side_frac and front_frac >= 0.4):
            camera_view = "front"
            camera_view_confidence = round(front_frac * avg_conf, 3)
            errors.append(
                "Front-view (or rear-view) recording detected. Only side-view squat videos are supported — "
                "squat depth, back angle, and barbell trajectory cannot be reliably measured from the front. "
                "Please upload a clear 90° side-view recording."
            )
        else:
            camera_view = "uncertain"
            camera_view_confidence = round(max(side_frac, front_frac) * 0.5, 3)
            errors.append(
                "Camera angle is uncertain (oblique angle, moving camera, or inconsistent framing). "
                "To avoid misleading measurements, please upload a clearer stationary side-view recording."
            )

    return VideoValidationReport(
        is_valid=len(errors) == 0,
        width=width,
        height=height,
        fps=round(fps, 2),
        duration_sec=round(duration_sec, 2),
        frame_count=frame_count,
        orientation=orientation,
        subject_visibility_ratio=round(subject_visibility_ratio, 3),
        camera_view=camera_view,
        camera_view_confidence=camera_view_confidence,
        side_view_suitable=side_view_suitable,
        warnings=warnings,
        errors=errors,
    )
