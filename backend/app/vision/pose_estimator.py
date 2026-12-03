from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

from app.models.schemas import LandmarkPoint

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
    "data",
    "models",
    "pose_landmarker_full.task",
)

# MediaPipe Pose 33-landmark indices
LM_INDICES = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}


def compute_interior_angle(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    width: int = 1,
    height: int = 1,
) -> float:
    """Compute interior angle (degrees, 0-180) at vertex b formed by segments b->a and b->c.
    Coordinates are scaled by (width, height) so angles are aspect-ratio accurate.
    """
    ba = np.array([(a[0] - b[0]) * width, (a[1] - b[1]) * height], dtype=np.float64)
    bc = np.array([(c[0] - b[0]) * width, (c[1] - b[1]) * height], dtype=np.float64)
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    cos_angle = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def compute_back_angle_horizontal(
    hip: Tuple[float, float],
    shoulder: Tuple[float, float],
    width: int = 1,
    height: int = 1,
) -> float:
    """Compute back angle (degrees, 0-90) between torso plane (hip->shoulder) and horizontal floor.
    90 deg = completely vertical torso; 0 deg = completely horizontal torso.
    Consistent with Figure 2-5 (Ref p. 9).
    """
    dx = abs((shoulder[0] - hip[0]) * width)
    dy = (hip[1] - shoulder[1]) * height  # positive when shoulder is above hip
    if dx < 1e-6 and abs(dy) < 1e-6:
        return 90.0
    angle = math.degrees(math.atan2(dy, dx))
    return float(max(0.0, min(90.0, angle)))


def compute_head_pitch(
    ear: Tuple[float, float],
    nose: Tuple[float, float],
    width: int = 1,
    height: int = 1,
) -> float:
    """Estimate head pitch in degrees relative to horizontal (+ = looking up, - = looking down)."""
    dx = abs((nose[0] - ear[0]) * width)
    dy = (ear[1] - nose[1]) * height  # positive when nose is higher than ear (looking up)
    if dx < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return float(math.degrees(math.atan2(dy, dx)))


def select_visible_side(landmarks: Dict[str, LandmarkPoint]) -> str:
    """Select 'left' or 'right' based on average visibility of shoulder, hip, knee, ankle."""
    left_keys = ["left_shoulder", "left_hip", "left_knee", "left_ankle"]
    right_keys = ["right_shoulder", "right_hip", "right_knee", "right_ankle"]
    left_score = sum(landmarks[k].visibility for k in left_keys if k in landmarks) / len(left_keys)
    right_score = sum(landmarks[k].visibility for k in right_keys if k in landmarks) / len(right_keys)
    return "left" if left_score >= right_score else "right"


def estimate_pose_sequence(
    video_path: str,
    min_landmark_confidence: float = 0.5,
    model_path: str = DEFAULT_MODEL_PATH,
    progress_callback=None,
) -> Tuple[List[Dict], int, int, float]:
    """Run MediaPipe PoseLandmarker across all frames of a video.
    Returns (frame_records, width, height, fps).
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"MediaPipe PoseLandmarker model not found at {model_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )

    records: List[Dict] = []
    dominant_side: Optional[str] = None
    left_votes = 0
    right_votes = 0

    with PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        last_ts_ms = -1
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            timestamp_sec = frame_idx / fps
            ts_ms = int(round(timestamp_sec * 1000))
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_image, ts_ms)

            landmarks: Dict[str, LandmarkPoint] = {}
            if res.pose_landmarks:
                raw_lm = res.pose_landmarks[0]
                for name, idx in LM_INDICES.items():
                    pt = raw_lm[idx]
                    vis = float(getattr(pt, "visibility", 0.0) or 0.0)
                    pres = float(getattr(pt, "presence", 0.0) or 0.0)
                    landmarks[name] = LandmarkPoint(
                        x=float(pt.x),
                        y=float(pt.y),
                        visibility=round(vis, 4),
                        presence=round(pres, 4),
                        is_observed=vis >= min_landmark_confidence,
                    )
                side = select_visible_side(landmarks)
                if side == "left":
                    left_votes += 1
                else:
                    right_votes += 1

            records.append(
                {
                    "frame_number": frame_idx,
                    "timestamp": round(timestamp_sec, 4),
                    "landmarks": landmarks,
                    "visible_side": None,  # filled after dominant side consensus
                    "hip_angle_deg": None,
                    "knee_angle_deg": None,
                    "back_angle_deg": None,
                    "head_pitch_deg": None,
                }
            )

            if progress_callback and total_frames > 0 and frame_idx % 10 == 0:
                progress_callback(frame_idx / total_frames)

            frame_idx += 1

    cap.release()

    dominant_side = "left" if left_votes >= right_votes else "right"

    # Compute angles using the dominant side consistently (avoiding left/right flip jitter)
    for rec in records:
        lm = rec["landmarks"]
        rec["visible_side"] = dominant_side
        if not lm:
            continue

        s_key = f"{dominant_side}_shoulder"
        h_key = f"{dominant_side}_hip"
        k_key = f"{dominant_side}_knee"
        a_key = f"{dominant_side}_ankle"
        e_key = f"{dominant_side}_ear"
        n_key = "nose"

        shoulder = lm.get(s_key)
        hip = lm.get(h_key)
        knee = lm.get(k_key)
        ankle = lm.get(a_key)
        ear = lm.get(e_key)
        nose = lm.get(n_key)

        if shoulder and hip and knee and shoulder.is_observed and hip.is_observed and knee.is_observed:
            rec["hip_angle_deg"] = round(
                compute_interior_angle(
                    (shoulder.x, shoulder.y),
                    (hip.x, hip.y),
                    (knee.x, knee.y),
                    width,
                    height,
                ),
                2,
            )

        if hip and knee and ankle and hip.is_observed and knee.is_observed and ankle.is_observed:
            rec["knee_angle_deg"] = round(
                compute_interior_angle(
                    (hip.x, hip.y),
                    (knee.x, knee.y),
                    (ankle.x, ankle.y),
                    width,
                    height,
                ),
                2,
            )

        if shoulder and hip and shoulder.is_observed and hip.is_observed:
            rec["back_angle_deg"] = round(
                compute_back_angle_horizontal(
                    (hip.x, hip.y),
                    (shoulder.x, shoulder.y),
                    width,
                    height,
                ),
                2,
            )

        if ear and nose and ear.is_observed and nose.is_observed:
            rec["head_pitch_deg"] = round(
                compute_head_pitch((ear.x, ear.y), (nose.x, nose.y), width, height),
                2,
            )

    return records, width, height, fps
