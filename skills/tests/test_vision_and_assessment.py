from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile

import httpx
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.analysis.assessment_engine import run_deterministic_assessment
from app.analysis.skill_loader import SkillLoader
from app.main import app
from app.models.schemas import (
    AssessmentResultEnum,
    LandmarkPoint,
    RepetitionMetrics,
    VideoValidationReport,
)
from app.vision.pose_estimator import (
    compute_back_angle_horizontal,
    compute_head_pitch,
    compute_interior_angle,
    select_visible_side,
)
from app.vision.rep_detector import detect_repetitions
from app.vision.video_validator import classify_frame_camera_view


def test_camera_view_classification():
    class Pt:
        def __init__(self, x, y, visibility=0.95):
            self.x = x
            self.y = y
            self.visibility = visibility

    def make_lm(l_sh_x, r_sh_x, l_hip_x, r_hip_x):
        lm = {i: Pt(0.5, 0.5, 0.9) for i in range(33)}
        lm[11] = Pt(l_sh_x, 0.3, 0.95)
        lm[12] = Pt(r_sh_x, 0.3, 0.95)
        lm[23] = Pt(l_hip_x, 0.6, 0.95)
        lm[24] = Pt(r_hip_x, 0.6, 0.95)
        return lm

    # Side-view: shoulders and hips overlap horizontally
    v_side, _ = classify_frame_camera_view(make_lm(0.50, 0.52, 0.49, 0.51), 1000, 1000)
    assert v_side == "side"

    # Front-view: wide shoulders and hips relative to torso height (0.3)
    v_front, _ = classify_frame_camera_view(make_lm(0.38, 0.62, 0.42, 0.58), 1000, 1000)
    assert v_front == "front"

    # Oblique / uncertain: intermediate separation
    v_uncertain, _ = classify_frame_camera_view(make_lm(0.42, 0.58, 0.45, 0.55), 1000, 1000)
    assert v_uncertain == "uncertain"


def test_angle_calculations():
    # Right angle at origin (0,1) -> (0,0) -> (1,0)
    ang = compute_interior_angle((0.0, 1.0), (0.0, 0.0), (1.0, 0.0), width=100, height=100)
    assert abs(ang - 90.0) < 1e-3

    # Straight 180 deg
    ang_straight = compute_interior_angle((0.0, 0.0), (0.5, 0.0), (1.0, 0.0), width=100, height=100)
    assert abs(ang_straight - 180.0) < 1e-3

    # Back angle: 45 deg torso
    back_45 = compute_back_angle_horizontal((0.5, 0.5), (0.6, 0.4), width=100, height=100)
    assert abs(back_45 - 45.0) < 1e-3

    # Vertical torso -> 90 deg
    back_90 = compute_back_angle_horizontal((0.5, 0.8), (0.5, 0.3), width=100, height=100)
    assert abs(back_90 - 90.0) < 1e-3

    # Head pitch looking up vs down
    up = compute_head_pitch((0.4, 0.3), (0.5, 0.2), width=100, height=100)
    down = compute_head_pitch((0.4, 0.2), (0.5, 0.3), width=100, height=100)
    assert up > 30.0
    assert down < -30.0


def test_landmark_side_selection():
    lm = {
        "left_shoulder": LandmarkPoint(x=0.5, y=0.3, visibility=0.95, is_observed=True),
        "left_hip": LandmarkPoint(x=0.5, y=0.5, visibility=0.92, is_observed=True),
        "left_knee": LandmarkPoint(x=0.5, y=0.7, visibility=0.90, is_observed=True),
        "left_ankle": LandmarkPoint(x=0.5, y=0.9, visibility=0.88, is_observed=True),
        "right_shoulder": LandmarkPoint(x=0.5, y=0.3, visibility=0.2, is_observed=False),
        "right_hip": LandmarkPoint(x=0.5, y=0.5, visibility=0.2, is_observed=False),
        "right_knee": LandmarkPoint(x=0.5, y=0.7, visibility=0.2, is_observed=False),
        "right_ankle": LandmarkPoint(x=0.5, y=0.9, visibility=0.2, is_observed=False),
    }
    assert select_visible_side(lm) == "left"


def test_rep_state_machine_counts_full_reps_and_ignores_partial():
    fps = 30.0
    records = []
    # Build 2 full squats + 1 tiny partial dip (should be ignored)
    # Standing hip_y = 0.45, bottom hip_y = 0.72
    def add_segment(ys):
        for y in ys:
            idx = len(records)
            records.append(
                {
                    "frame_number": idx,
                    "timestamp": idx / fps,
                    "visible_side": "left",
                    "landmarks": {
                        "left_shoulder": LandmarkPoint(x=0.52, y=y - 0.2, visibility=0.9, is_observed=True),
                        "left_hip": LandmarkPoint(x=0.45, y=y, visibility=0.9, is_observed=True),
                        "left_knee": LandmarkPoint(x=0.55, y=0.68, visibility=0.9, is_observed=True),
                        "left_ankle": LandmarkPoint(x=0.50, y=0.88, visibility=0.9, is_observed=True),
                    },
                    "hip_angle_deg": 75.0 if y > 0.65 else 165.0,
                    "knee_angle_deg": 80.0 if y > 0.65 else 170.0,
                    "back_angle_deg": 45.0 if y > 0.65 else 85.0,
                    "head_pitch_deg": -5.0,
                }
            )

    import numpy as np

    add_segment([0.45] * 15)
    # Rep 1: descent + ascent (40 frames)
    add_segment(np.linspace(0.45, 0.72, 20).tolist())
    add_segment(np.linspace(0.72, 0.45, 20).tolist())
    add_segment([0.45] * 10)
    # Partial tiny dip (0.45 -> 0.49 -> 0.45, should NOT count)
    add_segment(np.linspace(0.45, 0.49, 6).tolist())
    add_segment(np.linspace(0.49, 0.45, 6).tolist())
    add_segment([0.45] * 10)
    # Rep 2: descent + ascent (40 frames)
    add_segment(np.linspace(0.45, 0.71, 20).tolist())
    add_segment(np.linspace(0.71, 0.45, 20).tolist())
    add_segment([0.45] * 15)

    reps = detect_repetitions(records, fps=fps)
    assert len(reps) == 2
    assert reps[0].rep_number == 1
    assert reps[1].rep_number == 2
    assert reps[0].hip_below_knee_margin > 0


def test_depth_assessment_and_skill_modification():
    skill_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "skills", "squat_analysis_skill.json")
    )
    with open(skill_path, "r", encoding="utf-8") as f:
        base_skill = json.load(f)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_skill_path = os.path.join(tmpdir, "skill.json")
        with open(tmp_skill_path, "w", encoding="utf-8") as f:
            json.dump(base_skill, f)

        loader = SkillLoader(tmp_skill_path)
        val = VideoValidationReport(is_valid=True, side_view_suitable=True)

        rep_good = RepetitionMetrics(
            rep_number=1,
            start_frame=10,
            bottom_frame=30,
            end_frame=50,
            start_timestamp=0.33,
            bottom_timestamp=1.0,
            end_timestamp=1.67,
            bottom_hip_angle_deg=70.0,
            bottom_knee_angle_deg=78.0,
            bottom_back_angle_deg=45.0,
            min_back_angle_deg=44.0,
            max_back_angle_deg=85.0,
            hip_y_at_bottom=0.70,
            knee_y_at_bottom=0.68,
            patella_top_y_at_bottom=0.66,
            hip_below_knee_margin=0.02,
            hip_below_patella_margin=0.04,
            hip_rise_early_ascent=0.05,
            shoulder_rise_early_ascent=0.05,
            back_angle_change_early_ascent_deg=2.0,
            avg_landmark_confidence=0.92,
            bottom_landmark_confidence=0.92,
        )

        findings = run_deterministic_assessment(
            loader.get_skill(), [rep_good], val, barbell_tracking_available=False
        )
        depth_f = next(f for f in findings if f.criterion_id == "DEPTH_001")
        assert depth_f.result == AssessmentResultEnum.MEETS_STANDARD
        assert depth_f.reference_page == 2

        stance_f = next(f for f in findings if f.criterion_id == "STANCE_WIDTH_001")
        assert stance_f.result == AssessmentResultEnum.CANNOT_ASSESS

        # Modify skill file without changing application code: require margin > 0.05
        base_skill["configurable_parameters"]["depth_margin_normalized"] = 0.05
        with open(tmp_skill_path, "w", encoding="utf-8") as f:
            json.dump(base_skill, f)
        loader.reload()

        findings_after = run_deterministic_assessment(
            loader.get_skill(), [rep_good], val, barbell_tracking_available=False
        )
        depth_f2 = next(f for f in findings_after if f.criterion_id == "DEPTH_001")
        assert depth_f2.result == AssessmentResultEnum.DOES_NOT_MEET_STANDARD


def test_api_endpoints_and_validation(monkeypatch):
    from fastapi import HTTPException, UploadFile
    from io import BytesIO
    from app.core.database import repository
    from app.api.routes import (
        analyze_video,
        get_analysis_status,
        get_skill,
        health_check,
        reload_skill,
    )

    monkeypatch.setattr(repository, "get_job", lambda _job_id: None)

    h = health_check()
    assert h["status"] == "ok"

    sk = get_skill()
    assert len(sk["criteria"]) == 18

    rel = reload_skill()
    assert rel["status"] == "reloaded"

    # Reject invalid extension
    bad_file = UploadFile(filename="not_a_video.txt", file=BytesIO(b"hello"))
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(analyze_video(bad_file))
    assert exc_info.value.status_code == 400

    # Missing job
    with pytest.raises(HTTPException) as exc_missing:
        get_analysis_status("nonexistent123")
    assert exc_missing.value.status_code == 404
