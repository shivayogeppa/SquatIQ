# SquatIQ System Architecture

## Overview

SquatIQ separates **computer vision**, **skill specification**, **deterministic rule evaluation**, **LLM coaching synthesis**, and **presentation** into distinct layers so that assessment standards can evolve independently of the CV pipeline.

## Data Flow

1. **Upload & Validation (`backend/app/api/routes.py`, `backend/app/vision/video_validator.py`)**
   - `POST /api/analyze` streams the uploaded file to `data/jobs/<job_id>/original.<ext>` and enqueues `AnalysisPipelineService._run_pipeline` on a `ThreadPoolExecutor`.
   - `validate_video` checks OpenCV readability, dimensions, FPS, duration, and samples up to 12 frames with `PoseLandmarker` to verify human subject presence and side-view geometry.
2. **Pose & Angle Extraction (`backend/app/vision/pose_estimator.py`)**
   - `estimate_pose_sequence` runs MediaPipe `PoseLandmarker` (`RunningMode.VIDEO`) across all frames.
   - Selects the dominant visible side (`left` vs `right`) across the video to avoid frame-to-frame left/right flip jitter.
   - Marks each landmark `is_observed = visibility >= min_landmark_confidence`.
   - Computes aspect-ratio-corrected 2D angles: `hip_angle_deg`, `knee_angle_deg`, `back_angle_deg`, and `head_pitch_deg`.
3. **Barbell Tracking (`backend/app/vision/barbell_tracker.py`)**
   - `track_barbell_in_video` searches around the standing shoulder ROI using `cv2.HoughCircles` to locate the barbell plate/sleeve end, then tracks forward and backward via `cv2.matchTemplate`.
   - If lock fails or coverage < 35%, `barbell_tracking_available` is set to `False` and no trajectory is fabricated.
4. **Repetition Detection (`backend/app/vision/rep_detector.py`)**
   - `detect_repetitions` smooths `hip_y` and applies a 4-state hysteresis machine (`STANDING -> DESCENDING -> BOTTOM -> ASCENDING -> STANDING`) to isolate complete repetitions and bottom frames.
5. **Deterministic Assessment (`backend/app/analysis/skill_loader.py`, `backend/app/analysis/assessment_engine.py`)**
   - `SkillLoader` loads `skills/squat_analysis_skill.json`.
   - `run_deterministic_assessment` evaluates each criterion per repetition into `MEETS_STANDARD`, `DOES_NOT_MEET_STANDARD`, or `CANNOT_ASSESS` with exact `reference_page` citations and observed measurements.
6. **AI Feedback Agent (`backend/app/agents/feedback_agent.py`)**
   - `SquatFeedbackAgent` optionally calls OpenAI (`gpt-4o-mini` by default) with deterministic evidence only; it cannot override measurements or verdicts and falls back to deterministic skill guidance if `OPENAI_API_KEY` is unset.
7. **Annotated Video Rendering (`backend/app/vision/video_annotator.py`)**
   - `render_annotated_video` draws observed skeleton segments, knee-level depth line, barbell trail, and a top-left HUD, then transcodes via `imageio-ffmpeg` (`libx264`, `yuv420p`, `+faststart`) for universal HTML5 playback.
8. **Frontend Dashboard (`frontend/src/`)**
   - React + TypeScript + Tailwind CSS + Recharts + Lucide Icons communicating via Vite proxy (`/api` -> `127.0.0.1:8000`).
