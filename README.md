# SquatIQ — AI-Powered Squat Analysis

SquatIQ is an end-to-end computer vision and document-grounded barbell squat analysis web application. It accepts newly uploaded side-view squat videos, tracks human body landmarks and the barbell, detects individual repetitions and bottom positions, generates an annotated H.264 video, and evaluates each repetition against a structured, inspectable skill extracted from the 35-page squat technique reference (`Reference Pages 1–35`, combined PDF pages `4–38`).

## Features

- **Document-Derived Agent Skill (`skills/squat_analysis_skill.json`):** 18 structured criteria with exact reference page citations (`Ref pp. 1–35`), required landmarks, side-view assessability flags, and live reload (`POST /api/skill/reload`) without rewriting CV code.
- **Video Validation & Async Processing:** Drag-and-drop uploader with 9-stage live progress tracking, format/duration/resolution checks, and subject visibility pre-screening.
- **Real Computer Vision Engine:**
  - **Pose Estimation:** MediaPipe `PoseLandmarker` (`RunningMode.VIDEO`) tracking shoulders, hips, knees, ankles, heels, feet, ears, and nose, with intelligent dominant-side selection and explicit `is_observed` confidence gating.
  - **Barbell Tracking:** OpenCV Hough-circle plate detection + local template matching across frames (reports unavailable instead of fabricating when lock fails).
  - **Repetition State Machine:** Smoothed hip vertical trajectory with hysteresis (`STANDING -> DESCENDING -> BOTTOM -> ASCENDING -> STANDING`), ignoring partial dips.
  - **Anatomical Depth & Joint Angles:** Hip angle, knee angle, back angle from horizontal (Fig. 2-5, Ref p. 9), and hip-below-top-of-patella depth comparison (Fig. 2-1, Ref p. 2 & p. 15).
- **Annotated Video & Interactive Dashboard:** H.264 MP4 overlay video with skeleton, depth reference line, barbell trajectory trail, rep/phase HUD, Recharts angle & bar-path plots, and per-rep evidence cards.
- **Graceful AI Feedback Agent:** Uses OpenAI (`OPENAI_API_KEY`) when configured to refine coaching explanations strictly from deterministic measurements, with full deterministic fallback when no API key is set.

## Technology Stack

- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide Icons
- **Backend:** Python 3.11, FastAPI, Pydantic, OpenCV, MediaPipe Tasks (`PoseLandmarker`), NumPy, `imageio-ffmpeg`, OpenAI Python SDK
- **Persistence:** Local filesystem (`data/jobs/<job_id>/result.json` + MP4 artifacts), structured for straightforward migration to Supabase Storage + Postgres.

## Prerequisites

- Python 3.11+
- Node.js 20+ and npm
- MediaPipe `pose_landmarker_full.task` stored at `data/models/pose_landmarker_full.task`

## Installation & Environment Setup

1. Copy `.env.example` to `.env` and optionally set `OPENAI_API_KEY`:
   ```bash
   cp .env.example .env
   ```
2. Install backend dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```
3. Install frontend dependencies:
   ```bash
   cd frontend
   npm install
   cd ..
   ```

## Running the Application

1. **Start the Backend API** (from `backend/`):
   ```bash
   cd backend
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start the Frontend Dev Server** (from `frontend/`):
   ```bash
   cd frontend
   npm run dev -- --host 127.0.0.1 --port 5173
   ```
3. Open `http://127.0.0.1:5173` in your browser.

## API Endpoints

- `GET /api/health` — Service health, skill version, and OpenAI key status.
- `POST /api/analyze` — Upload a squat video (`.mp4`, `.mov`, `.avi`, `.webm`, `.mkv`, max 100 MB / 90s) and start async analysis.
- `GET /api/analyze/{job_id}` — Poll 9-stage processing status and error details.
- `GET /api/results/{job_id}` — Retrieve full structured `AnalysisResult` JSON.
- `GET /api/video/{job_id}/annotated` — Stream/download annotated H.264 MP4 video.
- `GET /api/video/{job_id}/original` — Stream original uploaded video for comparison.
- `GET /api/skill` — Inspect the currently loaded `squat_analysis_skill.json`.
- `POST /api/skill/reload` — Reload `squat_analysis_skill.json` from disk without restarting.

## Video Requirements

- Side-view camera angle (~90° perpendicular to the lifter), stationary tripod recommended.
- Full body visible from head to feet across all repetitions.
- Supported formats: `.mp4`, `.mov`, `.avi`, `.webm`, `.mkv`; max 100 MB; duration 1.5s–90s; minimum 240p resolution.
