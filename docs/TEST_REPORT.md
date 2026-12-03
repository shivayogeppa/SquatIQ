# Test Report

## 1. Automated Unit & API Tests (`tests/test_vision_and_assessment.py`)

- `test_angle_calculations`: Verified 90°/180° interior angles, 45°/90° back angles, and positive/negative head pitch.
- `test_landmark_side_selection`: Verified dominant visible side selection (`left` vs `right`) based on landmark visibility.
- `test_rep_state_machine_counts_full_reps_and_ignores_partial`: Verified 2 full repetitions detected and 1 partial dip ignored without double-counting.
- `test_depth_assessment_and_skill_modification`: Verified `DEPTH_001` (`MEETS_STANDARD`), `STANCE_WIDTH_001` (`CANNOT_ASSESS`), and live `SkillLoader.reload()` changing `DEPTH_001` to `DOES_NOT_MEET_STANDARD` when `depth_margin_normalized` is increased in JSON without touching application code.
- `test_api_endpoints_and_validation`: Verified `/api/health`, `/api/skill`, `/api/skill/reload`, 400 rejection on invalid file extension (`.txt`), and 404 on missing `job_id`.

## 2. Common Sample & Real Side-View Squat Video Test

- **Note on Assignment Common Sample:** The assignment PDF was provided inline without the raw URL behind the "View squat video on YouTube" hyperlink on page 1.
- **Substituted Real Side-View Sample:** Downloaded a real side-view barbell squat video from YouTube via `yt-dlp` (`https://www.youtube.com/watch?v=txnwoJz-Rno`, saved to `data/test_videos/sample_side_squat.f137.mp4`).
- **Observed Pipeline Output:**
  - Processing status: `COMPLETED`
  - Repetitions detected: `3`
  - Barbell tracking: `True` (`Barbell tracked via plate-circle detection and template matching across 100% of frames.`)
  - Assessment summary across 54 criterion evaluations (18 criteria × 3 reps):
    - `MEETS_STANDARD`: `11`
    - `DOES_NOT_MEET_STANDARD`: `17`
    - `CANNOT_ASSESS`: `26` (all non-side-view criteria plus any occluded observations)
  - Annotated video: Rendered and transcoded to H.264 MP4 (`annotated.mp4`).

## 3. Difficult / Unsuitable Video Test

- **Test Case (`data/test_videos/difficult_occluded.mp4`):** Created a 150-frame clip from the real squat video with the lower body (`y >= 0.45 * height`) darkened/occluded to simulate poor framing and severe occlusion.
- **Observed Pipeline Output:**
  - Processing status: `FAILED`
  - Error reported: `No clear human subject detected in video (visible in 8% of sampled frames).`
  - Verified that invalid/occluded videos are explicitly rejected during validation rather than producing fabricated landmarks or misleading assessments.

## 4. Camera-View Validation Test (Side-View vs. Front-View)

- **Side-View Video (`data/test_videos/sample_side_squat.f137.mp4`):**
  - `validate_video`: `is_valid=True`, `camera_view="side"`, `camera_view_confidence=0.649`, `errors=[]` -> proceeded to full 3-rep analysis.
- **Front-View Video (`data/test_videos/sample_front_squat.f137.mp4`, from `https://www.youtube.com/watch?v=wrsC8u34tnY`):**
  - `validate_video`: `is_valid=False`, `camera_view="front"`, `camera_view_confidence=0.815`
  - `AnalysisPipelineService._run_pipeline`: Immediately halted at `VALIDATING` with `ProcessingStage.FAILED` and `result=None` (no pose sequence, angles, reps, or feedback generated), returning: `"Front-view (or rear-view) recording detected. Only side-view squat videos are supported — squat depth, back angle, and barbell trajectory cannot be reliably measured from the front. Please upload a clear 90° side-view recording."`

## 5. Frontend Build & Live Server Verification

- `cd frontend && npm run build` (`tsc && vite build`): Passed with 0 TypeScript or bundler errors.
- Live backend (`http://127.0.0.1:8000/api/health`) and frontend (`http://127.0.0.1:5173`): Both verified reachable (`200 OK`).
