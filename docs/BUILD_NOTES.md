# Build Notes

## Time Box & Delivery
- **Actual Build Time:** ~2.5 hours end-to-end (environment setup, PDF-to-skill extraction, CV pipeline, FastAPI backend, React/TypeScript dashboard, real-video testing, and documentation).

## Technology & Model Choices
- **MediaPipe `PoseLandmarker` (`mediapipe 1.2.3` Tasks API):** Chosen over legacy `mp.solutions.pose` (removed in MediaPipe 1.x) for accurate 33-point full-body + foot/heel/face landmarks in `RunningMode.VIDEO`.
- **OpenCV HoughCircles + Template Matching for Barbell Tracking:** Chosen as a lightweight, zero-training-data tracker that anchors on circular plate geometry near the shoulder and fails honestly (`barbell_tracking_available = False`) when plates are absent or occluded.
- **`imageio-ffmpeg` for H.264 Transcoding:** OpenCV's `mp4v` codec does not play reliably in Chrome/Edge `<video>` tags; `imageio-ffmpeg` bundles a static `ffmpeg` binary so annotated videos transcode cleanly to `libx264`/`yuv420p` without requiring a global system `ffmpeg` install.
- **OpenAI API (`gpt-4o-mini`) with Deterministic Core:** Deterministic Python rules compute all geometry, rep counts, and `MEETS_STANDARD` / `DOES_NOT_MEET_STANDARD` / `CANNOT_ASSESS` verdicts; the LLM is strictly limited to synthesizing concise coaching prose from structured evidence.

## AI Usage, Inspection & Caught Mistake
- **Delegated/Generated:** Skill schema extraction from the 35-page reference, Pydantic models, CV pipeline modules, React dashboard components, and pytest suite.
- **Inspected:** Verified reference page numbering (PDF pages 4–38 mapped to Reference pages 1–35), MediaPipe 1.2.3 API surface, angle vector geometry, and real-video pipeline outputs.
- **Meaningful Mistake Caught & Corrected:**
  1. Initial `frontend/package.json` specified `postcss@^10.4.49`, which failed `npm install` peer dependency resolution against `autoprefixer@10.7.1` (`postcss@^8.1.0`); corrected to `^8.4.49`.
  2. The environment had `fastapi 0.115.0` paired with `starlette 1.10.0`, causing `TypeError: Router.__init__() got an unexpected keyword argument 'on_startup'` on import; upgraded `fastapi` to `0.165.0` to match `starlette 1.10.0`.
  3. On Windows, `pytest` walked up above the workspace into `C:\Users\rahul\Downloads\pyproject.toml` and hit a sandbox `PermissionError`; added a local `pytest.ini` to anchor test discovery inside the repository.

## Approximate Costs
- **Build & Testing:** Local compute only (\$0 API cost during deterministic runs).
- **Per-Video Inference Cost:** \$0 when running in deterministic fallback mode; ~\$0.001–\$0.003 per video when `OPENAI_API_KEY` is enabled with `gpt-4o-mini` (~1–2K input tokens + ~400 output tokens of structured JSON).
