from __future__ import annotations

import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, Optional

from app.agents.feedback_agent import SquatFeedbackAgent
from app.core.database import repository, upload_file
from app.analysis.assessment_engine import run_deterministic_assessment
from app.analysis.skill_loader import SkillLoader
from app.models.schemas import (
    AnalysisResult,
    AssessmentResultEnum,
    JobStatusResponse,
    ProcessingStage,
)
from app.vision.barbell_tracker import enrich_reps_with_barbell_metrics, track_barbell_in_video
from app.vision.pose_estimator import estimate_pose_sequence
from app.vision.rep_detector import detect_repetitions
from app.vision.video_annotator import render_annotated_video
from app.vision.video_validator import validate_video


class AnalysisPipelineService:
    """Manages asynchronous squat video analysis jobs and persistence."""

    def __init__(self, data_dir: str, skill_loader: SkillLoader):
        self.data_dir = os.path.abspath(data_dir)
        self.jobs_dir = os.path.join(self.data_dir, "jobs")
        os.makedirs(self.jobs_dir, exist_ok=True)
        self.skill_loader = skill_loader
        self.executor = ThreadPoolExecutor(max_workers=2)
        self._lock = threading.Lock()
        self._jobs: Dict[str, JobStatusResponse] = {}
        self._results: Dict[str, AnalysisResult] = {}

    def create_job(self, filename: str) -> str:
        job_id = uuid.uuid4().hex[:12]
        job_dir = os.path.join(self.jobs_dir, job_id)
        os.makedirs(job_dir, exist_ok=True)
        status = JobStatusResponse(
            job_id=job_id,
            status=ProcessingStage.UPLOADED,
            progress_pct=5,
            message="Video uploaded. Queued for validation.",
            stages_completed=["UPLOADED"],
        )
        with self._lock:
            self._jobs[job_id] = status
        # Persist job metadata when Supabase is configured; local mode remains supported.
        repository.create_job(
            job_id=job_id,
            video_filename=filename,
            status=status.status.value,
            progress_pct=status.progress_pct,
            message=status.message,
            stages_completed=status.stages_completed,
        )
        return job_id

    def get_job_dir(self, job_id: str) -> str:
        return os.path.join(self.jobs_dir, job_id)

    def persist_original_video(self, job_id: str, video_path: str, filename: str) -> Optional[str]:
        """Upload the original video to private Supabase Storage when configured."""
        if not repository.enabled:
            return None
        ext = os.path.splitext(filename)[1].lower() or ".mp4"
        storage_path = f"jobs/{job_id}/original{ext}"
        content_type = {
            ".mp4": "video/mp4",
            ".mov": "video/quicktime",
            ".avi": "video/x-msvideo",
            ".webm": "video/webm",
            ".mkv": "video/x-matroska",
        }.get(ext, "application/octet-stream")
        uploaded_path = upload_file(video_path, storage_path, content_type)
        if uploaded_path:
            repository.update_job(
                job_id=job_id,
                status=ProcessingStage.UPLOADED.value,
                progress_pct=5,
                message="Video uploaded. Queued for validation.",
                stages_completed=["UPLOADED"],
                original_storage_path=uploaded_path,
            )
        return uploaded_path

    def get_storage_path(self, job_id: str, kind: str) -> Optional[str]:
        record = repository.get_job(job_id)
        if not record:
            return None
        key = "annotated_storage_path" if kind == "annotated" else "original_storage_path"
        return record.get(key)

    def _update_job(
        self,
        job_id: str,
        stage: ProcessingStage,
        pct: int,
        message: str,
        error: Optional[str] = None,
        result_available: bool = False,
    ) -> None:
        with self._lock:
            prev = self._jobs.get(job_id)
            completed = list(prev.stages_completed) if prev else []
            if stage.value not in completed and stage != ProcessingStage.FAILED:
                completed.append(stage.value)
            self._jobs[job_id] = JobStatusResponse(
                job_id=job_id,
                status=stage,
                progress_pct=pct,
                message=message,
                stages_completed=completed,
                error=error,
                result_available=result_available,
            )
        repository.update_job(
            job_id=job_id,
            status=stage.value,
            progress_pct=pct,
            message=message,
            stages_completed=completed,
            error=error,
            result_available=result_available,
        )

    def get_status(self, job_id: str) -> Optional[JobStatusResponse]:
        with self._lock:
            if job_id in self._jobs:
                return self._jobs[job_id]
        # Restore persisted job state after a backend restart.
        record = repository.get_job(job_id)
        if record:
            try:
                restored = JobStatusResponse(
                    job_id=job_id,
                    status=record.get("status", ProcessingStage.UPLOADED.value),
                    progress_pct=record.get("progress_pct", 0),
                    message=record.get("message", "Restored job status."),
                    stages_completed=record.get("stages_completed") or [],
                    error=record.get("error"),
                    result_available=record.get("result_available", False),
                )
                with self._lock:
                    self._jobs[job_id] = restored
                return restored
            except Exception:
                pass

        # Check disk persistence
        result = self.get_result(job_id)
        if result is not None:
            return JobStatusResponse(
                job_id=job_id,
                status=ProcessingStage.COMPLETED,
                progress_pct=100,
                message="Analysis complete.",
                stages_completed=[
                    "UPLOADED",
                    "VALIDATING",
                    "EXTRACTING_FRAMES",
                    "POSE_DETECTION",
                    "BARBELL_TRACKING",
                    "REP_DETECTION",
                    "MEASUREMENT",
                    "ASSESSMENT",
                    "REPORT_GENERATION",
                    "COMPLETED",
                ],
                result_available=True,
            )
        return None

    def get_result(self, job_id: str) -> Optional[AnalysisResult]:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
        # Prefer the persisted JSON result when available.
        record = repository.get_job(job_id)
        if record and record.get("result"):
            res = AnalysisResult(**record["result"])
            with self._lock:
                self._results[job_id] = res
            return res

        result_path = os.path.join(self.get_job_dir(job_id), "result.json")
        if os.path.exists(result_path):
            with open(result_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            res = AnalysisResult(**data)
            with self._lock:
                self._results[job_id] = res
            return res
        return None

    def start_analysis(self, job_id: str, video_path: str, filename: str, max_duration_sec: float = 90.0, debug: bool = False) -> None:
        self.executor.submit(self._run_pipeline, job_id, video_path, filename, max_duration_sec, debug)

    def _run_pipeline(self, job_id: str, video_path: str, filename: str, max_duration_sec: float, debug: bool = False) -> None:
        try:
            skill = self.skill_loader.get_skill()
            min_conf = skill.configurable_parameters.get("min_landmark_confidence", 0.5)

            # 1. Validation
            self._update_job(job_id, ProcessingStage.VALIDATING, 12, "Validating video format, framing, and subject visibility...")
            validation = validate_video(video_path, max_duration_sec=max_duration_sec)
            if not validation.is_valid:
                err_msg = "; ".join(validation.errors)
                self._update_job(job_id, ProcessingStage.FAILED, 100, "Video validation failed.", error=err_msg)
                return

            # 2. Frame extraction & Pose Detection
            self._update_job(job_id, ProcessingStage.EXTRACTING_FRAMES, 20, "Extracting frames and initializing pose landmarker...")
            self._update_job(job_id, ProcessingStage.POSE_DETECTION, 25, "Running MediaPipe pose landmark estimation...")

            def on_pose_progress(frac: float):
                pct = 25 + int(frac * 25)
                self._update_job(job_id, ProcessingStage.POSE_DETECTION, pct, f"Detecting body landmarks ({int(frac*100)}%)...")

            frame_records, width, height, fps = estimate_pose_sequence(
                video_path,
                min_landmark_confidence=min_conf,
                progress_callback=on_pose_progress,
            )

            # 3. Barbell Tracking
            self._update_job(job_id, ProcessingStage.BARBELL_TRACKING, 55, "Tracking barbell plate trajectory...")
            barbell_ok, barbell_notes, midfoot_x_ref = track_barbell_in_video(video_path, frame_records, width, height)

            # 4. Repetition Detection
            self._update_job(job_id, ProcessingStage.REP_DETECTION, 68, "Detecting squat repetitions and bottom positions...")
            repetitions = detect_repetitions(frame_records, fps=fps)

            # 5. Measurement enrichment
            self._update_job(job_id, ProcessingStage.MEASUREMENT, 76, "Computing joint angles, hip drive, and barbell metrics...")
            if barbell_ok:
                enrich_reps_with_barbell_metrics(frame_records, repetitions)

            # 6. Deterministic Reference Assessment
            self._update_job(job_id, ProcessingStage.ASSESSMENT, 82, "Evaluating repetitions against document-derived squat skill...")
            findings = run_deterministic_assessment(
                skill=skill,
                repetitions=repetitions,
                validation=validation,
                barbell_tracking_available=barbell_ok,
            )

            # 7. AI Feedback Synthesis (optional OpenAI enhancement, deterministic fallback)
            self._update_job(job_id, ProcessingStage.REPORT_GENERATION, 88, "Generating structured feedback and rendering annotated video...")
            agent = SquatFeedbackAgent()
            overall_summary = agent.synthesize_feedback(skill=skill, repetitions=repetitions, findings=findings)

            annotated_path = os.path.join(self.get_job_dir(job_id), "annotated.mp4")
            render_annotated_video(
                input_video_path=video_path,
                output_video_path=annotated_path,
                frame_records=frame_records,
                width=width,
                height=height,
                fps=fps,
                debug=debug,
            )

            annotated_storage_path = None
            if repository.enabled and os.path.exists(annotated_path):
                annotated_storage_path = upload_file(
                    annotated_path,
                    f"jobs/{job_id}/annotated.mp4",
                    "video/mp4",
                )

            # Telemetry for frontend charts
            telemetry = []
            for r in frame_records:
                bar = r.get("barbell")
                telemetry.append(
                    {
                        "frame": r["frame_number"],
                        "timestamp": r["timestamp"],
                        "phase": r.get("phase", "STANDING"),
                        "rep_number": r.get("rep_number"),
                        "hip_angle": r.get("hip_angle_deg"),
                        "knee_angle": r.get("knee_angle_deg"),
                        "back_angle": r.get("back_angle_deg"),
                        "bar_x": bar.x if bar else None,
                        "bar_y": bar.y if bar else None,
                        "bar_observed": getattr(bar, "is_observed", True) if bar else None,
                    }
                )

            counts = {
                AssessmentResultEnum.MEETS_STANDARD.value: sum(
                    1 for f in findings if f.result == AssessmentResultEnum.MEETS_STANDARD
                ),
                AssessmentResultEnum.DOES_NOT_MEET_STANDARD.value: sum(
                    1 for f in findings if f.result == AssessmentResultEnum.DOES_NOT_MEET_STANDARD
                ),
                AssessmentResultEnum.CANNOT_ASSESS.value: sum(
                    1 for f in findings if f.result == AssessmentResultEnum.CANNOT_ASSESS
                ),
            }

            limitations_summary = [
                "Single side-view 2D video cannot measure stance width, 30-degree toe-out angle, or lateral knee-out tracking.",
                "Internal biomechanics (posterior-chain muscle activation, tendon tension, stretch-reflex force) cannot be measured from video.",
                "Barbell plates often occlude scapular spine bar placement, wrist alignment, and head/eye gaze landmarks.",
            ]
            if not barbell_ok:
                limitations_summary.append(barbell_notes)

            result = AnalysisResult(
                job_id=job_id,
                video_filename=filename,
                created_at=datetime.now(timezone.utc).isoformat(),
                skill_version=skill.version,
                validation=validation,
                total_reps=len(repetitions),
                summary_counts=counts,
                overall_summary=overall_summary,
                repetitions=repetitions,
                findings=findings,
                barbell_tracking_available=barbell_ok,
                barbell_tracking_notes=barbell_notes,
                midfoot_x_reference=midfoot_x_ref,
                annotated_video_url=f"/api/video/{job_id}/annotated",
                original_video_url=f"/api/video/{job_id}/original",
                frame_telemetry=telemetry,
                limitations_summary=limitations_summary,
            )

            result_path = os.path.join(self.get_job_dir(job_id), "result.json")
            with open(result_path, "w", encoding="utf-8") as f:
                f.write(result.model_dump_json(indent=2))

            with self._lock:
                self._results[job_id] = result

            if repository.enabled:
                repository.save_analysis_details(
                    job_id=job_id,
                    repetitions=[item.model_dump(mode="json") for item in repetitions],
                    findings=[item.model_dump(mode="json") for item in findings],
                )
                repository.update_job(
                    job_id=job_id,
                    status=ProcessingStage.COMPLETED.value,
                    progress_pct=100,
                    message="Analysis complete.",
                    stages_completed=[
                        "UPLOADED", "VALIDATING", "EXTRACTING_FRAMES",
                        "POSE_DETECTION", "BARBELL_TRACKING", "REP_DETECTION",
                        "MEASUREMENT", "ASSESSMENT", "REPORT_GENERATION", "COMPLETED",
                    ],
                    result_available=True,
                    annotated_storage_path=annotated_storage_path,
                    result=result.model_dump(mode="json"),
                )

            self._update_job(
                job_id,
                ProcessingStage.COMPLETED,
                100,
                "Analysis complete.",
                result_available=True,
            )
        except Exception as exc:
            self._update_job(
                job_id,
                ProcessingStage.FAILED,
                100,
                "Analysis failed due to an unexpected processing error.",
                error=str(exc),
            )
