from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AssessmentResultEnum(str, Enum):
    MEETS_STANDARD = "MEETS_STANDARD"
    DOES_NOT_MEET_STANDARD = "DOES_NOT_MEET_STANDARD"
    CANNOT_ASSESS = "CANNOT_ASSESS"


class SquatPhase(str, Enum):
    STANDING = "STANDING"
    DESCENDING = "DESCENDING"
    BOTTOM = "BOTTOM"
    ASCENDING = "ASCENDING"


class ProcessingStage(str, Enum):
    UPLOADED = "UPLOADED"
    VALIDATING = "VALIDATING"
    EXTRACTING_FRAMES = "EXTRACTING_FRAMES"
    POSE_DETECTION = "POSE_DETECTION"
    BARBELL_TRACKING = "BARBELL_TRACKING"
    REP_DETECTION = "REP_DETECTION"
    MEASUREMENT = "MEASUREMENT"
    ASSESSMENT = "ASSESSMENT"
    REPORT_GENERATION = "REPORT_GENERATION"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class LandmarkPoint(BaseModel):
    x: float
    y: float
    visibility: float
    presence: float = 0.0
    is_observed: bool = True


class BarbellPoint(BaseModel):
    x: float
    y: float
    confidence: float
    method: str = "cv_plate_tracker"
    is_observed: bool = True


class VideoValidationReport(BaseModel):
    is_valid: bool
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration_sec: float = 0.0
    frame_count: int = 0
    orientation: str = "unknown"
    subject_visibility_ratio: float = 0.0
    camera_view: str = "unknown"  # "side" | "front" | "uncertain" | "unknown"
    camera_view_confidence: float = 0.0
    side_view_suitable: bool = False
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


class RepetitionMetrics(BaseModel):
    rep_number: int
    start_frame: int
    bottom_frame: int
    end_frame: int
    start_timestamp: float
    bottom_timestamp: float
    end_timestamp: float
    bottom_hip_angle_deg: Optional[float] = None
    bottom_knee_angle_deg: Optional[float] = None
    bottom_back_angle_deg: Optional[float] = None
    min_back_angle_deg: Optional[float] = None
    max_back_angle_deg: Optional[float] = None
    hip_y_at_bottom: Optional[float] = None
    knee_y_at_bottom: Optional[float] = None
    patella_top_y_at_bottom: Optional[float] = None
    hip_below_knee_margin: Optional[float] = None
    hip_below_patella_margin: Optional[float] = None
    bottom_dwell_sec: float = 0.0
    measurement_quality: str = "MODERATE"
    midfoot_x_at_bottom: Optional[float] = None
    hip_rise_early_ascent: Optional[float] = None
    shoulder_rise_early_ascent: Optional[float] = None
    back_angle_change_early_ascent_deg: Optional[float] = None
    bar_horizontal_deviation_ratio: Optional[float] = None
    bar_midfoot_offset_ratio: Optional[float] = None
    bar_tracking_coverage: float = 0.0
    avg_landmark_confidence: float = 0.0
    bottom_landmark_confidence: float = 0.0
    head_pitch_at_bottom_deg: Optional[float] = None
    observations: List[str] = Field(default_factory=list)


class Finding(BaseModel):
    rep_number: int
    criterion_id: str
    criterion_name: str
    result: AssessmentResultEnum
    reference_page: int
    additional_reference_pages: List[int] = Field(default_factory=list)
    reference_section: str = ""
    timestamp: float
    frame_number: int
    observed_measurement: Dict[str, Any] = Field(default_factory=dict)
    evidence: str
    feedback: str
    confidence: float = Field(ge=0.0, le=1.0)
    limitations: List[str] = Field(default_factory=list)
    ai_enhanced: bool = False


class JobStatusResponse(BaseModel):
    job_id: str
    status: ProcessingStage
    progress_pct: int = Field(ge=0, le=100)
    message: str
    stages_completed: List[str] = Field(default_factory=list)
    error: Optional[str] = None
    result_available: bool = False


class AnalysisResult(BaseModel):
    job_id: str
    video_filename: str
    created_at: str
    skill_version: str
    validation: VideoValidationReport
    total_reps: int
    summary_counts: Dict[str, int]
    overall_summary: str
    repetitions: List[RepetitionMetrics]
    findings: List[Finding]
    barbell_tracking_available: bool
    barbell_tracking_notes: str
    midfoot_x_reference: Optional[float] = None
    annotated_video_url: Optional[str] = None
    original_video_url: Optional[str] = None
    frame_telemetry: List[Dict[str, Any]] = Field(default_factory=list)
    limitations_summary: List[str] = Field(default_factory=list)
