export type AssessmentResult =
  | 'MEETS_STANDARD'
  | 'DOES_NOT_MEET_STANDARD'
  | 'CANNOT_ASSESS';

export interface VideoValidationReport {
  is_valid: boolean;
  width: number;
  height: number;
  fps: number;
  duration_sec: number;
  frame_count: number;
  orientation: string;
  subject_visibility_ratio: number;
  camera_view: 'side' | 'front' | 'uncertain' | 'unknown';
  camera_view_confidence: number;
  side_view_suitable: boolean;
  warnings: string[];
  errors: string[];
}

export interface RepetitionMetrics {
  rep_number: number;
  start_frame: number;
  bottom_frame: number;
  end_frame: number;
  start_timestamp: number;
  bottom_timestamp: number;
  end_timestamp: number;
  bottom_hip_angle_deg: number | null;
  bottom_knee_angle_deg: number | null;
  bottom_back_angle_deg: number | null;
  min_back_angle_deg: number | null;
  max_back_angle_deg: number | null;
  hip_y_at_bottom: number | null;
  knee_y_at_bottom: number | null;
  patella_top_y_at_bottom: number | null;
  hip_below_knee_margin: number | null;
  hip_below_patella_margin: number | null;
  bottom_dwell_sec: number;
  measurement_quality: 'HIGH' | 'MODERATE' | 'LOW' | string;
  midfoot_x_at_bottom: number | null;
  hip_rise_early_ascent: number | null;
  shoulder_rise_early_ascent: number | null;
  back_angle_change_early_ascent_deg: number | null;
  bar_horizontal_deviation_ratio: number | null;
  bar_midfoot_offset_ratio: number | null;
  bar_tracking_coverage: number;
  avg_landmark_confidence: number;
  bottom_landmark_confidence: number;
  head_pitch_at_bottom_deg: number | null;
  observations: string[];
}

export interface Finding {
  rep_number: number;
  criterion_id: string;
  criterion_name: string;
  result: AssessmentResult;
  reference_page: number;
  additional_reference_pages: number[];
  reference_section: string;
  timestamp: number;
  frame_number: number;
  observed_measurement: Record<string, unknown>;
  evidence: string;
  feedback: string;
  confidence: number;
  limitations: string[];
  ai_enhanced: boolean;
}

export interface FrameTelemetry {
  frame: number;
  timestamp: number;
  phase: string;
  rep_number: number | null;
  hip_angle: number | null;
  knee_angle: number | null;
  back_angle: number | null;
  bar_x: number | null;
  bar_y: number | null;
  bar_observed?: boolean | null;
}

export interface AnalysisResult {
  job_id: string;
  video_filename: string;
  created_at: string;
  skill_version: string;
  validation: VideoValidationReport;
  total_reps: number;
  summary_counts: Record<string, number>;
  overall_summary: string;
  repetitions: RepetitionMetrics[];
  findings: Finding[];
  barbell_tracking_available: boolean;
  barbell_tracking_notes: string;
  midfoot_x_reference: number | null;
  annotated_video_url: string | null;
  original_video_url: string | null;
  frame_telemetry: FrameTelemetry[];
  limitations_summary: string[];
}

export interface JobStatusResponse {
  job_id: string;
  status: string;
  progress_pct: number;
  message: string;
  stages_completed: string[];
  error: string | null;
  result_available: boolean;
}

export interface SkillCriterion {
  criterion_id: string;
  criterion_name: string;
  category: string;
  description: string;
  reference_page: number;
  additional_reference_pages: number[];
  reference_section: string;
  side_view_assessable: boolean;
  known_limitations: string[];
}

export interface SquatSkill {
  skill_id: string;
  version: string;
  title: string;
  source_document: string;
  description: string;
  configurable_parameters: Record<string, number>;
  criteria: SkillCriterion[];
}
