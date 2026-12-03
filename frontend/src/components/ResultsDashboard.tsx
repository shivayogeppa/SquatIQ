import React, { useRef, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ScatterChart,
  Scatter,
  Legend,
  ReferenceLine,
} from 'recharts';
import {
  CheckCircle2,
  XCircle,
  HelpCircle,
  Play,
  AlertTriangle,
  Film,
  Activity,
  ChevronDown,
  ChevronUp,
  Code2,
  Upload,
} from 'lucide-react';
import type { AnalysisResult, AssessmentResult, Finding } from '../types/analysis';

interface ResultsDashboardProps {
  result: AnalysisResult;
  onNewUpload: () => void;
}

const badgeStyle = (res: AssessmentResult) => {
  if (res === 'MEETS_STANDARD') {
    return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30';
  }
  if (res === 'DOES_NOT_MEET_STANDARD') {
    return 'bg-rose-500/15 text-rose-300 border-rose-500/30';
  }
  return 'bg-slate-800/80 text-slate-300 border-slate-700';
};

const friendlyStatusLabel = (res: AssessmentResult) => {
  if (res === 'MEETS_STANDARD') return 'Good Form';
  if (res === 'DOES_NOT_MEET_STANDARD') return 'Needs Work';
  return 'Not Visible (Side View)';
};

const resultIcon = (res: AssessmentResult) => {
  if (res === 'MEETS_STANDARD') return <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />;
  if (res === 'DOES_NOT_MEET_STANDARD') return <XCircle className="w-4 h-4 text-rose-400 shrink-0" />;
  return <HelpCircle className="w-4 h-4 text-slate-400 shrink-0" />;
};

const stripRefTags = (text: string) =>
  text.replace(/\s*\(Ref\s+pp?\.\s*[^)]+\)/gi, '').trim();

export const ResultsDashboard: React.FC<ResultsDashboardProps> = ({ result, onNewUpload }) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [videoMode, setVideoMode] = useState<'annotated' | 'original'>('annotated');
  const [selectedRep, setSelectedRep] = useState<number>(
    result.repetitions.length > 0 ? result.repetitions[0].rep_number : 1
  );
  const [showTechnical, setShowTechnical] = useState(false);
  const [showUnassessable, setShowUnassessable] = useState(false);

  const seekTo = (timeSec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = Math.max(0, timeSec);
      videoRef.current.play().catch(() => {});
    }
  };

  const currentRep = result.repetitions.find((r) => r.rep_number === selectedRep);
  const repFindings: Finding[] = result.findings.filter((f) => f.rep_number === selectedRep);
  const assessableFindings = repFindings.filter(
    (f) => f.result !== 'CANNOT_ASSESS' && f.criterion_id !== 'COMMON_ERRORS_001'
  );
  const unassessableFindings = repFindings.filter((f) => f.result === 'CANNOT_ASSESS');

  const angleData = result.frame_telemetry.map((t) => ({
    time: Number(t.timestamp.toFixed(2)),
    hip: t.hip_angle,
    knee: t.knee_angle,
    back: t.back_angle,
  }));

  const repBarPoints = result.frame_telemetry
    .filter((t) => t.bar_x !== null && t.bar_y !== null && (t.rep_number === selectedRep || result.total_reps === 0))
    .map((t) => ({
      x: Number((t.bar_x! * 100).toFixed(2)),
      y: Number(((1 - t.bar_y!) * 100).toFixed(2)),
      time: t.timestamp,
      frame: t.frame,
      observed: t.bar_observed !== false,
    }));

  const barPathData = repBarPoints;
  const barStartPt = repBarPoints.length > 0 ? [repBarPoints[0]] : [];
  const barEndPt = repBarPoints.length > 1 ? [repBarPoints[repBarPoints.length - 1]] : [];
  const barBottomPt = currentRep
    ? repBarPoints.filter((p) => Math.abs(p.frame - currentRep.bottom_frame) <= 1).slice(0, 1)
    : [];
  const midfootXPercent =
    currentRep?.midfoot_x_at_bottom != null
      ? Number((currentRep.midfoot_x_at_bottom * 100).toFixed(2))
      : result.midfoot_x_reference != null
      ? Number((result.midfoot_x_reference * 100).toFixed(2))
      : null;

  const activeVideoSrc =
    videoMode === 'annotated' ? result.annotated_video_url : result.original_video_url;

  const repNeedsWorkCount = assessableFindings.filter((f) => f.result === 'DOES_NOT_MEET_STANDARD').length;
  const repGoodCount = assessableFindings.filter((f) => f.result === 'MEETS_STANDARD').length;

  const depthMargin = currentRep?.hip_below_patella_margin ?? currentRep?.hip_below_knee_margin;
  const depthLabel =
    depthMargin === null || depthMargin === undefined
      ? 'Not Clear'
      : depthMargin > 0
      ? 'Below Patella Top'
      : 'Above Patella Top';

  const barPathLabel =
    currentRep?.bar_horizontal_deviation_ratio === null || currentRep?.bar_horizontal_deviation_ratio === undefined
      ? 'Unavailable'
      : currentRep.bar_horizontal_deviation_ratio <= 0.25
      ? 'Straight Path'
      : 'Forward/Back Drift';

  return (
    <div className="space-y-6">
      {/* Header & Summary */}
      <div className="bg-slate-900/75 backdrop-blur-sm border border-slate-800/90 rounded-2xl p-6 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 shadow-xl">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2 text-xs text-sky-400 font-medium uppercase tracking-wider">
            <span>Squat Analysis Report</span>
            <span className="text-slate-600">&bull;</span>
            <span className="text-slate-300 normal-case font-mono">{result.video_filename}</span>
          </div>
          <h2 className="text-2xl font-bold text-white tracking-tight">Your Squat Technique Summary</h2>
          <p className="text-sm text-slate-300 max-w-3xl leading-relaxed">
            Detected <strong className="text-white">{result.total_reps}</strong> squat repetition(s).{' '}
            {result.summary_counts.DOES_NOT_MEET_STANDARD
              ? `Found ${result.summary_counts.DOES_NOT_MEET_STANDARD} form item(s) to improve and ${result.summary_counts.MEETS_STANDARD ?? 0} area(s) with good form.`
              : `All ${result.summary_counts.MEETS_STANDARD ?? 0} measurable side-view checks look solid.`}
          </p>
        </div>

        <button
          type="button"
          onClick={onNewUpload}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-white text-sm font-medium shrink-0 border border-slate-700/80 transition-colors"
        >
          <Upload className="w-4 h-4 text-sky-400" />
          Analyze Another Video
        </button>
      </div>

      {/* Warnings if any */}
      {result.validation.warnings.length > 0 && (
        <div className="bg-amber-950/35 border border-amber-700/50 rounded-xl p-4 text-xs text-amber-200 space-y-1">
          <div className="flex items-center gap-2 font-semibold text-amber-300">
            <AlertTriangle className="w-4 h-4" />
            <span>Recording Tips</span>
          </div>
          {result.validation.warnings.map((w, i) => (
            <p key={i}>&bull; {w}</p>
          ))}
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-slate-900/75 border border-slate-800/90 rounded-2xl p-5">
          <p className="text-xs font-medium text-slate-400 uppercase tracking-wider">Repetitions Detected</p>
          <p className="text-3xl font-bold text-white mt-1.5 tabular-nums">{result.total_reps}</p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">{result.validation.duration_sec}s clip &bull; {result.validation.fps} fps</p>
        </div>
        <div className="bg-slate-900/75 border border-emerald-500/20 rounded-2xl p-5">
          <p className="text-xs font-medium text-emerald-300 uppercase tracking-wider">Good Form Checks</p>
          <p className="text-3xl font-bold text-emerald-400 mt-1.5 tabular-nums">
            {result.summary_counts.MEETS_STANDARD ?? 0}
          </p>
          <p className="text-xs text-slate-500 mt-1">Across all repetitions</p>
        </div>
        <div className="bg-slate-900/75 border border-rose-500/20 rounded-2xl p-5">
          <p className="text-xs font-medium text-rose-300 uppercase tracking-wider">Areas to Improve</p>
          <p className="text-3xl font-bold text-rose-400 mt-1.5 tabular-nums">
            {result.summary_counts.DOES_NOT_MEET_STANDARD ?? 0}
          </p>
          <p className="text-xs text-slate-500 mt-1">Actionable form cues</p>
        </div>
      </div>

      {/* Video Player + Barbell / Joint Angle Charts */}
      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 bg-slate-900/75 border border-slate-800/90 rounded-2xl p-5 space-y-4 shadow-lg">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-white">
              <Film className="w-4 h-4 text-sky-400" />
              <span>Movement Playback</span>
            </div>
            <div className="inline-flex rounded-xl bg-slate-950 p-1 border border-slate-800 text-xs">
              <button
                type="button"
                onClick={() => setVideoMode('annotated')}
                className={`px-3.5 py-1.5 rounded-lg font-medium transition-colors ${
                  videoMode === 'annotated' ? 'bg-sky-500 text-slate-950 font-semibold' : 'text-slate-400 hover:text-white'
                }`}
              >
                Annotated
              </button>
              <button
                type="button"
                onClick={() => setVideoMode('original')}
                className={`px-3.5 py-1.5 rounded-lg font-medium transition-colors ${
                  videoMode === 'original' ? 'bg-sky-500 text-slate-950 font-semibold' : 'text-slate-400 hover:text-white'
                }`}
              >
                Original
              </button>
            </div>
          </div>

          {activeVideoSrc && (
            <video
              ref={videoRef}
              key={activeVideoSrc}
              src={activeVideoSrc}
              controls
              className="w-full max-h-[430px] rounded-xl bg-black object-contain border border-slate-800/80"
            />
          )}

          {result.repetitions.length > 0 && (
            <div className="flex flex-wrap gap-2 pt-1">
              {result.repetitions.map((rep) => (
                <button
                  key={rep.rep_number}
                  type="button"
                  onClick={() => {
                    setSelectedRep(rep.rep_number);
                    seekTo(rep.bottom_timestamp);
                  }}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-medium border transition-all tabular-nums ${
                    selectedRep === rep.rep_number
                      ? 'bg-sky-500/15 border-sky-400/70 text-sky-200 shadow-sm'
                      : 'bg-slate-950/80 border-slate-800 text-slate-300 hover:border-slate-600'
                  }`}
                >
                  <Play className="w-3 h-3 text-sky-400" />
                  Rep {rep.rep_number} Bottom ({rep.bottom_timestamp.toFixed(1)}s)
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="lg:col-span-5 space-y-6">
          {/* Joint Angles Chart */}
          <div className="bg-slate-900/75 border border-slate-800/90 rounded-2xl p-5 shadow-lg">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <Activity className="w-4 h-4 text-sky-400" />
                <span>Joint Angles Over Time</span>
              </div>
              <span className="text-[11px] text-slate-500">Dashed = Rep Bottom</span>
            </div>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={angleData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="time" stroke="#94a3b8" fontSize={11} unit="s" />
                  <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 180]} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '0.75rem',
                      fontSize: 12,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="hip" name="Hip°" stroke="#38bdf8" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="knee" name="Knee°" stroke="#34d399" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="back" name="Back°" stroke="#fbbf24" dot={false} strokeWidth={2} />
                  {result.repetitions.map((rep) => (
                    <ReferenceLine
                      key={rep.rep_number}
                      x={Number(rep.bottom_timestamp.toFixed(2))}
                      stroke="#f43f5e"
                      strokeDasharray="4 4"
                      label={{ value: `R${rep.rep_number}`, position: 'top', fill: '#fda4af', fontSize: 10 }}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Barbell Trajectory Chart */}
          <div className="bg-slate-900/75 border border-slate-800/90 rounded-2xl p-5 shadow-lg">
            <h3 className="text-sm font-semibold text-white mb-1">
              Barbell Trajectory (Rep {selectedRep})
            </h3>
            <p className="text-xs text-slate-400 mb-3">
              {result.barbell_tracking_available
                ? 'A straight vertical path aligned over midfoot is most efficient.'
                : result.barbell_tracking_notes}
            </p>
            {result.barbell_tracking_available && barPathData.length > 0 ? (
              <div className="h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" dataKey="x" name="Horiz" stroke="#94a3b8" fontSize={11} domain={['auto', 'auto']} />
                    <YAxis type="number" dataKey="y" name="Height" stroke="#94a3b8" fontSize={11} domain={['auto', 'auto']} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#334155',
                        borderRadius: '0.75rem',
                        fontSize: 12,
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    {midfootXPercent !== null && (
                      <ReferenceLine
                        x={midfootXPercent}
                        stroke="#fbbf24"
                        strokeDasharray="4 4"
                        label={{ value: 'Midfoot (Est)', position: 'top', fill: '#fcd34d', fontSize: 10 }}
                      />
                    )}
                    <Scatter name="Path" data={barPathData} fill="#94a3b8" line={{ stroke: '#fb7185', strokeWidth: 2 }} />
                    {barStartPt.length > 0 && <Scatter name="Start" data={barStartPt} fill="#34d399" />}
                    {barBottomPt.length > 0 && <Scatter name="Bottom" data={barBottomPt} fill="#f43f5e" />}
                    {barEndPt.length > 0 && <Scatter name="End" data={barEndPt} fill="#38bdf8" />}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="h-32 flex items-center justify-center rounded-xl bg-slate-950/60 border border-slate-800 text-xs text-amber-300 px-4 text-center">
                Barbell path could not be tracked reliably in this clip.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Individual Repetition Coaching Report */}
      {currentRep && (
        <div className="bg-slate-900/75 border border-slate-800/90 rounded-2xl p-6 space-y-5 shadow-lg">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 pb-4">
            <div>
              <h3 className="text-lg font-bold text-white">
                Repetition {currentRep.rep_number} Coaching Report
              </h3>
              <p className="text-xs text-slate-400 mt-0.5 tabular-nums">
                {currentRep.start_timestamp.toFixed(1)}s – {currentRep.end_timestamp.toFixed(1)}s &bull;{' '}
                <span className="text-emerald-300">{repGoodCount} good</span> &bull;{' '}
                <span className="text-rose-300">{repNeedsWorkCount} to improve</span> &bull;{' '}
                Quality: <span className="text-slate-200 font-medium">{currentRep.measurement_quality}</span> ({Math.round(currentRep.bottom_landmark_confidence * 100)}% conf)
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowTechnical((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium border transition-colors ${
                  showTechnical
                    ? 'bg-sky-500/15 border-sky-500/40 text-sky-200'
                    : 'bg-slate-950/80 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                <Code2 className="w-3.5 h-3.5" />
                {showTechnical ? 'Hide Technical Details' : 'Show Technical Details'}
              </button>
              <button
                type="button"
                onClick={() => seekTo(currentRep.bottom_timestamp)}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-sky-500 hover:bg-sky-400 text-xs font-semibold text-slate-950 transition-colors tabular-nums"
              >
                <Play className="w-3 h-3" />
                Watch Bottom ({currentRep.bottom_timestamp.toFixed(1)}s)
              </button>
            </div>
          </div>

          {/* Easy-to-read summary metrics */}
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs">
            <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-3.5">
              <span className="text-slate-400">Squat Depth (Est.)</span>
              <p className={`text-base font-semibold mt-1 ${
                depthLabel === 'Below Patella Top' ? 'text-emerald-400' : depthLabel === 'Above Patella Top' ? 'text-rose-400' : 'text-slate-300'
              }`}>
                {depthLabel}
              </p>
            </div>
            <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-3.5">
              <span className="text-slate-400">Barbell Path</span>
              <p className={`text-base font-semibold mt-1 ${
                barPathLabel === 'Straight Path' ? 'text-emerald-400' : barPathLabel === 'Forward/Back Drift' ? 'text-rose-400' : 'text-slate-300'
              }`}>
                {barPathLabel}
              </p>
            </div>
            <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-3.5">
              <span className="text-slate-400">Back Angle (Bottom)</span>
              <p className="text-base font-semibold text-white mt-1 tabular-nums">
                {currentRep.bottom_back_angle_deg !== null ? `${Math.round(currentRep.bottom_back_angle_deg)}°` : 'N/A'}
              </p>
            </div>
            <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-3.5">
              <span className="text-slate-400">Hip Angle (Bottom)</span>
              <p className="text-base font-semibold text-white mt-1 tabular-nums">
                {currentRep.bottom_hip_angle_deg !== null ? `${Math.round(currentRep.bottom_hip_angle_deg)}°` : 'N/A'}
              </p>
            </div>
            <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-3.5">
              <span className="text-slate-400">Knee Angle (Bottom)</span>
              <p className="text-base font-semibold text-white mt-1 tabular-nums">
                {currentRep.bottom_knee_angle_deg !== null ? `${Math.round(currentRep.bottom_knee_angle_deg)}°` : 'N/A'}
              </p>
            </div>
          </div>

          {/* Actionable Coaching Findings */}
          <div className="space-y-3">
            {assessableFindings.map((f) => (
              <div
                key={`${f.rep_number}-${f.criterion_id}`}
                onClick={() => seekTo(f.timestamp)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => e.key === 'Enter' && seekTo(f.timestamp)}
                className="group bg-slate-950/60 hover:bg-slate-900/90 border border-slate-800/90 hover:border-sky-500/40 rounded-xl p-4 space-y-2 cursor-pointer transition-all"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    {resultIcon(f.result)}
                    <span className="font-semibold text-sm text-white group-hover:text-sky-200 transition-colors">
                      {f.criterion_name}
                    </span>
                    {showTechnical && (
                      <span className="text-xs font-mono text-slate-500">({f.criterion_id})</span>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] text-slate-500 group-hover:text-sky-400 transition-colors tabular-nums">
                      Jump to {f.timestamp.toFixed(1)}s
                    </span>
                    <span className={`text-xs font-medium px-2.5 py-0.5 rounded-full border ${badgeStyle(f.result)}`}>
                      {friendlyStatusLabel(f.result)}
                    </span>
                  </div>
                </div>

                <p className="text-sm text-slate-200 leading-relaxed">
                  {stripRefTags(f.feedback)}
                </p>

                {showTechnical && (
                  <div className="pt-2 space-y-1 border-t border-slate-800/70 text-xs text-slate-400">
                    <p>
                      <span className="text-slate-500">Observed ({f.timestamp.toFixed(2)}s, Frame {f.frame_number}): </span>
                      {f.evidence}
                    </p>
                    {f.limitations.length > 0 && (
                      <p className="text-slate-500">Limitation: {f.limitations[0]}</p>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* Collapsible Unassessable Criteria */}
          {unassessableFindings.length > 0 && (
            <div className="border border-slate-800/80 rounded-xl bg-slate-950/40">
              <button
                type="button"
                onClick={() => setShowUnassessable((v) => !v)}
                className="w-full flex items-center justify-between px-4 py-3 text-xs text-slate-400 hover:text-slate-200 transition-colors"
              >
                <span>
                  {unassessableFindings.length} criteria not assessable from a side-view camera (e.g., stance width, toe angle, muscle activation)
                </span>
                {showUnassessable ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
              {showUnassessable && (
                <div className="px-4 pb-4 grid sm:grid-cols-2 gap-2.5">
                  {unassessableFindings.map((f) => (
                    <div key={f.criterion_id} className="bg-slate-900/70 border border-slate-800/80 rounded-lg p-3 text-xs space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-slate-200">{f.criterion_name}</span>
                      </div>
                      <p className="text-slate-400 leading-relaxed">{stripRefTags(f.feedback)}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
