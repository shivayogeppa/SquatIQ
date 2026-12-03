import React from 'react';
import { CheckCircle2, Loader2, XCircle, RotateCcw } from 'lucide-react';
import type { JobStatusResponse } from '../types/analysis';

const STAGES: { key: string; label: string }[] = [
  { key: 'UPLOADED', label: '1. Video uploaded' },
  { key: 'VALIDATING', label: '2. Camera view & framing check' },
  { key: 'EXTRACTING_FRAMES', label: '3. Frame extraction' },
  { key: 'POSE_DETECTION', label: '4. Pose landmark detection' },
  { key: 'BARBELL_TRACKING', label: '5. Barbell trajectory tracking' },
  { key: 'REP_DETECTION', label: '6. Repetition segmentation' },
  { key: 'MEASUREMENT', label: '7. Joint & depth measurement' },
  { key: 'ASSESSMENT', label: '8. Technique evaluation' },
  { key: 'REPORT_GENERATION', label: '9. Video overlay & report' },
];

interface ProcessingTrackerProps {
  status: JobStatusResponse;
  onRetry: () => void;
}

export const ProcessingTracker: React.FC<ProcessingTrackerProps> = ({ status, onRetry }) => {
  const isFailed = status.status === 'FAILED';

  return (
    <div className="max-w-2xl mx-auto bg-slate-900/80 backdrop-blur-sm border border-slate-800/90 rounded-2xl p-6 md:p-8 shadow-2xl space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <span className="text-xs font-medium uppercase tracking-wider text-sky-400">
            {isFailed ? 'Validation Halted' : 'Processing Pipeline'}
          </span>
          <h2 className="text-xl font-bold text-white mt-0.5">
            {isFailed ? 'Unable to Analyze Video' : 'Analyzing Squat Video'}
          </h2>
          <p className="text-xs text-slate-500 font-mono mt-1">Job ID: {status.job_id}</p>
        </div>
        <div className="text-right">
          <span className={`text-2xl font-mono font-bold tabular-nums ${isFailed ? 'text-rose-400' : 'text-sky-400'}`}>
            {status.progress_pct}%
          </span>
        </div>
      </div>

      <div className="w-full bg-slate-800/80 rounded-full h-2.5 overflow-hidden">
        <div
          className={`h-2.5 transition-all duration-300 ${isFailed ? 'bg-rose-500' : 'bg-gradient-to-r from-sky-500 to-cyan-400'}`}
          style={{ width: `${status.progress_pct}%` }}
        />
      </div>

      <p className="text-sm text-slate-300">{status.message}</p>

      {isFailed && status.error && (
        <div className="bg-rose-950/50 border border-rose-800/80 rounded-xl p-5 space-y-4">
          <div className="flex items-start gap-3 text-rose-200 text-sm">
            <XCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold text-white">
                {status.error.toLowerCase().includes('front-view')
                  ? 'Unsupported Camera View (Front-Facing Video)'
                  : status.error.toLowerCase().includes('uncertain')
                  ? 'Uncertain Camera Angle'
                  : 'Video Validation Failed'}
              </p>
              <p className="text-rose-200/90 mt-1 leading-relaxed">{status.error}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-rose-500 hover:bg-rose-400 text-slate-950 font-semibold text-xs transition-colors"
          >
            <RotateCcw className="w-4 h-4" />
            Upload a Side-View Video
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-1">
        {STAGES.map((st) => {
          const done = status.stages_completed.includes(st.key) && status.status !== st.key;
          const active = status.status === st.key && !isFailed;
          return (
            <div
              key={st.key}
              className={`flex items-center gap-2.5 px-3.5 py-2.5 rounded-xl border text-xs transition-colors ${
                done
                  ? 'border-emerald-800/60 bg-emerald-950/30 text-emerald-200'
                  : active
                  ? 'border-sky-500/70 bg-sky-950/40 text-sky-200'
                  : 'border-slate-800/80 bg-slate-950/40 text-slate-500'
              }`}
            >
              {done ? (
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
              ) : active ? (
                <Loader2 className="w-4 h-4 text-sky-400 animate-spin shrink-0" />
              ) : (
                <div className="w-4 h-4 rounded-full border border-slate-700 shrink-0" />
              )}
              <span className="font-medium">{st.label}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
