import { useEffect, useState } from 'react';
import {
  Activity,
  Upload,
  BookOpen,
  ArrowRight,
  ShieldCheck,
  ScanLine,
  Target,
  BarChart3,
} from 'lucide-react';
import { VideoUploader } from './components/VideoUploader';
import { ProcessingTracker } from './components/ProcessingTracker';
import { ResultsDashboard } from './components/ResultsDashboard';
import { MethodologyView } from './components/MethodologyView';
import {
  fetchAnalysisResult,
  fetchJobStatus,
  uploadVideoForAnalysis,
} from './services/api';
import type { AnalysisResult, JobStatusResponse } from './types/analysis';

type Page = 'landing' | 'upload' | 'processing' | 'results' | 'methodology';

export default function App() {
  const [page, setPage] = useState<Page>('landing');
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<JobStatusResponse | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);

  useEffect(() => {
    if (page !== 'processing' || !jobId) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const st = await fetchJobStatus(jobId);
        if (cancelled) return;
        setJobStatus(st);
        if (st.status === 'COMPLETED' && st.result_available) {
          const res = await fetchAnalysisResult(jobId);
          if (!cancelled) {
            setAnalysisResult(res);
            setPage('results');
          }
        }
      } catch (err) {
        if (!cancelled) {
          setJobStatus((prev) =>
            prev
              ? { ...prev, status: 'FAILED', error: err instanceof Error ? err.message : 'Polling failed' }
              : null
          );
        }
      }
    };
    poll();
    const timer = setInterval(poll, 1200);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [page, jobId]);

  const handleFileSelected = async (file: File) => {
    setUploading(true);
    setUploadError(null);
    setUploadProgress(0);
    try {
      const resp = await uploadVideoForAnalysis(file, setUploadProgress);
      setJobId(resp.job_id);
      setJobStatus({
        job_id: resp.job_id,
        status: 'UPLOADED',
        progress_pct: 5,
        message: 'Video uploaded. Starting validation...',
        stages_completed: ['UPLOADED'],
        error: null,
        result_available: false,
      });
      setPage('processing');
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="min-h-screen text-slate-100 flex flex-col">
      <header className="border-b border-slate-800/70 bg-[#060913]/85 backdrop-blur-xl sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
          <button
            type="button"
            onClick={() => setPage('landing')}
            className="flex items-center gap-3 text-left group"
          >
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-sky-400/20 to-cyan-500/10 border border-sky-400/30 flex items-center justify-center shadow-inner group-hover:border-sky-400/60 transition-colors">
              <Activity className="w-5 h-5 text-sky-400" />
            </div>
            <div className="flex items-baseline gap-2">
              <span className="font-display font-bold text-lg text-white tracking-tight">SquatIQ</span>
              <span className="hidden sm:inline text-xs text-slate-400 font-medium">
                Biomechanics Studio
              </span>
            </div>
          </button>

          <nav className="flex items-center gap-1.5 bg-slate-900/70 border border-slate-800/80 rounded-xl p-1 text-xs sm:text-sm">
            <button
              type="button"
              onClick={() => setPage('upload')}
              className={`px-3.5 py-1.5 rounded-lg font-medium transition-all ${
                page === 'upload'
                  ? 'bg-sky-500 text-slate-950 shadow-sm font-semibold'
                  : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
              }`}
            >
              Upload Video
            </button>
            {analysisResult && (
              <button
                type="button"
                onClick={() => setPage('results')}
                className={`px-3.5 py-1.5 rounded-lg font-medium transition-all ${
                  page === 'results'
                    ? 'bg-sky-500 text-slate-950 shadow-sm font-semibold'
                    : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
                }`}
              >
                Dashboard
              </button>
            )}
            <button
              type="button"
              onClick={() => setPage('methodology')}
              className={`px-3.5 py-1.5 rounded-lg font-medium transition-all ${
                page === 'methodology'
                  ? 'bg-sky-500 text-slate-950 shadow-sm font-semibold'
                  : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
              }`}
            >
              Methodology
            </button>
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8 sm:py-10">
        {page === 'landing' && (
          <div className="space-y-14 py-6 sm:py-10">
            <div className="max-w-3xl mx-auto text-center space-y-6">
              <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-sky-500/10 border border-sky-400/25 text-sky-300 text-xs font-medium tracking-wide">
                <ShieldCheck className="w-3.5 h-3.5 text-sky-400" />
                Computer Vision Pose &amp; Barbell Kinematics
              </div>
              <h1 className="font-display text-4xl sm:text-6xl font-extrabold tracking-tight text-white leading-[1.1]">
                Precision Barbell Squat{' '}
                <span className="bg-gradient-to-r from-sky-400 via-cyan-300 to-emerald-300 bg-clip-text text-transparent">
                  Technique Analysis
                </span>
              </h1>
              <p className="text-slate-300 text-base sm:text-lg leading-relaxed max-w-2xl mx-auto">
                Upload a side-view squat video. SquatIQ tracks joint landmarks and barbell trajectory frame by frame,
                isolates every repetition, and delivers clear, evidence-backed coaching.
              </p>
              <div className="flex flex-wrap items-center justify-center gap-3.5 pt-2">
                <button
                  type="button"
                  onClick={() => setPage('upload')}
                  className="inline-flex items-center gap-2.5 px-6 py-3.5 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-sm shadow-lg shadow-sky-500/20 transition-all"
                >
                  <Upload className="w-4 h-4" />
                  Analyze a Squat Video
                  <ArrowRight className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setPage('methodology')}
                  className="inline-flex items-center gap-2 px-6 py-3.5 rounded-xl bg-slate-900/80 hover:bg-slate-800 border border-slate-700/80 text-slate-200 font-medium text-sm transition-colors"
                >
                  <BookOpen className="w-4 h-4 text-slate-400" />
                  How It Works
                </button>
              </div>
            </div>

            <div className="grid md:grid-cols-3 gap-5 max-w-5xl mx-auto">
              <div className="bg-slate-900/60 backdrop-blur-sm border border-slate-800/90 hover:border-slate-700 rounded-2xl p-6 space-y-3 transition-colors">
                <div className="w-10 h-10 rounded-xl bg-sky-500/10 border border-sky-500/25 flex items-center justify-center">
                  <ScanLine className="w-5 h-5 text-sky-400" />
                </div>
                <h3 className="font-semibold text-white text-base">1. Pose &amp; Barbell Tracking</h3>
                <p className="text-xs sm:text-sm text-slate-400 leading-relaxed">
                  Tracks hip, knee, ankle, shoulder, and foot landmarks alongside frame-by-frame barbell motion with explicit confidence gating.
                </p>
              </div>

              <div className="bg-slate-900/60 backdrop-blur-sm border border-slate-800/90 hover:border-slate-700 rounded-2xl p-6 space-y-3 transition-colors">
                <div className="w-10 h-10 rounded-xl bg-emerald-500/10 border border-emerald-500/25 flex items-center justify-center">
                  <Target className="w-5 h-5 text-emerald-400" />
                </div>
                <h3 className="font-semibold text-white text-base">2. Depth &amp; Rep Detection</h3>
                <p className="text-xs sm:text-sm text-slate-400 leading-relaxed">
                  A smoothed state machine isolates every repetition and checks whether the hip crease descends below the top of the patella.
                </p>
              </div>

              <div className="bg-slate-900/60 backdrop-blur-sm border border-slate-800/90 hover:border-slate-700 rounded-2xl p-6 space-y-3 transition-colors">
                <div className="w-10 h-10 rounded-xl bg-amber-500/10 border border-amber-500/25 flex items-center justify-center">
                  <BarChart3 className="w-5 h-5 text-amber-400" />
                </div>
                <h3 className="font-semibold text-white text-base">3. Honest Coaching Report</h3>
                <p className="text-xs sm:text-sm text-slate-400 leading-relaxed">
                  Delivers rep-by-rep feedback, synchronized video overlays, and honestly marks unobservable criteria when evidence is insufficient.
                </p>
              </div>
            </div>
          </div>
        )}

        {page === 'upload' && (
          <VideoUploader
            onFileSelected={handleFileSelected}
            uploading={uploading}
            uploadProgress={uploadProgress}
            error={uploadError}
          />
        )}

        {page === 'processing' && jobStatus && (
          <ProcessingTracker
            status={jobStatus}
            onRetry={() => {
              setJobStatus(null);
              setJobId(null);
              setPage('upload');
            }}
          />
        )}

        {page === 'results' && analysisResult && (
          <ResultsDashboard
            result={analysisResult}
            onNewUpload={() => {
              setAnalysisResult(null);
              setJobId(null);
              setPage('upload');
            }}
          />
        )}

        {page === 'methodology' && <MethodologyView />}
      </main>

      <footer className="border-t border-slate-900/90 py-5 text-center text-xs text-slate-500">
        SquatIQ &bull; Side-View Barbell Squat Biomechanics &amp; Coaching
      </footer>
    </div>
  );
}
