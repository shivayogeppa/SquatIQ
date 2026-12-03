import React, { useRef, useState } from 'react';
import { UploadCloud, FileVideo, AlertCircle, CheckCircle2, Camera, ArrowRight, Sparkles } from 'lucide-react';

interface VideoUploaderProps {
  onFileSelected: (file: File) => void;
  uploading: boolean;
  uploadProgress: number;
  error: string | null;
}

const ACCEPTED_EXT = ['.mp4', '.mov', '.avi', '.webm', '.mkv'];

export const VideoUploader: React.FC<VideoUploaderProps> = ({
  onFileSelected,
  uploading,
  uploadProgress,
  error,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);

  const handleFile = (file: File) => {
    setLocalError(null);
    const ext = '.' + (file.name.split('.').pop()?.toLowerCase() || '');
    if (!ACCEPTED_EXT.includes(ext)) {
      setLocalError(`Unsupported format '${ext}'. Please upload MP4, MOV, AVI, WEBM, or MKV.`);
      return;
    }
    if (file.size > 100 * 1024 * 1024) {
      setLocalError('File exceeds the 100 MB limit.');
      return;
    }
    setSelectedFile(file);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="bg-slate-900/75 backdrop-blur-sm border border-slate-800/90 rounded-2xl p-6 md:p-8 shadow-2xl space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-2xl font-bold text-white tracking-tight">Upload Side-View Squat Video</h2>
            <p className="text-slate-400 text-sm mt-1">
              Upload a barbell squat clip filmed from the side to generate pose overlays and rep-by-rep feedback.
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 self-start px-3 py-1 rounded-full bg-slate-950 border border-slate-800 text-xs text-slate-300 font-medium">
            <Sparkles className="w-3.5 h-3.5 text-sky-400" />
            Side-View Only
          </span>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={onDrop}
          onClick={() => !uploading && inputRef.current?.click()}
          className={`group border-2 border-dashed rounded-2xl p-10 text-center cursor-pointer transition-all ${
            dragActive
              ? 'border-sky-400 bg-sky-950/30 scale-[1.01]'
              : 'border-slate-700/80 hover:border-sky-500/60 bg-slate-950/50 hover:bg-slate-950/80'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPTED_EXT.join(',')}
            className="hidden"
            onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
            disabled={uploading}
          />
          <div className="w-14 h-14 rounded-2xl bg-sky-500/10 border border-sky-500/20 flex items-center justify-center mx-auto mb-4 group-hover:scale-105 transition-transform">
            <UploadCloud className="w-7 h-7 text-sky-400" />
          </div>
          <p className="text-slate-100 font-semibold text-base">
            Drag &amp; drop your squat video here, or <span className="text-sky-400">browse files</span>
          </p>
          <div className="flex flex-wrap items-center justify-center gap-2 mt-3 text-xs text-slate-400">
            <span className="px-2.5 py-0.5 rounded-md bg-slate-900 border border-slate-800">MP4 / MOV / AVI / WEBM</span>
            <span className="px-2.5 py-0.5 rounded-md bg-slate-900 border border-slate-800">Max 100 MB</span>
            <span className="px-2.5 py-0.5 rounded-md bg-slate-900 border border-slate-800">1.5s – 90s</span>
          </div>
        </div>

        {(localError || error) && (
          <div className="flex items-start gap-2.5 bg-rose-950/50 border border-rose-800/70 text-rose-200 rounded-xl p-4 text-sm">
            <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
            <span>{localError || error}</span>
          </div>
        )}

        {selectedFile && previewUrl && (
          <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-4 space-y-4">
            <div className="flex items-center justify-between flex-wrap gap-3">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-lg bg-sky-500/10 border border-sky-500/20 flex items-center justify-center">
                  <FileVideo className="w-5 h-5 text-sky-400" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-white">{selectedFile.name}</p>
                  <p className="text-xs text-slate-400 tabular-nums">
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB &bull; Ready to analyze
                  </p>
                </div>
              </div>
              <button
                type="button"
                disabled={uploading}
                onClick={() => onFileSelected(selectedFile)}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-sm shadow-lg shadow-sky-500/20 transition-all"
              >
                {uploading ? `Uploading (${uploadProgress}%)...` : 'Start Squat Analysis'}
                {!uploading && <ArrowRight className="w-4 h-4" />}
              </button>
            </div>

            {uploading && (
              <div className="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
                <div
                  className="bg-sky-400 h-2 transition-all duration-200"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            )}

            <video
              src={previewUrl}
              controls
              className="w-full max-h-80 rounded-xl bg-black object-contain border border-slate-800/80"
            />
          </div>
        )}
      </div>

      <div className="bg-slate-900/50 border border-slate-800/80 rounded-2xl p-6">
        <div className="flex items-center gap-2 text-sky-400 font-semibold text-sm mb-3.5">
          <Camera className="w-4 h-4" />
          <span>Recording Guidelines for Best Accuracy</span>
        </div>
        <div className="grid md:grid-cols-2 gap-3 text-xs text-slate-300">
          <div className="flex items-start gap-2.5 bg-slate-950/40 border border-slate-800/60 rounded-xl p-3">
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
            <span>Position camera perpendicular (90°) to your side at roughly hip height.</span>
          </div>
          <div className="flex items-start gap-2.5 bg-slate-950/40 border border-slate-800/60 rounded-xl p-3">
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
            <span>Keep your full body in frame from head to feet throughout every rep.</span>
          </div>
          <div className="flex items-start gap-2.5 bg-slate-950/40 border border-slate-800/60 rounded-xl p-3">
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
            <span>Ensure clear lighting and contrast around barbell plates, hips, and knees.</span>
          </div>
          <div className="flex items-start gap-2.5 bg-slate-950/40 border border-slate-800/60 rounded-xl p-3">
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
            <span>Use a stationary camera (tripod) so barbell trajectory stays accurate.</span>
          </div>
        </div>
      </div>
    </div>
  );
};
