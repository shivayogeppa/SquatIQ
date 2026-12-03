import type { AnalysisResult, JobStatusResponse, SquatSkill } from '../types/analysis';

export async function uploadVideoForAnalysis(
  file: File,
  onUploadProgress?: (pct: number) => void
): Promise<{ job_id: string; status: string }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/analyze');
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onUploadProgress) {
        onUploadProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(JSON.parse(xhr.responseText));
      } else {
        try {
          const err = JSON.parse(xhr.responseText);
          reject(new Error(err.detail || `Upload failed (${xhr.status})`));
        } catch {
          reject(new Error(`Upload failed (${xhr.status})`));
        }
      }
    };
    xhr.onerror = () => reject(new Error('Network error while uploading video.'));
    const form = new FormData();
    form.append('file', file);
    xhr.send(form);
  });
}

export async function fetchJobStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`/api/analyze/${jobId}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to fetch status (${res.status})`);
  }
  return res.json();
}

export async function fetchAnalysisResult(jobId: string): Promise<AnalysisResult> {
  const res = await fetch(`/api/results/${jobId}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to fetch results (${res.status})`);
  }
  return res.json();
}

export async function fetchSkill(): Promise<SquatSkill> {
  const res = await fetch('/api/skill');
  if (!res.ok) throw new Error('Failed to load squat analysis skill');
  return res.json();
}

export async function reloadSkill(): Promise<{ status: string; version: string; criteria_count: number }> {
  const res = await fetch('/api/skill/reload', { method: 'POST' });
  if (!res.ok) throw new Error('Failed to reload skill');
  return res.json();
}
