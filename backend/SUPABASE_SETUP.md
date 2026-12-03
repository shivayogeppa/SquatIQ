# SquatIQ Backend – Supabase Database + Storage

This integration preserves the existing FastAPI endpoints, request/response schemas,
analysis function signatures, computer-vision modules and local working directories.

## What is persisted

- `analysis_jobs`: job status, progress, error, original/annotated Storage paths,
  and the complete `AnalysisResult` JSON.
- `repetitions`: one JSONB payload per repetition.
- `assessment_findings`: one JSONB payload per assessment finding.
- Supabase Storage private bucket `squat-videos`: original and annotated MP4/video files.

The backend continues to use `DATA_DIR` as a local working directory. Video processing
still runs against local files. Supabase Storage receives copies for persistence.
The existing `/api/video/{job_id}/original` and `/api/video/{job_id}/annotated`
routes serve local files first and fall back to Supabase Storage.

## 1. Create a Supabase project

Create a project at https://supabase.com/dashboard.

## 2. Create database tables and private Storage bucket

In Supabase Dashboard, open SQL Editor -> New query.
Paste and run `supabase_schema.sql` from this backend folder.

The script creates the three tables, enables RLS, and creates the private bucket.

## 3. Create backend environment file

Copy `.env.example` to `.env` in the backend root and set:

- `SUPABASE_ENABLED`: set `false` to force local-only storage, or leave `true` to use Supabase.
- `SUPABASE_URL`: Project URL from Project Settings -> API.
- `SUPABASE_SECRET_KEY`: Secret key from Project Settings -> API Keys.
  If your project dashboard still shows the legacy service_role key, it can be used
  as `SUPABASE_SERVICE_ROLE_KEY` instead.
- `SUPABASE_STORAGE_BUCKET`: keep `squat-videos` unless you changed the SQL bucket name.

Use a backend-only secret key. Never place it in React/Vite variables or commit `.env`.
The secret key bypasses RLS, so any user authorization must be enforced by FastAPI.
For a public multi-user production application, add authentication and ownership checks
before exposing user-specific job records.

## 4. Install dependencies

From the backend folder:

Windows PowerShell:
    python -m venv .venv
    .venv\\Scripts\\Activate.ps1
    pip install -r requirements.txt

If you already have a virtual environment, activate it and run:
    pip install -r requirements.txt

## 5. Start the backend

From the backend folder, use your existing startup command, for example:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Check:
    http://localhost:8000/api/health

The health response now includes `supabase_configured: true` when the URL and key
are loaded. It does not expose the credentials.

## 6. Verify the integration

1. Upload a supported video through the existing frontend.
2. Confirm an `analysis_jobs` row appears shortly after upload.
3. Confirm an object appears under `jobs/<job_id>/original.<ext>` in the private bucket.
4. Wait for processing to complete.
5. Confirm the job row has status COMPLETED and `result_available = true`.
6. Confirm repetition and finding rows appear where the analysis produced them.
7. Confirm an annotated video object appears at `jobs/<job_id>/annotated.mp4`.
8. Open the existing frontend results and video playback routes.

## Local fallback

Set `SUPABASE_ENABLED=false` to force local-only mode even if Supabase credentials are
present. The backend then uses local job/result behavior and local video routes, and the
health endpoint reports `supabase_configured: false`. If the flag is true (the default)
but `SUPABASE_URL` or the key is absent, the backend also stays in local-only mode.

## Important limitations / production notes

- The existing job executor is an in-process ThreadPoolExecutor. Jobs are not durable
  across a process crash while processing; the database restores completed/persisted
  job status and results, but does not resume interrupted video analysis automatically.
- The Storage upload currently buffers/downloads files through the Python SDK and the
  video response fallback returns file bytes. For very large production videos, consider
  signed URLs or streaming/object-storage proxying to reduce memory usage.
- The current application does not include end-user authentication or per-user ownership.
  Do not expose job IDs as an authorization mechanism.
- Database operations are synchronous, consistent with the existing synchronous pipeline.
- Local files remain useful as working copies. On ephemeral hosting, use persistent disk
  or rely on Storage for retrieval after deployment restarts.
- Do not commit `.env`; rotate any key accidentally pushed to a public repository.
