from __future__ import annotations

import os
import shutil
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from app.core.database import download_file, is_supabase_configured

from app.analysis.skill_loader import SkillLoader
from app.models.schemas import AnalysisResult, JobStatusResponse
from app.services.analysis_pipeline import AnalysisPipelineService

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
MAX_UPLOAD_MB = int(os.getenv("MAX_VIDEO_SIZE_MB", "100"))
MAX_DURATION_SEC = float(os.getenv("MAX_VIDEO_DURATION_SEC", "90"))

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)


def _project_path(name: str, default: str) -> str:
    path = os.getenv(name, default)
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    return os.path.abspath(path)


DATA_DIR = _project_path("DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
SKILL_PATH = _project_path(
    "SKILL_PATH", os.path.join(PROJECT_ROOT, "skills", "squat_analysis_skill.json")
)

skill_loader = SkillLoader(SKILL_PATH)
pipeline_service = AnalysisPipelineService(DATA_DIR, skill_loader)

router = APIRouter(prefix="/api")


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "skill_version": skill_loader.get_skill().version,
        "openai_configured": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        "supabase_configured": is_supabase_configured(),
    }


@router.post("/analyze")
async def analyze_video(file: UploadFile = File(...), debug: bool = False):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Supported: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    job_id = pipeline_service.create_job(file.filename)
    job_dir = pipeline_service.get_job_dir(job_id)
    original_path = os.path.join(job_dir, f"original{ext}")

    size_bytes = 0
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    try:
        with open(original_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
                    )
                out.write(chunk)
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded video: {exc}")

    try:
        pipeline_service.persist_original_video(job_id, original_path, file.filename)
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(
            status_code=502,
            detail=f"Video was saved locally but Supabase Storage upload failed: {exc}",
        )

    pipeline_service.start_analysis(job_id, original_path, file.filename, max_duration_sec=MAX_DURATION_SEC, debug=debug)
    return {"job_id": job_id, "status": "UPLOADED"}


@router.get("/analyze/{job_id}", response_model=JobStatusResponse)
def get_analysis_status(job_id: str):
    status = pipeline_service.get_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return status


@router.get("/results/{job_id}", response_model=AnalysisResult)
def get_analysis_results(job_id: str):
    status = pipeline_service.get_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if status.status == "FAILED":
        raise HTTPException(status_code=400, detail=status.error or "Analysis failed.")
    result = pipeline_service.get_result(job_id)
    if result is None:
        raise HTTPException(status_code=202, detail="Analysis still in progress.")
    return result


@router.get("/video/{job_id}/annotated")
def get_annotated_video(job_id: str):
    path = os.path.join(pipeline_service.get_job_dir(job_id), "annotated.mp4")
    if os.path.exists(path):
        return FileResponse(path, media_type="video/mp4", filename=f"squatiq_{job_id}_annotated.mp4")

    storage_path = pipeline_service.get_storage_path(job_id, "annotated")
    if storage_path:
        try:
            content = download_file(storage_path)
            if content:
                return Response(
                    content=content,
                    media_type="video/mp4",
                    headers={"Content-Disposition": f'inline; filename="squatiq_{job_id}_annotated.mp4"'},
                )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not retrieve annotated video: {exc}")
    raise HTTPException(status_code=404, detail="Annotated video not found.")


@router.get("/video/{job_id}/original")
def get_original_video(job_id: str):
    job_dir = pipeline_service.get_job_dir(job_id)
    if os.path.exists(job_dir):
        for fname in os.listdir(job_dir):
            if fname.startswith("original."):
                return FileResponse(os.path.join(job_dir, fname))

    storage_path = pipeline_service.get_storage_path(job_id, "original")
    if storage_path:
        try:
            content = download_file(storage_path)
            if content:
                ext = os.path.splitext(storage_path)[1].lower()
                media_type = {
                    ".mp4": "video/mp4",
                    ".mov": "video/quicktime",
                    ".avi": "video/x-msvideo",
                    ".webm": "video/webm",
                    ".mkv": "video/x-matroska",
                }.get(ext, "application/octet-stream")
                return Response(content=content, media_type=media_type)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not retrieve original video: {exc}")
    raise HTTPException(status_code=404, detail="Original video not found.")


@router.get("/skill")
def get_skill():
    return skill_loader.get_skill().model_dump()


@router.post("/skill/reload")
def reload_skill():
    skill = skill_loader.reload()
    return {"status": "reloaded", "version": skill.version, "criteria_count": len(skill.criteria)}
