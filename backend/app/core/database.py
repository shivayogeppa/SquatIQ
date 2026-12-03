from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from supabase import Client, create_client

logger = logging.getLogger(__name__)

load_dotenv()

SUPABASE_ENABLED = os.getenv("SUPABASE_ENABLED", "true").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = (
    os.getenv("SUPABASE_SECRET_KEY", "").strip()
    or os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    or os.getenv("SUPABASE_KEY", "").strip()
)
SUPABASE_BUCKET = os.getenv("SUPABASE_STORAGE_BUCKET", "squat-videos").strip()

supabase: Optional[Client] = None
if SUPABASE_ENABLED and SUPABASE_URL and SUPABASE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


def is_supabase_configured() -> bool:
    return supabase is not None


def get_supabase_client() -> Optional[Client]:
    return supabase


def upload_file(local_path: str, storage_path: str, content_type: str) -> Optional[str]:
    """Upload a local file to the private Supabase Storage bucket.

    Returns the object path, or None when Supabase is not configured.
    Raises on configured-but-failed uploads so callers can report the issue.
    """
    if supabase is None:
        return None

    with open(local_path, "rb") as file_obj:
        supabase.storage.from_(SUPABASE_BUCKET).upload(
            path=storage_path,
            file=file_obj,
            file_options={
                "content-type": content_type,
                "upsert": "true",
            },
        )
    return storage_path


def download_file(storage_path: str) -> Optional[bytes]:
    """Download a private Storage object. Returns None when not configured/path absent."""
    if supabase is None or not storage_path:
        return None
    return supabase.storage.from_(SUPABASE_BUCKET).download(storage_path)


def delete_file(storage_path: str) -> None:
    if supabase is not None and storage_path:
        supabase.storage.from_(SUPABASE_BUCKET).remove([storage_path])


class SupabaseRepository:
    """Persistence adapter. Keeps Supabase calls out of CV/assessment modules."""

    def __init__(self) -> None:
        self.client = supabase

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def _require_client(self) -> Client:
        if self.client is None:
            raise RuntimeError("Supabase is not configured.")
        return self.client

    def create_job(self, job_id: str, video_filename: str, status: str,
                   progress_pct: int, message: str, stages_completed: list[str]) -> None:
        if not self.enabled:
            return
        self._require_client().table("analysis_jobs").insert({
            "job_id": job_id,
            "video_filename": video_filename,
            "status": status,
            "progress_pct": progress_pct,
            "message": message,
            "stages_completed": stages_completed,
            "result_available": False,
        }).execute()

    def update_job(self, job_id: str, status: str, progress_pct: int, message: str,
                   stages_completed: list[str], error: Optional[str] = None,
                   result_available: bool = False, original_storage_path: Optional[str] = None,
                   annotated_storage_path: Optional[str] = None,
                   result: Optional[Dict[str, Any]] = None) -> None:
        if not self.enabled:
            return
        payload: Dict[str, Any] = {
            "status": status,
            "progress_pct": progress_pct,
            "message": message,
            "stages_completed": stages_completed,
            "error": error,
            "result_available": result_available,
        }
        if original_storage_path is not None:
            payload["original_storage_path"] = original_storage_path
        if annotated_storage_path is not None:
            payload["annotated_storage_path"] = annotated_storage_path
        if result is not None:
            payload["result"] = result
        self._require_client().table("analysis_jobs").update(payload).eq("job_id", job_id).execute()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        response = (
            self._require_client().table("analysis_jobs")
            .select("*").eq("job_id", job_id).limit(1).execute()
        )
        return response.data[0] if response.data else None

    def save_analysis_details(self, job_id: str, repetitions: list[Dict[str, Any]],
                              findings: list[Dict[str, Any]]) -> None:
        if not self.enabled:
            return
        client = self._require_client()

        # Idempotent replacement makes retrying a completed job safe.
        client.table("repetitions").delete().eq("job_id", job_id).execute()
        if repetitions:
            rows = [{
                "job_id": job_id,
                "rep_number": item.get("rep_number"),
                "payload": item,
            } for item in repetitions]
            client.table("repetitions").insert(rows).execute()

        client.table("assessment_findings").delete().eq("job_id", job_id).execute()
        if findings:
            rows = [{
                "job_id": job_id,
                "rep_number": item.get("rep_number"),
                "criterion_id": item.get("criterion_id"),
                "outcome": item.get("result"),
                "payload": item,
            } for item in findings]
            client.table("assessment_findings").insert(rows).execute()


repository = SupabaseRepository()
