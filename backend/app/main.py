from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from app.api.routes import router  # noqa: E402

app = FastAPI(
    title="SquatIQ — AI-Powered Squat Analysis API",
    version="1.0.0",
    description="Computer vision + document-grounded squat technique assessment API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
