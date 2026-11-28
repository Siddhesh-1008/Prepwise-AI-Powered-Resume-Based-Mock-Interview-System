from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.build_info import compute_build_id
from app.db import models as _models  # Register tables before create_all runs.
from app.db.base import Base
from app.db.session import engine
from app.routers.health import router as health_router
from app.routers.interview import router as interview_router, generation_runs_router
from app.routers.resume import router as resume_router
from app.routers.rag import router as rag_router

settings = get_settings()


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.build_id = compute_build_id()
    application.state.startup_id = uuid4().hex
    # Connect and initialize the local SQLite database on startup.
    Base.metadata.create_all(bind=engine)
    # Use app state so tests can redirect all file I/O into their tmp_path.
    Path(application.state.upload_dir).mkdir(parents=True, exist_ok=True)
    yield
    engine.dispose()


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Generation-Run-ID"],
)
app.include_router(health_router, prefix="/api")
app.state.upload_dir = settings.upload_dir
app.state.rag_service = None
app.state.question_generation_service = None
app.include_router(resume_router, prefix="/api")
app.include_router(interview_router, prefix="/api")
app.include_router(generation_runs_router, prefix="/api")
app.include_router(rag_router, prefix="/api")
