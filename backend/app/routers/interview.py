import logging
from time import perf_counter

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi import Response
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models.interview_question import InterviewQuestion
from app.db.models.interview_session import InterviewSession
from app.db.models.generation_run import GenerationRun
from app.db.models.resume import Resume
from app.db.session import get_db
from app.integrations.text_generation import (
    OllamaProvider,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.schemas.interview import (
    InterviewQuestionsResponse,
    InterviewSessionCreate,
    InterviewSessionResponse,
    GenerationRunResponse,
)
from app.services.question_generation import (
    InvalidGeneratedQuestions,
    MissingGenerationContext,
    QuestionGenerationService,
)
from app.services.generation_observability import GenerationRunTracker
from app.services.rag_service import RagService, RagServiceError
from app.routers.rag import get_rag_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/interview/sessions", tags=["interview sessions"])
generation_runs_router = APIRouter(prefix="/interview/generation-runs", tags=["generation diagnostics"])


@router.post("", response_model=InterviewSessionResponse, status_code=status.HTTP_201_CREATED)
def create_interview_session(
    payload: InterviewSessionCreate,
    db: Session = Depends(get_db),
) -> InterviewSession:
    resume = db.get(Resume, payload.resume_id)
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")

    session = InterviewSession(
        resume=resume,
        job_role=payload.job_role,
        experience_level=payload.experience_level,
        interview_type=payload.interview_type,
        difficulty=payload.difficulty,
        question_count=payload.question_count,
        status="ready",
    )
    db.add(session)
    try:
        db.commit()
        db.refresh(session)
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Could not save interview session")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The interview setup could not be saved. Please try again.",
        ) from None
    return session


@router.get("/{session_id}", response_model=InterviewSessionResponse)
def get_interview_session(
    session_id: int,
    db: Session = Depends(get_db),
) -> InterviewSession:
    session = db.get(InterviewSession, session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Interview session not found.")
    return session


def get_question_generation_service() -> QuestionGenerationService:
    settings = get_settings()
    if settings.llm_provider.casefold() != "ollama":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The configured LLM_PROVIDER is unsupported. Set LLM_PROVIDER=ollama.",
        )
    provider = OllamaProvider(
        base_url=settings.ollama_base_url,
        model_name=settings.ollama_model,
        timeout_seconds=settings.llm_timeout_seconds,
        # A single bounded provider call makes the backend timeout predictable.
        retries=0,
    )
    # One-question topic slots make local constrained-generation more reliable.
    # Allow a targeted retry per requested question plus a small safety margin.
    return QuestionGenerationService(provider, retry_invalid_output=24)


@router.post("/{session_id}/generate-questions", response_model=InterviewQuestionsResponse)
def generate_session_questions(
    session_id: int,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    rag: RagService = Depends(get_rag_service),
) -> dict:
    session = db.get(InterviewSession, session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Interview session not found.")
    request_started = perf_counter()
    tracker = GenerationRunTracker.create(
        db,
        session,
        getattr(request.app.state, "build_id", "build-id-unavailable"),
        getattr(request.app.state, "startup_id", "startup-id-unavailable"),
    )
    run_id = tracker.run_id
    run_header = {"X-Generation-Run-ID": run_id}
    response.headers["X-Generation-Run-ID"] = run_id

    def finish_run(run_status: str, final_reason: str) -> None:
        tracker.finish(
            status=run_status,
            final_reason=final_reason,
            total_duration_ms=(perf_counter() - request_started) * 1000,
        )

    resume = db.get(Resume, session.resume_id)
    if resume is None:
        finish_run("failed", "associated_resume_missing")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The resume associated with this interview session was not found.",
            headers=run_header,
        )

    saved = db.scalars(
        select(InterviewQuestion).where(InterviewQuestion.session_id == session.id).order_by(InterviewQuestion.position)
    ).all()
    if saved:
        finish_run("skipped", "questions_already_saved")
        return {"session_id": session.id, "generated": False, "questions": saved, "run_id": run_id}

    try:
        service = getattr(request.app.state, "question_generation_service", None)
        if service is None:
            service = get_question_generation_service()
        questions = service.generate_and_save(db, session, resume, rag, tracker=tracker)
    except HTTPException as exc:
        finish_run("failed", "unsupported_provider_configuration")
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.detail,
            headers={**(exc.headers or {}), **run_header},
        ) from exc
    except ProviderUnavailableError as exc:
        finish_run("failed", "provider_unavailable")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc), headers=run_header) from exc
    except ProviderTimeoutError as exc:
        finish_run("failed", "provider_timeout")
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc), headers=run_header) from exc
    except ProviderResponseError as exc:
        finish_run("failed", "provider_response_error")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc), headers=run_header) from exc
    except InvalidGeneratedQuestions as exc:
        finish_run("failed", "invalid_or_incomplete_question_set")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc), headers=run_header) from exc
    except MissingGenerationContext as exc:
        finish_run("failed", "missing_generation_context")
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc), headers=run_header) from exc
    except RagServiceError as exc:
        finish_run("failed", "retrieval_error")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc), headers=run_header) from exc
    except SQLAlchemyError:
        db.rollback()
        finish_run("failed", "database_error")
        logger.exception("Question generation failed while accessing the database")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Questions could not be saved. Please retry.", headers=run_header,
        ) from None
    except Exception:
        finish_run("failed", "unexpected_error")
        logger.exception("Unexpected question-generation failure session_id=%s run_id=%s", session.id, run_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Question generation failed unexpectedly. Check the run diagnostics.", headers=run_header,
        ) from None
    finish_run("succeeded", "generation_complete")
    return {"session_id": session.id, "generated": True, "questions": questions, "run_id": run_id}


@router.get("/{session_id}/questions", response_model=InterviewQuestionsResponse)
def get_session_questions(
    session_id: int,
    db: Session = Depends(get_db),
) -> dict:
    if db.get(InterviewSession, session_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Interview session not found.")
    questions = db.scalars(
        select(InterviewQuestion).where(InterviewQuestion.session_id == session_id).order_by(InterviewQuestion.position)
    ).all()
    return {"session_id": session_id, "generated": bool(questions), "questions": questions, "run_id": None}


@generation_runs_router.get("/{run_id}", response_model=GenerationRunResponse)
def get_generation_run(run_id: str, db: Session = Depends(get_db)) -> GenerationRun:
    run = db.scalar(select(GenerationRun).where(GenerationRun.run_id == run_id))
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Generation run not found.")
    return run
