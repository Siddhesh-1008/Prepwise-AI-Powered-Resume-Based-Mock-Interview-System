import logging
import re
import uuid
from pathlib import Path

import pymupdf
from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.resume import Resume
from app.core.config import get_settings
from app.db.session import get_db
from app.schemas.resume import ResumeProfileUpdate, ResumeResponse, ResumeSelection
from app.services.pdf_extractor import PdfExtractionError, extract_pdf_text
from app.services.resume_parser import parse_resume_text

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/resume", tags=["resume"])

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"application/pdf", "application/octet-stream"}
PDF_SIGNATURE = re.compile(rb"%PDF-[0-9]\.[0-9]")


def _safe_original_filename(filename: str | None) -> str:
    # Strip both POSIX and Windows path components before storing display metadata.
    basename = (filename or "resume.pdf").replace("\\", "/").split("/")[-1]
    basename = "".join(char for char in basename if char.isprintable()).strip(" .")
    if not basename or basename in {".", ".."}:
        return "resume.pdf"
    return basename[:255]


def _is_pdf_signature(data: bytes) -> bool:
    return PDF_SIGNATURE.search(data[:1024]) is not None


def _resolve_stored_file(stored_path: str, upload_root: Path) -> Path | None:
    """Return a path only when it remains inside the configured upload directory."""
    try:
        root = upload_root.resolve()
        candidate = Path(stored_path).resolve()
        return candidate if candidate.is_relative_to(root) else None
    except (OSError, RuntimeError, ValueError):
        return None


@router.get("", response_model=list[ResumeSelection])
def list_resumes(db: Session = Depends(get_db)) -> list[ResumeSelection]:
    resumes = db.scalars(select(Resume).order_by(Resume.created_at.desc(), Resume.id.desc())).all()
    return [
        ResumeSelection(
            id=resume.id,
            original_filename=resume.original_filename,
            full_name=str((resume.parsed_profile or {}).get("full_name", "")),
            created_at=resume.created_at,
        )
        for resume in resumes
    ]


async def _process_resume_upload(request: Request, file: UploadFile, db: Session) -> Resume:
    original_filename = _safe_original_filename(file.filename)
    suffix = Path(original_filename).suffix.casefold()
    content_type = (file.content_type or "").split(";", maxsplit=1)[0].strip().casefold()
    if suffix != ".pdf" or content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload a PDF file. Other file types are not supported.",
        )

    pdf_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="The PDF exceeds the 5 MB upload limit.",
        )
    if not _is_pdf_signature(pdf_bytes):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded file does not have a valid PDF signature.",
        )

    try:
        extracted_text = extract_pdf_text(pdf_bytes)
        parsed_profile = parse_resume_text(extracted_text)
    except PdfExtractionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except (pymupdf.FileDataError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The PDF could not be parsed. Check that it is a valid, readable resume.",
        ) from exc

    upload_root = Path(request.app.state.upload_dir).resolve()
    try:
        upload_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.exception("Could not create resume upload directory")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Resume uploads are temporarily unavailable. Please try again.",
        ) from None
    stored_file = upload_root / f"{uuid.uuid4().hex}.pdf"
    try:
        stored_file.write_bytes(pdf_bytes)
        resume = Resume(
            original_filename=original_filename,
            storage_path=str(stored_file.resolve()),
            extracted_text=extracted_text,
            parsed_profile=parsed_profile.model_dump(),
            parsing_status="completed",
        )
        db.add(resume)
        db.commit()
        db.refresh(resume)
        return resume
    except (OSError, SQLAlchemyError):
        db.rollback()
        try:
            stored_file.unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove an uncommitted resume upload")
        logger.exception("Could not persist uploaded resume")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The resume could not be saved. Please try again.",
        ) from None


@router.post("/upload", response_model=ResumeResponse, status_code=status.HTTP_201_CREATED)
async def upload_resume(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> Resume:
    # UploadFile wraps a spooled temporary file. Close it for success and for every
    # validation/parser/storage error so Windows can clean up request temp files.
    try:
        return await _process_resume_upload(request, file, db)
    finally:
        await file.close()


@router.get("/{resume_id}", response_model=ResumeResponse)
def get_resume(resume_id: int, db: Session = Depends(get_db)) -> Resume:
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")
    return resume


@router.patch("/{resume_id}", response_model=ResumeResponse)
def update_resume_profile(
    resume_id: int,
    payload: ResumeProfileUpdate,
    db: Session = Depends(get_db),
) -> Resume:
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")
    resume.parsed_profile = payload.parsed_profile.model_dump()
    try:
        db.commit()
        db.refresh(resume)
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Could not update resume profile")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The profile could not be saved. Please try again.",
        ) from None
    return resume


@router.delete("/{resume_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_resume(request: Request, resume_id: int, db: Session = Depends(get_db)) -> Response:
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")

    upload_root = Path(request.app.state.upload_dir)
    stored_file = _resolve_stored_file(resume.storage_path, upload_root)
    db.delete(resume)
    try:
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Could not delete resume record")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The resume could not be deleted. Please try again.",
        ) from None

    if stored_file is not None:
        try:
            stored_file.unlink(missing_ok=True)
        except OSError:
            # Never delete outside the upload root; an orphan can be cleaned up later.
            logger.warning("Resume record %s was deleted but its file could not be removed", resume_id)

    # Remove candidate-specific embeddings when the vector index exists. Keep the
    # resume deletion API available if Chroma itself is temporarily unavailable.
    rag_service = getattr(request.app.state, "rag_service", None)
    if rag_service is None:
        settings = get_settings()
        chroma_dir = Path(settings.chroma_dir)
        if not chroma_dir.is_absolute():
            chroma_dir = Path.cwd() / chroma_dir
        if (chroma_dir / "chroma.sqlite3").is_file():
            try:
                from app.services.rag_service import RagService

                rag_service = RagService(
                    books_dir=settings.books_dir,
                    chroma_dir=chroma_dir,
                    chunk_size=settings.rag_chunk_size,
                    chunk_overlap=settings.rag_chunk_overlap,
                    min_relevance_score=settings.rag_min_relevance_score,
                    min_resume_relevance_score=settings.rag_min_resume_relevance_score,
                    embedding_cache_dir=settings.embedding_model_dir,
                )
            except Exception:
                logger.exception("Could not initialize Chroma to clear resume %s embeddings", resume_id)
    if rag_service is not None:
        try:
            rag_service.delete_resume_index(resume_id)
        except Exception:
            logger.exception("Could not clear resume %s embeddings after deletion", resume_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
