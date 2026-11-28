import logging
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models.resume import Resume
from app.db.session import get_db
from app.schemas.rag import (
    BookIngestionResponse,
    BookListResponse,
    RetrievalRequest,
    RetrievalResponse,
    ResumeIndexResponse,
    SearchRequest,
)
from app.services.rag_service import RagService, RagServiceError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/rag", tags=["retrieval augmented generation"])


def get_rag_service(request: Request) -> RagService:
    service = getattr(request.app.state, "rag_service", None)
    if service is not None:
        return service
    settings = get_settings()
    try:
        service = RagService(
            books_dir=settings.books_dir,
            chroma_dir=settings.chroma_dir,
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
            min_relevance_score=settings.rag_min_relevance_score,
            min_resume_relevance_score=settings.rag_min_resume_relevance_score,
            embedding_cache_dir=settings.embedding_model_dir,
        )
    except RagServiceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    request.app.state.rag_service = service
    return service


@router.get("/books", response_model=BookListResponse)
def list_books(db: Session = Depends(get_db), rag: RagService = Depends(get_rag_service)) -> dict:
    try:
        books = rag.list_books(db)
    except OSError as exc:
        logger.exception("Could not inspect the configured Books directory")
        raise HTTPException(status_code=500, detail="The Books directory could not be read.") from exc
    return {
        "discovered": len(books),
        "indexed": sum(book["status"] == "indexed" for book in books),
        "out_of_date": sum(book["status"] == "out_of_date" for book in books),
        "not_indexed": sum(book["status"] == "not_indexed" for book in books),
        "failed": sum(book["status"] == "error" for book in books),
        "books": books,
    }


@router.post("/ingest", response_model=BookIngestionResponse)
def ingest_books(db: Session = Depends(get_db), rag: RagService = Depends(get_rag_service)) -> dict:
    try:
        return rag.ingest_books(db)
    except RagServiceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post("/search", response_model=RetrievalResponse)
def search_books(payload: SearchRequest, rag: RagService = Depends(get_rag_service)) -> dict:
    try:
        results = rag.search_books(payload.query, payload.top_k, payload.job_role)
    except RagServiceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return {"query": payload.query, "results": results}


@router.post("/resume/index/{resume_id}", response_model=ResumeIndexResponse)
def index_resume(
    resume_id: int,
    db: Session = Depends(get_db),
    rag: RagService = Depends(get_rag_service),
) -> dict:
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")
    try:
        return rag.index_resume(resume)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except RagServiceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post("/retrieve", response_model=RetrievalResponse)
def retrieve_context(
    payload: RetrievalRequest,
    db: Session = Depends(get_db),
    rag: RagService = Depends(get_rag_service),
) -> dict:
    resume_record = db.get(Resume, payload.resume_id) if payload.include_resume else None
    if payload.include_resume and resume_record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")
    if payload.include_resume and not rag.has_resume_index(payload.resume_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The selected resume has not been indexed. Index or refresh this resume before searching its content.",
        )
    try:
        if payload.include_books and payload.include_resume:
            results = rag.retrieve(
                payload.query, payload.top_k, payload.job_role, payload.resume_id,
                resume_profile=resume_record.parsed_profile,
            )
        elif payload.include_books:
            results = rag.search_books(payload.query, payload.top_k, payload.job_role)
        else:
            results = rag.search_resume(payload.query, payload.resume_id, payload.top_k)
    except RagServiceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return {"query": payload.query, "results": results}
