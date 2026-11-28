from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import get_settings


class BookStatus(BaseModel):
    book_name: str
    file_name: str
    file_size: int
    status: Literal["not_indexed", "indexed", "out_of_date", "error"]
    page_count: int
    chunk_count: int
    message: str | None = None
    indexed_at: datetime | None = None


class BookListResponse(BaseModel):
    discovered: int
    indexed: int
    out_of_date: int
    not_indexed: int
    failed: int
    books: list[BookStatus]


class BookIngestionItem(BaseModel):
    book_name: str
    file_name: str
    status: Literal["indexed", "skipped", "error"]
    page_count: int
    chunk_count: int
    message: str | None = None


class BookIngestionResponse(BaseModel):
    discovered: int
    indexed: int
    skipped: int
    failed: int
    page_count: int
    chunk_count: int
    books: list[BookIngestionItem]


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default_factory=lambda: get_settings().rag_default_top_k, ge=1, le=20)
    job_role: str | None = Field(default=None, max_length=80)
    resume_id: int | None = Field(default=None, gt=0)
    include_books: bool = True
    include_resume: bool = False

    @model_validator(mode="after")
    def validate_sources(self):
        if not self.include_books and not self.include_resume:
            raise ValueError("Select at least one knowledge source.")
        if self.include_resume and self.resume_id is None:
            raise ValueError("resume_id is required when include_resume is true.")
        return self


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default_factory=lambda: get_settings().rag_default_top_k, ge=1, le=20)
    job_role: str | None = Field(default=None, max_length=80)


class RetrievedChunk(BaseModel):
    chunk_id: str | int
    source_type: Literal["book", "resume"]
    book_name: str | None = None
    file_name: str
    page_start: int | None = None
    page_end: int | None = None
    resume_id: int | None = None
    text: str
    distance: float
    score: float = Field(
        description="Clamped cosine similarity (1 - Chroma cosine distance); this is not answer accuracy or a relevance guarantee."
    )


class RetrievalResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]


class ResumeIndexResponse(BaseModel):
    resume_id: int
    status: Literal["indexed", "skipped"]
    chunk_count: int
