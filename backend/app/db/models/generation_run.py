from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, JSON, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class GenerationRun(Base):
    """Privacy-safe summary for one question-generation HTTP request."""

    __tablename__ = "generation_runs"
    __table_args__ = (
        Index("ix_generation_runs_session_id", "session_id"),
        Index("ix_generation_runs_run_id", "run_id", unique=True),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(String(32), nullable=False, unique=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("interview_sessions.id", ondelete="CASCADE"), nullable=False,
    )
    build_id: Mapped[str] = mapped_column(String(80), nullable=False)
    startup_id: Mapped[str] = mapped_column(String(32), nullable=False)
    requested_question_count: Mapped[int] = mapped_column(Integer, nullable=False)
    accepted_draft_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rejection_counts: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    retrieval_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    role_analysis_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    ollama_duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_generation_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="running")
    final_reason: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc),
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    attempts: Mapped[list["GenerationAttempt"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="GenerationAttempt.attempt_number",
    )


class GenerationAttempt(Base):
    """One bounded model attempt; stores diagnostics only, never user content."""

    __tablename__ = "generation_attempts"
    __table_args__ = (
        Index("ix_generation_attempts_run_id", "generation_run_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    generation_run_id: Mapped[int] = mapped_column(
        ForeignKey("generation_runs.id", ondelete="CASCADE"), nullable=False,
    )
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    topic_id: Mapped[str] = mapped_column(String(140), nullable=False)
    source_basis: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="started")
    rejection_category: Mapped[str | None] = mapped_column(String(80), nullable=True)
    rejection_categories: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    hard_criteria: Mapped[dict[str, bool] | None] = mapped_column(JSON, nullable=True)
    book_diagnostics: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    citation_validation_status: Mapped[str] = mapped_column(String(24), nullable=False, default="not_checked")
    ollama_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    retrieval_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc),
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    run: Mapped[GenerationRun] = relationship(back_populates="attempts")
