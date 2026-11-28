"""Persist privacy-safe generation run summaries and per-call diagnostics."""

from datetime import datetime, timezone
import hashlib
from typing import Any, Literal
from uuid import uuid4

from sqlalchemy.orm import Session

from app.db.models.generation_run import GenerationAttempt, GenerationRun
from app.db.models.interview_session import InterviewSession
from app.services.topic_planner import QuestionTopic

AttemptStatus = Literal["accepted", "rejected", "duplicate", "partial"]


class GenerationRunTracker:
    """A small persistence boundary for metadata-only generation diagnostics."""

    def __init__(self, db: Session, run: GenerationRun) -> None:
        self.db = db
        self.run_pk = run.id
        self.run_id = run.run_id
        self.active_attempt_pk: int | None = None

    @classmethod
    def create(
        cls, db: Session, session: InterviewSession, build_id: str, startup_id: str,
    ) -> "GenerationRunTracker":
        run = GenerationRun(
            run_id=uuid4().hex,
            session_id=session.id,
            build_id=build_id,
            startup_id=startup_id,
            requested_question_count=session.question_count,
            rejection_counts={},
            status="running",
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        return cls(db, run)

    def set_retrieval_duration(self, duration_ms: float) -> None:
        run = self._run()
        run.retrieval_duration_ms = max(0.0, duration_ms)
        self.db.commit()

    def set_role_analysis_duration(self, duration_ms: float) -> None:
        run = self._run()
        run.role_analysis_duration_ms = max(0.0, duration_ms)
        self.db.commit()

    def start_attempt(self, attempt_number: int, topic: QuestionTopic) -> int:
        run = self._run()
        source_basis = {
            "book": "BOOK",
            "role": "ROLE",
            "behavioral": "RESUME",
            "resume_behavioral": "RESUME",
            "resume_skill": "RESUME",
            "project": "RESUME",
        }.get(topic.basis, "ROLE")
        attempt = GenerationAttempt(
            generation_run_id=run.id,
            attempt_number=attempt_number,
            # Topic IDs may contain slugs derived from candidate project titles.
            # Persist a stable opaque identifier instead of retaining that text.
            topic_id=f"topic:{hashlib.sha256(topic.topic_id.encode('utf-8')).hexdigest()[:24]}",
            source_basis=source_basis,
            status="started",
            rejection_categories=[],
            citation_validation_status="not_checked",
            retrieval_duration_ms=run.retrieval_duration_ms,
        )
        run.total_attempts = attempt_number
        self.db.add(attempt)
        self.db.commit()
        self.db.refresh(attempt)
        self.active_attempt_pk = attempt.id
        return attempt.id

    def finish_attempt(
        self,
        attempt_pk: int,
        *,
        accepted_count: int = 0,
        duplicate_count: int = 0,
        rejection_categories: list[str] | None = None,
        hard_criteria: dict[str, Any] | None = None,
        book_diagnostics: dict[str, Any] | None = None,
        citation_validation_status: str = "not_checked",
        ollama_duration_ms: float | None = None,
    ) -> None:
        attempt = self.db.get(GenerationAttempt, attempt_pk)
        if attempt is None or attempt.status != "started":
            return
        categories = list(rejection_categories or [])
        non_duplicate_categories = [
            category for category in categories
            if category not in {"duplicate_generated_question", "duplicate_planned_topic"}
        ]
        if accepted_count and non_duplicate_categories:
            attempt.status = "partial"
        elif accepted_count:
            attempt.status = "accepted"
        elif duplicate_count and not non_duplicate_categories:
            attempt.status = "duplicate"
        else:
            attempt.status = "rejected"
        attempt.rejection_category = categories[0] if categories else None
        attempt.rejection_categories = categories
        attempt.hard_criteria = _safe_hard_criteria(hard_criteria)
        attempt.book_diagnostics = _safe_book_diagnostics(book_diagnostics)
        attempt.citation_validation_status = _citation_status(citation_validation_status)
        attempt.ollama_duration_ms = _safe_duration(ollama_duration_ms)
        attempt.completed_at = datetime.now(timezone.utc)

        run = self._run()
        run.accepted_draft_count += max(0, accepted_count)
        run.duplicate_count += max(0, duplicate_count)
        run.ollama_duration_ms += _safe_duration(ollama_duration_ms) or 0.0
        counts = dict(run.rejection_counts or {})
        for category in categories:
            counts[category] = counts.get(category, 0) + 1
        run.rejection_counts = counts
        self.db.commit()
        if self.active_attempt_pk == attempt_pk:
            self.active_attempt_pk = None

    def finish(
        self, *, status: str, final_reason: str, total_duration_ms: float,
    ) -> None:
        if self.active_attempt_pk is not None:
            self.finish_attempt(
                self.active_attempt_pk,
                rejection_categories=["interrupted_attempt"],
                citation_validation_status="not_checked",
            )
        run = self._run()
        run.status = status if status in {"succeeded", "failed", "skipped"} else "failed"
        run.final_reason = _safe_category(final_reason)
        run.total_generation_duration_ms = _safe_duration(total_duration_ms)
        run.finished_at = datetime.now(timezone.utc)
        self.db.commit()

    def _run(self) -> GenerationRun:
        run = self.db.get(GenerationRun, self.run_pk)
        if run is None:
            raise RuntimeError("Generation run tracking row disappeared.")
        return run


def provider_failure_category(error: Exception) -> str:
    """Map an exception to a safe, fixed diagnostic category."""
    name = type(error).__name__
    return {
        "ProviderTimeoutError": "provider_timeout",
        "ProviderUnavailableError": "provider_unavailable",
        "ProviderResponseError": "provider_response_error",
    }.get(name, "provider_error")


def validation_failure_category(error: Exception) -> str:
    """Map a parser/schema exception without persisting its message or input."""
    name = type(error).__name__
    return {
        "JSONDecodeError": "invalid_json",
        "ValidationError": "schema_validation",
        "ValueError": "invalid_response",
    }.get(name, "response_validation_error")


def _safe_category(value: str) -> str:
    allowed = {
        "generation_complete", "invalid_or_incomplete_question_set", "provider_timeout",
        "provider_unavailable", "provider_response_error", "missing_generation_context",
        "retrieval_error", "database_error", "unexpected_error", "questions_already_saved",
        "associated_resume_missing", "session_missing", "interrupted_attempt",
        "unsupported_provider_configuration",
    }
    return value if value in allowed else "unexpected_error"


def _safe_duration(value: float | None) -> float | None:
    if value is None:
        return None
    return round(max(0.0, float(value)), 3)


def _safe_hard_criteria(value: dict[str, Any] | None) -> dict[str, bool | int] | None:
    if not value:
        return None
    boolean_keys = (
        "reasoning_action", "scenario", "evidence", "decision_check",
        "observation_has_condition", "condition_relation_match", "signal_condition_match",
    )
    count_keys = ("evidence_signal_count", "observation_term_count")
    result: dict[str, bool | int] = {
        key: bool(value.get(key, False)) for key in boolean_keys
    }
    result.update({
        key: max(0, min(1000, int(value.get(key, 0))))
        for key in count_keys
        if isinstance(value.get(key, 0), (int, float))
    })
    return result


def _safe_book_diagnostics(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if not value:
        return None
    allowed = (
        "topic_term_matches", "topic_term_count", "book_topic_match",
        "book_concept_supported", "book_evidence_coverage", "book_evidence_threshold",
        "book_technical_claim_term_count", "book_unsupported_reasoning_term_count",
    )
    result = {key: value[key] for key in allowed if key in value and isinstance(value[key], (int, float, bool))}
    # Fixed categories only; never persist rejected wording or its terms.
    reason = value.get("book_rejection_reason")
    if reason in {
        "does_not_address_planned_topic", "book_passage_does_not_explain_topic",
        "book_evidence_coverage_below_threshold", "unsupported_book_reasoning_claim",
    }:
        result["book_rejection_reason"] = reason
    return result


def _citation_status(value: str) -> str:
    allowed = {"not_checked", "in_progress", "passed", "failed"}
    return value if value in allowed else "not_checked"
