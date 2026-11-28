from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated

from app.schemas.resume import ResumeSelection

JobRole = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=80)]
ExperienceLevel = Literal["Fresher", "0–2 years", "2–5 years", "5+ years"]
InterviewType = Literal["Technical", "HR", "Mixed"]
Difficulty = Literal["Easy", "Medium", "Hard"]
QuestionCount = Literal[5, 10, 12, 15, 20]
QuestionCategory = Literal[
    "Technical fundamentals", "Resume-based", "Project deep-dive", "Programming language",
    "Framework and technology", "Practical implementation", "Scenario-based",
    "Problem-solving", "Role-specific conceptual", "Behavioral",
]
QuestionSource = Literal["RESUME", "BOOK", "BOTH", "ROLE", "MIXED"]


class InterviewSessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_id: int = Field(gt=0)
    job_role: JobRole
    experience_level: ExperienceLevel
    interview_type: InterviewType
    difficulty: Difficulty
    question_count: QuestionCount


class ResumeReference(BaseModel):
    id: int
    original_filename: str


class InterviewSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    resume_id: int
    resume: ResumeReference
    job_role: JobRole
    experience_level: ExperienceLevel
    interview_type: InterviewType
    difficulty: Difficulty
    question_count: QuestionCount
    status: str
    created_at: datetime
    updated_at: datetime


class QuestionSourceReference(BaseModel):
    source_id: str
    source_type: Literal["RESUME", "BOOK", "ROLE"]
    file_name: str
    book_name: str | None = None
    resume_id: int | None = None
    page_start: int | None = None
    page_end: int | None = None


class InterviewQuestionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    position: int
    question_text: str
    difficulty: Difficulty
    category: QuestionCategory
    related_skill: str | None
    project_reference: str | None
    source_type: QuestionSource
    supporting_sources: list[QuestionSourceReference]
    relevance_explanation: str
    generation_metadata: dict[str, Any]
    created_at: datetime


class InterviewQuestionsResponse(BaseModel):
    session_id: int
    generated: bool
    questions: list[InterviewQuestionResponse]
    run_id: str | None = None


class GenerationAttemptResponse(BaseModel):
    attempt_number: int
    topic_id: str
    source_basis: Literal["BOOK", "ROLE", "RESUME"]
    status: Literal["started", "accepted", "rejected", "duplicate", "partial"]
    rejection_category: str | None
    rejection_categories: list[str]
    hard_criteria: dict[str, bool] | None
    book_diagnostics: dict[str, Any] | None
    citation_validation_status: Literal["not_checked", "in_progress", "passed", "failed"]
    ollama_duration_ms: float | None
    retrieval_duration_ms: float | None
    created_at: datetime
    completed_at: datetime | None


class GenerationRunResponse(BaseModel):
    run_id: str
    session_id: int
    build_id: str
    startup_id: str
    requested_question_count: int
    accepted_draft_count: int
    total_attempts: int
    duplicate_count: int
    rejection_counts: dict[str, int]
    retrieval_duration_ms: float | None
    role_analysis_duration_ms: float | None
    ollama_duration_ms: float
    total_generation_duration_ms: float | None
    status: Literal["running", "succeeded", "failed", "skipped"]
    final_reason: str | None
    created_at: datetime
    finished_at: datetime | None
    attempts: list[GenerationAttemptResponse]
