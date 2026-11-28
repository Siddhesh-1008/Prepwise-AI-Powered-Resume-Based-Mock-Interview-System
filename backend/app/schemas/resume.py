from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ResumeProfile(BaseModel):
    """Validated, editable information extracted from a resume."""

    model_config = ConfigDict(extra="forbid")

    full_name: str = ""
    email: str = ""
    phone: str = ""
    technical_skills: list[str] = Field(default_factory=list)
    programming_languages: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    work_experience: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    domain_expertise: list[str] = Field(default_factory=list)


class ResumeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    original_filename: str
    parsed_profile: ResumeProfile
    parsing_status: str
    created_at: datetime
    updated_at: datetime


class ResumeProfileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parsed_profile: ResumeProfile


class ResumeSelection(BaseModel):
    id: int
    original_filename: str
    full_name: str
    created_at: datetime
