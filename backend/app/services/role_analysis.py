"""Provider-backed, role-agnostic analysis used to plan technical retrieval."""

import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.integrations.text_generation import TextGenerationProvider

logger = logging.getLogger(__name__)


class RoleBrief(BaseModel):
    responsibilities: list[str] = Field(min_length=4, max_length=8)
    technical_concepts: list[str] = Field(default_factory=list, max_length=12)
    core_concepts: list[str] = Field(default_factory=list, min_length=5, max_length=8)
    adjacent_concepts: list[str] = Field(default_factory=list, max_length=4)
    quality_concerns: list[str] = Field(min_length=2, max_length=8)

    @property
    def prioritized_concepts(self) -> list[str]:
        core = self.core_concepts or self.technical_concepts
        return list(dict.fromkeys([*core, *self.adjacent_concepts]))


def role_analysis_prompt(role: str) -> str:
    return (
        "ROLE_ANALYSIS_JSON\nAnalyze this selected job role for interview planning. "
        "Do not use a predefined role-family taxonomy. Derive 4-8 core responsibilities, "
        "5-8 core technical concepts and 1-4 adjacent (useful but secondary) concepts from this role. "
        "Do not promote a technology merely because it is on the candidate's resume. "
        "Return JSON only with responsibilities, core_concepts, adjacent_concepts, and quality_concerns arrays. "
        "Core concepts must cover routine high-value role work; adjacent concepts are optional extensions. "
        "Use concise, specific concepts, no questions and no candidate claims.\n"
        f"Selected role: {role.strip()[:80]}"
    )


def analyze_role(provider: TextGenerationProvider, role: str) -> RoleBrief:
    """Analyze any selected role, retrying once when output misses the strict schema."""
    prompt = role_analysis_prompt(role)
    brief: RoleBrief | None = None
    last_error: Exception | None = None
    for attempt in range(2):
        current_prompt = prompt
        if attempt:
            current_prompt += (
                "\nThe previous JSON did not satisfy the output schema. Return the same role analysis again, "
                "with all required arrays and valid item counts. Do not add commentary."
            )
        try:
            raw = json.loads(provider.generate(current_prompt))
            if not isinstance(raw, dict):
                raise TypeError("Role analysis must be a JSON object.")
            # Accept legacy provider payloads while retaining the same strict
            # model validation and concept priority ordering.
            raw = dict(raw)
            if not raw.get("core_concepts"):
                legacy_concepts = raw.get("technical_concepts", [])
                if not isinstance(legacy_concepts, list):
                    raise TypeError("technical_concepts must be an array.")
                raw["core_concepts"] = legacy_concepts[:8]
                raw.setdefault("adjacent_concepts", legacy_concepts[8:12])
            else:
                raw.setdefault("adjacent_concepts", [])
            raw.setdefault("technical_concepts", [*raw["core_concepts"], *raw["adjacent_concepts"]])
            brief = RoleBrief.model_validate(raw)
            break
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            last_error = exc
            if isinstance(exc, ValidationError):
                fields = sorted({
                    str(error.get("loc", ["output"])[0])
                    for error in exc.errors(include_input=False)
                })
                issue = ",".join(fields) or "schema"
            elif isinstance(exc, json.JSONDecodeError):
                issue = "invalid_json"
            elif isinstance(exc, TypeError):
                issue = "invalid_field_type"
            else:
                issue = "invalid_role_output"
            logger.warning(
                "Role analysis validation failed role=%s attempt=%d issue=%s",
                role[:80], attempt + 1, issue,
            )
    if brief is None:
        raise ValueError("The selected role could not be analyzed for technical planning.") from last_error
    clean = lambda values: list(dict.fromkeys(" ".join(value.split()).strip() for value in values if value.strip()))
    try:
        return RoleBrief(
            responsibilities=clean(brief.responsibilities),
            technical_concepts=clean(brief.prioritized_concepts or brief.technical_concepts),
            core_concepts=clean(brief.core_concepts or brief.technical_concepts),
            adjacent_concepts=clean(brief.adjacent_concepts),
            quality_concerns=clean(brief.quality_concerns),
        )
    except ValidationError as exc:
        raise ValueError("The selected role analysis did not contain enough distinct planning details.") from exc


def role_query_variants(role: str, brief: RoleBrief) -> list[str]:
    """Role-derived retrieval probes; candidate details never lead these queries."""
    concepts = brief.prioritized_concepts
    queries = [
        f"Technical explanation of {concept} for a {role}"
        for concept in concepts
    ]
    return list(dict.fromkeys(queries))


def concepts_supported_by_resume(concepts: list[str], profile: dict[str, Any]) -> list[str]:
    """Keep resume personalization only when concept terms overlap actual profile text."""
    resume_text = " ".join(
        value for field in ("technical_skills", "programming_languages", "frameworks", "tools", "domain_expertise", "projects")
        for value in (profile.get(field) or []) if isinstance(value, str)
    ).casefold()
    result = []
    for concept in concepts:
        terms = [term for term in re.findall(r"[a-z0-9+#.]+", concept.casefold()) if len(term) > 2]
        if terms and sum(term in resume_text for term in terms) >= max(1, (len(terms) + 1) // 2):
            result.append(concept)
    return result
