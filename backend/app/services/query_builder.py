"""Deterministic query expansion based only on the user's query and saved resume fields."""

import re
from collections.abc import Mapping, Sequence


PROJECT_CONCEPT_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("generative AI", ("generative ai", "genai")),
    ("large language models", ("large language model", "llm", "gpt")),
    ("multi-agent systems", ("multi-agent", "multi agent", "agent orchestration", "multi-agent systems")),
    ("tool and function calling", ("function calling", "tool calling", "tool use")),
    ("retrieval-augmented generation", ("retrieval-augmented generation", "retrieval augmented generation", "rag")),
    ("embedding-based search", ("embedding-based search", "embedding based search", "embeddings", "vector search")),
    ("natural language processing", ("natural language processing", "nlp")),
    ("model evaluation", ("llm evaluation", "rag evaluation", "ragas", "model evaluation")),
    ("machine learning", ("machine learning", "ml model", "model evaluation")),
    ("Python", ("python",)),
)


def build_book_search_query(query: str, job_role: str | None = None) -> str:
    clean_query = " ".join(query.split())
    clean_role = " ".join((job_role or "").split())
    if not clean_role or clean_role.casefold() in clean_query.casefold():
        return clean_query
    # Keep the user intent prominent; a long role prompt can dilute a concise
    # semantic query enough to hide otherwise relevant book passages.
    return f"{clean_query} {clean_role}"


def _string_values(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [item for item in value if isinstance(item, str)]
    return []


def _has_phrase(text: str, phrase: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(phrase.casefold())}(?![a-z0-9])"
    return re.search(pattern, text.casefold()) is not None


def extract_project_concepts(profile: Mapping[str, object] | None) -> list[str]:
    """Select known technical concepts explicitly supported by a saved profile."""
    if not profile:
        return []

    project_text = " ".join(_string_values(profile.get("projects")))
    skill_fields = (
        "technical_skills", "programming_languages", "frameworks", "tools", "domain_expertise",
    )
    skill_text = " ".join(
        item
        for field in skill_fields
        for item in _string_values(profile.get(field))
    )
    project_text = " ".join(project_text.split())
    skill_text = " ".join(skill_text.split())

    concepts: list[str] = []
    for canonical, aliases in PROJECT_CONCEPT_ALIASES:
        # Prefer a term explicitly present in project descriptions; skills are
        # supporting context when the project text itself omits the term.
        if any(_has_phrase(project_text, alias) for alias in aliases) or any(
            _has_phrase(skill_text, alias) for alias in aliases
        ):
            if canonical not in concepts:
                concepts.append(canonical)
    return concepts[:8]


def build_project_aware_book_queries(
    query: str,
    profile: Mapping[str, object] | None,
    job_role: str | None = None,
) -> tuple[list[str], list[str]]:
    """Create bounded book-search variants from selected-resume project evidence."""
    base = build_book_search_query(query, job_role)
    concepts = extract_project_concepts(profile)
    # Personalize only when the user asks for candidate context or the query
    # itself concerns a detected concept. Avoid unrelated queries inheriting
    # every concept from the resume.
    query_mentions_concept = any(
        _has_phrase(query, alias)
        for _canonical, aliases in PROJECT_CONCEPT_ALIASES
        for alias in aliases
    )
    requests_candidate_context = bool(re.search(
        r"\b(candidate|resume|project|projects|skill|skills|relevant|personalized)\b",
        query, re.I,
    ))
    if not (query_mentions_concept or requests_candidate_context):
        concepts = []
    if not concepts:
        return [base], []

    # Separate semantic probes preserve the user's query while finding passages
    # that explain the candidate's actual project concepts.
    project_query = "Technical explanations and methods for " + ", ".join(concepts)
    focused = " ".join(concepts[:5])
    variants = [base, project_query, f"How {focused} works in machine learning systems"]
    unique: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        normalized = " ".join(variant.split())
        key = normalized.casefold()
        if normalized and key not in seen:
            unique.append(normalized)
            seen.add(key)
    return unique, concepts
