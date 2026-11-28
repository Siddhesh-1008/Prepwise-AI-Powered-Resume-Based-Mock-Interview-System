"""Deterministic, evidence-backed topic planning for interview question sets."""

from dataclasses import asdict, dataclass
import re
from typing import Any, Mapping, Sequence

from app.services.book_ingestion import is_excluded_book_reference
from app.services.book_reranker import classify_book_passage


@dataclass(frozen=True)
class QuestionTopic:
    topic_id: str
    basis: str
    label: str
    evidence_ids: tuple[str, ...]
    related_skill: str | None = None
    project_reference: str | None = None
    experience_anchor: str | None = None
    evidence_claim: str | None = None

    def as_prompt_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["evidence_ids"] = list(self.evidence_ids)
        return value


_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is", "it",
    "of", "on", "or", "the", "this", "to", "using", "what", "when", "where", "which", "why", "with",
    "candidate", "project", "system", "technology", "technologies", "skill", "skills", "developer",
    "you", "your", "would",
}
_PROJECT_VERBS = re.compile(r"^(built|designed|implemented|engineered|created|developed|integrated|wrote|used|worked|led|contributed)\b", re.I)
_BEHAVIORAL_ROLE_TEXT = re.compile(
    r"\b(?:communicat\w*|collaborat\w*|stakeholder\w*|teamwork|leadership|"
    r"conflict\w*|interpersonal|adaptabilit\w*|career goal\w*|motivat\w*|"
    r"feedback|present\w* to (?:a )?(?:team|stakeholder|audience)|"
    r"manage (?:people|a team)|relationship[- ]building)\b",
    re.I,
)
_GENERIC_BOOK_TOPICS = {"python", "java", "sql", "javascript", "typescript", "c", "c++", "git", "linux", "api"}
_EXPLANATORY_RELATION = re.compile(
    r"\b(?:(?:is|are)\s+(?:a|an|the|defined|used|calculated|estimated|modeled|modelled)|means?|refers? to|describes?|consists? of|uses?|estimates?|"
    r"measures?|compares?|predicts?|requires?|depends? on|produces?|reveals?|"
    r"indicates?|summari[sz]es?|identifies?|learns?|optimizes?|minimi[sz]es?|"
    r"maximi[sz]es?|calculates?|represents?|models?|evaluates?|classifies?|"
    r"shows?|demonstrates?|establishes?|implies?|explains?|determines?|"
    r"groups?|fits?|weighs?|assigns?|combines?|transforms?|maps?)\b",
    re.I,
)
_GENERIC_CONCEPT_TERMS = {
    "data", "model", "models", "system", "systems", "method", "methods", "approach",
    "concept", "concepts", "technology", "technologies", "analysis", "engineering",
    "process", "processes", "technique", "techniques", "network", "networks",
    # Broad shared heads should not make unrelated compounds appear to match:
    # "deep learning" is not evidence for "machine learning" by itself.
    "learning",
}
_BOOK_QUESTION_FILLER = {
    "according", "cited", "passage", "book", "question", "concept", "candidate", "interview",
    "what", "why", "when", "where", "which", "how", "does", "do", "did", "is", "are",
    "the", "a", "an", "of", "to", "in", "for", "and", "or", "with", "from", "on",
    "use", "used", "using", "work", "works", "way", "explain", "describe", "discuss",
    "primary", "main", "key", "difference", "differences", "between", "purpose", "role", "relate", "related",
    "evaluate", "evaluating", "account", "accounting", "identify", "identified", "described", "diagnostic",
    # Interview scaffolding and reasoning verbs are not claims about book
    # content. Keep them out of the passage-coverage denominator while leaving
    # technical nouns and asserted mechanisms in it.
    "given", "when", "while", "despite", "under", "across", "if", "although", "whereas",
    "observed", "observation", "scenario", "condition", "evidence", "reasoning", "reason",
    "analyze", "analyse", "assess", "diagnose", "interpret", "infer", "investigate",
    "measure", "quantify", "decide", "decision", "justify", "select", "compare", "test",
    "confirm", "validate", "consequence", "implication", "effect", "result", "outcome", "pattern",
    "tradeoff", "tradeoffs", "would", "could", "should", "you", "your", "candidate",
    "which", "what", "method", "approach", "choice", "alternative", "assumption",
    # The prompt explicitly asks for analysis, interpretation, diagnostics,
    # confirmation and a decision. These describe the requested act, not
    # additional technical facts asserted about the cited source.
    "analysis", "analyze", "analyse", "assess", "assessment", "diagnosis",
    "interpretation", "inference", "investigation", "comparison", "estimate",
    "quantification", "decision", "verification", "confirm", "confirmation",
    "criterion", "criteria", "metric", "metrics", "option", "options",
    "cause", "causes", "impact", "whether", "retain", "retains", "intended",
    "their", "its", "they", "those", "these", "it",
    "change", "changes",
    # Imperatives and connective language used to ask for analysis are not
    # assertions that the book contains the named technical mechanism.
    "consider", "considering", "determine", "determining", "recommend",
    "recommending", "choose", "choosing", "selecting", "examine", "examining",
    "inspect", "inspecting", "reason", "reasoning", "conclude", "concluding",
    "appropriate", "suitable", "alternative", "alternatives", "tradeoff",
    "tradeoffs", "trade-off", "trade-offs", "factor", "factors", "affect",
    "affects", "affecting", "influence", "influences", "influencing",
    "account", "accounting", "inform", "informing", "support", "supporting",
    "favor", "favoring", "prefer", "preferring", "warrant", "warranting",
    "check", "checking", "establish", "establishing",
    "meaning", "meanings", "preserve", "preserves", "preserving", "retaining",
}


def _book_claim_terms(question: str, topic_label: str) -> set[str]:
    """Return technical/content terms whose claims should be supported by a passage.

    Topic matching and passage support remain independent mandatory gates. This
    coverage measure excludes question framing and analytical scaffolding, so
    those words cannot dilute a genuinely grounded technical claim.
    """
    filler = {_claim_token_form(term) for term in _BOOK_QUESTION_FILLER}
    topic_terms = {_claim_token_form(term) for term in _tokens(topic_label)}
    return {
        term for term in _tokens(question)
        if _claim_token_form(term) not in filler
        and _claim_token_form(term) not in topic_terms
    }


def _clean(value: str) -> str:
    return " ".join(value.split()).strip(" ;,|\u2022")


def _tokens(value: str) -> set[str]:
    # Ignore sentence punctuation while keeping dotted numeric versions such as 3.2.
    return {token for token in re.findall(r"[a-z0-9+#]+(?:\.[0-9]+)?", value.casefold()) if len(token) > 1 and token not in _STOP}


def _overlap_is_specific(phrase: str, text_terms: set[str]) -> bool:
    phrase_terms = _tokens(phrase)
    if not phrase_terms:
        return False
    # A distinctive head concept (for example, regression in "regression
    # analysis") is enough; generic scaffolding such as "data" or "method"
    # never establishes a match on its own. Concepts without a distinctive
    # head still require the full phrase to avoid superficial overlap.
    meaningful = phrase_terms - _GENERIC_CONCEPT_TERMS
    if not meaningful:
        meaningful = phrase_terms
    phrase_head = next((token for token in reversed(re.findall(r"[a-z0-9+#]+", phrase.casefold()))
                        if token not in _GENERIC_CONCEPT_TERMS), None)
    if phrase_head and phrase_head in text_terms:
        return True
    overlap = len(meaningful & text_terms)
    minimum = 1 if len(meaningful) == 1 else max(2, (2 * len(meaningful) + 2) // 3)
    return overlap >= minimum


def passage_supports_concept(concept: str, passage_text: str) -> bool:
    """Conservative concept-to-passage grounding check used before adding citations."""
    return _overlap_is_specific(concept, _tokens(passage_text))


def passage_explains_concept(concept: str, passage_text: str) -> bool:
    """Require a concept-bearing explanatory sentence before planning a BOOK slot.

    A concept mention in a heading, list, or passing example is not enough to
    justify a technical citation. Sentence-local support keeps this generic
    across roles and avoids relying on a fixed list of job titles or topics.
    """
    return explanatory_claim_for_concept(concept, passage_text) is not None


def explanatory_claim_for_concept(concept: str, passage_text: str) -> str | None:
    """Return the exact supporting explanatory sentence, if one is present."""
    if not passage_supports_concept(concept, passage_text):
        return None
    section = classify_book_passage(passage_text)
    if section in {"references", "front_matter", "generic_introduction"}:
        return None
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", passage_text) if part.strip()]
    for index, sentence in enumerate(sentences):
        if not passage_supports_concept(concept, sentence):
            continue
        sentence_terms = _tokens(sentence)
        minimum_explanation_terms = max(4, len(_tokens(concept)) + 2)
        if len(sentence_terms) >= minimum_explanation_terms and _EXPLANATORY_RELATION.search(sentence):
            return sentence
        # Some PDFs split a definition and its explanation across adjacent
        # sentences. Accept that only when the following sentence elaborates
        # the same concept, rather than merely sharing the page citation.
        if index + 1 < len(sentences):
            following = sentences[index + 1]
            if (
                passage_supports_concept(concept, following)
                and len(_tokens(following)) >= minimum_explanation_terms
                and _EXPLANATORY_RELATION.search(following)
            ):
                return following
    return None


def _question_claim_terms(
    question: str, topic_label: str, structured_parts: Mapping[str, str] | None = None,
) -> set[str]:
    if structured_parts is None:
        return _book_claim_terms(question, topic_label)
    # Coverage measures the factual observation, the structured field that
    # states what happened. Scenario is hypothetical framing, and the action
    # and check fields are instructions to reason rather than assertions.
    return _book_claim_terms(structured_parts.get("observation", ""), topic_label)


def _claim_token_form(token: str) -> str:
    """Normalize common English inflections without conflating concepts."""
    token = token.casefold()
    if len(token) > 8 and token.endswith("ations"):
        token = token[:-6]
    elif len(token) > 7 and token.endswith("ation"):
        token = token[:-5]
    elif len(token) > 6 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 6 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 5 and token.endswith("ed"):
        token = token[:-2]
    # Compare/compared and optimize/optimized should share one stem.
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
        if len(token) > 4 and token.endswith("e"):
            token = token[:-1]
    return token


def _unsupported_book_reasoning_terms(
    structured_parts: Mapping[str, str] | None, topic_label: str, evidence_text: str,
) -> set[str]:
    if structured_parts is None:
        return set()
    # Keep observation grounding measured by the unchanged 0.45 coverage
    # gate, while preventing reasoning/check instructions from adding new
    # technical terms that the cited passage does not support.
    actions = " ".join(
        structured_parts.get(name, "")
        for name in ("reasoning_action", "decision_check")
    )
    action_terms = _book_claim_terms(actions, topic_label)
    supported_terms = {_claim_token_form(term) for term in _tokens(evidence_text)}
    return {
        term for term in action_terms
        if _claim_token_form(term) not in supported_terms
    }


def book_validation_rejection_reason(
    topic: QuestionTopic, question: str, evidence_text: str | None = None,
    structured_parts: Mapping[str, str] | None = None,
) -> str | None:
    """Return a safe, specific BOOK rejection category without exposing text."""
    question_terms = _tokens(question)
    if structured_parts is not None:
        if _normalize_topic(str(structured_parts.get("topic_focus", ""))) != _normalize_topic(topic.label):
            return "does_not_address_planned_topic"
    elif not _overlap_is_specific(topic.label, question_terms):
        return "does_not_address_planned_topic"
    if not evidence_text or not passage_explains_concept(topic.label, evidence_text):
        return "book_passage_does_not_explain_topic"
    question_concepts = _question_claim_terms(question, topic.label, structured_parts)
    normalized_concepts = {_claim_token_form(term) for term in question_concepts}
    normalized_evidence = {_claim_token_form(term) for term in _tokens(evidence_text)}
    coverage = (
        len(normalized_concepts & normalized_evidence) / len(normalized_concepts)
        if normalized_concepts else 1.0
    )
    if coverage < 0.45:
        return "book_evidence_coverage_below_threshold"
    if _unsupported_book_reasoning_terms(structured_parts, topic.label, evidence_text):
        return "unsupported_book_reasoning_claim"
    return None


def topic_is_relevant_to_question(
    topic: QuestionTopic, question: str, evidence_text: str | None = None,
    structured_parts: Mapping[str, str] | None = None,
) -> bool:
    question_terms = _tokens(question)
    if topic.basis == "behavioral":
        index = topic.topic_id.rsplit(":", 1)[-1]
        behavioral_concepts = {
            "1": ("communicat", "explain", "stakeholder", "finding", "report"),
            "2": ("collaborat", "team", "disagreement", "colleague", "conflict"),
            "3": ("ownership", "mistake", "learn", "responsibility", "challenge"),
            "4": ("adapt", "change", "requirement", "priority"),
            "5": ("deadline", "prioriti", "risk", "competing", "manage"),
            "6": ("feedback", "improve", "growth", "develop"),
            "7": ("career", "goal", "motivat", "future"),
            "8": ("explain", "present", "communicat", "complex", "result"),
        }
        return any(term in question.casefold() for term in behavioral_concepts.get(index, ()))
    if topic.basis == "resume_behavioral":
        index = topic.topic_id.rsplit(":", 1)[-1]
        question_text = question.casefold()
        anchor = topic.experience_anchor or ""
        anchor_terms = _tokens(anchor)
        question_terms = _tokens(question)
        # The anchor must be a documented, specific work detail (e.g. the
        # recorded team size, role, or review activity), not just a role-level
        # topic. Its RESUME citation is separately validated by the caller.
        # Work-experience anchors are factual claims, so require the complete
        # recorded detail. The broad concept matcher may accept a compound's
        # distinctive head; that is too permissive for e.g. "four-member team"
        # when a generated question only says "team".
        anchor_mentioned = bool(anchor_terms) and anchor_terms.issubset(question_terms)
        behavioral_wording = bool(
            re.search(r"^\s*(?:tell|describe|share|how|what|can|could|would)\b", question_text)
            and re.search(r"\b(?:you|your|work|working|experience|team|collaborat)\b", question_text)
        )
        return anchor_mentioned and behavioral_wording
    if structured_parts is not None:
        # Structured Hard Technical output must match its exact planned focus;
        # a generic word shared with the question cannot establish relevance.
        if _normalize_topic(str(structured_parts.get("topic_focus", ""))) != _normalize_topic(topic.label):
            return False
        if topic.basis != "book":
            return True
    if topic.basis == "resume_skill":
        return _overlap_is_specific(topic.related_skill or topic.label, question_terms)
    if topic.basis == "project":
        title = topic.project_reference or topic.label.split(":", 1)[0]
        title_terms = _tokens(title)
        return bool(title_terms & question_terms)
    if topic.basis in {"role", "behavioral"}:
        role_slug = topic.topic_id.split(":")[1].replace("-", " ") if ":" in topic.topic_id else ""
        concept_terms = _tokens(topic.label) - _tokens(role_slug)
        return bool(concept_terms & question_terms)
    # Hard structured output has an exact, schema-constrained topic_focus,
    # and the application assembles the final wording with that focus. A
    # second raw lexical-overlap gate is redundant and can reject inflections.
    if structured_parts is None and not _overlap_is_specific(topic.label, question_terms):
        return False
    if topic.basis == "book":
        # Keep focus, explanatory passage support, coverage and unsupported
        # claims as independent gates. Coverage remains fixed at 0.45.
        return book_validation_rejection_reason(
            topic, question, evidence_text, structured_parts,
        ) is None
    return True


def topic_relevance_diagnostic(
    topic: QuestionTopic, question: str, evidence_text: str | None = None,
    structured_parts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return privacy-safe counts explaining a topic-relevance rejection."""
    question_terms = _tokens(question)
    topic_terms = _tokens(topic.related_skill or topic.label) if topic.basis == "resume_skill" else _tokens(topic.label)
    matched_topic_terms = len(topic_terms & question_terms)
    result: dict[str, Any] = {
        "topic_term_matches": matched_topic_terms,
        "topic_term_count": len(topic_terms),
    }
    if topic.basis == "resume_behavioral":
        result["experience_anchor_match"] = bool(
            topic.experience_anchor and _overlap_is_specific(topic.experience_anchor, question_terms)
        )
        question_text = question.casefold()
        result["behavioral_wording"] = bool(
            re.search(r"^\s*(?:tell|describe|share|how|what|can|could|would)\b", question_text)
            and re.search(r"\b(?:you|your|work|working|experience|team|collaborat)\b", question_text)
        )
    if topic.basis == "book" and evidence_text:
        result["book_topic_match"] = _overlap_is_specific(topic.label, question_terms)
        result["book_concept_supported"] = passage_explains_concept(topic.label, evidence_text)
        question_concepts = _question_claim_terms(question, topic.label, structured_parts)
        evidence_terms = _tokens(evidence_text)
        result["book_evidence_coverage"] = (
            round(
                len({_claim_token_form(term) for term in question_concepts}
                    & {_claim_token_form(term) for term in evidence_terms})
                / len({_claim_token_form(term) for term in question_concepts}),
                3,
            )
            if question_concepts else 1.0
        )
        result["book_technical_claim_term_count"] = len(question_concepts)
        result["book_evidence_threshold"] = 0.45
        result["book_unsupported_reasoning_term_count"] = len(
            _unsupported_book_reasoning_terms(structured_parts, topic.label, evidence_text)
        )
        result["book_rejection_reason"] = book_validation_rejection_reason(
            topic, question, evidence_text, structured_parts,
        )
    elif topic.basis == "book":
        result["book_topic_match"] = _overlap_is_specific(topic.label, question_terms)
        result["book_concept_supported"] = False
        result["book_evidence_coverage"] = 0.0
        result["book_evidence_threshold"] = 0.45
        result["book_rejection_reason"] = "book_passage_does_not_explain_topic"
    return result


def _slug(value: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", value.casefold()))[:48] or "topic"


def _normalize_topic(value: str) -> str:
    return " ".join(sorted(_tokens(value)))


def _atomic_concepts(value: str) -> list[str]:
    """Split coordinated concepts and carry a shared final head to each atom."""
    segments = [part.strip(" ,;/") for part in re.split(r",\s*|\s+(?:and|or|&)\s+", value, flags=re.I)]
    segments = [part for part in segments if part]
    if len(segments) < 2:
        return segments or [value.strip()]
    last = segments[-1].split()
    shared_heads = {"learning", "algorithms", "methods", "models", "techniques", "systems", "analysis"}
    result: list[str] = []
    for segment in segments:
        words = segment.split()
        if words and last and last[-1].casefold() in shared_heads and words[-1].casefold() != last[-1].casefold():
            words.append(last[-1])
        result.append(" ".join(words))
    return list(dict.fromkeys(result))


def _resume_skills(profile: Mapping[str, Sequence[str]]) -> list[tuple[str, str]]:
    fields = (
        ("programming_languages", "Programming language"), ("frameworks", "Framework and technology"),
        ("tools", "Framework and technology"), ("technical_skills", "Technical fundamentals"),
        ("domain_expertise", "Technical fundamentals"),
    )
    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for field, category in fields:
        for raw in profile.get(field, []):
            value = _clean(raw)
            # The parser sometimes retains a section title and its first value
            # together. Keep the resume wording after the label delimiter.
            if ":" in value:
                value = _clean(value.rsplit(":", 1)[-1])
            if not value or len(value) > 100 or len(_tokens(value)) == 0:
                continue
            key = re.sub(r"\W+", " ", value.casefold()).strip()
            if key not in seen:
                result.append((value, category))
                seen.add(key)
    return result


def _projects(profile: Mapping[str, Sequence[str]]) -> list[tuple[str, str]]:
    entries = [_clean(item) for item in profile.get("projects", []) if _clean(item)]
    groups: list[tuple[str, list[str]]] = []
    for entry in entries:
        is_title = (
            len(entry) <= 100 and entry[:1].isupper() and "," not in entry and not _PROJECT_VERBS.match(entry)
            and not entry.endswith((".", ":"))
        )
        if is_title:
            groups.append((entry, [entry]))
        elif groups:
            groups[-1][1].append(entry)
        else:
            # Resume parsers may keep a project title and its stack on one line
            # separated by a pipe. Keep the title concise for planning/UI while
            # retaining the complete original text as supporting detail.
            inferred_title = re.split(r"\s*[|]\s*|\s+using\s+", entry, maxsplit=1, flags=re.I)[0].rstrip(".")
            groups.append((inferred_title[:100] or "Resume project", [entry]))
    return [(title, " ".join(parts)[:900]) for title, parts in groups[:8]]


def _role_topics(role: str, interview_type: str = "Technical", role_concepts: Sequence[str] = ()) -> list[str]:
    """Build role topics from dynamically analyzed concepts, never role-name maps."""
    if interview_type == "HR":
        return []
    return list(dict.fromkeys(" ".join(concept.split()) for concept in role_concepts if concept.strip()))


def _technical_role_items(items: Sequence[str]) -> list[str]:
    """Remove purely behavioral text from Technical topic candidates only."""
    return [item for item in items if item.strip() and not _BEHAVIORAL_ROLE_TEXT.search(item)]


def _behavioral_topics(role: str) -> list[str]:
    return [
        "Communicating a complex idea clearly to a non-technical audience",
        "Collaborating across a team with different perspectives",
        "Taking ownership and learning from a challenge",
        "Adapting when priorities or requirements change",
        "Managing competing deadlines and communicating risks",
        "Receiving feedback and improving your work",
        "Career goals and motivation",
        "Explaining a complex result clearly",
    ]


def _book_topics(
    passages: Sequence[dict[str, Any]], concept_phrases: Sequence[str],
    core_concept_phrases: Sequence[str] = (),
) -> list[QuestionTopic]:
    topics_by_concept: dict[str, tuple[tuple[int, int, float], QuestionTopic]] = {}
    atomic_phrases = list(dict.fromkeys(
        atom for phrase in concept_phrases for atom in _atomic_concepts(phrase)
    ))
    atomic_core = {
        _normalize_topic(atom)
        for phrase in core_concept_phrases for atom in _atomic_concepts(phrase)
    }
    for passage_index, passage in enumerate(passages, start=1):
        text = str(passage.get("text", ""))
        section = classify_book_passage(text)
        if section in {"references", "front_matter", "generic_introduction"}:
            continue
        text_terms = _tokens(text)
        matches = [
            phrase for phrase in atomic_phrases
            if _tokens(phrase) and not _tokens(phrase).issubset(_GENERIC_BOOK_TOPICS)
            and _overlap_is_specific(phrase, text_terms)
        ]
        matches = [label for label in matches if explanatory_claim_for_concept(label, text)]
        if not matches:
            continue
        source_id = str(passage.get("source_id", f"B{passage_index}"))
        # One explanatory chunk can support several distinct planned concepts.
        # Keep one slot per concept (not per passage) so citations stay narrow.
        for label in matches[:4]:
            concept_key = _normalize_topic(label)
            # Keep one planned slot per concept. The first supporting passage
            # with the best explanatory support supplies the citation.
            topic = QuestionTopic(
                f"book:{_slug(label)}", "book", label, (source_id,),
                evidence_claim=explanatory_claim_for_concept(label, text),
            )
            section_score = {"technical_explanation": 2, "general": 1}.get(section, 0)
            concept_score = len(_tokens(label) & text_terms)
            passage_rank = (section_score, concept_score, float(passage.get("score", 0.0)))
            previous = topics_by_concept.get(concept_key)
            if previous is None or passage_rank > previous[0]:
                topics_by_concept[concept_key] = (passage_rank, topic)
    concept_order = {_normalize_topic(label): i for i, label in enumerate(atomic_phrases)}
    core_keys = atomic_core
    topics = [item[1] for item in topics_by_concept.values()]
    return sorted(topics, key=lambda topic: (
        0 if _normalize_topic(topic.label) in core_keys else 1,
        concept_order.get(_normalize_topic(topic.label), len(concept_order)),
        topic.label.casefold(),
    ))


def _allocate(count: int, pools: Mapping[str, list[QuestionTopic]], interview_type: str) -> dict[str, int]:
    # Book-backed role concepts and dynamic role topics lead; resume topics
    # personalize only when the role analysis shows overlap.
    weights = {"resume_skill": 3, "project": 3, "role": 4, "book": 5}
    if interview_type == "HR":
        weights = {"resume_skill": 0, "project": 0, "role": 0, "book": 0, "behavioral": 6, "resume_behavioral": 4}
    available = {key: topics for key, topics in pools.items() if topics}
    quotas = {key: 0 for key in available}
    if interview_type == "Mixed" and "behavioral" in available:
        behavioral_count = count // 2
        if "resume_behavioral" in available and behavioral_count:
            quotas["resume_behavioral"] = 1
        quotas["behavioral"] = behavioral_count - quotas.get("resume_behavioral", 0)
        technical_count = count - behavioral_count
        technical_pools = {key: value for key, value in available.items() if key not in {"behavioral", "resume_behavioral"}}
        technical_weights = {key: weights[key] for key in technical_pools}
        technical_quotas = {key: 0 for key in technical_pools}
        # Mixed mode reserves a technical slot for each available source the
        # interview is meant to combine: explanatory books and candidate
        # context. Remaining slots are allocated by the existing weights.
        if technical_count and technical_pools.get("book"):
            technical_quotas["book"] = 1
        remaining_slots = technical_count - sum(technical_quotas.values())
        resume_basis = next((basis for basis in ("resume_skill", "project") if technical_pools.get(basis)), None)
        if remaining_slots and resume_basis:
            technical_quotas[resume_basis] += 1
            remaining_slots -= 1
        for _ in range(remaining_slots):
            key = max(technical_pools, key=lambda group: (technical_weights[group] / (technical_quotas[group] + 1), -list(technical_pools).index(group)))
            technical_quotas[key] += 1
        quotas.update(technical_quotas)
        return quotas
    if interview_type == "HR" and "resume_behavioral" in available:
        quotas["resume_behavioral"] = 1
        remaining_count = count - 1
        other_pools = {key: value for key, value in available.items() if key != "resume_behavioral"}
        other_weights = {key: weights[key] for key in other_pools}
        for _ in range(remaining_count):
            key = max(other_pools, key=lambda group: (other_weights[group] / (quotas[group] + 1), -list(other_pools).index(group)))
            quotas[key] += 1
        return quotas
    for _ in range(count):
        key = max(available, key=lambda group: (weights[group] / (quotas[group] + 1), -list(available).index(group)))
        quotas[key] += 1
    return quotas


def build_topic_plan(
    profile: Mapping[str, Sequence[str]], role: str, interview_type: str, count: int,
    book_passages: Sequence[dict[str, Any]], reserve_count: int = 0,
    role_concepts: Sequence[str] = (), role_responsibilities: Sequence[str] = (),
    role_quality_concerns: Sequence[str] = (),
    core_role_concepts: Sequence[str] = (), adjacent_role_concepts: Sequence[str] = (),
) -> list[QuestionTopic]:
    """Build a weighted plan plus optional evidence-backed replacement topics."""
    skills = _resume_skills(profile)
    core_concepts = list(dict.fromkeys(
        atom for phrase in (core_role_concepts or role_concepts) for atom in _atomic_concepts(phrase)
    ))
    adjacent_concepts = list(dict.fromkeys(
        atom for phrase in adjacent_role_concepts for atom in _atomic_concepts(phrase)
    ))
    role_concepts = list(dict.fromkeys(
        atom for phrase in role_concepts for atom in _atomic_concepts(phrase)
    ))
    concepts = list(dict.fromkeys([*core_concepts, *adjacent_concepts, *role_concepts]))
    def matching_skills(concept_pool: Sequence[str]) -> list[tuple[str, str]]:
        return [(skill, category) for skill, category in skills if any(
            _overlap_is_specific(concept, _tokens(skill))
            or bool(_tokens(skill)) and _tokens(skill).issubset(_tokens(concept))
            for concept in concept_pool
        )]
    if concepts:
        # Resume skills personalize the plan only when they support a core role
        # concept; an adjacent skill cannot displace core role coverage.
        # Keep resume skills that match either core or adjacent role concepts.
        # Core coverage remains first in the plan; relevant adjacent skills
        # are still useful personalization and should not disappear entirely.
        skills = matching_skills(concepts)
    skill_topics = [
        QuestionTopic(f"skill:{_slug(skill)}", "resume_skill", skill, ("P0",), related_skill=skill)
        for skill, _category in skills
    ]

    project_topics: list[QuestionTopic] = []
    is_hr = interview_type == "HR"
    # HR topics are supplied by the behavioral pool, which also receives only
    # the candidate's work-experience evidence. Technical project aspects are
    # deliberately absent from HR planning.
    project_aspects = () if is_hr else (
        "architecture", "implementation decisions", "testing and failure handling", "trade-offs and limitations"
    )
    project_concepts = core_concepts or concepts
    relevant_projects = [item for item in _projects(profile) if not concepts or any(_overlap_is_specific(concept, _tokens(item[1])) for concept in project_concepts)]
    for project_index, (title, detail) in enumerate(relevant_projects, start=1):
        for aspect in project_aspects:
            project_topics.append(QuestionTopic(
                f"project:{project_index}:{_slug(title)}:{_slug(aspect)}", "project",
                f"{title}: {aspect}", ("P0",), project_reference=title,
            ))

    role_evidence = ("J0",)
    if interview_type == "Technical":
        candidate_responsibilities = _technical_role_items(role_responsibilities)
        candidate_quality_concerns = _technical_role_items(role_quality_concerns)
    else:
        candidate_responsibilities = list(role_responsibilities)
        candidate_quality_concerns = list(role_quality_concerns)
    role_labels = list(dict.fromkeys([
        *core_concepts, *candidate_responsibilities, *adjacent_concepts, *candidate_quality_concerns,
    ]))
    role_topics = [
        QuestionTopic(f"role:{_slug(role)}:{index}", "role", label, role_evidence)
        for index, label in enumerate(_role_topics(role, interview_type, role_labels), start=1)
    ]
    # A resume skill is already a stronger source for the same concept. Keep
    # one slot, personalized with resume evidence, instead of planning a
    # duplicate generic role slot beside it.
    skill_terms = [_tokens(skill) for skill, _category in skills]
    role_topics = [
        topic for topic in role_topics
        if not any(
            _overlap_is_specific(topic.label, terms) or (terms and terms.issubset(_tokens(topic.label)))
            for terms in skill_terms
        )
    ]
    behavioral_topics = [
        QuestionTopic(f"behavioral:{_slug(role)}:{index}", "behavioral", label, ("P0",))
        for index, label in enumerate(_behavioral_topics(role), start=1)
    ] if interview_type in {"HR", "Mixed"} else []
    resume_behavioral_topics: list[QuestionTopic] = []
    if interview_type in {"HR", "Mixed"} and profile.get("work_experience"):
        experience = " ".join(_clean(value) for value in profile.get("work_experience", []) if _clean(value))
        first_entry = _clean(profile.get("work_experience", [""])[0])
        title_parts = [part.strip() for part in first_entry.split("|")]
        title = _clean(title_parts[0]) or "documented work experience"
        employer = _clean(title_parts[1].split(",", 1)[0]) if len(title_parts) > 1 else ""
        at_employer = lambda label: f"{label} at {employer}" if employer else label
        topics: list[tuple[int, str]] = []
        if re.search(r"\bteam|member|collaborat", experience, re.I):
            number_words = "one|two|three|four|five|six|seven|eight|nine|ten"
            team_size = re.search(rf"\b(?:\d+|{number_words})\s*[- ]?member\b", experience, re.I)
            documented_team = f"{team_size.group(0)} team" if team_size else "teamwork"
            topics.append((1, at_employer(f"{documented_team} collaboration during {title}")))
        if re.search(r"\bfeedback|review|senior developer", experience, re.I):
            if re.search(r"\bsenior developers?\b", experience, re.I):
                feedback_label = f"Feedback and collaboration with senior developers during {title}"
            elif re.search(r"\bfeedback\b", experience, re.I):
                feedback_label = f"Receiving feedback during {title}"
            else:
                feedback_label = f"Participating in code reviews during {title}"
            topics.append((2, at_employer(feedback_label)))
        if re.search(r"\bdebug|troubleshoot|mistake|challenge", experience, re.I):
            if re.search(r"\bdebug|troubleshoot", experience, re.I):
                learning_label = f"Debugging and troubleshooting during {title}"
            else:
                learning_label = f"Learning from a challenge during {title}"
            topics.append((3, at_employer(learning_label)))
        for index, label in topics:
            if index == 1:
                anchor = documented_team
            elif index == 2:
                anchor = "senior developers" if re.search(r"\bsenior developers?\b", experience, re.I) else "code review" if re.search(r"\breview\b", experience, re.I) else "feedback"
            else:
                anchor = "debugging" if re.search(r"\bdebug|troubleshoot", experience, re.I) else "challenge"
            resume_behavioral_topics.append(QuestionTopic(
                f"resume_behavioral:{_slug(role)}:{index}", "resume_behavioral",
                f"{label} relevant to {role}", ("P0",),
                experience_anchor=anchor,
            ))

    concept_phrases = list(dict.fromkeys([*core_concepts, *adjacent_concepts, *role_concepts]))
    book_topics = [] if is_hr else _book_topics(
        book_passages, concept_phrases, core_concept_phrases=core_concepts,
    )
    # If a role concept has a grounded book slot, that source-specific slot
    # represents it. Avoid also asking the same concept as a generic J0 topic.
    role_topics = [
        topic for topic in role_topics
        if not any(
            _normalize_topic(topic.label) == _normalize_topic(book.label)
            or _overlap_is_specific(topic.label, _tokens(book.label))
            for book in book_topics
        )
    ]

    pools = {
        "resume_skill": [] if is_hr else skill_topics,
        "project": project_topics,
        "role": role_topics,
        "book": book_topics,
        "behavioral": behavioral_topics,
        "resume_behavioral": resume_behavioral_topics,
    }
    if interview_type == "Technical":
        # A technical session is driven by the selected role. Choose one slot
        # per core concept first (BOOK when an explanatory passage supports it,
        # otherwise ROLE); resume topics personalize only after core coverage.
        core_keys = {_normalize_topic(value) for value in core_concepts}
        core_topic_keys = {
            _normalize_topic(topic.label) for topic in [*book_topics, *role_topics]
            if _normalize_topic(topic.label) in core_keys
        }
        # Select at most one source for each core concept, in the role
        # analysis's priority order. A relevant explanatory passage wins;
        # otherwise use the role plan, then a resume skill that is itself the
        # core concept as a personalized substitute for that generic slot.
        primary: list[QuestionTopic] = []
        for concept in core_concepts:
            topic = next((item for item in book_topics if _normalize_topic(item.label) == _normalize_topic(concept)), None)
            topic = topic or next((item for item in role_topics if _normalize_topic(item.label) == _normalize_topic(concept)), None)
            matching_skill = next((topic for topic in skill_topics if (
                _overlap_is_specific(concept, _tokens(topic.label))
                or bool(_tokens(topic.label)) and _tokens(topic.label).issubset(_tokens(concept))
            )), None)
            if (topic is None or topic.basis == "role") and matching_skill is not None:
                topic = matching_skill
            if topic is not None and topic.topic_id not in {item.topic_id for item in primary}:
                primary.append(topic)
        adjacent_books = [topic for topic in book_topics if _normalize_topic(topic.label) not in core_topic_keys]
        adjacent_roles = [topic for topic in role_topics if _normalize_topic(topic.label) not in core_topic_keys]
        # Reserve a small share for real project personalization, scaling
        # slowly with interview length so one project cannot dominate a short set.
        project_primary = project_topics[:max(1, count // 5)] if project_topics else []
        personalized = [*project_topics, *skill_topics]
        primary_quota = max(0, count - len(project_primary))
        candidates = [
            *primary[:primary_quota], *project_primary, *primary[primary_quota:],
            # Resume-derived technical context is a real personalization
            # source; keep it ahead of adjacent-only role/book extras while
            # retaining the selected role's core topics at the front.
            *personalized, *adjacent_books, *adjacent_roles,
        ]
        unique_candidates: list[QuestionTopic] = []
        seen_candidate_ids: set[str] = set()
        for topic in candidates:
            if topic.topic_id not in seen_candidate_ids:
                unique_candidates.append(topic)
                seen_candidate_ids.add(topic.topic_id)
        chosen = unique_candidates[:count]
        # Replacements keep the same hierarchy, so rejecting a book topic
        # cannot cause a resume skill or project to jump ahead of core topics.
        remaining = unique_candidates[count:]
    else:
        quotas = _allocate(count, pools, interview_type)
        chosen = []
        for group, quota in quotas.items():
            chosen.extend(pools[group][:quota])

    # If an evidence pool did not contain enough distinct topics, redistribute
    # remaining slots across unused evidence-backed topics before repeating any.
    selected_ids = {topic.topic_id for topic in chosen}
    if interview_type != "Technical":
        remaining = [topic for topics in pools.values() for topic in topics if topic.topic_id not in selected_ids]
    if len(chosen) < count:
        chosen.extend(remaining[:count - len(chosen)])
        selected_ids = {topic.topic_id for topic in chosen}
        remaining = [topic for topic in remaining if topic.topic_id not in selected_ids]

    # HR and Mixed retain the existing mode balance. Technical order is
    # already concept-prioritized above and must not be interleaved by source.
    base_order = (
        ("behavioral", "resume_behavioral", "book", "resume_skill", "project", "role")
        if interview_type == "Mixed"
        else ("behavioral", "resume_behavioral", "resume_skill", "project", "role", "book")
    )
    ordered: list[QuestionTopic] = []
    if interview_type == "Technical":
        ordered = chosen
    else:
        queues = {basis: [topic for topic in chosen if topic.basis == basis] for basis in base_order}
        while len(ordered) < len(chosen):
            for basis in base_order:
                if queues[basis]:
                    ordered.append(queues[basis].pop(0))
    # Keep deterministic, lower-priority alternates available. If a model
    # cannot produce a grounded question for one slot after a controlled retry,
    # generation can request a different resume/role-backed topic instead of
    # spending the whole retry budget on the same impossible slot.
    reserve = (remaining if interview_type == "Technical" else
               sorted(remaining, key=lambda topic: (base_order.index(topic.basis), topic.topic_id)))
    return (ordered[:count] + reserve[:max(0, reserve_count)])


def filter_relevant_book_passages(
    passages: Sequence[dict[str, Any]], profile: Mapping[str, Sequence[str]], role: str,
    role_concepts: Sequence[str] = (), core_concepts: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Keep passages that explain a role-derived concept; resume cannot broaden relevance."""
    phrases = list(dict.fromkeys(atom for phrase in role_concepts for atom in _atomic_concepts(phrase)))
    core_phrases = list(dict.fromkeys(
        atom for phrase in (core_concepts or role_concepts) for atom in _atomic_concepts(phrase)
    ))
    relevant: list[tuple[float, dict[str, Any]]] = []
    for passage in passages:
        if is_excluded_book_reference(str(passage.get("file_name", ""))) or is_excluded_book_reference(
            str(passage.get("book_name", ""))
        ):
            continue
        text = str(passage.get("text", ""))
        if classify_book_passage(text) in {"references", "front_matter"}:
            continue
        tokens = _tokens(text)
        overlaps = sum(_overlap_is_specific(phrase, tokens) for phrase in phrases)
        core_overlaps = sum(_overlap_is_specific(phrase, tokens) for phrase in core_phrases)
        if overlaps == 0:
            continue
        section_bonus = 0.15 if classify_book_passage(text) == "technical_explanation" else 0.0
        similarity = float(passage.get("score", 0.0))
        relevant.append(((core_overlaps, overlaps, section_bonus, similarity), passage))
    return [item for _, item in sorted(relevant, key=lambda pair: pair[0], reverse=True)]

