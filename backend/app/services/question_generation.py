"""Build selected-resume RAG context and persist validated interview questions."""

from difflib import SequenceMatcher
from dataclasses import replace
import json
import logging
import re
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session

from app.db.models.interview_question import InterviewQuestion
from app.db.models.interview_session import InterviewSession
from app.db.models.resume import Resume
from app.integrations.text_generation import TextGenerationProvider
from app.schemas.interview import QuestionCategory
from app.schemas.resume import ResumeProfile
from app.services.rag_service import RagService, RagServiceError
from app.services.role_analysis import RoleBrief, analyze_role
from app.services.generation_observability import (
    GenerationRunTracker, provider_failure_category, validation_failure_category,
)
from app.services.topic_planner import (
    QuestionTopic, build_topic_plan, filter_relevant_book_passages, topic_is_relevant_to_question,
    topic_relevance_diagnostic, passage_explains_concept,
    explanatory_claim_for_concept,
    _overlap_is_specific,
)

logger = logging.getLogger(__name__)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_PERSONAL_SKILL_CLAIM = re.compile(
    r"\b(?:your\s+(?:experience|skills?|proficiency|expertise|knowledge)|"
    r"you\s+(?:have\s+(?:experience|skills?|knowledge)|are\s+(?:skilled|proficient|experienced)))\b",
    re.IGNORECASE,
)

# Questions can discuss a project generally, but claims about a specific
# implementation choice must be present in the cited resume evidence. This
# catches common LLM embellishments (for example, adding caching or circuit
# breakers to a project that never mentions them) without banning theoretical
# or hypothetical questions in role/book topics.
_PROJECT_IMPLEMENTATION_CLAIMS = (
    re.compile(r"\b(?:experience|familiarity|work|worked)\s+(?:with|using)\s+(.+?)(?=\s+(?:affect|affects|impact|impacts|shape|shapes|influence|influences|change|changes)\b|[?!.;,]|$)", re.I),
    re.compile(r"\b(?:implementation|use|usage|handling|configuration|integration|deployment)\s+of\s+(?:the\s+|a\s+|an\s+)?(.+?)(?=\s+(?:in|for|within|on|during)\s+(?=[A-Z])|\s+(?:in|for|within|on|during)\s+(?:the\s+|a\s+|an\s+|your\s+)?(?:project|system|application|service)\b|\s+(?:affect|affects|impact|impacts|shape|shapes|influence|influences|change|changes)\b|[?!.;,]|$)", re.I),
    re.compile(r"\b(?:(?:did|do)\s+you\s+)?(?:handle|handled|use|used|integrate|integrated|configure|configured|deploy|deployed|implement|implemented|build|built|design|designed)\s+(.+?)(?=\s+(?:in|for|within|on|during)\s+(?=[A-Z])|\s+(?:in|for|within|on|during)\s+(?:the\s+|a\s+|an\s+|your\s+)?(?:project|system|application|service)\b|[?!.;,]|$)", re.I),
)
_CLAIM_STOP_WORDS = {"a", "an", "the", "your", "their", "our", "this", "that", "overall", "specific", "actual"}
_BEHAVIORAL_SCENARIO_EVIDENCE = (
    (re.compile(r"\b(?:conflict\w*|disagree\w*|opposing (?:views|opinions))\b", re.I), re.compile(r"\b(?:conflict\w*|disagree\w*|opposing (?:views|opinions))\b", re.I)),
    (re.compile(r"\b(?:mistake|error|failure|failed|made a mistake)\b", re.I), re.compile(r"\b(?:mistake|error|failure|failed)\b", re.I)),
    (re.compile(r"\b(?:deadline|time pressure|fast-paced|urgent)\b", re.I), re.compile(r"\b(?:deadline|time pressure|fast-paced|urgent)\b", re.I)),
    (re.compile(r"\b(?:what was the )?(?:outcome|result)\b", re.I), re.compile(r"\b(?:outcome|result)\b", re.I)),
    # A documented code review supports a feedback question without requiring
    # the resume parser to have used the word "feedback" itself.
    (re.compile(r"\bfeedback\b", re.I), re.compile(r"\b(?:feedback|review)\b", re.I)),
)


def unsupported_behavioral_scenario(question: str, resume_evidence: str) -> str | None:
    """Reject concrete past events the selected resume does not document."""
    past_claim = bool(re.search(r"\b(?:how did (?:you|your)|what did you|when you|your experience|in your (?:previous|prior|last) role)\b", question, re.I))
    if not past_claim:
        return None
    for question_pattern, evidence_pattern in _BEHAVIORAL_SCENARIO_EVIDENCE:
        match = question_pattern.search(question)
        if match and not evidence_pattern.search(resume_evidence):
            return match.group(0)
    return None


def unsupported_project_implementation_claim(question: str, resume_evidence: str) -> str | None:
    """Return the unsupported claimed implementation detail, if any.

    We deliberately validate claims, not every technical word in the question:
    a project question may ask hypothetically about a possible improvement, but
    must not state that the candidate already implemented it.
    """
    evidence = resume_evidence.casefold()
    hypothetical = bool(re.search(r"\b(?:would|could|might|should)\s+you\b|\bif\s+you\s+(?:were|had)\b", question, re.I))
    # Hypothetical design questions are allowed to propose improvements; only
    # reject them when the same wording also asserts prior candidate experience.
    patterns = _PROJECT_IMPLEMENTATION_CLAIMS[:1] if hypothetical else _PROJECT_IMPLEMENTATION_CLAIMS
    for pattern in patterns:
        for match in pattern.finditer(question):
            claim = match.group(1).strip(" \t,:'\"`")
            words = [word.casefold() for word in re.findall(r"@[A-Za-z_][\w]*|[A-Za-z][A-Za-z0-9+#.-]*", claim)]
            meaningful = [word.lstrip("@").rstrip(".") for word in words if word.casefold() not in _CLAIM_STOP_WORDS]
            # Avoid treating generic grammar captured from a malformed phrase
            # as a technical assertion; only check a concise substantive claim.
            if not meaningful:
                continue
            missing = [word for word in meaningful if word not in evidence]
            if missing:
                return claim[:120]
    return None

QUESTION_CATEGORIES = (
    "Technical fundamentals", "Resume-based", "Project deep-dive", "Programming language",
    "Framework and technology", "Practical implementation", "Scenario-based",
    "Problem-solving", "Role-specific conceptual", "Behavioral",
)
_INTERNAL_REFERENCE = re.compile(r"\b(?:P|R|B|J)\d+\b", re.IGNORECASE)
_BEHAVIORAL_STYLE = re.compile(
    r"\b(?:tell me about (?:a time|your experience)|describe (?:a time|an experience)|share an example|"
    r"what motivates you|career goals?|leadership style|teamwork|conflict resolution|"
    r"stakeholder buy[- ]in|collaborat\w* (?:with|across) (?:stakeholders?|teams?|colleagues?)|"
    r"cross[- ]functional teams?|how did you (?:handle|resolve|manage|communicate|collaborate))\b",
    re.IGNORECASE,
)
_REASONING_ACTION = re.compile(
    r"\b(?:analy[sz](?:e|es|ed|ing)|assess\w*|attribute\w*|calibrat\w*|diagnos\w*|"
    r"determin\w*|estim\w*|evaluat\w*|infer\w*|interpret\w*|investigat\w*|"
    r"measur\w*|optim[iz]\w*|prioriti[sz]\w*|quantif\w*|reconcil\w*|"
    r"select\w*|test\w*|trace\w*|troubleshoot\w*|validat\w*|verify\w*|"
    r"distinguish\w*|decid\w*|design\w*|justify\w*|compare\w*)\b", re.I,
)
_SCENARIO_STRUCTURE = re.compile(
    r"\b(?:given|when|while|despite|under|across|if|although|whereas|"
    r"observ(?:e|ed|ing)|once|after|before|with)\b", re.I,
)
_EVIDENCE_SIGNAL = re.compile(
    r"\b(?:shift\w*|drift\w*|rise\w*|fall\w*|vary\w*|cluster\w*|"
    r"differ\w*|sparse|skew\w*|missing|noisy|inconsistent|delayed|"
    r"residual\w*|error\w*|failure\w*|imbalance|uncertain\w*|"
    r"limited|constrained|degrad\w*|diverg\w*|outlier\w*|variance|bias|"
    r"latency|throughput|cohort\w*|subgroup\w*|sample\w*|distribution\w*|"
    r"threshold\w*|metric\w*|assumption\w*|resource\w*|constraint\w*|"
    r"widen\w*|narrow\w*|expand\w*|contract\w*|increase\w*|decrease\w*|"
    r"exceed\w*|below|above|remain\w*|concentrat\w*|converge\w*|"
    r"observation\w*|measurement\w*|estimate\w*|interval\w*|correlat\w*|"
    r"proportion\w*|rate\w*|score\w*|count\w*|group\w*|segment\w*|fold\w*|round\w*|batch\w*)\b", re.I,
)
_OBSERVATION_COMPARISON = re.compile(
    r"\b(?:more|less|fewer|greater|higher|lower|different|differs?|changes?|changed|"
    r"remains?|stable|unstable|than|compared|versus|exceeds?|below|above|"
    r"increases?|decreases?|rises?|falls?|drops?|grows?|shrinks?|varies?|"
    r"clusters?|concentrates?|correlates?|outperforms?|underperforms?)\b|\d+(?:\.\d+)?\s*%?",
    re.I,
)
_TECHNICAL_CONDITION_RELATION = re.compile(
    r"\b(?:contain\w*|form\w*|connect\w*|depend\w*|queue\w*|block\w*|"
    r"wait\w*|stall\w*|saturat\w*|contend\w*|lock\w*|deadlock\w*|"
    r"stale\w*|mismatch\w*|corrupt\w*|fail\w*|error\w*|timeout\w*|"
    r"retry\w*|reject\w*|drop\w*|miss\w*|propagat\w*|route\w*|"
    r"starv\w*|overflow\w*|underflow\w*|degrad\w*|diverg\w*|"
    r"expir\w*|invalid\w*|unavailable|inconsistent|duplicat\w*|"
    r"exceed\w*|increase\w*|decrease\w*|remain\w*|produce\w*|"
    r"return\w*|yield\w*|grow\w*|shrink\w*|accumulat\w*|"
    r"reference\w*|call\w*|link\w*|include\w*|consist\w*|"
    r"point\w* to|map\w* to|belong\w* to|depend\w* on|"
    r"is connect\w* to|are connect\w* to|is block\w* by|are block\w* by)\b",
    re.I,
)
_GENERIC_OBSERVATION_TERMS = {
    "model", "models", "system", "systems", "data", "feature", "features",
    "output", "outputs", "input", "inputs", "several", "multiple", "many",
    "some", "various", "different", "new", "overall", "result", "results",
    "value", "values", "thing", "things", "component", "components",
}
_DECISION_OR_CHECK = re.compile(
    r"\b(?:decid\w*|select\w*|choos\w*|recommend\w*|adjust\w*|chang\w*|justify\w*|"
    r"verify\w*|test\w*|measure\w*|confirm\w*|validat\w*|falsif\w*|"
    r"consequence\w*|implication\w*|impact\w*|effect\w*|result\w*|"
    r"suggest\w*|indicat\w*|interpret\w*|impli\w*|mean\w*|"
    r"what (?:result|evidence|diagnostic|criterion|consequence|implication|metric)|"
    r"which (?:estimate|metric|model|method|strategy|test|diagnostic)|"
    r"(?:evidence|metric|diagnostic|criterion|test|threshold|estimate|result|measure)\w*\s+"
    r"(?:would|could|should|can|will)\s+(?:confirm|distinguish|reveal|indicate|support|rule out|"
    r"change|favor|justify|establish|demonstrate|show))\b", re.I,
)


class QuestionDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=20, max_length=1000)
    topic_focus: str | None = Field(default=None, max_length=180)
    scenario: str | None = Field(default=None, max_length=180)
    observation: str | None = Field(default=None, max_length=180)
    reasoning_action: str | None = Field(default=None, max_length=180)
    decision_check: str | None = Field(default=None, max_length=180)
    topic_id: str = Field(min_length=3, max_length=140)
    difficulty_fit: Literal["basic", "applied", "advanced"]
    category: QuestionCategory
    related_skill: str | None = Field(default=None, max_length=120)
    project_reference: str | None = Field(default=None, max_length=500)
    evidence_ids: list[str] = Field(min_length=1, max_length=4)
    relevance_explanation: str = Field(min_length=8, max_length=500)


class QuestionGenerationError(RuntimeError):
    pass


class InvalidGeneratedQuestions(QuestionGenerationError):
    pass


class MissingGenerationContext(QuestionGenerationError):
    pass


def _profile_context(profile: ResumeProfile) -> dict[str, list[str]]:
    """Exclude direct contact details and keep prompt input bounded."""
    names = (
        # Keep the resume's skill inventory together so the validator does not
        # see only the first few skills while the model is asked to use them.
        "technical_skills", "programming_languages", "frameworks", "tools",
        "domain_expertise", "projects", "work_experience", "education", "certifications",
    )
    bounded: dict[str, list[str]] = {name: [] for name in names}
    remaining_chars = 3000
    for name in names:
        for item in getattr(profile, name):
            cleaned = " ".join(item.split())
            if not cleaned or remaining_chars <= 0:
                continue
            excerpt = cleaned[: min(240, remaining_chars)]
            bounded[name].append(excerpt)
            remaining_chars -= len(excerpt)
            field_limit = 24 if name in {"technical_skills", "programming_languages", "frameworks", "tools", "domain_expertise", "projects"} else 3
            if len(bounded[name]) >= field_limit:
                break
    return bounded


def _build_prompt(
    session: InterviewSession,
    profile: dict[str, list[str]],
    sources: list[dict[str, Any]],
    count: int,
    topics: list[QuestionTopic],
    retry_note: str = "",
) -> str:
    # Each provider call receives one source-backed topic slot. Keep the local
    # model prompt focused on that evidence instead of repeating the whole
    # resume and every retrieved passage for every individual question.
    topic = topics[0] if len(topics) == 1 else None
    prompt_profile = {key: [] for key in profile}
    prompt_sources = []
    if topic is None:
        prompt_profile = profile
        prompt_sources = sources
    elif topic.basis == "resume_skill":
        skill = (topic.related_skill or topic.label).casefold()
        for field, values in profile.items():
            prompt_profile[field] = [value for value in values if skill in value.casefold()]
        prompt_sources = [
            {**source, "text": json.dumps({"resume_supported_skill": topic.related_skill}, ensure_ascii=False)
             if source["source_id"] == "P0" else source["text"]}
            for source in sources
        ]
    elif topic.basis == "project":
        project = (topic.project_reference or "").casefold()
        prompt_profile["projects"] = [value for value in profile.get("projects", []) if project and project in value.casefold()]
        if session.interview_type == "HR":
            prompt_profile["work_experience"] = profile.get("work_experience", [])
        prompt_sources = [
            {**source, "text": json.dumps({"resume_supported_project": topic.project_reference,
                                           "project_details": prompt_profile["projects"]}, ensure_ascii=False)
             if source["source_id"] == "P0" else source["text"]}
            for source in sources
        ]
    elif topic.basis in {"behavioral", "resume_behavioral"}:
        # HR/Mixed behavioral slots may use documented projects, skills,
        # education, and experience for personalization, but they receive no
        # technical BOOK or ROLE passages that could be misattributed as
        # candidate history or cited for behavioral claims.
        prompt_profile = {key: list(values) for key, values in profile.items()}
        profile_evidence = next((source for source in sources if source["source_id"] == "P0"), None)
        prompt_sources = ([{
            **profile_evidence,
            "text": json.dumps(prompt_profile, ensure_ascii=False),
        }] if profile_evidence else [])
    elif session.interview_type == "Technical" and session.difficulty == "Hard":
        # Hard Technical slots only expose the source bound to their plan item.
        prompt_sources = [source for source in sources if source["source_id"] in topic.evidence_ids]
    else:
        # Role fundamentals and book theory must not invite candidate-skill
        # attribution from unrelated resume fields.
        prompt_sources = sources
    context = {
        "configuration": {
            "job_role": session.job_role,
            "experience_level": session.experience_level,
            "interview_type": session.interview_type,
            "difficulty": session.difficulty,
            "question_count": count,
        },
        "candidate_profile": prompt_profile,
        "topic_plan": [topic.as_prompt_dict() for topic in topics],
        "evidence_sources": [
            {"source_id": item["source_id"], "source_type": item["source_type"],
             "metadata": {key: item.get(key) for key in ("file_name", "book_name", "page_start", "page_end")},
             "text": item["text"][:3000 if item["source_id"] == "P0" else 500]}
            for item in prompt_sources
        ],
    }
    difficulty_guidance = {
        "Easy": "Test fundamental concepts, definitions, basic understanding, and simple applications of documented technologies.",
        "Medium": "Ask about practical implementation, project architecture, comparisons, technical decisions, and realistic debugging.",
        "Hard": "Require multi-step technical reasoning: analyze or interpret concrete evidence/constraints, compare defensible options, and explain a consequence or justify a decision. Avoid simple tool comparisons and generic 'how would you approach' prompts.",
    }[session.difficulty]
    if session.interview_type == "HR":
        difficulty_guidance = {
            "Easy": "Use a straightforward behavioral reflection or communication scenario.",
            "Medium": "Use a practical workplace scenario involving teamwork, feedback, prioritization, or communication.",
            "Hard": "Use a nuanced workplace scenario involving competing priorities, disagreement, or stakeholder needs.",
        }[session.difficulty]
    interview_guidance = {
        "Technical": f"Generate role-specific technical and conceptual questions for a candidate at {session.experience_level}; each question must assess technical knowledge, analysis, troubleshooting, implementation, or a technical decision. Do not ask behavioral, stakeholder, teamwork, or workplace-personality questions.",
        "HR": f"Generate behavioral, communication, teamwork, leadership, conflict-resolution, adaptability, career-goal, and resume-experience questions suitable for {session.job_role} at {session.experience_level}. Do not ask technical implementation questions.",
        "Mixed": f"Use the planned balanced behavioral and technical mix for {session.job_role} at {session.experience_level}; keep each question in its assigned mode.",
    }[session.interview_type]
    expected_fit = {"Easy": "basic", "Medium": "applied", "Hard": "advanced"}[session.difficulty]
    structured_hard_contract = (
        session.interview_type == "Technical" and session.difficulty == "Hard"
    )
    object_contract = (
        "Each object must include topic_focus, scenario, observation, reasoning_action, decision_check, topic_id, difficulty_fit, category, related_skill, project_reference, evidence_ids, and relevance_explanation. Do not include a question field; the application assembles it from the validated structure."
        if structured_hard_contract else
        "Each object must include question, topic_id, difficulty_fit, category, related_skill, project_reference, evidence_ids, relevance_explanation."
    )
    topic_mix_guidance = {
        "HR": "Use only planned behavioral and resume-experience topics; do not introduce technical skills or book concepts.",
        "Technical": "Use the exact planned resume, project, role, or book topic for each slot.",
        "Mixed": "Preserve the planner's balanced behavioral and technical topic mix.",
    }[session.interview_type]
    diversity_guidance = (
        " Make the technical condition and reasoning specific to this slot's distinctive mechanism. "
        "Do not reuse the same underlying mechanism, failure pattern, comparison, or analytical approach from an accepted question; "
        "a different topic label alone does not make a duplicate."
        if session.interview_type == "Technical" else ""
    )
    question_length_guidance = (
        "Keep each question to one concise, clear sentence with no fixed word cap; preserve all reasoning steps."
        if session.interview_type == "Technical" and session.difficulty == "Hard"
        else "Keep each question to one concise sentence of at most 18 words."
    )
    slot_guidance = ""
    if topic is not None:
        slot_guidance = (
            f"\nMANDATORY SINGLE TOPIC: basis={topic.basis}; concept={topic.label}. "
            "This is the only topic for this response. Ask about this concept explicitly; do not substitute another skill, project, or role topic."
        )
        if topic.basis == "resume_skill":
            slot_guidance += f" Include the exact resume skill '{topic.related_skill}' in the question."
        elif topic.basis == "project":
            slot_guidance += (
                f" Ask about the resume project '{topic.project_reference}' and the requested aspect. "
                "The aspect is a prompt for an open-ended discussion, not evidence that the candidate implemented a particular feature. "
                "Do not assert a tool, feature, challenge, contribution, result, or design decision unless the supplied project details explicitly state it. "
                "When details are absent, ask what the candidate would consider or how they would approach the aspect."
            )
        elif topic.basis == "role":
            slot_guidance += (
                " Keep it a general role-fundamentals question, not a claim about the candidate's experience. "
                "Use the exact distinctive concept words from the topic label; do not substitute an adjacent concept."
            )
        elif topic.basis == "book":
            slot_guidance += (
                " The only technical claim to test is this exact sentence from the aligned book passage: "
                f"{topic.evidence_claim or '[No verified claim is available.]'} "
                "Identify the specific technical content in that claim and test it directly. "
                "Keep the scenario neutral. Base the observation, reasoning and decision/check on this claim only. "
                "Do not add another technology, metric, mechanism, algorithm, causal claim or fact unless this sentence states it."
            )
        elif topic.basis == "resume_behavioral":
            slot_guidance += (
                " Ask a past-experience behavioral question using only the supplied work_experience facts. "
                f"Use the exact documented work detail '{topic.experience_anchor}' in the question so it is clearly anchored to the resume. "
                f"Ask the candidate directly in second person (you/your), using a reflective behavioral form such as 'What did you learn from [documented experience]?' or 'How did you contribute to [documented experience]?' "
                f"Connect transferable behavior to a {session.job_role} interview naturally; the question need not repeat the job title. "
                "Do not add a conflict, mistake, deadline, pressure, feedback event, outcome, responsibility, or technical accomplishment unless the supplied work_experience explicitly states it."
            )
        elif topic.basis == "behavioral":
            slot_guidance += (
                " Ask one behavioral, communication, teamwork, leadership, conflict-resolution, adaptability, career-goal, or resume-experience question. "
                "Use supplied resume facts from any profile section when personalizing a reflection, but do not claim an event, action, result, conflict, or achievement that the resume does not state. "
                "When the resume does not establish that the candidate experienced a situation, ask it explicitly as a hypothetical and do not imply it happened."
            )
        else:
            slot_guidance += (
                " Ask neutrally about the book concept; do not describe it as a candidate skill. "
                "First identify one specific mechanism, assumption, result, definition, or technical statement that appears in the supplied passage, then ask a question that directly tests that item and explicitly uses the planned concept. "
                "Use only technical details stated or clearly entailed by that passage; do not add adjacent concepts, outside examples, metrics, mechanisms, or assumptions. "
                "For Hard questions, put a concrete analytical condition around that supported concept without changing what the passage says. "
                "The passage and planned topic override any style example; omit a style example that would introduce a different concept."
            )
        if session.interview_type == "Technical" and session.difficulty == "Hard":
            slot_guidance += (
                " This is a TECHNICAL interview question, not a behavioral or stakeholder question. "
                "The scenario must describe a technical problem involving a system, dataset, model, code, process, or technical artifact; "
                "do not ask about teamwork, communication, conflict, leadership, or personal workplace behavior. "
                "Return the Hard structure fields topic_focus, scenario, observation, reasoning_action, and decision_check. "
                "topic_focus must exactly equal the planned concept. scenario is a concise technical problem setup; observation is a concrete "
                "measured, comparative, structural, or failure pattern tied to the topic; reasoning_action must perform real analysis, diagnosis, interpretation "
                "or justified choice; decision_check must name what evidence, metric, diagnostic or criterion would confirm or change "
                "the conclusion. For BOOK topics, ground observation and reasoning in the exact supplied claim; add no technical claims "
                "beyond it. Do not invent candidate facts. Use fragments: scenario is a setup, observation is a condition, reasoning_action "
                "starts with an analytical verb, and decision_check starts with a technical noun phrase such as 'diagnostic would distinguish the causes'. "
                "The final question must ask the candidate to analyze the technical condition and justify or verify a technical decision."
            )
    return f"""Create exactly {count} distinct interview questions for this candidate and configuration.

Requirements:
- Adapt the questions to the role, level, interview type, and requested difficulty; difficulty must affect reasoning depth.
{slot_guidance}
- Difficulty guidance: {difficulty_guidance}
- Interview type guidance: {interview_guidance}
- Use only technologies, projects, and facts present in the candidate profile or evidence. Do not invent experience or project details.
- The current planned topic and its evidence always take priority over generic examples or adjacent concepts.
- {topic_mix_guidance}{diversity_guidance} Produce exactly one question for each supplied topic slot and use its exact topic_id.
- Resume and project slots must stay grounded in resume evidence. A project slot's project_reference must match the supplied resume wording. Role slots are general role fundamentals, not claims about the candidate. Book slots are theoretical concepts and must not be phrased as candidate experience.
- Use only the evidence_ids listed in that topic slot. Role slots cite J0, which is the user's selected role configuration, not candidate history.
- related_skill is an explicit claim that the candidate has that skill: set it only to a skill named in the resume profile or selected-resume passages; never infer candidate ability from book evidence. For book-only concepts, ask a neutral theoretical question and set related_skill to null.
- Book passages may support conceptual questions, but must not be used as proof of the candidate's personal skills or experience.
- Select question categories relevant to this candidate. Do not force every category.
- Every question must cite one or more source_id values from evidence_sources. Use P0 for the saved structured resume profile, R* for retrieved selected-resume passages, and B* for retrieved book passages.
- A question may cite both resume and book evidence when both directly support it. Citations must support the question; do not copy metadata into your answer.
- Return a JSON object with one property "questions", containing exactly {count} objects. Each object's category, related_skill (string or null), project_reference (string or null), evidence_ids (array of source_id strings), and relevance_explanation must follow the contract below.
- Allowed category values: {", ".join(QUESTION_CATEGORIES)}.
- For HR, every category must be Behavioral and each question must focus on behavior, communication, teamwork, leadership, conflict-resolution, adaptability, career goals, or documented resume experience. Do not ask technical implementation questions.
- For Technical, do not use Behavioral; ask role-specific technical or conceptual questions.
- For Mixed, use Behavioral for behavioral-plan slots and a non-Behavioral category for technical-plan slots.
- Match question scope and ownership to the stated experience level. For 2–5 years, favor practical individual-contributor scenarios rather than senior-leadership assumptions.
- Behavioral-plan questions must be clearly behavioral in wording (for example, ask about a time, collaboration, communication, feedback, conflict, or prioritization). Anchor resume-experience questions only to the supplied work_experience field.
- Never include retrieval labels, evidence IDs, or unexplained tokens such as P0, R1, B2, or J0 in question or rationale text.
- {question_length_guidance} Keep each relevance_explanation to one short sentence (at most 10 words).
- Difficulty must match {expected_fit}: Easy asks definitions/basic usage; Medium asks applied implementation, comparisons, or debugging; Hard requires meaningful reasoning across technical factors and an explicit consequence, interpretation, or justified decision. A difficulty label or simple comparison alone is insufficient. Set difficulty_fit to exactly "{expected_fit}" only when the wording matches.
- Use null for related_skill or project_reference when no concise exact value applies. Keep every question answerable and distinct.
- Keep evidence_ids to one or two IDs. Do not repeat source metadata in text. Do not include analysis or commentary.
- Return compact JSON with no markdown and no text outside the JSON object. {object_contract}
{retry_note}
Context JSON:
{json.dumps(context, ensure_ascii=False)}"""


def _normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _is_behavioral_question(question: str) -> bool:
    return bool(re.search(
        r"\b(?:tell me about|describe a time|share an example|how did you|how have you|"
        r"how would you|how do you|what motivates you|what are your career goals|"
        r"communicat\w*|collaborat\w*|team\w*|stakeholder\w*|conflict\w*|"
        r"disagreement\w*|feedback|adapt\w*|prioriti\w*|deadline\w*|"
        r"ownership|mistake\w*|learn\w*|career goals|motivat\w*|explain\w*|"
        r"present\w*|leadership|responsibilit\w*)\b",
        question, re.IGNORECASE,
    ))


def _is_behavioral_style_question(question: str) -> bool:
    """Identify behavioral framing independently of the model's category label."""
    return bool(_BEHAVIORAL_STYLE.search(question))


def _hard_technical_diagnostic(
    question: str, topic: QuestionTopic | None = None, evidence_text: str = "",
    structured_parts: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return privacy-safe structural checks; never include the question text."""
    # Inspect the condition/scenario clause, not later reasoning language
    # (for example, a bare mention of an "estimate" in the decision clause).
    # Structured generation keeps the observation separate from scenario and
    # question wording. Splitting the assembled sentence at its first comma
    # can otherwise cut off the observation entirely.
    condition_clause = (
        structured_parts.get("observation", "")
        if structured_parts is not None
        else re.split(r"[,;?]", question, maxsplit=1)[0]
    )
    evidence_signals = {
        match.group(0).casefold()
        for pattern in (_EVIDENCE_SIGNAL, _OBSERVATION_COMPARISON)
        for match in pattern.finditer(condition_clause)
    }
    if re.search(r"\d+(?:\.\d+)?\s*(?:%|ms|s|seconds?|minutes?|hours?|points?)?\b", condition_clause, re.I):
        evidence_signals.add("numeric_observation")
    question_terms = set(re.findall(r"[a-z0-9+#]+", question.casefold()))
    condition_terms = set(re.findall(r"[a-z0-9+#]+", condition_clause.casefold()))
    topic_terms = set(re.findall(r"[a-z0-9+#]+", topic.label.casefold())) if topic else set()
    source_terms = set(re.findall(r"[a-z0-9+#]+", evidence_text.casefold())) if evidence_text else set()
    ignored = {"and", "or", "the", "of", "in", "for", "with", "from", "this", "that", "what", "how"}
    anchor_terms = question_terms if structured_parts is not None else condition_terms
    topic_anchor = bool((topic_terms - ignored) & anchor_terms)
    source_supports_topic = bool(topic and evidence_text and _overlap_is_specific(topic.label, source_terms))
    cited_anchor = source_supports_topic and bool((source_terms - ignored) & condition_terms)
    evidence_condition = bool(evidence_signals) and (topic_anchor or cited_anchor)
    condition_relation_match = bool(
        structured_parts is not None
        and _TECHNICAL_CONDITION_RELATION.search(structured_parts.get("observation", ""))
    )
    signal_condition_match = bool(evidence_signals)
    reasoning_text = question
    decision_text = question
    if structured_parts is not None:
        observation = structured_parts.get("observation", "")
        observation_terms = set(re.findall(r"[a-z0-9+#]+", observation.casefold()))
        meaningful_observation = observation_terms - ignored - {
            "observed", "observation", "shows", "showing", "condition", "pattern", "scenario",
        }
        # Three meaningful terms plus an observation cue (or explicit numeric
        # value) is a concrete condition. The exact topic focus and, for BOOK,
        # claim/citation checks remain independently required.
        # A concrete technical observation may be structural (for example,
        # dependency cycles form across services) or a failure/state condition
        # (for example, a cache returns stale values). Do not require a
        # statistics-only whitelist, but keep a minimum of substantive terms
        # and an explicit condition/comparison relation.
        substantive_observation = meaningful_observation - _GENERIC_OBSERVATION_TERMS
        concrete_condition = bool(
            evidence_signals or _TECHNICAL_CONDITION_RELATION.search(observation)
        )
        observation_has_condition = len(substantive_observation) >= 3 and concrete_condition
        focus_matches = bool(topic) and _normalize(structured_parts.get("topic_focus", "")) == _normalize(topic.label)
        claim = structured_parts.get("evidence_claim", "")
        claim_is_cited = bool(claim and _normalize(claim) in _normalize(evidence_text))
        if topic and topic.basis == "book":
            claim_terms = set(re.findall(r"[a-z0-9+#]+", claim.casefold())) - ignored
            observation_anchor = bool(claim_terms & observation_terms)
            evidence_condition = observation_has_condition and focus_matches and claim_is_cited and observation_anchor
        else:
            # For ROLE/RESUME slots, the exact structured focus and requested
            # topic ID provide the binding; no fuzzy word-overlap gate is used.
            observation_anchor = focus_matches
            evidence_condition = observation_has_condition and focus_matches
        reasoning_text = structured_parts.get("reasoning_action", "")
        decision_text = structured_parts.get("decision_check", "")
    else:
        observation = ""
        focus_matches = topic_anchor
        claim_is_cited = False
        observation_anchor = cited_anchor
        meaningful_observation = condition_terms
    return {
        "reasoning_action": bool(
            _REASONING_ACTION.search(reasoning_text)
            and (structured_parts is None or len(_normalize(reasoning_text).split()) >= 3)
        ),
        "scenario": bool(
            len(_normalize(structured_parts.get("scenario", "")).split()) >= 3
            if structured_parts is not None else _SCENARIO_STRUCTURE.search(question)
        ),
        "evidence": evidence_condition,
        "decision_check": bool(
            _DECISION_OR_CHECK.search(decision_text)
            and (structured_parts is None or len(_normalize(decision_text).split()) >= 3)
        ),
        "evidence_signal_count": len(evidence_signals),
        "evidence_topic_anchor": topic_anchor,
        "evidence_cited_source_anchor": cited_anchor,
        "evidence_source_supports_topic": source_supports_topic,
        "topic_focus_matches": focus_matches,
        "book_claim_cited": claim_is_cited,
        "observation_topic_anchored": observation_anchor,
        "observation_term_count": len(meaningful_observation - _GENERIC_OBSERVATION_TERMS),
        "condition_relation_match": condition_relation_match,
        "signal_condition_match": signal_condition_match,
        "observation_has_condition": (
            len(meaningful_observation - _GENERIC_OBSERVATION_TERMS) >= 3
            and bool(signal_condition_match or condition_relation_match)
        ),
    }


def _assemble_structured_hard_question(raw_item: dict[str, Any], topic: QuestionTopic) -> dict[str, Any]:
    """Assemble Hard Technical wording from validated, topic-bound components."""
    names = ("topic_focus", "scenario", "observation", "reasoning_action", "decision_check")
    values = {name: raw_item.get(name) for name in names}
    if any(not isinstance(value, str) or len(value.strip()) < 5 for value in values.values()):
        raise ValueError("Hard technical structure is incomplete.")
    clean = {name: " ".join(value.split()).strip(" .?!,;:") for name, value in values.items()}
    if _normalize(clean["topic_focus"]) != _normalize(topic.label):
        raise ValueError("Hard technical focus does not match the planned topic.")
    question = (
        f"Given {clean['scenario']} when {clean['observation']}, "
        f"how would you {clean['reasoning_action']} regarding {clean['topic_focus']}, "
        f"and what {clean['decision_check']}?"
    )
    return {**raw_item, "question": question}


def _is_advanced_technical_question(
    question: str, topic: QuestionTopic | None = None, evidence_text: str = "",
    structured_parts: dict[str, str] | None = None,
) -> bool:
    """Require all four structural parts of an advanced technical question."""
    diagnostic = _hard_technical_diagnostic(question, topic, evidence_text, structured_parts)
    # Standalone structural checks used by callers/tests without a topic retain
    # the lexical evidence signal check; generation always supplies its plan.
    if topic is None and not evidence_text:
        diagnostic["evidence"] = diagnostic["evidence_signal_count"] > 0
    return all(diagnostic[key] for key in ("reasoning_action", "scenario", "evidence", "decision_check"))


def _topic_failure_limit(topic: QuestionTopic, interview_type: str | None = None, difficulty: str | None = None) -> int:
    """Allow one reason-guided repair for Hard Technical topic failures."""
    if interview_type == "Technical" and difficulty == "Hard":
        return 2
    if topic.basis == "resume_behavioral":
        return 4
    return 1 if topic.basis == "book" else 2


def _generation_attempt_limit(
    retry_invalid_output: int, topic_count: int, question_count: int,
    hard_technical: bool = False,
) -> int:
    """Bound provider calls, reserving one repair per requested Hard slot."""
    topic_count = max(0, topic_count)
    question_count = max(1, question_count)
    replacement_margin = min(3, question_count)
    hard_repair_budget = min(topic_count, question_count) if hard_technical else 0
    return min(
        max(0, retry_invalid_output) + 1,
        topic_count + replacement_margin + hard_repair_budget,
    )


def _is_duplicate(question: str, accepted: list[str], excluded_terms: set[str] | None = None) -> bool:
    generic = {"what", "why", "when", "where", "which", "how", "does", "do", "did", "is", "are", "the", "a", "an", "of", "to", "in", "for", "and", "or", "with", "your", "you", "candidate", "explain", "describe", "discuss", "outline", "difference", "between", "purpose", "role", "main", "primary", "key", "using", "would", "could", "should", "consider", "affect", "reliable", "implementation", "assess", "selected", "interview"}
    candidate = _normalize(question)
    candidate_terms = set(candidate.split()) - generic - (excluded_terms or set())
    for existing in accepted:
        normalized = _normalize(existing)
        existing_terms = set(normalized.split()) - generic - (excluded_terms or set())
        if candidate == normalized:
            return True
        shared = candidate_terms & existing_terms
        semantic_union = candidate_terms | existing_terms
        candidate_meaning = " ".join(sorted(candidate_terms))
        existing_meaning = " ".join(sorted(existing_terms))
        if len(shared) >= 3 and (
            len(shared) / max(1, len(semantic_union)) >= 0.65
            or SequenceMatcher(None, candidate_meaning, existing_meaning).ratio() >= 0.88
        ):
            return True
    return False


def _semantic_duplicate(question: str, accepted: list[str], rag: RagService) -> bool:
    """Use the configured embedding model to catch paraphrases lexically missed."""
    if not accepted or not hasattr(rag, "_embed"):
        return False
    vectors = rag._embed([question, *accepted])
    candidate = vectors[0]
    candidate_norm = sum(value * value for value in candidate) ** 0.5
    for vector in vectors[1:]:
        norm = sum(value * value for value in vector) ** 0.5
        if not candidate_norm or not norm:
            continue
        cosine = sum(left * right for left, right in zip(candidate, vector, strict=False)) / (candidate_norm * norm)
        if cosine >= 0.88:
            return True
    return False


def _planned_topic_duplicate(topic: QuestionTopic, accepted: list[QuestionTopic], rag: RagService) -> bool:
    """Avoid reserving two slots for the same planned concept/aspect."""
    labels = [item.label for item in accepted]
    if any(_normalize(topic.label) == _normalize(label) for label in labels):
        return True
    return _semantic_duplicate(topic.label, labels, rag)


def _deduplicate_topic_plan(topics: list[QuestionTopic], rag: RagService) -> list[QuestionTopic]:
    """Keep the first planned occurrence of each exact or semantic concept."""
    unique: list[QuestionTopic] = []
    for topic in topics:
        if _planned_topic_duplicate(topic, unique, rag):
            logger.info("Skipped duplicate planned interview topic topic_id=%s", topic.topic_id)
            continue
        unique.append(topic)
    return unique


def _align_book_topic_evidence(
    topics: list[QuestionTopic], passages: list[dict[str, Any]],
) -> list[QuestionTopic]:
    """Bind each BOOK topic to a retrieved passage that supports that concept.

    If its preferred passage no longer supports the topic, select another
    retrieved supporting passage. Drop the topic when the evidence pool has no
    valid passage; a ROLE question is not silently substituted for a BOOK slot.
    """
    aligned: list[QuestionTopic] = []
    used_passage_ids: set[str] = set()
    for topic in topics:
        if topic.basis != "book":
            aligned.append(topic)
            continue
        # `passages` is already ordered by role relevance and explanatory
        # quality. Walk that bounded retrieval result once, assigning each
        # topic its first relevant passage not yet used. If no unused passage
        # supports a distinct topic, reuse the first relevant one rather than
        # discarding valid evidence or inventing a replacement source.
        supporting = []
        for passage in passages:
            source_id = str(passage.get("source_id", ""))
            if not source_id:
                continue
            claim = explanatory_claim_for_concept(topic.label, str(passage.get("text", "")))
            if claim:
                supporting.append((passage, claim))
        if not supporting:
            continue
        unused = next((
            (passage, claim) for passage, claim in supporting
            if str(passage["source_id"]) not in used_passage_ids
        ), None)
        if unused is not None:
            preferred, claim = unused
        else:
            # A different, independently explanatory concept may legitimately
            # reuse a passage only after every matching retrieved chunk has
            # already been allocated.
            preferred, claim = supporting[0]
        selected_source_id = str(preferred["source_id"])
        used_passage_ids.add(selected_source_id)
        aligned.append(replace(
            topic,
            evidence_ids=(selected_source_id,),
            evidence_claim=claim,
        ))
    return aligned


class QuestionGenerationService:
    def __init__(self, provider: TextGenerationProvider, retry_invalid_output: int = 24) -> None:
        self.provider = provider
        # Production may need several one-question replacement calls after a
        # larger response contains duplicates or unsupported attributions.
        self.retry_invalid_output = max(0, min(retry_invalid_output, 24))

    @staticmethod
    def _resume_behavioral_fallback(
        topic: QuestionTopic, session: InterviewSession, profile_data: dict[str, Any],
        source_map: dict[str, dict[str, Any]],
    ) -> QuestionDraft | None:
        """Build one narrow question from an exact resume work fact after repeated model failures."""
        anchor = (topic.experience_anchor or "").strip()
        if not anchor:
            return None
        fact = next((
            " ".join(str(entry).split()).strip()
            for entry in profile_data.get("work_experience", [])
            if anchor.casefold() in str(entry).casefold()
            and 20 <= len(" ".join(str(entry).split()).strip()) <= 400
        ), None)
        profile_evidence = source_map.get("P0")
        if (
            not fact or not profile_evidence
            or profile_evidence.get("source_type") != "RESUME"
            or fact.casefold() not in str(profile_evidence.get("text", "")).casefold()
        ):
            return None
        question = (
            f'Describe how you worked with others during this documented experience: "{fact}" '
            f"What did you learn, and how would you apply that in a {session.job_role} role?"
        )
        if (
            not _is_behavioral_question(question)
            or not topic_is_relevant_to_question(topic, question)
            or unsupported_behavioral_scenario(question, str(profile_evidence["text"]))
        ):
            return None
        return QuestionDraft(
            question=question,
            topic_id=topic.topic_id,
            difficulty_fit={"Easy": "basic", "Medium": "applied", "Hard": "advanced"}[session.difficulty],
            category="Behavioral",
            related_skill=None,
            project_reference=None,
            evidence_ids=["P0"],
            relevance_explanation="Anchored to a work-experience fact documented in the selected resume.",
        )

    def generate_and_save(
        self, db: Session, session: InterviewSession, resume: Resume, rag: RagService,
        tracker: GenerationRunTracker | None = None,
    ) -> list[InterviewQuestion]:
        try:
            profile = ResumeProfile.model_validate(resume.parsed_profile or {})
        except ValidationError as exc:
            raise MissingGenerationContext("The saved resume profile is invalid. Review and save the profile before retrying.") from exc
        profile_data = _profile_context(profile)
        if not resume.extracted_text.strip() and not any(profile_data.values()):
            raise MissingGenerationContext("The selected resume has no usable text or parsed profile. Update the resume before generating questions.")

        retrieval_started = perf_counter()
        role_brief: RoleBrief | None = None
        if session.interview_type != "HR":
            role_analysis_started = perf_counter()
            try:
                role_brief = analyze_role(self.provider, session.job_role)
            except ValueError as exc:
                raise MissingGenerationContext(str(exc)) from exc
            finally:
                if tracker is not None:
                    tracker.set_role_analysis_duration((perf_counter() - role_analysis_started) * 1000)
        query = self._retrieval_query(session, profile_data, role_brief)
        try:
            # Indexing only the session's own resume is safe and avoids silently
            # searching another candidate or falling back to a book as resume evidence.
            # index_resume is content-hash idempotent: it repairs a missing or
            # stale index for this one associated resume and skips unchanged data.
            rag.index_resume(resume)
            if not rag.has_resume_index(resume.id):
                raise MissingGenerationContext("The selected resume could not be indexed. Open the Knowledge Base and refresh this resume, then retry.")
            book_hits = (
                rag.search_books_for_role(session.job_role, role_brief, profile.model_dump(), top_k=12)
                if role_brief is not None and hasattr(rag, "search_books_for_role")
                else rag.search_books_for_resume(query, profile.model_dump(), top_k=10, job_role=session.job_role)
            ) if session.interview_type != "HR" else []
            resume_hits = rag.search_resume(query, resume.id, top_k=4)
            logger.info(
                "Interview context retrieved session_id=%s resume_id=%s book_hits=%d resume_hits=%d elapsed_seconds=%.2f",
                session.id, resume.id, len(book_hits), len(resume_hits), perf_counter() - retrieval_started,
            )
            if tracker is not None:
                tracker.set_retrieval_duration((perf_counter() - retrieval_started) * 1000)
        except (RagServiceError, ValueError) as exc:
            if tracker is not None:
                tracker.set_retrieval_duration((perf_counter() - retrieval_started) * 1000)
            raise MissingGenerationContext(
                "Resume/book context could not be prepared. Check the local vector database and retry."
            ) from exc
        except Exception as exc:
            if tracker is not None:
                tracker.set_retrieval_duration((perf_counter() - retrieval_started) * 1000)
            logger.exception("Could not retrieve RAG context for interview session %s", session.id)
            raise MissingGenerationContext(
                "Resume/book retrieval is unavailable. Check the local vector database and retry."
            ) from exc

        source_map: dict[str, dict[str, Any]] = {}
        profile_source = {
            "source_id": "P0", "source_type": "RESUME", "file_name": resume.original_filename,
            "resume_id": resume.id,
            "text": json.dumps(profile_data, ensure_ascii=False),
        }
        source_map["P0"] = profile_source
        role_source = {
            "source_id": "J0", "source_type": "ROLE", "file_name": "Selected interview configuration",
            "resume_id": None, "book_name": None, "page_start": None, "page_end": None,
            "text": (f"User-selected role: {session.job_role}. Experience level: {session.experience_level}. "
                     f"Interview type: {session.interview_type}. Role analysis: "
                     f"{json.dumps(role_brief.model_dump() if role_brief else {}, ensure_ascii=False)}. "
                     "These are role-level topics, not claims about candidate experience."),
        }
        source_map["J0"] = role_source
        book_sources: list[dict[str, Any]] = []
        resume_sources: list[dict[str, Any]] = []
        for prefix, hits, source_type, output in (
            ("B", book_hits, "BOOK", book_sources), ("R", resume_hits, "RESUME", resume_sources),
        ):
            for number, hit in enumerate(hits, start=1):
                source_id = f"{prefix}{number}"
                source = {
                    "source_id": source_id, "source_type": source_type,
                    "file_name": hit.get("file_name", ""), "book_name": hit.get("book_name"),
                    "resume_id": resume.id if source_type == "RESUME" else None,
                    "page_start": hit.get("page_start"), "page_end": hit.get("page_end"),
                    "text": self._redact(str(hit.get("text", ""))),
                }
                output.append(source)
        role_concepts = role_brief.prioritized_concepts if role_brief else []
        book_sources = filter_relevant_book_passages(
            book_sources, profile_data, session.job_role, role_concepts,
            core_concepts=role_brief.core_concepts if role_brief else (),
        )[:8]
        for source in [*book_sources, *resume_sources]:
            source_map[source["source_id"]] = source
        sources = [profile_source, role_source, *book_sources, *resume_sources]
        if len(sources) == 2 and not any(profile_data.values()):
            raise MissingGenerationContext("No relevant resume or book context was found. Add resume details before generating questions.")

        topic_plan = build_topic_plan(
            profile_data, session.job_role, session.interview_type, session.question_count,
            # Keep a bounded reserve for duplicate or unusable model outputs;
            # the provider-call cap below prevents exhausting every weak slot.
            book_sources, reserve_count=min(16, max(8, session.question_count)), role_concepts=role_concepts,
            role_responsibilities=role_brief.responsibilities if role_brief else (),
            role_quality_concerns=role_brief.quality_concerns if role_brief else (),
            core_role_concepts=role_brief.core_concepts if role_brief else (),
            adjacent_role_concepts=role_brief.adjacent_concepts if role_brief else (),
        )
        # Re-check each selected BOOK topic against the exact passages that
        # will be sent to the model. Try another retrieved passage supporting
        # the same concept before dropping an unsupported slot.
        topic_plan = _align_book_topic_evidence(topic_plan, book_sources)
        # Remove repeated planned concepts before any provider calls. Preserve
        # planner priority so the strongest role/evidence-backed slot wins.
        topic_plan = _deduplicate_topic_plan(topic_plan, rag)
        if len(topic_plan) < session.question_count:
            raise MissingGenerationContext(
                "The resume and selected role do not provide enough distinct topics for this question count. Add resume detail or choose a smaller interview."
            )
        topic_map = {topic.topic_id: topic for topic in topic_plan}

        retry_note = ""
        last_error: Exception | None = None
        drafts: list[QuestionDraft] = []
        abandoned_topic_ids: set[str] = set()
        topic_failure_counts: dict[str, int] = {}
        max_attempts = _generation_attempt_limit(
            self.retry_invalid_output, len(topic_plan), session.question_count,
            hard_technical=(session.interview_type == "Technical" and session.difficulty == "Hard"),
        )
        for _attempt in range(max_attempts):
            accepted_topic_ids = {item.topic_id for item in drafts}
            remaining_topics = [
                topic for topic in topic_plan
                if topic.topic_id not in accepted_topic_ids and topic.topic_id not in abandoned_topic_ids
            ]
            if (
                session.interview_type == "Technical" and session.difficulty == "Hard"
                and any(
                    topic.basis == "book" and topic_failure_counts.get(topic.topic_id, 0) > 0
                    for topic in topic_plan
                )
            ):
                # Once a Book claim fails its strict grounding/depth checks,
                # try role- and resume-backed alternatives before spending more
                # calls on other passages the model may not be able to use.
                remaining_topics.sort(key=lambda topic: topic.basis == "book")
            if not remaining_topics:
                break
            # Local models are much more reliable with one explicit topic slot
            # than with a large array whose topic IDs and citations must align.
            requested_topics = remaining_topics[:1]
            requested_count = len(requested_topics)
            allowed_source_ids = set(requested_topics[0].evidence_ids)
            topic_sources = [source for source in sources if source["source_id"] in allowed_source_ids]
            prompt = _build_prompt(session, profile_data, topic_sources, requested_count, requested_topics, retry_note)
            logger.info(
                "Interview generation started session_id=%s attempt=%d question_count=%d prompt_chars=%d",
                session.id, _attempt + 1, requested_count, len(prompt),
            )
            attempt_pk = tracker.start_attempt(_attempt + 1, requested_topics[0]) if tracker else None
            provider_started = perf_counter()
            try:
                raw = self.provider.generate(prompt)
            except Exception as provider_error:
                if tracker is not None and attempt_pk is not None:
                    tracker.finish_attempt(
                        attempt_pk,
                        rejection_categories=[provider_failure_category(provider_error)],
                        ollama_duration_ms=(perf_counter() - provider_started) * 1000,
                    )
                raise
            ollama_duration_ms = (perf_counter() - provider_started) * 1000
            attempt_rejections: list[str] = []
            attempt_hard_criteria: dict[str, Any] | None = None
            attempt_book_diagnostics: dict[str, Any] | None = None
            citation_validation_status = "not_checked"
            duplicate_count = 0
            accepted_this_attempt: list[QuestionDraft] = []
            try:
                payload = json.loads(raw)
                if not isinstance(payload, dict) or not isinstance(payload.get("questions"), list):
                    raise ValueError("Response must be an object containing a questions array.")
                raw_items = payload["questions"]
                # Models sometimes over-generate. Validate and persist exactly
                # the requested remainder without paying for another full call.
                if len(raw_items) > requested_count:
                    logger.warning(
                        "Model returned extra questions session_id=%s requested=%d received=%d; keeping the first requested set",
                        session.id, requested_count, len(raw_items),
                    )
                seen = [item.question for item in drafts]
                rejected_count = 0
                for question_index, raw_item in enumerate(raw_items[:requested_count], start=1):
                    topic_for_response = (
                        topic_map.get(raw_item.get("topic_id")) if isinstance(raw_item, dict) else None
                    )
                    hard_structure: dict[str, str] | None = None
                    if (session.interview_type == "Technical" and session.difficulty == "Hard"
                            and topic_for_response is not None and isinstance(raw_item, dict)):
                        try:
                            raw_item = _assemble_structured_hard_question(raw_item, topic_for_response)
                            hard_structure = {
                                name: str(raw_item[name])
                                for name in ("topic_focus", "scenario", "observation", "reasoning_action", "decision_check")
                            }
                            if topic_for_response.basis == "book":
                                hard_structure["evidence_claim"] = topic_for_response.evidence_claim or ""
                        except ValueError as structure_error:
                            rejected_count += 1
                            attempt_rejections.append("hard_structure_invalid")
                            logger.warning(
                                "Rejected generated question session_id=%s attempt=%d question_index=%d field=hard_structure reason=%s",
                                session.id, _attempt + 1, question_index,
                                "missing_or_mismatched_topic_focus" if "focus" in str(structure_error) else "missing_structure_field",
                            )
                            continue
                    if isinstance(raw_item, dict) and isinstance(raw_item.get("related_skill"), str):
                        # Some local models serialize JSON null as the literal
                        # string "null" despite the response schema.
                        if raw_item["related_skill"].strip().casefold() in {"null", "none", "n/a"}:
                            raw_item = {**raw_item, "related_skill": None}
                    if isinstance(raw_item, dict) and isinstance(raw_item.get("project_reference"), str):
                        if raw_item["project_reference"].strip().casefold() in {"null", "none", "n/a"}:
                            raw_item = {**raw_item, "project_reference": None}
                    try:
                        item = QuestionDraft.model_validate(raw_item)
                    except ValidationError as item_error:
                        rejected_count += 1
                        attempt_rejections.append("schema_validation")
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=%s reason=schema_validation",
                            session.id, _attempt + 1, question_index,
                            ".".join(str(part) for part in item_error.errors(include_input=False)[0].get("loc", ())) or "question",
                        )
                        continue
                    excluded_duplicate_terms = {
                        token for topic in topic_plan for value in (topic.project_reference or "", session.job_role)
                        for token in _normalize(value).split()
                    }
                    if _is_duplicate(item.question, seen, excluded_duplicate_terms) or _semantic_duplicate(item.question, seen, rag):
                        duplicate_count += 1
                        attempt_rejections.append("duplicate_generated_question")
                        continue
                    seen.append(item.question)
                    topic = topic_map.get(item.topic_id)
                    if (topic is None or item.topic_id not in {planned.topic_id for planned in requested_topics}
                            or item.topic_id in {saved.topic_id for saved in drafts} or item.topic_id in {saved.topic_id for saved in accepted_this_attempt}):
                        rejected_count += 1
                        attempt_rejections.append("topic_id_not_in_requested_plan")
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=topic_id reason=not_in_requested_plan",
                            session.id, _attempt + 1, question_index,
                        )
                        continue
                    if topic.basis == "book":
                        attempt_book_diagnostics = topic_relevance_diagnostic(topic, item.question)
                    hard_check: dict[str, Any] | None = None
                    if session.interview_type == "Technical" and session.difficulty == "Hard":
                        available_cited_text = " ".join(
                            source_map[source_id]["text"]
                            for source_id in item.evidence_ids if source_id in source_map
                        )
                        hard_check = _hard_technical_diagnostic(
                            item.question, topic, available_cited_text, hard_structure,
                        )
                        attempt_hard_criteria = {
                            key: hard_check[key]
                            for key in (
                                "reasoning_action", "scenario", "evidence", "decision_check",
                                "evidence_signal_count", "observation_term_count",
                                "observation_has_condition", "condition_relation_match",
                                "signal_condition_match",
                            )
                        }
                    if _INTERNAL_REFERENCE.search(item.question) or _INTERNAL_REFERENCE.search(item.relevance_explanation):
                        rejected_count += 1
                        attempt_rejections.append("internal_retrieval_reference")
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=user_visible_text reason=internal_retrieval_reference topic_id=%s",
                            session.id, _attempt + 1, question_index, topic.topic_id,
                        )
                        continue
                    if topic.basis in {"behavioral", "resume_behavioral"} and not _is_behavioral_question(item.question):
                        rejected_count += 1
                        attempt_rejections.append("behavioral_topic_not_behavioral_wording")
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=question reason=behavioral_topic_not_behavioral_wording topic_id=%s",
                            session.id, _attempt + 1, question_index, topic.topic_id,
                        )
                        continue
                    if session.interview_type == "HR":
                        if re.search(r"\b(?:RSA(?:-OAEP)?|cryptograph\w*|DBMS|database (?:schema|design)|encryption algorithm|API architecture)\b", item.question, re.I):
                            rejected_count += 1
                            attempt_rejections.append("technical_topic_in_hr")
                            logger.warning(
                                "Rejected generated question session_id=%s attempt=%d question_index=%d field=question reason=technical_topic_in_hr topic_id=%s",
                                session.id, _attempt + 1, question_index, topic.topic_id,
                            )
                            continue
                        if item.category != "Behavioral":
                            if _is_behavioral_question(item.question):
                                item.category = "Behavioral"
                            else:
                                rejected_count += 1
                                attempt_rejections.append("non_behavioral_question_in_hr")
                                logger.warning(
                                    "Rejected generated question session_id=%s attempt=%d question_index=%d field=category reason=non_behavioral_question_in_hr category=%s topic_id=%s",
                                    session.id, _attempt + 1, question_index, item.category, topic.topic_id,
                                )
                                continue
                    if session.interview_type == "Technical" and (
                        item.category == "Behavioral" or _is_behavioral_style_question(item.question)
                    ):
                        rejected_count += 1
                        attempt_rejections.append("behavioral_style_in_technical_interview")
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=question reason=behavioral_style_in_technical_interview category=%s topic_id=%s",
                            session.id, _attempt + 1, question_index, item.category, topic.topic_id,
                        )
                        continue
                    if session.interview_type == "Mixed" and (
                        (topic.basis in {"behavioral", "resume_behavioral"}) != (item.category == "Behavioral")
                    ):
                        if topic.basis in {"behavioral", "resume_behavioral"} and _is_behavioral_question(item.question):
                            item.category = "Behavioral"
                        else:
                            rejected_count += 1
                            attempt_rejections.append("category_does_not_match_mixed_plan")
                            logger.warning(
                                "Rejected generated question session_id=%s attempt=%d question_index=%d field=category reason=category_does_not_match_mixed_plan basis=%s category=%s",
                                session.id, _attempt + 1, question_index, topic.basis, item.category,
                            )
                            continue
                    if topic.basis in {"role", "book"}:
                        # These slots are conceptual, not candidate-skill claims.
                        # Never carry a model-inferred skill label into the UI.
                        if _PERSONAL_SKILL_CLAIM.search(item.question):
                            rejected_count += 1
                            attempt_rejections.append("personal_claim_without_resume_evidence")
                            logger.warning(
                                "Rejected generated question session_id=%s attempt=%d question_index=%d field=question reason=personal_claim_without_resume_evidence basis=%s",
                                session.id, _attempt + 1, question_index, topic.basis,
                            )
                            continue
                        item.related_skill = None
                    if topic.basis in {"behavioral", "resume_behavioral"}:
                        # The question may be grounded in work history, but an
                        # HR slot must not surface an inferred technical skill tag.
                        item.related_skill = None
                    if topic.basis == "project":
                        # The canonical project label is selected from P0 by the
                        # deterministic plan; do not trust a shortened or
                        # hallucinated model echo for this display field.
                        item.project_reference = topic.project_reference
                    if not set(item.evidence_ids).issubset(source_map):
                        rejected_count += 1
                        attempt_rejections.append("unknown_citation_source")
                        citation_validation_status = "failed"
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=evidence_ids reason=unknown_source",
                            session.id, _attempt + 1, question_index,
                        )
                        continue
                    cited_book_text = " ".join(
                        source_map[source_id]["text"]
                        for source_id in item.evidence_ids
                        if source_map[source_id]["source_type"] == "BOOK"
                    )
                    citation_validation_status = "in_progress"
                    relevance = topic_relevance_diagnostic(
                        topic, item.question, cited_book_text or None, hard_structure,
                    )
                    if topic.basis == "book":
                        attempt_book_diagnostics = relevance
                    if topic.basis == "resume_behavioral":
                        cited_resume_text = " ".join(
                            source_map[source_id]["text"]
                            for source_id in item.evidence_ids
                            if source_map[source_id]["source_type"] == "RESUME"
                        )
                        unsupported_scenario = unsupported_behavioral_scenario(
                            item.question, cited_resume_text,
                        )
                        if unsupported_scenario:
                            rejected_count += 1
                            attempt_rejections.append("unsupported_past_behavioral_scenario")
                            logger.warning(
                                "Rejected generated question session_id=%s attempt=%d question_index=%d field=question reason=unsupported_past_behavioral_scenario scenario_type=%s topic_id=%s",
                                session.id, _attempt + 1, question_index,
                                re.sub(r"[^a-z_]+", "_", unsupported_scenario.casefold()).strip("_"), topic.topic_id,
                            )
                            continue
                    if topic.basis == "project":
                        cited_resume_text = " ".join(
                            source_map[source_id]["text"]
                            for source_id in item.evidence_ids
                            if source_map[source_id]["source_type"] == "RESUME"
                        )
                        unsupported_claim = unsupported_project_implementation_claim(
                            item.question, cited_resume_text,
                        )
                        if unsupported_claim:
                            rejected_count += 1
                            attempt_rejections.append("unsupported_project_implementation_claim")
                            logger.warning(
                                "Rejected generated question session_id=%s attempt=%d question_index=%d field=question reason=unsupported_project_implementation_claim claim=%r topic_id=%s",
                                session.id, _attempt + 1, question_index, unsupported_claim, topic.topic_id,
                            )
                            continue
                    if not topic_is_relevant_to_question(
                        topic, item.question, cited_book_text or None, hard_structure,
                    ):
                        rejected_count += 1
                        book_reason = relevance.get("book_rejection_reason") if topic.basis == "book" else None
                        rejection_category = book_reason or "does_not_address_planned_topic"
                        attempt_rejections.append(rejection_category)
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=question reason=%s basis=%s topic_id=%s topic_term_matches=%d topic_term_count=%d experience_anchor_match=%s behavioral_wording=%s book_concept_supported=%s book_evidence_coverage=%s book_evidence_threshold=%s book_unsupported_reasoning_term_count=%s",
                            session.id, _attempt + 1, question_index, rejection_category, topic.basis, topic.topic_id,
                            relevance.get("topic_term_matches", 0), relevance.get("topic_term_count", 0),
                            relevance.get("experience_anchor_match", "n/a"), relevance.get("behavioral_wording", "n/a"),
                            relevance.get("book_concept_supported", "n/a"),
                            relevance.get("book_evidence_coverage", "n/a"),
                            relevance.get("book_evidence_threshold", "n/a"),
                            relevance.get("book_unsupported_reasoning_term_count", "n/a"),
                        )
                        continue
                    accepted_topics = [topic_map[draft.topic_id] for draft in drafts]
                    if _planned_topic_duplicate(topic, accepted_topics, rag):
                        duplicate_count += 1
                        attempt_rejections.append("duplicate_planned_topic")
                        logger.info(
                            "Skipped duplicate planned concept session_id=%s topic_id=%s",
                            session.id, topic.topic_id,
                        )
                        continue
                    if not set(item.evidence_ids).intersection(topic.evidence_ids):
                        rejected_count += 1
                        attempt_rejections.append("citation_does_not_support_planned_topic")
                        citation_validation_status = "failed"
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=evidence_ids reason=does_not_support_planned_topic topic_id=%s",
                            session.id, _attempt + 1, question_index, topic.topic_id,
                        )
                        continue
                    expected_fit = {"Easy": "basic", "Medium": "applied", "Hard": "advanced"}[session.difficulty]
                    if item.difficulty_fit != expected_fit:
                        rejected_count += 1
                        attempt_rejections.append("difficulty_fit_mismatch")
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=difficulty_fit expected=%s received=%s",
                            session.id, _attempt + 1, question_index, expected_fit, item.difficulty_fit,
                        )
                        continue
                    if session.interview_type == "Technical" and session.difficulty == "Hard":
                        cited_context_text = " ".join(
                            source_map[source_id]["text"] for source_id in item.evidence_ids
                        )
                        hard_check = _hard_technical_diagnostic(
                            item.question, topic, cited_context_text, hard_structure,
                        )
                        if not _is_advanced_technical_question(
                            item.question, topic, cited_context_text, hard_structure,
                        ):
                            rejected_count += 1
                            attempt_rejections.append("hard_question_lacks_technical_reasoning")
                            logger.warning(
                                "Rejected generated question session_id=%s attempt=%d question_index=%d field=question reason=hard_question_lacks_technical_reasoning topic_id=%s reasoning_action=%s scenario=%s evidence=%s decision_check=%s evidence_signal_count=%d observation_term_count=%d observation_has_condition=%s condition_relation_match=%s signal_condition_match=%s evidence_topic_anchor=%s evidence_cited_source_anchor=%s evidence_source_supports_topic=%s",
                                session.id, _attempt + 1, question_index, topic.topic_id,
                                hard_check["reasoning_action"], hard_check["scenario"],
                                hard_check["evidence"], hard_check["decision_check"],
                                hard_check["evidence_signal_count"], hard_check["observation_term_count"],
                                hard_check["observation_has_condition"], hard_check["condition_relation_match"],
                                hard_check["signal_condition_match"],
                                hard_check["evidence_topic_anchor"],
                                hard_check["evidence_cited_source_anchor"], hard_check["evidence_source_supports_topic"],
                            )
                            continue
                    if topic.basis == "book" and item.related_skill:
                        rejected_count += 1
                        attempt_rejections.append("book_topic_claimed_as_candidate_skill")
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=related_skill reason=book_topic_cannot_claim_candidate_skill",
                            session.id, _attempt + 1, question_index,
                        )
                        continue
                    role_book_coverage = any(
                        passage_explains_concept(topic.label, source["text"])
                        for source in book_sources
                    ) if topic.basis == "role" else False
                    if topic.basis == "role" and role_brief is not None and not role_book_coverage:
                        item.relevance_explanation = (
                            "No relevant indexed book passage was retrieved; based on selected-role analysis."
                        )
                    if topic.basis == "resume_skill" and (
                        not item.related_skill
                        or _normalize(item.related_skill) != _normalize(topic.related_skill or "")
                    ):
                        rejected_count += 1
                        attempt_rejections.append("does_not_match_resume_skill_topic")
                        citation_validation_status = "failed"
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=related_skill value=%r reason=does_not_match_resume_skill_topic topic_id=%s",
                            session.id, _attempt + 1, question_index, (item.related_skill or "")[:120], topic.topic_id,
                        )
                        continue
                    required_source_type = {"role": "ROLE", "behavioral": "RESUME", "resume_behavioral": "RESUME", "book": "BOOK"}.get(topic.basis)
                    if required_source_type and not any(source_map[source_id]["source_type"] == required_source_type for source_id in item.evidence_ids):
                        rejected_count += 1
                        attempt_rejections.append("wrong_source_for_topic_basis")
                        citation_validation_status = "failed"
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=evidence_ids reason=wrong_source_for_topic_basis basis=%s",
                            session.id, _attempt + 1, question_index, topic.basis,
                        )
                        continue
                    if len(set(item.evidence_ids)) != len(item.evidence_ids):
                        rejected_count += 1
                        attempt_rejections.append("duplicate_citation_reference")
                        citation_validation_status = "failed"
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=evidence_ids reason=duplicate_source_reference",
                            session.id, _attempt + 1, question_index,
                        )
                        continue
                    if item.related_skill and not self._resume_supported(item.related_skill, item.evidence_ids, source_map):
                        rejected_count += 1
                        attempt_rejections.append("resume_skill_not_supported_by_citations")
                        citation_validation_status = "failed"
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=related_skill value=%r evidence_ids=%s reason=not_supported_by_selected_resume",
                            session.id, _attempt + 1, question_index, item.related_skill[:120], item.evidence_ids,
                        )
                        continue
                    if item.project_reference and not self._resume_supported(item.project_reference, item.evidence_ids, source_map):
                        rejected_count += 1
                        attempt_rejections.append("project_reference_not_supported_by_citations")
                        citation_validation_status = "failed"
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=project_reference reason=not_supported_by_cited_evidence",
                            session.id, _attempt + 1, question_index,
                        )
                        continue
                    if topic.basis == "project" and (
                        not item.project_reference
                        or _normalize(item.project_reference) != _normalize(topic.project_reference or "")
                        or not self._resume_supported(topic.project_reference or "", item.evidence_ids, source_map)
                    ):
                        rejected_count += 1
                        attempt_rejections.append("project_slot_missing_grounded_reference")
                        citation_validation_status = "failed"
                        logger.warning(
                            "Rejected generated question session_id=%s attempt=%d question_index=%d field=project_reference reason=project_slot_missing_grounded_reference topic_id=%s",
                            session.id, _attempt + 1, question_index, topic.topic_id,
                        )
                        continue
                    citation_validation_status = "passed"
                    accepted_this_attempt.append(item)
                if not raw_items and not attempt_rejections:
                    attempt_rejections.append("empty_question_response")
                if tracker is not None and attempt_pk is not None:
                    tracker.finish_attempt(
                        attempt_pk,
                        accepted_count=len(accepted_this_attempt),
                        duplicate_count=duplicate_count,
                        rejection_categories=attempt_rejections,
                        hard_criteria=attempt_hard_criteria,
                        book_diagnostics=attempt_book_diagnostics,
                        citation_validation_status=citation_validation_status,
                        ollama_duration_ms=ollama_duration_ms,
                    )
                drafts.extend(accepted_this_attempt)
                if len(drafts) == session.question_count:
                    break
                failure_limit = 0
                if not accepted_this_attempt:
                    attempted_topic_id = requested_topics[0].topic_id
                    topic_failure_counts[attempted_topic_id] = topic_failure_counts.get(attempted_topic_id, 0) + 1
                    # Duplicate output is not repaired in place: accepted text
                    # is already in the prompt, so move on to a new topic.
                    duplicate_only = duplicate_count > 0 and rejected_count == 0
                    failure_limit = 1 if duplicate_only else _topic_failure_limit(
                        requested_topics[0], session.interview_type, session.difficulty,
                    )
                    if topic_failure_counts[attempted_topic_id] >= failure_limit:
                        if requested_topics[0].basis == "resume_behavioral":
                            fallback = self._resume_behavioral_fallback(
                                requested_topics[0], session, profile_data, source_map,
                            )
                            if fallback is None:
                                raise InvalidGeneratedQuestions(
                                    "The language model could not produce a behavioral question anchored to the selected resume's work experience, and no safe resume-grounded replacement could be formed. Please retry generation."
                                )
                            drafts.append(fallback)
                            logger.warning(
                                "Used exact-resume behavioral fallback session_id=%s topic_id=%s after_model_failures=%d",
                                session.id, attempted_topic_id, topic_failure_counts[attempted_topic_id],
                            )
                            retry_note = ""
                            continue
                        abandoned_topic_ids.add(attempted_topic_id)
                        logger.warning(
                            "Replacing repeatedly invalid topic session_id=%s topic_id=%s basis=%s failures=%d with an unused evidence-backed topic",
                            session.id, attempted_topic_id, requested_topics[0].basis,
                            topic_failure_counts[attempted_topic_id],
                        )
                remaining_count = session.question_count - len(drafts)
                logger.warning(
                    "Question set incomplete after a model response session_id=%s accepted=%d requested=%d duplicates_skipped=%d rejected=%d",
                    session.id, len(drafts), session.question_count, duplicate_count, rejected_count,
                )
                unfilled_after_response = [
                    topic for topic in topic_plan
                    if topic.topic_id not in {draft.topic_id for draft in drafts}
                    and topic.topic_id not in abandoned_topic_ids
                ]
                next_topic_label = unfilled_after_response[0].label if unfilled_after_response else "the next unfilled topic"
                retry_note = (
                    f"Generate exactly one question for the next unfilled topic slot: {next_topic_label}. "
                    f"Do not repeat or paraphrase any accepted question: "
                    f"{json.dumps([item.question for item in drafts], ensure_ascii=False)}. "
                    f"The previous response contained {duplicate_count} duplicate question(s); choose a distinct concept and follow the missing topic slot exactly."
                )
                failed_categories = list(dict.fromkeys(attempt_rejections))
                if (
                    session.interview_type == "Technical" and session.difficulty == "Hard"
                    and requested_topics[0].topic_id not in abandoned_topic_ids
                    and topic_failure_counts.get(requested_topics[0].topic_id, 0) < failure_limit
                ):
                    retry_note = (
                        f"REPAIR THE SAME PLANNED TOPIC ({requested_topics[0].label}) before replacing it. "
                        f"The prior draft failed validation categories: {', '.join(failed_categories) or 'incomplete_structure'}. "
                        "Keep the exact planned topic, provide a concrete technical condition, perform topic-specific analysis, "
                        "and state a technical decision/check. For BOOK topics, base the observation on the supplied evidence claim "
                        "and do not add unsupported technical facts. Correct the failed criterion; do not change the topic. "
                        + retry_note
                    )
                if rejected_count:
                    retry_note += (
                        f" The previous response also contained {rejected_count} unsupported or malformed question(s); "
                        "omit candidate-skill attribution unless the skill is explicitly present in the resume. "
                        "Book-only concepts may be asked as theory questions with related_skill set to null."
                    )
                    if requested_topics[0].basis == "resume_behavioral":
                        retry_note += (
                            f" For this HR resume-experience slot, include the exact documented phrase "
                            f"'{requested_topics[0].experience_anchor}' in a direct second-person reflective behavioral question. "
                            "Do not add any conflict, mistake, deadline, pressure, or feedback event unless the supplied work_experience states it. "
                            f"Connect its transferable behavior to a {session.job_role} interview without requiring the job title in the question. "
                            "Do not substitute a generic hypothetical."
                        )
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                if tracker is not None and attempt_pk is not None:
                    tracker.finish_attempt(
                        attempt_pk,
                        accepted_count=len(accepted_this_attempt),
                        duplicate_count=duplicate_count,
                        rejection_categories=[validation_failure_category(exc)],
                        hard_criteria=attempt_hard_criteria,
                        book_diagnostics=attempt_book_diagnostics,
                        citation_validation_status=citation_validation_status,
                        ollama_duration_ms=ollama_duration_ms,
                    )
                last_error = exc
                attempted_topic = requested_topics[0]
                topic_failure_counts[attempted_topic.topic_id] = topic_failure_counts.get(attempted_topic.topic_id, 0) + 1
                if isinstance(exc, ValidationError):
                    issue = ";".join(
                        f"{'.'.join(str(part) for part in error.get('loc', ()))}:{error.get('type', 'invalid')}"
                        for error in exc.errors(include_input=False)[:6]
                    )
                elif isinstance(exc, json.JSONDecodeError):
                    issue = "invalid_json_or_truncated_output; shorten values and return compact JSON"
                else:
                    issue = str(exc)[:160]
                logger.warning(
                    "Generated question response failed validation session_id=%s attempt=%d response_chars=%d issue=%s",
                    session.id, _attempt + 1, len(raw), issue,
                )
                failure_limit = _topic_failure_limit(
                    attempted_topic, session.interview_type, session.difficulty,
                )
                if topic_failure_counts[attempted_topic.topic_id] >= failure_limit:
                    abandoned_topic_ids.add(attempted_topic.topic_id)
                    logger.warning(
                        "Replacing invalid topic after bounded validation failure session_id=%s topic_id=%s basis=%s failures=%d",
                        session.id, attempted_topic.topic_id, attempted_topic.basis,
                        topic_failure_counts[attempted_topic.topic_id],
                    )
                retry_note = (
                    f"Previous response failed validation ({issue}). Generate exactly one valid, distinct replacement question now; "
                    f"{session.question_count - len(drafts)} question(s) remain in the full set. "
                    f"Do not repeat these already accepted questions: "
                    f"{json.dumps([item.question for item in drafts], ensure_ascii=False)}. "
                    "Use only source IDs supplied in evidence_sources."
                )
                if (
                    session.interview_type == "Technical" and session.difficulty == "Hard"
                    and attempted_topic.topic_id not in abandoned_topic_ids
                ):
                    retry_note = (
                        f"REPAIR THE SAME PLANNED TOPIC ({attempted_topic.label}) before replacing it. "
                        f"Correct this response/schema failure: {validation_failure_category(exc)}. "
                        "Return every required Hard Technical structure field, keep topic_focus exactly aligned, and preserve source grounding. "
                        + retry_note
                    )
        if len(drafts) != session.question_count:
            raise InvalidGeneratedQuestions(
                f"Generation stopped after validating {len(drafts)} of {session.question_count} requested questions. "
                "No questions were saved because the complete set must pass validation. "
                "Review the generation run diagnostics for the limiting evidence or validation reason before retrying."
            ) from last_error

        rows: list[InterviewQuestion] = []
        for position, draft in enumerate(drafts, start=1):
            refs = [source_map[source_id] for source_id in draft.evidence_ids]
            source_types = {item["source_type"] for item in refs}
            source_type = (
                next(iter(source_types)) if len(source_types) == 1
                else "BOTH" if source_types == {"BOOK", "RESUME"}
                else "MIXED"
            )
            supporting_sources = [
                {key: item.get(key) for key in (
                    "source_id", "source_type", "file_name", "book_name", "resume_id", "page_start", "page_end",
                )}
                for item in refs
            ]
            rows.append(InterviewQuestion(
                session_id=session.id,
                position=position,
                question_text=draft.question.strip(),
                difficulty=session.difficulty,
                category=draft.category,
                related_skill=draft.related_skill,
                project_reference=draft.project_reference,
                source_type=source_type,
                supporting_sources=supporting_sources,
                relevance_explanation=draft.relevance_explanation.strip(),
                generation_metadata={
                    "provider": self.provider.provider_name,
                    "model": self.provider.model_name,
                    "context_source_ids": draft.evidence_ids,
                    "topic_id": draft.topic_id,
                    "topic_label": topic_map[draft.topic_id].label,
                    "question_basis": topic_map[draft.topic_id].basis,
                    "difficulty_fit": draft.difficulty_fit,
                },
            ))
        try:
            db.add_all(rows)
            db.commit()
            for row in rows:
                db.refresh(row)
        except Exception:
            db.rollback()
            logger.exception("Could not persist generated interview questions for session %s", session.id)
            raise
        return rows

    @staticmethod
    def _supported(value: str, evidence_ids: list[str], source_map: dict[str, dict[str, Any]]) -> bool:
        target = value.casefold().strip()
        return bool(target) and any(target in source_map[key]["text"].casefold() for key in evidence_ids)

    @staticmethod
    def _resume_supported(value: str, evidence_ids: list[str], source_map: dict[str, dict[str, Any]]) -> bool:
        """A related_skill is a claim about the candidate, so only resume sources can establish it."""
        target = value.casefold().strip()
        resume_text = " ".join(
            source_map[key]["text"].casefold()
            for key in evidence_ids
            if source_map[key]["source_type"] == "RESUME"
        )
        if not target or not resume_text:
            return False
        if target in resume_text:
            return True
        # PDF extraction can separate a compound skill label with punctuation,
        # line wraps, or a section heading. Accept it only when every meaningful
        # token is still present in the cited selected-resume passages.
        tokens = [token for token in re.findall(r"[a-z0-9+#.]+", target) if len(token) > 1]
        return bool(tokens) and all(token in resume_text for token in tokens)

    @staticmethod
    def _redact(text: str) -> str:
        """Keep technical context while omitting common direct contact details."""
        text = _EMAIL_PATTERN.sub("[email omitted]", text)
        return _PHONE_PATTERN.sub("[phone omitted]", text)

    @staticmethod
    def _retrieval_query(
        session: InterviewSession, profile: dict[str, list[str]], role_brief: RoleBrief | None = None,
    ) -> str:
        if role_brief is not None:
            return f"Role: {session.job_role}. Technical concepts: {'; '.join(role_brief.technical_concepts)}"[:1600]
        experience = " ".join(profile.get("work_experience", [])[:2])
        return f"Behavioral interview and documented experience for {session.job_role}: {experience}"[:1200]
