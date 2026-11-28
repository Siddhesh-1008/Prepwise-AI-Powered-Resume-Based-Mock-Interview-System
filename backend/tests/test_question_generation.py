from collections.abc import Generator
import json
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.error import URLError
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import Session, sessionmaker

import app.main as main_module
from app.db.base import Base
from app.db.models.interview_question import InterviewQuestion
from app.db.models.interview_session import InterviewSession
from app.db.models.resume import Resume
from app.db.session import get_db
from app.integrations.text_generation import (
    OllamaProvider,
    ProviderTimeoutError,
    ProviderUnavailableError,
    _response_schema,
)
from app.routers.rag import get_rag_service
from app.services.question_generation import (
    QuestionGenerationService, unsupported_behavioral_scenario,
    unsupported_project_implementation_claim, _is_advanced_technical_question,
    _is_behavioral_style_question, _topic_failure_limit, _generation_attempt_limit,
    _hard_technical_diagnostic, _build_prompt, _deduplicate_topic_plan,
    _align_book_topic_evidence, _assemble_structured_hard_question,
)
from app.services.topic_planner import (
    QuestionTopic, topic_is_relevant_to_question, topic_relevance_diagnostic,
)
from app.services.role_analysis import RoleBrief, analyze_role, role_query_variants
from app.services.question_generation import _semantic_duplicate, _planned_topic_duplicate
from app.services.topic_planner import build_topic_plan, filter_relevant_book_passages


class FakeRag:
    def __init__(self, indexed: bool = True, empty: bool = False) -> None:
        self.indexed = indexed
        self.empty = empty
        self.indexed_ids: set[int] = set()
        self.resume_search_ids: list[int] = []
        self.profile_queries: list[tuple[int, str, str | None]] = []

    def has_resume_index(self, resume_id: int) -> bool:
        return self.indexed or resume_id in self.indexed_ids

    def index_resume(self, resume: Resume) -> dict:
        self.indexed_ids.add(resume.id)
        return {"resume_id": resume.id, "status": "indexed", "chunk_count": 1}

    def search_books_for_resume(self, query: str, profile: dict, top_k: int, job_role: str | None = None) -> list[dict]:
        self.profile_queries.append((profile.get("id", 0), query, job_role))
        if self.empty:
            return []
        return [{
            "source_type": "book", "file_name": "ml-book.pdf", "book_name": "ML Concepts",
            "page_start": 42, "page_end": 43,
            "text": (
                "Machine learning algorithms learn patterns from examples to make predictions. "
                "An attention mechanism assigns weights to input tokens so a model can emphasize "
                "the context most relevant to each output. Retrieval augmented generation combines "
                "retrieved documents with language model context to ground a response."
            ),
            "score": 0.72,
        }]

    def search_books_for_role(self, role: str, role_brief: RoleBrief, profile: dict, top_k: int) -> list[dict]:
        self.profile_queries.append((profile.get("id", 0), "; ".join(role_brief.technical_concepts), role))
        if self.empty:
            return []
        if role == "Data Analyst":
            return [{
                "source_type": "book", "file_name": "analytics-methods.pdf", "book_name": "Analytics Methods",
                "page_start": 42, "page_end": 43,
                "text": "Statistics summarize data distributions. Linear regression estimates relationships between variables and evaluates residual error. Data cleaning identifies missing values.",
                "score": 0.72,
            }]
        return [{
            "source_type": "book", "file_name": "ml-book.pdf", "book_name": "ML Concepts",
            "page_start": 42, "page_end": 43,
            "text": (
                "Machine learning algorithms learn patterns from examples to make predictions. "
                "An attention mechanism assigns weights to input tokens so a model can emphasize "
                "the context most relevant to each output. Retrieval augmented generation combines "
                "retrieved documents with language model context to ground a response."
            ),
            "score": 0.72,
        }]

    def search_resume(self, query: str, resume_id: int, top_k: int) -> list[dict]:
        self.resume_search_ids.append(resume_id)
        if self.empty:
            return []
        return [{
            "source_type": "resume", "file_name": f"resume-{resume_id}.pdf", "resume_id": resume_id,
            "page_start": None, "page_end": None,
            "text": (
                "Python project: Multi-agent research system using tool calling and retrieval augmented generation."
                if resume_id == 1 else "Java service implementation and deployment experience."
            ),
            "score": 0.8,
        }]


class FakeProvider:
    provider_name = "fake-test-provider"
    model_name = "deterministic-test-model"

    def __init__(self, mode: str = "valid") -> None:
        self.mode = mode
        self.prompts: list[str] = []
        self.generated_question_texts: list[str] = []
        self.last_question = ""
        self.project_topic_calls = 0

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.mode == "unavailable":
            raise ProviderUnavailableError("Local Ollama is not running.")
        if self.mode == "timeout":
            raise ProviderTimeoutError("Ollama timed out.")
        if prompt.startswith("ROLE_ANALYSIS_JSON"):
            selected_role = prompt.split("Selected role:", 1)[1].strip()
            if selected_role == "Python Developer":
                concepts = ["Python programming", "machine learning", "attention mechanisms", "retrieval augmented generation", "tool calling", "software testing", "data structures", "API design", "database access", "error handling", "testing strategies", "application reliability"]
            elif selected_role == "Forensic Accountant":
                concepts = ["forensic accounting", "financial statement analysis", "audit evidence", "fraud risk", "financial controls", "transaction tracing", "data integrity", "regulatory compliance", "evidence preservation", "case reporting"]
            elif selected_role == "Data Analyst":
                concepts = ["statistics", "SQL querying", "data analysis", "regression", "data quality", "data visualization", "machine learning", "Python", "data transformation", "sampling methods"]
            elif selected_role == "DevOps Engineer":
                concepts = ["Linux systems", "networking", "containerization", "Kubernetes orchestration", "CI/CD pipelines", "monitoring", "cloud infrastructure", "infrastructure as code", "security", "reliability engineering"]
            elif "ai" in selected_role.casefold() or "machine learning" in selected_role.casefold():
                concepts = ["machine learning", "few-shot prompting", "prompt engineering", "model evaluation", "neural networks", "training data", "retrieval augmented generation", "Python programming", "statistical validation", "data preparation", "model deployment", "embedding search"]
            else:
                concepts = [selected_role.lower(), "role-specific methods", "data quality", "professional standards", "project evaluation", "field methods", "evidence quality", "validation methods", "risk assessment", "workflow design"]
            core_count = 6 if selected_role in {"Data Analyst", "DevOps Engineer"} else 8
            core_concepts = concepts[:core_count]
            adjacent_concepts = concepts[core_count:core_count + 4]
            return json.dumps({"responsibilities": [f"perform work as {selected_role}", "communicate findings", "evaluate technical outputs", "maintain quality standards"], "technical_concepts": concepts, "core_concepts": core_concepts, "adjacent_concepts": adjacent_concepts, "quality_concerns": ["accuracy", "validation"]})
        if self.mode == "malformed":
            return "not-json"
        context = json.loads(prompt.split("Context JSON:\n", 1)[1])
        question_call = sum("Context JSON:\n" in value for value in self.prompts)
        structure_index = (question_call - 1) % 13
        count = context["configuration"]["question_count"]
        role = context["configuration"]["job_role"]
        difficulty = context["configuration"]["difficulty"]
        interview_type = context["configuration"]["interview_type"]
        topics = context["topic_plan"]
        if topics and topics[0]["basis"] == "project":
            self.project_topic_calls += 1
        fit = {"Easy": "basic", "Medium": "applied", "Hard": "advanced"}[difficulty]
        questions = []
        for index in range(count):
            topic = topics[index]
            basis = topic["basis"]
            if basis == "behavioral":
                text = f"Tell me about a time you demonstrated {topic['label']} in work relevant to {role}."
                category = "Behavioral"
            elif basis == "resume_behavioral":
                text = f"Tell me about your experience with {topic['label']}, and how it transfers to a {role} role."
                category = "Behavioral"
            elif basis == "project":
                aspect = topic["label"].split(":", 1)[1].split(";", 1)[0].strip()
                if interview_type == "HR":
                    text = f"How would you approach {aspect} for {topic['project_reference']} as a {role}?"
                    category = "Behavioral"
                else:
                    text = f"How would you assess the {aspect} of {topic['project_reference']} for a {role} role?"
                    category = "Project deep-dive"
            elif basis == "resume_skill":
                text = f"How does {topic['related_skill']} affect reliable implementation in a {role} role?"
                category = "Technical fundamentals"
            elif basis == "book":
                text = f"How does {topic['label']} work, according to the cited book passage?"
                category = "Role-specific conceptual"
            else:
                text = f"What should a {role} consider about {topic['label']}?"
                category = "Role-specific conceptual"
            if difficulty == "Hard" and interview_type == "Technical":
                if basis == "resume_skill":
                    text = f"How would you evaluate trade-offs when applying {topic['related_skill']} under data quality and performance constraints?"
                elif basis == "project":
                    text = f"How would you assess trade-offs in {topic['label']} under scale and failure constraints?"
                elif basis == "book":
                    text = f"How would you evaluate {topic['label']} when accounting for missing values and residual error?"
                else:
                    text = f"How would you evaluate trade-offs in {topic['label']} under changing data constraints?"
            if interview_type == "HR":
                category = "Behavioral"
            if self.mode == "duplicate-first" and question_call == 2:
                text = self.last_question
            questions.append({
                "question": text,
                "topic_id": topic["topic_id"],
                "difficulty_fit": fit,
                "category": category,
                "related_skill": topic["related_skill"],
                "project_reference": topic["project_reference"],
                "evidence_ids": topic["evidence_ids"],
                "relevance_explanation": f"It tests {topic['label'][:80]} in this interview.",
            })
            if difficulty == "Hard" and interview_type == "Technical":
                questions[-1].update({
                    "topic_focus": topic["label"],
                    "scenario": [
                        "a model is evaluated across two cohorts",
                        "a validation sample is divided into five segments",
                        "a predictor is monitored over successive time periods",
                        "a fitted model is tested on a held-out population",
                        "a classification threshold is applied to rare outcomes",
                        "a model is validated after a sampling change",
                        "a prediction system is compared across regions",
                        "an estimate is reviewed for missing observations",
                        "a classifier is assessed under a shifted prevalence",
                        "a forecast is tested during a noisy interval",
                        "a dataset is divided by acquisition source",
                        "a model is monitored after deployment",
                        "a validation result is compared with training results",
                    ][structure_index],
                    "observation": [
                        "prediction errors rise for one cohort",
                        "false negatives increase in one segment",
                        "feature distributions drift over time",
                        "residual spread widens in the held-out population",
                        "recall falls as the threshold increases",
                        "the observed class proportions differ from training",
                        "error rates are higher in one region",
                        "missing values cluster in a key variable",
                        "precision drops as prevalence declines",
                        "forecast residuals remain systematically positive",
                        "measurements vary by data source",
                        "latency increases while error rates stay stable",
                        "validation performance falls below training performance",
                    ][structure_index],
                    "reasoning_action": [
                        f"distinguish sampling variation from systematic error for {topic['label']}",
                        f"assess the impact of segment imbalance on {topic['label']}",
                        f"attribute the change to a cause in {topic['label']}",
                        f"interpret the residual pattern for {topic['label']}",
                        f"quantify the trade-off associated with {topic['label']}",
                        f"evaluate whether sampling shift explains {topic['label']}",
                        f"compare regional performance for {topic['label']}",
                        f"diagnose the effect of missingness on {topic['label']}",
                        f"estimate the precision recall trade-off for {topic['label']}",
                        f"interpret the residual direction for {topic['label']}",
                        f"separate source effects from noise in {topic['label']}",
                        f"weigh runtime constraints against {topic['label']}",
                        f"attribute the generalization gap in {topic['label']}",
                    ][structure_index],
                    "decision_check": [
                        "diagnostic would confirm the cause",
                        "metric would verify whether the gap is material",
                        "test would distinguish drift from noise",
                        "residual check would validate the interpretation",
                        "criterion would justify the threshold choice",
                        "comparison would confirm whether retraining is warranted",
                        "metric would measure the regional disparity",
                        "sensitivity test would determine the impact",
                        "validation curve would guide the threshold choice",
                        "test would confirm whether bias remains",
                        "control would verify whether the pattern persists",
                        "service metric would confirm the operational trade-off",
                        "held-out score would test the generalization claim",
                    ][structure_index],
                })
        if self.mode == "unsupported-skill-first" and question_call == 1:
            index = next(i for i, item in enumerate(questions) if topics[i]["basis"] == "resume_skill")
            questions[index]["related_skill"] = "Kubernetes"
        if self.mode == "unsupported-project-first" and topics[0]["basis"] == "project" and self.project_topic_calls == 1:
            questions[0]["project_reference"] = "UnlistedProject"
        if self.mode == "unsupported-project-detail" and topics[0]["basis"] == "project" and self.project_topic_calls <= 2:
            questions[0]["question"] = (
                "How does the implementation of a caching layer in the Multi-agent research system "
                "impact its performance under high traffic conditions?"
            )
        if self.mode == "role-claims-skill" and topics[0]["basis"] == "role":
            questions[0]["related_skill"] = "Machine Learning"
        if self.mode == "book-only-concept" and topics[0]["basis"] == "book":
            questions[0]["question"] = f"How does {topics[0]['label']} work according to the cited book passage?"
            questions[0]["related_skill"] = "null"
            questions[0]["project_reference"] = "null"
        if self.mode == "resume-later-skill" and questions[0].get("related_skill") == "Few-Shot Prompting":
            pass
        if self.mode == "fewer-first" and question_call == 1:
            questions.pop()
        if self.mode == "overcount":
            extra = dict(questions[-1])
            extra["question"] = "How would you extend the documented implementation with another measured safeguard?"
            questions.append(extra)
        if self.mode == "unknown-source" and question_call == 1:
            questions[0]["evidence_ids"] = ["B999"]
        if self.mode == "internal-reference" and question_call == 1:
            questions[0]["question"] = "Tell me how you would communicate a result, citing P0, to a stakeholder."
        if self.mode == "technical-behavioral-style" and question_call == 1 and interview_type == "Technical":
            questions[0]["question"] = (
                "How would you balance data-driven insights with stakeholder buy-in while collaborating with cross-functional teams?"
            )
            questions[0]["category"] = "Role-specific conceptual"
        if self.mode == "always-missing-resume-anchor" and topics[0]["basis"] == "resume_behavioral":
            questions[0]["question"] = "How would you handle competing priorities on a team?"
        if self.mode == "unsupported-resume-conflict" and topics[0]["basis"] == "resume_behavioral":
            questions[0]["question"] = (
                f"How did you resolve a disagreement while working with {topics[0]['experience_anchor']}?"
            )
        if self.mode == "missing-resume-anchor" and topics[0]["basis"] == "resume_behavioral" and question_call == 2:
            questions[0]["question"] = "How would you handle competing priorities on a team?"
        self.last_question = questions[0]["question"] if questions else self.last_question
        self.generated_question_texts.extend(item["question"] for item in questions)
        return json.dumps({"questions": questions})


def _question_prompts(provider: FakeProvider) -> list[str]:
    return [prompt for prompt in provider.prompts if "Context JSON:\n" in prompt]


@pytest.fixture
def phase5_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[TestClient, Path, int, int, FakeRag, FakeProvider], None, None]:
    db_path = tmp_path / "question-tests.sqlite3"
    engine = create_engine("sqlite:///" + db_path.as_posix(), connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    with Session(engine) as db:
        first = Resume(
            original_filename="candidate-one.pdf", storage_path=str(tmp_path / "one.pdf"),
            extracted_text="Python and machine learning project experience.",
            parsed_profile={
                "full_name": "Candidate One", "email": "candidate@example.test", "phone": "",
                "technical_skills": ["Python", "Machine Learning", "Few-Shot Prompting", "Prompt Engineering"], "programming_languages": ["Python"],
                "frameworks": [], "tools": ["Git"], "work_experience": [
                    "Data Analyst Intern | Example Analytics",
                    "Collaborated with a four-member team and presented findings to stakeholders.",
                ],
                "projects": ["Multi-agent research system using tool calling and retrieval augmented generation."],
                "education": [], "certifications": [], "domain_expertise": ["AI"],
            }, parsing_status="completed",
        )
        second = Resume(
            original_filename="candidate-two.pdf", storage_path=str(tmp_path / "two.pdf"),
            extracted_text="Java service development.",
            parsed_profile={"full_name": "Candidate Two", "programming_languages": ["Java"]}, parsing_status="completed",
        )
        db.add_all([first, second])
        db.commit()
        first_id, second_id = first.id, second.id

    def override_get_db() -> Generator[Session, None, None]:
        db = factory()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(main_module, "engine", engine)
    main_module.app.dependency_overrides[get_db] = override_get_db
    rag = FakeRag()
    provider = FakeProvider()
    monkeypatch.setattr(main_module.app.state, "question_generation_service", QuestionGenerationService(provider), raising=False)
    main_module.app.dependency_overrides[get_rag_service] = lambda: rag
    try:
        with TestClient(main_module.app) as client:
            first_session = client.post("/api/interview/sessions", json={
                "resume_id": first_id, "job_role": "Python Developer", "experience_level": "0–2 years",
                "interview_type": "Technical", "difficulty": "Medium", "question_count": 5,
            })
            second_session = client.post("/api/interview/sessions", json={
                "resume_id": second_id, "job_role": "Java Developer", "experience_level": "Fresher",
                "interview_type": "Technical", "difficulty": "Easy", "question_count": 5,
            })
            assert first_session.status_code == second_session.status_code == 201
            yield client, db_path, first_id, second_id, rag, provider
    finally:
        main_module.app.dependency_overrides.pop(get_db, None)
        main_module.app.dependency_overrides.pop(get_rag_service, None)
        engine.dispose()


def test_successful_generation_is_personalized_by_resume_project_role_and_difficulty(phase5_context):
    client, _, resume_id, _, rag, provider = phase5_context
    session_id = 1
    response = client.post(f"/api/interview/sessions/{session_id}/generate-questions")
    assert response.status_code == 200
    body = response.json()
    assert body["generated"] is True and len(body["questions"]) == 5
    assert "Python Developer" in provider.prompts[0]
    assert any("Multi-agent research system" in prompt for prompt in provider.prompts)
    assert "Python" in provider.prompts[0]
    assert "candidate@example.test" not in provider.prompts[0]
    assert rag.resume_search_ids == [resume_id]
    assert body["questions"][0]["difficulty"] == "Medium"
    assert any(question["project_reference"] == "Multi-agent research system" for question in body["questions"])
    question_prompt = next(prompt for prompt in provider.prompts if "Context JSON:\n" in prompt)
    first_context = json.loads(question_prompt.split("Context JSON:\n", 1)[1])
    assert len(first_context["topic_plan"]) == 1
    assert first_context["evidence_sources"][0]["source_id"] == first_context["topic_plan"][0]["evidence_ids"][0]


@pytest.mark.parametrize("difficulty", ["Easy", "Medium", "Hard"])
def test_selected_difficulty_is_applied_and_sent_to_provider(phase5_context, difficulty):
    client, _, _, _, rag, provider = phase5_context
    if difficulty == "Hard":
        # Isolate the structured Hard role path; strict BOOK-grounding has
        # separate tests with actual evidence-bearing passages below.
        rag.empty = True
    with Session(main_module.engine) as db:
        session = db.get(InterviewSession, 1)
        session.difficulty = difficulty
        db.commit()
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    assert all(question["difficulty"] == difficulty for question in response.json()["questions"])
    assert f'"difficulty": "{difficulty}"' in _question_prompts(provider)[0]


@pytest.mark.parametrize("count", [5, 10, 12, 15, 20])
def test_requested_question_count_is_returned_exactly(phase5_context, count):
    client, _, resume_id, _, _, _ = phase5_context
    # Session's API-supported count is persisted; create a dedicated session with count.
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Python Developer", "experience_level": "Fresher",
        "interview_type": "Technical", "difficulty": "Easy", "question_count": count,
    }).json()
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200
    assert len(response.json()["questions"]) == count


def test_project_and_role_specific_fields_are_returned(phase5_context):
    client, _, _, _, _, _ = phase5_context
    questions = client.post("/api/interview/sessions/1/generate-questions").json()["questions"]
    project = next(question for question in questions if question["project_reference"])
    assert project["project_reference"] == "Multi-agent research system"
    assert "Python Developer" in project["question_text"]


def test_book_and_resume_attribution_and_actual_page_citation(phase5_context):
    client, _, resume_id, _, _, _ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Python Developer", "experience_level": "Fresher",
        "interview_type": "Technical", "difficulty": "Medium", "question_count": 10,
    }).json()
    questions = client.post(f"/api/interview/sessions/{created['id']}/generate-questions").json()["questions"]
    book_question = next(question for question in questions if question["generation_metadata"]["question_basis"] == "book")
    resume_question = next(question for question in questions if question["generation_metadata"]["question_basis"] in {"resume_skill", "project"})
    book = next(source for source in book_question["supporting_sources"] if source["source_type"] == "BOOK")
    resume = next(source for source in resume_question["supporting_sources"] if source["source_type"] == "RESUME")
    assert book["file_name"] == "ml-book.pdf" and book["page_start"] == 42 and book["page_end"] == 43
    assert resume["resume_id"] == resume_id


def test_retrieval_uses_session_role_profile_and_only_associated_resume(phase5_context):
    client, _, first_id, second_id, rag, _ = phase5_context
    # Attempt to smuggle a different candidate ID in the body; endpoint uses the session association.
    response = client.post("/api/interview/sessions/1/generate-questions", json={"resume_id": second_id})
    assert response.status_code == 200
    assert rag.resume_search_ids == [first_id]
    assert rag.profile_queries[0][2] == "Python Developer"
    assert len(rag.profile_queries) == 1  # one batched role-first book retrieval, not a search per question


def test_missing_resume_index_is_refreshed_for_the_session_resume(phase5_context):
    client, _, resume_id, _, rag, _ = phase5_context
    rag.indexed = False
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    assert resume_id in rag.indexed_ids


def test_no_retrieved_vector_context_can_still_use_saved_profile_without_fake_citations(phase5_context):
    client, _, _, _, rag, _ = phase5_context
    rag.empty = True
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    assert all(question["source_type"] != "BOOK" for question in response.json()["questions"])
    assert all(all(source["source_type"] != "BOOK" for source in question["supporting_sources"]) for question in response.json()["questions"])


def test_unindexed_resume_profile_source_is_candidate_specific(phase5_context):
    client, _, resume_id, _, rag, _ = phase5_context
    rag.indexed = False
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    assert all(source["resume_id"] == resume_id for q in response.json()["questions"] for source in q["supporting_sources"] if source["source_type"] == "RESUME")


def test_duplicate_generation_returns_saved_questions_without_regenerating(phase5_context):
    client, _, _, _, _, provider = phase5_context
    first = client.post("/api/interview/sessions/1/generate-questions").json()
    second = client.post("/api/interview/sessions/1/generate-questions").json()
    assert first["generated"] is True and second["generated"] is False
    assert first["questions"] == second["questions"]
    assert len(provider.prompts) == 6


def test_near_duplicate_response_triggers_one_controlled_retry(phase5_context):
    client, _, _, _, _, provider = phase5_context
    provider.mode = "duplicate-first"
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200 and len(response.json()["questions"]) == 5
    assert len(provider.prompts) == 7
    prompts = _question_prompts(provider)
    retry_context = json.loads(prompts[1].split("Context JSON:\n", 1)[1])
    assert retry_context["configuration"]["question_count"] == 1
    assert "Do not repeat or paraphrase any accepted question" in prompts[1]


def test_fewer_than_requested_questions_triggers_retry(phase5_context):
    client, _, resume_id, _, _, provider = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Python Developer", "experience_level": "Fresher",
        "interview_type": "Technical", "difficulty": "Easy", "question_count": 10,
    }).json()
    provider.mode = "fewer-first"
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200 and len(response.json()["questions"]) == 10
    # The first planned BOOK topic returns an empty response. It is replaced
    # immediately instead of spending a second call retrying that same slot.
    assert len(provider.prompts) == 12


def test_overgenerated_questions_are_bounded_to_the_requested_count(phase5_context):
    client, *_ = phase5_context
    provider = FakeProvider("overcount")
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    assert len(response.json()["questions"]) == 5
    assert len(provider.prompts) == 6


def test_unknown_source_reference_rejects_only_that_question_and_is_replaced(phase5_context):
    client, _, _, _, _, provider = phase5_context
    provider.mode = "unknown-source"
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    assert len(response.json()["questions"]) == 5
    assert len(provider.prompts) == 7


def test_unsupported_resume_skill_rejects_only_that_question_and_recovers_missing_one(phase5_context, caplog):
    client, _, _, _, _, provider = phase5_context
    provider.mode = "unsupported-skill-first"
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    assert len(response.json()["questions"]) == 5
    assert len(provider.prompts) == 7
    prompts = _question_prompts(provider)
    retry_context = json.loads(prompts[1].split("Context JSON:\n", 1)[1])
    assert retry_context["configuration"]["question_count"] == 1
    assert "book-only concepts" in prompts[1]
    assert "field=related_skill value='Kubernetes'" in caplog.text
    assert all(q["related_skill"] != "Kubernetes" for q in response.json()["questions"])


def test_unsupported_project_reference_is_rejected_and_replaced(phase5_context, caplog):
    client, *_rest, provider = phase5_context
    provider.mode = "unsupported-project-first"
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    assert len(response.json()["questions"]) == 5
    assert len(provider.prompts) == 6
    assert all(question["project_reference"] != "UnlistedProject" for question in response.json()["questions"])
    assert any(question["project_reference"] == "Multi-agent research system" for question in response.json()["questions"])


def test_project_questions_reject_unlisted_implementation_details_and_recover(phase5_context, caplog):
    client, *_rest, provider = phase5_context
    provider.mode = "unsupported-project-detail"
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    questions = response.json()["questions"]
    assert len(questions) == 5
    assert provider.project_topic_calls == 2
    assert any("reason=unsupported_project_implementation_claim" in line for line in caplog.messages)
    assert any("Replacing repeatedly invalid topic" in line for line in caplog.messages)
    assert all("caching layer" not in question["question_text"].casefold() for question in questions)
    assert all(question["project_reference"] in {None, "Multi-agent research system"} for question in questions)


@pytest.mark.parametrize("question, expected", [
    ("How does your experience with Spring Boot's @Transactional annotation affect the architecture of MeshPay?", "Spring Boot's @Transactional annotation"),
    ("How does the implementation of a caching layer in MeshPay affect performance?", "caching layer"),
    ("How did you handle retries and circuit breakers in MeshPay?", "retries and circuit breakers"),
])
def test_project_claim_validator_flags_unlisted_features(question, expected):
    evidence = "MeshPay is a Java, Spring Boot offline payment routing system using REST APIs and H2."
    assert unsupported_project_implementation_claim(question, evidence) == expected


def test_project_claim_validator_accepts_resume_supported_technology():
    question = "How did you use Spring Boot in the MeshPay payment routing project?"
    evidence = "MeshPay is a Java, Spring Boot offline payment routing system."
    assert unsupported_project_implementation_claim(question, evidence) is None


def test_resume_behavioral_validator_rejects_unreported_past_events_but_allows_resume_facts():
    evidence = '{"work_experience": ["Collaborated with a six-member team", "Participated in code reviews with senior developers"]}'
    assert unsupported_behavioral_scenario(
        "How did you handle conflicting priorities and feedback in a six-member team?", evidence,
    ) == "conflicting"
    assert unsupported_behavioral_scenario(
        "How did you handle a mistake made by a team member in your six-member team?", evidence,
    ) == "mistake"
    assert unsupported_behavioral_scenario(
        "How did you handle conflicting opinions within the six-member team?", evidence,
    ) == "conflicting"
    assert unsupported_behavioral_scenario(
        "How did your work with the six-member team affect the project outcome?", evidence,
    ) == "outcome"
    assert unsupported_behavioral_scenario(
        "How did your participation in code reviews with senior developers shape your approach?", evidence,
    ) is None
    assert unsupported_behavioral_scenario(
        "If a teammate disagreed with an analysis, how would you resolve it?", evidence,
    ) is None
    topic = QuestionTopic(
        "resume_behavioral:data-analyst:1", "resume_behavioral",
        "six-member team collaboration relevant to Data Analyst", ("P0",),
        experience_anchor="six-member",
    )
    assert topic_is_relevant_to_question(
        topic, "What did working in a six-member team teach you about collaboration?",
    )


def test_role_fundamentals_do_not_receive_model_inferred_resume_skill_tags(phase5_context):
    client, _, resume_id, *_ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Python Developer", "experience_level": "Fresher",
        "interview_type": "Technical", "difficulty": "Easy", "question_count": 10,
    }).json()
    provider = FakeProvider("role-claims-skill")
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200
    role_question = next(q for q in response.json()["questions"] if q["generation_metadata"]["question_basis"] == "role")
    assert role_question["related_skill"] is None


def test_book_only_concept_is_allowed_without_candidate_skill_attribution(phase5_context):
    client, _, resume_id, *_ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Python Developer", "experience_level": "Fresher",
        "interview_type": "Technical", "difficulty": "Easy", "question_count": 10,
    }).json()
    provider = FakeProvider("book-only-concept")
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200
    book_question = next(q for q in response.json()["questions"] if q["generation_metadata"]["question_basis"] == "book")
    assert "according to the cited book passage" in book_question["question_text"].lower()
    assert book_question["related_skill"] is None
    assert book_question["source_type"] == "BOOK"
    assert book_question["supporting_sources"][0]["source_type"] == "BOOK"


def test_resume_supported_skill_can_be_attributed_to_candidate(phase5_context):
    client, *_ = phase5_context
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    attributed = next(q for q in response.json()["questions"] if q["related_skill"] == "Python")
    assert any(source["source_type"] == "RESUME" for source in attributed["supporting_sources"])


def test_resume_skill_beyond_first_few_entries_remains_supported_in_context(phase5_context):
    client, _, resume_id, *_ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "AI/ML Engineer", "experience_level": "Fresher",
        "interview_type": "Technical", "difficulty": "Easy", "question_count": 15,
    }).json()
    provider = FakeProvider("resume-later-skill")
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200
    attributed = next(q for q in response.json()["questions"] if q["related_skill"] == "Few-Shot Prompting")
    assert any(source["source_id"] == "P0" for source in attributed["supporting_sources"])
    skill_prompt = next(prompt for prompt in provider.prompts if "Few-Shot Prompting" in prompt)
    context = json.loads(skill_prompt.split("Context JSON:\n", 1)[1])
    assert any("Few-Shot Prompting" in values for values in context["candidate_profile"].values())


def test_compound_skill_label_can_be_verified_from_cited_resume_tokens():
    source_map = {
        "R2": {"source_type": "RESUME", "text": "Generative AI and LLM Development"},
        "R3": {"source_type": "RESUME", "text": "LLM Function Calling"},
        "B1": {"source_type": "BOOK", "text": "LLM Function Calling"},
    }
    assert QuestionGenerationService._resume_supported(
        "LLM Development: LLM Function Calling", ["R2", "R3"], source_map,
    )
    assert not QuestionGenerationService._resume_supported(
        "Kubernetes", ["R2", "R3", "B1"], source_map,
    )


def test_malformed_llm_json_is_retried_then_reported(phase5_context):
    client, _, _, _, _, provider = phase5_context
    provider.mode = "malformed"
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 502
    # Behavioral-only responsibility/quality items are no longer admitted
    # into Technical role topics, so the bounded candidate pool is one slot
    # smaller than before.
    assert len(provider.prompts) == 16  # role analysis + 15 bounded question attempts
    saved = client.get("/api/interview/sessions/1/questions").json()
    assert saved["generated"] is False
    assert saved["questions"] == []


def test_invalid_session_id_is_404_for_generation_and_questions(phase5_context):
    client, *_ = phase5_context
    assert client.post("/api/interview/sessions/99999/generate-questions").status_code == 404
    assert client.get("/api/interview/sessions/99999/questions").status_code == 404


def test_missing_associated_resume_is_reported(phase5_context):
    client, _, resume_id, _, _, _ = phase5_context
    with Session(main_module.engine) as db:
        db.execute(delete(Resume).where(Resume.id == resume_id))
        db.commit()
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 404


def test_questions_persist_to_sqlite_and_get_endpoint_reloads_them(phase5_context):
    client, db_path, _, _, _, _ = phase5_context
    generated = client.post("/api/interview/sessions/1/generate-questions").json()["questions"]
    loaded = client.get("/api/interview/sessions/1/questions").json()["questions"]
    assert loaded == generated
    reopened = create_engine("sqlite:///" + db_path.as_posix(), connect_args={"check_same_thread": False})
    try:
        with Session(reopened) as db:
            saved = db.query(InterviewQuestion).filter_by(session_id=1).all()
            assert len(saved) == 5
            assert saved[0].supporting_sources
    finally:
        reopened.dispose()


def test_empty_resume_profile_and_text_returns_actionable_context_error(phase5_context):
    client, _, resume_id, _, _, provider = phase5_context
    with Session(main_module.engine) as db:
        resume = db.get(Resume, resume_id)
        resume.parsed_profile = {"full_name": "", "email": "", "phone": ""}
        resume.extracted_text = ""
        db.commit()
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 422
    assert "no usable text" in response.json()["detail"]
    assert not provider.prompts


def test_missing_llm_configuration_is_actionable(phase5_context, monkeypatch):
    client, *_ = phase5_context
    main_module.app.state.question_generation_service = None
    from app.routers import interview as interview_router_module
    monkeypatch.setattr(interview_router_module, "get_settings", lambda: SimpleNamespace(llm_provider="remote"))
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 503
    assert "LLM_PROVIDER=ollama" in response.json()["detail"]


def test_unavailable_local_llm_is_not_replaced_by_static_questions(phase5_context):
    client, *_ = phase5_context
    main_module.app.state.question_generation_service = QuestionGenerationService(FakeProvider("unavailable"))
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 503
    assert "not running" in response.json()["detail"]
    assert response.json().get("questions") is None


def test_llm_timeout_returns_gateway_timeout(phase5_context):
    client, *_ = phase5_context
    main_module.app.state.question_generation_service = QuestionGenerationService(FakeProvider("timeout"))
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 504
    assert "timed out" in response.json()["detail"]


def test_ollama_provider_reports_service_unavailable_without_downloading_models():
    provider = OllamaProvider("http://127.0.0.1:11434", "test-model", timeout_seconds=1, retries=1)
    with patch("app.integrations.text_generation.urlopen", side_effect=URLError("refused")):
        with pytest.raises(ProviderUnavailableError, match="local Ollama service is unavailable"):
            provider.generate("{}")


def test_ollama_wrapped_socket_timeout_is_reported_as_timeout():
    provider = OllamaProvider("http://127.0.0.1:11434", "test-model", timeout_seconds=1, retries=0)
    with patch("app.integrations.text_generation.urlopen", side_effect=URLError(TimeoutError("timed out"))):
        with pytest.raises(ProviderTimeoutError, match="did not respond within 1 seconds"):
            provider.generate("{}")


def test_ollama_provider_uses_count_constrained_json_schema():
    provider = OllamaProvider("http://ollama.test", "test-model", timeout_seconds=1, retries=0)
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps({"message": {"content": "{}"}}).encode()
    prompt = 'Context JSON:\n{"configuration":{"question_count":7,"difficulty":"Hard","interview_type":"Technical"},"topic_plan":[{"topic_id":"t1","label":"regression"}],"evidence_sources":[{"source_id":"P0"},{"source_id":"B1"}]}'
    with patch("app.integrations.text_generation.urlopen", return_value=response) as urlopen_mock:
        provider.generate(prompt)
    body = json.loads(urlopen_mock.call_args.args[0].data)
    schema = body["format"]
    assert schema["properties"]["questions"]["minItems"] == 7
    assert schema["properties"]["questions"]["maxItems"] == 7
    assert schema["properties"]["questions"]["items"]["additionalProperties"] is False
    assert schema["properties"]["questions"]["items"]["properties"]["evidence_ids"]["items"]["enum"] == ["P0", "B1"]
    assert schema["properties"]["questions"]["items"]["properties"]["topic_id"]["enum"] == ["t1"]
    assert schema["properties"]["questions"]["items"]["properties"]["difficulty_fit"]["enum"] == ["advanced"]
    assert schema["properties"]["questions"]["items"]["properties"]["topic_focus"]["enum"] == ["regression"]
    assert {"scenario", "observation", "reasoning_action", "decision_check"}.issubset(
        schema["properties"]["questions"]["items"]["required"]
    )
    assert body["options"]["num_predict"] == 1260
    assert body["options"]["temperature"] == 0.4


def test_ollama_role_analysis_uses_role_brief_schema_instead_of_unconstrained_json():
    schema = _response_schema("ROLE_ANALYSIS_JSON\nAnalyze Data Scientist")
    assert schema["type"] == "object"
    assert schema["required"] == ["responsibilities", "core_concepts", "adjacent_concepts", "quality_concerns"]
    assert schema["properties"]["responsibilities"]["minItems"] == 4
    assert schema["properties"]["core_concepts"]["minItems"] == 5
    assert schema["properties"]["core_concepts"]["maxItems"] == 8
    assert schema["properties"]["adjacent_concepts"]["maxItems"] == 4
    assert schema["properties"]["quality_concerns"]["minItems"] == 2
    assert schema["additionalProperties"] is False


def test_ollama_provider_uses_lower_temperature_for_single_topic_replacements():
    provider = OllamaProvider("http://ollama.test", "test-model", timeout_seconds=1, retries=0)
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps({"message": {"content": "{}"}}).encode()
    prompt = 'Context JSON:\n{"configuration":{"question_count":1,"difficulty":"Easy"},"topic_plan":[{"topic_id":"t1"}],"evidence_sources":[{"source_id":"P0"}]}'
    with patch("app.integrations.text_generation.urlopen", return_value=response) as urlopen_mock:
        provider.generate(prompt)
    body = json.loads(urlopen_mock.call_args.args[0].data)
    assert body["options"]["temperature"] == 0.2


def test_ollama_single_topic_call_respects_configured_timeout():
    provider = OllamaProvider("http://ollama.test", "test-model", timeout_seconds=120, retries=0)
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps({"message": {"content": "{}"}}).encode()
    prompt = 'Context JSON:\n{"configuration":{"question_count":1},"topic_plan":[{"topic_id":"t1"}]}'
    with patch("app.integrations.text_generation.urlopen", return_value=response) as urlopen_mock:
        provider.generate(prompt)
    assert urlopen_mock.call_args.kwargs["timeout"] == 120


def test_selected_session_resume_is_the_only_source_for_second_candidate(phase5_context):
    client, _, first_id, second_id, rag, provider = phase5_context
    second_session = client.post("/api/interview/sessions", json={
        "resume_id": second_id, "job_role": "Java Developer", "experience_level": "Fresher",
        "interview_type": "Technical", "difficulty": "Easy", "question_count": 5,
    }).json()
    response = client.post(f"/api/interview/sessions/{second_session['id']}/generate-questions")
    assert response.status_code == 200
    assert rag.resume_search_ids[-1] == second_id and rag.resume_search_ids[-1] != first_id
    assert any("Java" in prompt for prompt in provider.prompts)
    assert all("Multi-agent research system" not in prompt for prompt in provider.prompts)


@pytest.mark.parametrize(
    "interview_type,role",
    [("HR", "Data Analyst"), ("Technical", "Data Analyst"), ("Mixed", "Data Analyst")],
)
def test_interview_type_enforces_question_mode_and_role(phase5_context, interview_type, role):
    client, _, resume_id, *_ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": role, "experience_level": "2–5 years",
        "interview_type": interview_type, "difficulty": "Medium", "question_count": 5,
    }).json()
    provider = FakeProvider()
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200, response.text
    questions = response.json()["questions"]
    assert len(questions) == 5
    categories = [item["category"] for item in questions]
    if interview_type == "HR":
        assert categories == ["Behavioral"] * 5
        assert all(item["generation_metadata"]["question_basis"] in {"behavioral", "resume_behavioral"} for item in questions)
        assert sum(item["generation_metadata"]["question_basis"] == "resume_behavioral" for item in questions) == 1
        assert not any(token in item["question_text"].casefold() for item in questions for token in ("rsa-oaep", "cryptography", "dbms implementation"))
        assert "education" not in " ".join(item["question_text"] for item in questions).casefold()
    elif interview_type == "Technical":
        assert all(category != "Behavioral" for category in categories)
    else:
        assert 2 <= categories.count("Behavioral") <= 3
        assert 2 <= sum(category != "Behavioral" for category in categories) <= 3
        source_types = {
            source["source_type"]
            for item in questions for source in item["supporting_sources"]
        }
        assert {"BOOK", "RESUME"}.issubset(source_types)


def test_hr_prompt_names_role_level_and_excludes_technical_inventory(phase5_context):
    client, _, resume_id, _, rag, _ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Data Analyst", "experience_level": "2–5 years",
        "interview_type": "HR", "difficulty": "Medium", "question_count": 5,
    }).json()
    provider = FakeProvider()
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200
    assert all("citing P0" not in item["question_text"] for item in response.json()["questions"])
    assert all('"interview_type": "HR"' in prompt for prompt in provider.prompts)
    assert all('"technical_skills": ["Python"' in prompt for prompt in provider.prompts)
    assert all("Multi-agent research system" in prompt for prompt in provider.prompts)
    assert all("RSA-OAEP" not in prompt for prompt in provider.prompts)
    assert rag.profile_queries == []


def test_hr_includes_a_resume_anchored_work_experience_question(phase5_context):
    client, _, resume_id, *_ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Data Analyst", "experience_level": "2–5 years",
        "interview_type": "HR", "difficulty": "Medium", "question_count": 5,
    }).json()
    provider = FakeProvider("missing-resume-anchor")
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200
    questions = response.json()["questions"]
    experience_questions = [item for item in questions if item["generation_metadata"]["question_basis"] == "resume_behavioral"]
    assert len(experience_questions) == 1
    assert "four-member" in experience_questions[0]["question_text"].casefold()
    assert "data analyst" in experience_questions[0]["question_text"].casefold()
    assert experience_questions[0]["supporting_sources"][0]["source_type"] == "RESUME"


@pytest.mark.parametrize("provider_mode", ["always-missing-resume-anchor", "unsupported-resume-conflict"])
def test_hr_uses_exact_resume_grounded_fallback_when_model_never_returns_anchor(phase5_context, provider_mode):
    client, _, resume_id, *_ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Data Analyst", "experience_level": "2–5 years",
        "interview_type": "HR", "difficulty": "Medium", "question_count": 5,
    }).json()
    provider = FakeProvider(provider_mode)
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200, response.text
    questions = response.json()["questions"]
    experience_questions = [item for item in questions if item["generation_metadata"]["question_basis"] == "resume_behavioral"]
    assert len(experience_questions) == 1
    question = experience_questions[0]
    assert "four-member team" in question["question_text"].casefold()
    assert "what did you learn" in question["question_text"].casefold()
    assert "conflict" not in question["question_text"].casefold()
    assert question["supporting_sources"][0]["source_type"] == "RESUME"
    assert "could not produce a behavioral question anchored" not in response.text
    assert len(provider.prompts) >= 4
    saved = client.get(f"/api/interview/sessions/{created['id']}/questions").json()
    assert len(saved["questions"]) == 5


def test_internal_retrieval_reference_in_question_is_rejected_and_recovered(phase5_context, caplog):
    client, _, resume_id, *_ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Data Analyst", "experience_level": "2–5 years",
        "interview_type": "HR", "difficulty": "Medium", "question_count": 5,
    }).json()
    provider = FakeProvider("internal-reference")
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200 and len(response.json()["questions"]) == 5
    assert all("p0" not in item["question_text"].casefold() for item in response.json()["questions"])
    assert any("reason=internal_retrieval_reference" in line for line in caplog.messages)


@pytest.mark.parametrize("role,concepts", [
    ("Forensic Accountant", ["audit evidence", "financial statement analysis", "fraud risk", "forensic accounting", "financial controls"]),
    ("Marine Ecologist", ["population sampling", "marine ecosystems", "species distribution", "field survey design", "environmental impact"]),
])
def test_dynamic_role_analysis_supports_unmapped_roles(role, concepts):
    class RoleProvider:
        provider_name = "test"
        model_name = "deterministic"

        def generate(self, prompt):
            assert prompt.startswith("ROLE_ANALYSIS_JSON")
            return json.dumps({"responsibilities": ["analyze evidence", "communicate findings", "evaluate technical outputs", "maintain quality standards"], "technical_concepts": concepts, "quality_concerns": ["accuracy", "validation"]})

    brief = analyze_role(RoleProvider(), role)
    assert brief.technical_concepts == concepts
    queries = role_query_variants(role, brief)
    assert queries[0] == f"Technical explanation of {concepts[0]} for a {role}"
    assert all(role in query for query in queries)


def test_role_analysis_retains_explicit_core_and_adjacent_concepts():
    class PriorityProvider:
        provider_name = "test"
        model_name = "deterministic"

        def generate(self, _prompt):
            return json.dumps({
                "responsibilities": ["analyze data", "validate findings", "build reports", "communicate results"],
                "core_concepts": ["SQL querying", "statistical analysis", "regression", "data quality", "data visualization"],
                "adjacent_concepts": ["machine learning", "Python"],
                "quality_concerns": ["accuracy", "reliability"],
            })

    brief = analyze_role(PriorityProvider(), "Data Analyst")
    assert brief.core_concepts == ["SQL querying", "statistical analysis", "regression", "data quality", "data visualization"]
    assert brief.adjacent_concepts == ["machine learning", "Python"]
    assert brief.prioritized_concepts[:5] == brief.core_concepts


def test_session36_data_scientist_hard_technical_config_recovers_invalid_role_analysis(phase5_context, caplog):
    client, _, resume_id, _, rag, _ = phase5_context
    rag.empty = True
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Data Scientist", "experience_level": "5+ years",
        "interview_type": "Technical", "difficulty": "Hard", "question_count": 5,
    })

    class RoleSchemaRecoveryProvider(FakeProvider):
        def __init__(self):
            super().__init__()
            self.role_calls = 0

        def generate(self, prompt):
            if prompt.startswith("ROLE_ANALYSIS_JSON"):
                self.prompts.append(prompt)
                self.role_calls += 1
                if self.role_calls == 1:
                    # Reproduce the schema failure hidden by the old generic
                    # error message: required arrays are undersized.
                    return json.dumps({
                        "responsibilities": ["analyze data"],
                        "core_concepts": ["statistics"],
                        "adjacent_concepts": [],
                        "quality_concerns": ["accuracy"],
                    })
                return json.dumps({
                    "responsibilities": ["analyze data", "evaluate evidence", "build models", "interpret findings"],
                    "core_concepts": ["statistics", "probability", "regression", "feature engineering", "model evaluation"],
                    "adjacent_concepts": ["deep learning"],
                    "quality_concerns": ["validity", "reliability"],
                })
            self.prompts.append(prompt)
            context = json.loads(prompt.split("Context JSON:\n", 1)[1])
            topic = context["topic_plan"][0]
            question_index = sum("Context JSON:\n" in item for item in self.prompts) - 1
            factor_pairs = [
                "sample size and measurement error",
                "distribution shift and false negatives",
                "class imbalance and recall",
                "residual error and outliers",
                "probability calibration and threshold choice",
            ]
            factor = factor_pairs[question_index % len(factor_pairs)]
            templates = [
                    f"Given {topic['label']} under {factor} conflict, how should it be assessed, and what evidence would justify the model choice?",
                    f"When {topic['label']} changes with {factor}, which diagnostic would reveal whether the estimate remains reliable?",
                    f"Observed {topic['label']} under {factor} diverges; how can you distinguish its effect from sampling noise, then verify the conclusion?",
                    f"With {topic['label']} and {factor} in conflict, what test would determine whether it remains valid across evaluation conditions?",
                    f"If {topic['label']} shifts across cohorts with {factor}, how would you quantify the consequence and choose a corrective action?",
            ]
            question = templates[question_index % len(templates)]
            return json.dumps({"questions": [{
                "question": question, "topic_id": topic["topic_id"], "difficulty_fit": "advanced",
                "topic_focus": topic["label"],
                    "scenario": f"a model is evaluated with {factor}",
                    "observation": f"measured {factor} differs across two cohorts",
                    "reasoning_action": f"distinguish the effect of {factor} for {topic['label']}",
                    "decision_check": f"diagnostic would confirm the effect of {factor}",
                "category": "Role-specific conceptual", "related_skill": None,
                "project_reference": None, "evidence_ids": topic["evidence_ids"],
                "relevance_explanation": "Evaluates evidence and technical trade-offs.",
            }]})

    provider = RoleSchemaRecoveryProvider()
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created.json()['id']}/generate-questions")
    assert response.status_code == 200, response.text
    assert len(response.json()["questions"]) == 5
    assert provider.role_calls == 2
    assert "issue=core_concepts,quality_concerns,responsibilities" in caplog.text


@pytest.mark.parametrize("role,core,adjacent", [
    ("Data Scientist", ["statistics", "probability", "exploratory data analysis", "feature engineering", "regression"], ["deep learning", "NLP"]),
    ("Data Analyst", ["SQL querying", "statistics", "regression", "data analysis", "data quality"], ["machine learning", "Python"]),
    ("DevOps Engineer", ["Linux systems", "networking", "containerization", "Kubernetes", "CI/CD"], ["machine learning", "SQL"]),
    ("AI/ML Engineer", ["machine learning", "model evaluation", "deep learning", "training data", "statistics"], ["Kubernetes", "SQL"]),
])
def test_role_priority_keeps_core_concepts_ahead_of_adjacent_resume_skills(role, core, adjacent):
    from app.services.role_analysis import RoleBrief

    brief = RoleBrief(
        responsibilities=["analyze inputs", "build workflows", "evaluate outputs", "maintain quality"],
        technical_concepts=[*core, *adjacent], core_concepts=core, adjacent_concepts=adjacent,
        quality_concerns=["accuracy", "reliability"],
    )
    queries = role_query_variants(role, brief)
    assert queries[:len(core)] == [f"Technical explanation of {concept} for a {role}" for concept in core]
    profile = {
        "technical_skills": ["Machine Learning", "Kubernetes", "SQL"],
        "programming_languages": [], "frameworks": [], "tools": [], "projects": [],
    }
    plan = build_topic_plan(
        profile, role, "Technical", 5, [], role_concepts=brief.prioritized_concepts,
        core_role_concepts=core, adjacent_role_concepts=adjacent,
        role_responsibilities=brief.responsibilities,
    )
    planned_skill_labels = {topic.label.casefold() for topic in plan if topic.basis == "resume_skill"}
    adjacent_resume_skills = {skill.casefold() for skill in profile["technical_skills"]} & {item.casefold() for item in adjacent}
    assert not planned_skill_labels.intersection(adjacent_resume_skills)
    assert any(topic.label.casefold() in {item.casefold() for item in core} for topic in plan if topic.basis == "role")


@pytest.mark.parametrize("role", ["Data Analyst", "DevOps Engineer", "AI/ML Engineer"])
def test_technical_mode_regression_roles_emit_nonbehavioral_hard_questions(phase5_context, role):
    client, _, resume_id, _, rag, _ = phase5_context
    rag.empty = True
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": role, "experience_level": "5+ years",
        "interview_type": "Technical", "difficulty": "Hard", "question_count": 5,
    }).json()
    provider = FakeProvider()
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200, response.text
    questions = response.json()["questions"]
    assert len(questions) == 5
    assert all(item["category"] != "Behavioral" for item in questions)
    assert all(not _is_behavioral_style_question(item["question_text"]) for item in questions)
    assert all(_is_advanced_technical_question(item["question_text"]) for item in questions)


def test_technical_mode_rejects_behavioral_stakeholder_question_despite_technical_category(phase5_context):
    client, _, resume_id, *_ = phase5_context
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Data Analyst", "experience_level": "5+ years",
        "interview_type": "Technical", "difficulty": "Medium", "question_count": 5,
    }).json()
    provider = FakeProvider("technical-behavioral-style")
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200, response.text
    assert all(not _is_behavioral_style_question(item["question_text"]) for item in response.json()["questions"])
    assert any("stakeholder buy-in" in question for question in provider.generated_question_texts)


def test_hard_technical_quality_requires_reasoning_and_a_technical_constraint():
    assert _is_advanced_technical_question(
        "How would you compare regression models under missing data and justify the assumptions?"
    )
    assert _is_advanced_technical_question(
        "How would you evaluate trade-offs in Kubernetes scaling under resource constraints, and what metric validates your choice?"
    )
    assert _is_advanced_technical_question(
        "Given validation results shift across cohorts, diagnose whether sampling or target definition explains subgroup error patterns, then justify a change to evaluation."
    )
    assert _is_advanced_technical_question(
        "Validation errors cluster in sparse cohorts while overall accuracy holds; what diagnostic would distinguish drift from label noise, and what result would change calibration?"
    )
    assert _is_advanced_technical_question(
        "With missing labels and skewed samples, which estimate remains defensible, and what diagnostic would falsify that interpretation?"
    )
    assert _is_advanced_technical_question(
        "Given feature distributions shift across production regions, how would you assess calibration and what consequence follows for deployment thresholds?"
    )
    assert _is_advanced_technical_question(
        "When residuals fan out with larger predictions, how would you interpret the pattern and what does it imply for uncertainty intervals?"
    )
    assert _is_advanced_technical_question(
        "Given residual errors widen across groups, how would you distinguish variance changes from model misspecification, and what diagnostic would confirm your interpretation?"
    )
    assert _is_advanced_technical_question(
        "Given missing values and skewed measurements, how would you evaluate the estimator and explain the consequence for uncertainty?"
    )
    assert not _is_advanced_technical_question("What is regression analysis?")
    assert not _is_advanced_technical_question("How would you manage stakeholder expectations?")
    assert not _is_advanced_technical_question(
        "What is the trade-off between Matplotlib and Seaborn, and how would you choose one for a project?"
    )
    assert not _is_advanced_technical_question(
        "How would you approach a data pipeline and consider speed and quality?"
    )


def test_hard_validator_diagnostics_are_structured_and_do_not_include_question_text():
    diagnostic = _hard_technical_diagnostic("What is regression analysis?")
    assert all(diagnostic[key] is False for key in (
        "reasoning_action", "scenario", "evidence", "decision_check",
        "evidence_topic_anchor", "evidence_cited_source_anchor",
        "evidence_source_supports_topic", "topic_focus_matches", "book_claim_cited",
        "observation_topic_anchored",
    ))
    assert diagnostic["evidence_signal_count"] == 0
    assert "question" not in diagnostic


def test_hard_evidence_accepts_alternate_observation_wording_tied_to_topic_or_source():
    topic = QuestionTopic("book:regression-analysis", "book", "regression analysis", ("B1",))
    cited = "Regression analysis estimates variable relationships; residual plots reveal unequal variance."
    question = (
        "Given residual intervals expand across groups, how would you analyze regression and what implication follows for the estimate?"
    )
    diagnostic = _hard_technical_diagnostic(question, topic, cited)
    assert diagnostic["reasoning_action"] is True
    assert diagnostic["scenario"] is True
    assert diagnostic["evidence"] is True
    assert diagnostic["decision_check"] is True
    assert _is_advanced_technical_question(question, topic, cited)


def test_hard_evidence_rejects_missing_concrete_condition_even_with_reasoning_words():
    topic = QuestionTopic("role:data-scientist:1", "role", "regression analysis", ("J0",))
    question = "Given a model, how would you analyze regression and what implication follows for the estimate?"
    diagnostic = _hard_technical_diagnostic(question, topic, "Role analysis includes regression analysis.")
    assert diagnostic["reasoning_action"] is True
    assert diagnostic["scenario"] is True
    assert diagnostic["decision_check"] is True
    assert diagnostic["evidence"] is False
    assert not _is_advanced_technical_question(question, topic, "Role analysis includes regression analysis.")


def test_hard_validator_accepts_structural_software_architecture_observation():
    topic = QuestionTopic("role:backend:1", "role", "service architecture", ("J0",))
    parts = {
        "topic_focus": "service architecture",
        "scenario": "a service dependency graph is reviewed before release",
        "observation": "The dependency graph contains cycles across shared services",
        "reasoning_action": "diagnose how the dependency cycles affect service architecture",
        "decision_check": "test would verify whether separating the dependency resolves the cycle",
    }
    question = (
        "Given a service dependency graph is reviewed before release when the dependency graph contains cycles across shared services, "
        "how would you diagnose how the dependency cycles affect service architecture, and what test would verify whether separating the dependency resolves the cycle?"
    )
    diagnostic = _hard_technical_diagnostic(question, topic, "Role analysis includes service architecture and dependency management.", parts)
    assert diagnostic["evidence_signal_count"] == 0
    assert diagnostic["condition_relation_match"] is True
    assert diagnostic["signal_condition_match"] is False
    assert diagnostic["observation_term_count"] >= 3
    assert diagnostic["observation_has_condition"] is True
    assert all(diagnostic[key] for key in ("reasoning_action", "scenario", "evidence", "decision_check"))


def test_hard_book_definition_accepts_prompt_analytic_inflections_with_strict_grounding():
    evidence = (
        "Python programming uses dynamic typing, so variables can refer to values of different types during execution."
    )
    topic = QuestionTopic("book:python-programming", "book", "python programming", ("B1",), evidence_claim=evidence)
    parts = {
        "topic_focus": "python programming",
        "scenario": "a parser processes records from two input sources",
        "observation": "Variables refer to different value types during execution",
        "reasoning_action": "analyzing variable type changes during execution",
        "decision_check": "diagnostics would confirm whether the values retain their intended types",
        "evidence_claim": evidence,
    }
    question = (
        "Given a parser processes records from two input sources when variables refer to different value types during execution, "
        "how would you analyze variable type changes during execution regarding python programming, and what diagnostics would confirm whether the values retain their intended types?"
    )
    diagnostic = topic_relevance_diagnostic(topic, question, evidence, parts)
    assert diagnostic["book_concept_supported"] is True
    assert diagnostic["book_topic_match"] is True
    assert diagnostic["book_evidence_coverage"] >= 0.45
    assert diagnostic["book_evidence_threshold"] == 0.45
    assert diagnostic["book_unsupported_reasoning_term_count"] == 0
    hard = _hard_technical_diagnostic(question, topic, evidence, parts)
    assert all(hard[key] for key in ("reasoning_action", "scenario", "evidence", "decision_check"))
    assert topic_is_relevant_to_question(topic, question, evidence, parts)


def test_book_reasoning_still_rejects_unsupported_technical_facts_after_inflection_normalization():
    evidence = "Python programming uses dynamic typing so variables can refer to values of different types."
    topic = QuestionTopic("book:python-programming", "book", "python programming", ("B1",), evidence_claim=evidence)
    parts = {
        "topic_focus": "python programming",
        "scenario": "a parser processes records from two input sources",
        "observation": "Variables refer to different value types during execution",
        "reasoning_action": "analyze how attention heads route tokens during execution",
        "decision_check": "diagnostics would confirm whether the values retain their intended types",
        "evidence_claim": evidence,
    }
    question = "How would you analyze attention heads in python programming?"
    diagnostic = topic_relevance_diagnostic(topic, question, evidence, parts)
    assert diagnostic["book_evidence_coverage"] >= 0.45
    assert diagnostic["book_unsupported_reasoning_term_count"] > 0
    assert not topic_is_relevant_to_question(topic, question, evidence, parts)


def test_hard_topic_gets_one_repair_opportunity_but_duplicate_is_replaced():
    hard_topic = QuestionTopic("role:data-scientist:1", "role", "regression analysis", ("J0",))
    assert _topic_failure_limit(hard_topic, "Technical", "Hard") == 2
    assert _topic_failure_limit(hard_topic, "Technical", "Medium") == 2


def test_hard_invalid_topic_is_repaired_once_before_topic_replacement(phase5_context, monkeypatch):
    client, _, resume_id, _, rag, _ = phase5_context
    rag.empty = True
    created = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Data Scientist", "experience_level": "5+ years",
        "interview_type": "Technical", "difficulty": "Hard", "question_count": 5,
    }).json()

    class RepairProvider(FakeProvider):
        def __init__(self):
            super().__init__()
            self.question_calls = 0

        def generate(self, prompt):
            raw = super().generate(prompt)
            if not prompt.startswith("ROLE_ANALYSIS_JSON"):
                self.question_calls += 1
                if self.question_calls == 1:
                    payload = json.loads(raw)
                    payload["questions"][0]["observation"] = "the model has several features and outputs"
                    return json.dumps(payload)
            return raw

    provider = RepairProvider()
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    response = client.post(f"/api/interview/sessions/{created['id']}/generate-questions")
    assert response.status_code == 200, response.text
    question_prompts = _question_prompts(provider)
    assert len(question_prompts) >= 6
    first = json.loads(question_prompts[0].split("Context JSON:\n", 1)[1])["topic_plan"][0]
    second_context = json.loads(question_prompts[1].split("Context JSON:\n", 1)[1])
    assert second_context["topic_plan"][0]["topic_id"] == first["topic_id"]
    assert "REPAIR THE SAME PLANNED TOPIC" in question_prompts[1]


def test_book_diagnostics_persist_unsupported_term_count_without_content():
    from app.services.generation_observability import _safe_book_diagnostics

    safe = _safe_book_diagnostics({
        "topic_term_matches": 2,
        "topic_term_count": 2,
        "book_evidence_coverage": 1.0,
        "book_evidence_threshold": 0.45,
        "book_unsupported_reasoning_term_count": 3,
        "question_text": "private generated content",
        "unsupported_terms": ["private technical term"],
    })
    assert safe["book_unsupported_reasoning_term_count"] == 3
    assert "question_text" not in safe
    assert "unsupported_terms" not in safe


def test_hard_evidence_cannot_be_anchored_by_an_unrelated_cited_source():
    topic = QuestionTopic("book:regression-analysis", "book", "regression analysis", ("B1",))
    question = "Given Python error counts vary across batches, how would you analyze regression and what implication follows?"
    diagnostic = _hard_technical_diagnostic(
        question, topic, "Python error handling reports counts across batches.",
    )
    assert diagnostic["evidence_signal_count"] > 0
    assert diagnostic["evidence_source_supports_topic"] is False
    assert diagnostic["evidence"] is False


def test_structured_hard_question_is_assembled_and_passes_each_structural_criterion():
    topic = QuestionTopic("role:data-scientist:1", "role", "regression analysis", ("J0",))
    raw = {
        "topic_focus": "regression analysis",
        "scenario": "a fitted model is evaluated across cohorts",
        "observation": "residual variance rises for one cohort",
        "reasoning_action": "distinguish sampling variation from model misspecification",
        "decision_check": "diagnostic would confirm the cause",
    }
    assembled = _assemble_structured_hard_question(raw, topic)
    assert assembled["question"] == (
        "Given a fitted model is evaluated across cohorts when residual variance rises for one cohort, "
        "how would you distinguish sampling variation from model misspecification regarding regression analysis, "
        "and what diagnostic would confirm the cause?"
    )
    parts = {name: assembled[name] for name in (
        "topic_focus", "scenario", "observation", "reasoning_action", "decision_check",
    )}
    diagnostic = _hard_technical_diagnostic(assembled["question"], topic, "Role concepts include regression analysis.", parts)
    assert all(diagnostic[key] for key in ("reasoning_action", "scenario", "evidence", "decision_check"))
    assert _is_advanced_technical_question(assembled["question"], topic, "Role concepts include regression analysis.", parts)
    # The same assembled question remains structurally recognizable to callers
    # that only receive the persisted question text.
    assert _is_advanced_technical_question(assembled["question"])


def test_structured_observation_is_checked_directly_even_when_scenario_has_comma():
    topic = QuestionTopic("role:data-scientist:1", "role", "regression analysis", ("J0",))
    raw = {
        "topic_focus": "regression analysis",
        "scenario": "a data pipeline is evaluated, with separate acquisition groups",
        "observation": "validation error patterns diverge by acquisition cohort",
        "reasoning_action": "diagnose the effect on regression estimates",
        "decision_check": "validation score would confirm the change",
    }
    assembled = _assemble_structured_hard_question(raw, topic)
    parts = {name: assembled[name] for name in (
        "topic_focus", "scenario", "observation", "reasoning_action", "decision_check",
    )}
    diagnostic = _hard_technical_diagnostic(assembled["question"], topic, "Role concepts include regression analysis.", parts)
    assert diagnostic["evidence_signal_count"] > 0
    assert diagnostic["evidence"] is True
    assert _is_advanced_technical_question(assembled["question"], topic, "Role concepts include regression analysis.", parts)


def test_structured_hard_observation_without_a_concrete_condition_still_fails():
    topic = QuestionTopic("role:data-scientist:1", "role", "regression analysis", ("J0",))
    parts = {
        "topic_focus": "regression analysis",
        "scenario": "a model is checked across cohorts",
        "observation": "the model has several features and outputs",
        "reasoning_action": "analyze the model behavior for regression analysis",
        "decision_check": "diagnostic score would confirm the cause",
    }
    question = "Given a model is checked across cohorts when the model has several features and outputs, how would you analyze the model behavior for regression analysis, and what diagnostic score would confirm the cause?"
    diagnostic = _hard_technical_diagnostic(question, topic, "Role concepts include regression analysis.", parts)
    assert diagnostic["evidence_signal_count"] == 0
    assert diagnostic["evidence"] is False


def test_structured_hard_question_rejects_missing_required_reasoning_fields():
    topic = QuestionTopic("role:data-scientist:1", "role", "regression analysis", ("J0",))
    with pytest.raises(ValueError, match="structure is incomplete"):
        _assemble_structured_hard_question({
            "topic_focus": "regression analysis",
            "scenario": "a model is evaluated across cohorts",
            "observation": "residual variance rises for one cohort",
            "reasoning_action": "distinguish sampling variation from model error",
        }, topic)


def test_structured_book_question_keeps_topic_passage_coverage_and_citation_strict():
    topic = QuestionTopic("book:linear-regression", "book", "linear regression", ("B2",))
    evidence = (
        "Linear regression estimates coefficients linking predictor variables to outcomes in samples; "
        "coefficient estimates differ between groups, and diagnostic plots confirm whether residual patterns are systematic."
    )
    raw = {
        "topic_focus": "linear regression",
        "scenario": "a regression analysis compares estimates across samples",
        "observation": "coefficient estimates differ between groups",
        "reasoning_action": "interpret coefficient differences for linear regression",
        "decision_check": "diagnostic plots would confirm the residual pattern",
    }
    topic = QuestionTopic("book:linear-regression", "book", "linear regression", ("B2",), evidence_claim=evidence)
    assembled = _assemble_structured_hard_question(raw, topic)
    parts = {name: assembled[name] for name in (
        "topic_focus", "scenario", "observation", "reasoning_action", "decision_check",
    )}
    parts["evidence_claim"] = evidence
    diagnostic = topic_relevance_diagnostic(topic, assembled["question"], evidence, parts)
    assert diagnostic["book_topic_match"] is True
    assert diagnostic["book_concept_supported"] is True
    assert diagnostic["book_evidence_coverage"] >= 0.45
    assert diagnostic["book_unsupported_reasoning_term_count"] == 0
    assert topic_is_relevant_to_question(topic, assembled["question"], evidence, parts)
    unsupported = {
        **raw,
        "reasoning_action": "interpret coefficients and explain transformer attention heads, self-attention token embeddings, and positional encoding mechanisms",
    }
    bad = _assemble_structured_hard_question(unsupported, topic)
    bad_parts = {name: bad[name] for name in (
        "topic_focus", "scenario", "observation", "reasoning_action", "decision_check",
    )}
    bad_parts["evidence_claim"] = evidence
    bad_diagnostic = topic_relevance_diagnostic(topic, bad["question"], evidence, bad_parts)
    assert bad_diagnostic["book_evidence_coverage"] >= 0.45
    assert bad_diagnostic["book_unsupported_reasoning_term_count"] > 0
    assert not topic_is_relevant_to_question(topic, bad["question"], evidence, bad_parts)


def test_book_coverage_ignores_unrelated_scenario_and_reasoning_scaffolding_but_not_claims():
    topic = QuestionTopic("book:feature-engineering", "book", "feature engineering", ("B1",))
    evidence = (
        "Feature engineering transforms raw variables into representations that allow models to learn useful patterns."
    )
    parts = {
        "topic_focus": "feature engineering",
        "scenario": "a team reviews a noisy multi-region dataset after a new deployment",
        "observation": "raw variables are transformed into useful representations",
        "reasoning_action": "interpret the transformation for feature engineering",
        "decision_check": "patterns would confirm the result",
        "evidence_claim": evidence,
    }
    topic = QuestionTopic("book:feature-engineering", "book", "feature engineering", ("B1",), evidence_claim=evidence)
    question = "Given a team reviews a noisy multi-region dataset after a new deployment, and using the cited claim, how would you interpret the transformation for feature engineering, and what representation quality would confirm the interpretation?"
    diagnostic = topic_relevance_diagnostic(topic, question, evidence, parts)
    assert diagnostic["book_evidence_coverage"] >= 0.45
    assert diagnostic["book_evidence_threshold"] == 0.45
    assert diagnostic["book_unsupported_reasoning_term_count"] == 0
    assert topic_is_relevant_to_question(topic, question, evidence, parts)


def test_book_topic_evidence_alignment_uses_an_alternate_relevant_passage_and_drops_mismatch():
    topic = QuestionTopic("book:linear-regression", "book", "linear regression", ("B1",))
    passages = [
        {"source_id": "B1", "text": "Preface discusses the author's background and publication history."},
        {"source_id": "B2", "text": "Regression estimates relationships between variables and residual plots reveal unequal variance."},
        {"source_id": "B3", "text": "Unrelated material on container orchestration and service deployment."},
    ]
    aligned = _align_book_topic_evidence([topic], passages)
    assert len(aligned) == 1
    assert aligned[0].topic_id == topic.topic_id
    assert aligned[0].evidence_ids == ("B2",)
    assert aligned[0].evidence_claim == "Regression estimates relationships between variables and residual plots reveal unequal variance."
    unsupported = QuestionTopic("book:posterior-calibration", "book", "posterior calibration", ("B3",))
    assert _align_book_topic_evidence([unsupported], passages) == []


def test_book_topics_advance_to_next_relevant_passage_before_reusing_a_chunk():
    passages = [
        {"source_id": "B1", "file_name": "statistics.pdf", "book_name": "Statistics",
         "page_start": 20, "page_end": 20,
         "text": "Linear regression estimates coefficient relationships between observed predictors and outcomes. Feature engineering transforms raw variables into useful representations for modeling and analysis."},
        {"source_id": "B2", "file_name": "feature-guide.pdf", "book_name": "Feature Guide",
         "page_start": 8, "page_end": 8,
         "text": "Feature engineering transforms raw input variables into useful representations for prediction models and downstream analysis."},
    ]
    topics = [
        QuestionTopic("book:linear-regression", "book", "linear regression", ("B1",)),
        QuestionTopic("book:feature-engineering", "book", "feature engineering", ("B1",)),
    ]
    aligned = _align_book_topic_evidence(topics, passages)
    assert [topic.evidence_ids for topic in aligned] == [("B1",), ("B2",)]
    assert aligned[0].evidence_claim and "regression" in aligned[0].evidence_claim.casefold()
    assert aligned[1].evidence_claim and "feature engineering" in aligned[1].evidence_claim.casefold()
    # Source identifiers are retained as the exact citation keys; the caller
    # resolves their book and page metadata from the retrieved source map.
    assert aligned[0].evidence_ids[0] == "B1" and aligned[1].evidence_ids[0] == "B2"


def test_one_relevant_chunk_can_support_distinct_topics_when_no_next_match_exists():
    passage = {
        "source_id": "B4",
        "text": "Linear regression estimates relationships between observed variables. Classification assigns observations to labeled categories using learned decision boundaries.",
    }
    topics = [
        QuestionTopic("book:linear-regression", "book", "linear regression", ("B4",)),
        QuestionTopic("book:classification", "book", "classification", ("B4",)),
    ]
    aligned = _align_book_topic_evidence(topics, [passage])
    assert len(aligned) == 2
    assert aligned[0].evidence_ids == aligned[1].evidence_ids == ("B4",)
    assert aligned[0].label != aligned[1].label


def test_hard_prompt_is_role_independent_without_changing_other_modes():
    topic = QuestionTopic("role:data-scientist:1", "role", "regression analysis", ("J0",))
    source = {"source_id": "J0", "source_type": "ROLE", "file_name": "selected role", "text": "Selected role: Data Scientist."}
    technical_hard = SimpleNamespace(
        job_role="Data Scientist", experience_level="5+ years", interview_type="Technical",
        difficulty="Hard", question_count=5,
    )
    prompt = _build_prompt(technical_hard, {}, [source], 1, [topic])
    assert "Hard Data Scientist style example" not in prompt
    assert "scenario, observation, reasoning_action, and decision_check" in prompt
    assert "no fixed word cap" in prompt
    assert "regression analysis" in prompt
    assert "TECHNICAL interview question, not a behavioral or stakeholder question" in prompt
    assert "technical problem involving a system, dataset, model, code, process, or technical artifact" in prompt
    assert "justify or verify a technical decision" in prompt
    assert "The current planned topic and its evidence always take priority" in prompt
    assert "Do not include a question field" in prompt
    assert "same underlying mechanism, failure pattern, comparison, or analytical approach" in prompt

    for interview_type in ("HR", "Mixed"):
        other_mode = SimpleNamespace(
            job_role="Data Scientist", experience_level="5+ years", interview_type=interview_type,
            difficulty="Hard", question_count=5,
        )
        mode_prompt = _build_prompt(other_mode, {}, [source], 1, [topic])
        assert "Hard Data Scientist style example" not in mode_prompt
        assert "at most 18 words" in mode_prompt
        assert "TECHNICAL interview question, not a behavioral or stakeholder question" not in mode_prompt


def test_technical_hard_json_schema_excludes_behavioral_category_without_changing_hr_or_mixed():
    source = {"source_id": "J0", "source_type": "ROLE", "file_name": "selected role", "text": "Selected role overview."}
    topic = QuestionTopic("role:sample:1", "role", "technical diagnostics", ("J0",))
    for interview_type in ("Technical", "HR", "Mixed"):
        session = SimpleNamespace(
            job_role="Sample Role", experience_level="5+ years", interview_type=interview_type,
            difficulty="Hard", question_count=5,
        )
        schema = _response_schema(_build_prompt(session, {}, [source], 1, [topic]))
        categories = schema["properties"]["questions"]["items"]["properties"]["category"]["enum"]
        if interview_type == "Technical":
            assert "Behavioral" not in categories
        else:
            assert "Behavioral" in categories


def test_book_prompt_prioritizes_a_specific_passage_claim_over_data_scientist_example():
    claim = "Regression estimates relationships between variables; residual plots reveal unequal variance."
    topic = QuestionTopic("book:regression", "book", "regression analysis", ("B1",), evidence_claim=claim)
    book = {"source_id": "B1", "source_type": "BOOK", "file_name": "stats.pdf",
            "text": claim}
    session = SimpleNamespace(
        job_role="Data Scientist", experience_level="5+ years", interview_type="Technical",
        difficulty="Hard", question_count=5,
    )
    prompt = _build_prompt(session, {}, [book], 1, [topic])
    assert claim in prompt
    assert "Identify the specific technical content in that claim and test it directly" in prompt
    assert "Do not add another technology, metric, mechanism, algorithm, causal claim or fact" in prompt
    assert "Hard Data Scientist style example" not in prompt
    assert "the exact supplied claim" in prompt


@pytest.mark.parametrize("interview_type", ["HR", "Mixed"])
def test_behavioral_prompt_uses_resume_facts_without_exposing_book_passages(interview_type):
    topic = QuestionTopic("behavioral:sample-role:1", "behavioral", "adaptability", ("P0",))
    profile = {
        "technical_skills": ["Python"], "projects": ["MeshPay offline payment routing simulator"],
        "work_experience": ["Software intern at Example Company"], "education": [],
        "programming_languages": ["Python"], "frameworks": [], "tools": [],
        "domain_expertise": [], "certifications": [],
    }
    sources = [
        {"source_id": "P0", "source_type": "RESUME", "file_name": "resume.pdf",
         "text": "structured profile"},
        {"source_id": "B1", "source_type": "BOOK", "file_name": "technical-book.pdf",
         "text": "A book-only technical explanation that must not enter a behavioral prompt."},
        {"source_id": "J0", "source_type": "ROLE", "file_name": "role", "text": "Selected role."},
    ]
    session = SimpleNamespace(
        job_role="Software Engineer", experience_level="2–5 years",
        interview_type=interview_type, difficulty="Medium", question_count=1,
    )
    prompt = _build_prompt(session, profile, sources, 1, [topic])
    context = json.loads(prompt.split("Context JSON:\n", 1)[1])
    assert context["candidate_profile"]["projects"] == ["MeshPay offline payment routing simulator"]
    assert [source["source_id"] for source in context["evidence_sources"]] == ["P0"]
    assert "book-only technical explanation" not in prompt
    assert "do not imply it happened" in prompt


def test_misaligned_book_topic_is_removed_before_any_question_provider_call(phase5_context, monkeypatch):
    client, _, resume_id, _, _, _ = phase5_context
    session = client.post("/api/interview/sessions", json={
        "resume_id": resume_id, "job_role": "Data Analyst", "experience_level": "5+ years",
        "interview_type": "Technical", "difficulty": "Hard", "question_count": 5,
    }).json()
    provider = FakeProvider()
    main_module.app.state.question_generation_service = QuestionGenerationService(provider)
    topics = [
        QuestionTopic("book:posterior-calibration", "book", "posterior calibration", ("B1",)),
        *[
            QuestionTopic(f"role:data-analyst:{index}", "role", label, ("J0",))
            for index, label in enumerate(
                ("SQL joins", "sampling theory", "data visualization", "metric design"), start=1,
            )
        ],
    ]
    monkeypatch.setattr("app.services.question_generation.build_topic_plan", lambda *_args, **_kwargs: topics)
    response = client.post(f"/api/interview/sessions/{session['id']}/generate-questions")
    assert response.status_code == 422
    assert _question_prompts(provider) == []


def test_duplicate_planned_topics_are_removed_before_provider_generation():
    class NoEmbeddingRag:
        pass

    first = QuestionTopic("book:regression", "book", "Regression analysis", ("B1",))
    duplicate = QuestionTopic("role:regression", "role", "regression analysis", ("J0",))
    distinct = QuestionTopic("book:classification", "book", "classification metrics", ("B2",))
    result = _deduplicate_topic_plan([first, duplicate, distinct], NoEmbeddingRag())
    assert result == [first, distinct]


def test_duplicate_planned_topic_is_skipped_before_any_ollama_question_call(phase5_context, monkeypatch):
    client, _, _, _, _, provider = phase5_context
    plan = [
        QuestionTopic("role:python:1", "role", "Python runtime", ("J0",)),
        QuestionTopic("book:python-runtime", "role", "Python runtime", ("J0",)),
        QuestionTopic("role:python:2", "role", "API design", ("J0",)),
        QuestionTopic("role:python:3", "role", "error handling", ("J0",)),
        QuestionTopic("role:python:4", "role", "database access", ("J0",)),
        QuestionTopic("role:python:5", "role", "software testing", ("J0",)),
    ]
    monkeypatch.setattr("app.services.question_generation.build_topic_plan", lambda *args, **kwargs: plan)
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200, response.text
    assert len(response.json()["questions"]) == 5
    assert len(_question_prompts(provider)) == 5
    first_context = json.loads(_question_prompts(provider)[0].split("Context JSON:\n", 1)[1])
    assert first_context["topic_plan"][0]["topic_id"] == "role:python:1"


def test_semantic_duplicate_generated_questions_are_still_detected():
    class FakeEmbeddings:
        @staticmethod
        def _embed(_texts):
            return [[1.0, 0.0], [0.99, 0.01]]

    assert _semantic_duplicate(
        "How should residual diagnostics assess unequal variance?",
        ["How can residual plots detect heteroscedasticity?"], FakeEmbeddings(),
    )


def test_hard_topic_gets_one_repair_attempt_before_abandonment():
    assert _topic_failure_limit(QuestionTopic("book:regression", "book", "regression", ("B1",))) == 1
    assert _topic_failure_limit(QuestionTopic("role:analyst:1", "role", "statistics", ("J0",))) == 2
    assert _topic_failure_limit(QuestionTopic("role:analyst:1", "role", "statistics", ("J0",)), "Technical", "Hard") == 2
    assert _topic_failure_limit(QuestionTopic("book:regression", "book", "regression", ("B1",)), "Technical", "Hard") == 2
    assert _topic_failure_limit(QuestionTopic("resume_behavioral:analyst:1", "resume_behavioral", "teamwork", ("P0",)), "HR", "Hard") == 4


def test_generation_attempt_budget_is_bounded_by_distinct_topics_and_small_retry_margin():
    assert _generation_attempt_limit(24, topic_count=13, question_count=5) == 16
    assert _generation_attempt_limit(24, topic_count=3, question_count=5) == 6
    assert _generation_attempt_limit(2, topic_count=13, question_count=5) == 3
    assert _generation_attempt_limit(24, topic_count=13, question_count=5, hard_technical=True) == 21


def test_role_concepts_drive_topics_and_filter_unrelated_resume_details():
    profile = {
        "programming_languages": ["Python"], "technical_skills": ["Kubernetes", "SQL", "Statistical analysis"],
        "frameworks": [], "tools": [], "domain_expertise": [], "projects": ["Kubernetes cluster deployment project"],
    }
    concepts = ["SQL querying", "statistical analysis", "data visualization", "data quality", "metric design"]
    plan = build_topic_plan(profile, "Data Analyst", "Technical", 5, [], role_concepts=concepts)
    assert all(topic.label in concepts for topic in plan if topic.basis == "role")
    assert not any(topic.related_skill == "Kubernetes" for topic in plan)
    assert not any(topic.project_reference for topic in plan)
    assert len({topic.label for topic in plan}) == len(plan)


def test_role_first_retrieval_queries_are_not_overridden_by_resume_terms():
    from app.services.rag_service import RagService

    service = object.__new__(RagService)
    service.book_collection = object()
    captured = {}
    def fake_search(_collection, queries, top_k, where):
        captured["queries"] = queries
        captured["where"] = where
        return [{"file_name": "analytics.pdf", "chunk_id": 1, "score": 0.75,
                 "text": "SQL joins combine related tables through matching keys."}]
    service._search_many = fake_search
    brief = RoleBrief(
        responsibilities=["analyze data", "report findings", "validate results", "communicate conclusions"],
        technical_concepts=["SQL joins", "statistical analysis", "data visualization", "data quality", "metric design"],
        quality_concerns=["accuracy", "validation"],
    )
    service.search_books_for_role("Data Analyst", brief, {"technical_skills": ["Kubernetes"]}, 5)
    assert captured["queries"][0].startswith("Technical explanation of SQL joins for a Data Analyst")
    assert len(captured["queries"]) > 1  # role probes are batched into one Chroma query call
    assert all("Kubernetes" not in query for query in captured["queries"])
    assert captured["where"] == {"source_type": "book"}


def test_role_first_book_ranking_prefers_core_passage_over_adjacent_match():
    from app.services.rag_service import RagService

    service = object.__new__(RagService)
    service.book_collection = object()
    service._concept_present = RagService._concept_present
    service._search_many = lambda *_args, **_kwargs: [
        {"file_name": "ml.pdf", "chunk_id": "adjacent", "score": 0.95,
         "text": "Machine learning models can be optimized with several algorithms."},
        {"file_name": "stats.pdf", "chunk_id": "core", "score": 0.55,
         "text": "Linear regression estimates relationships and evaluates residual assumptions."},
    ]
    brief = RoleBrief(
        responsibilities=["analyze data", "report findings", "validate results", "communicate conclusions"],
        technical_concepts=["linear regression", "statistics", "classification", "probability", "model evaluation", "machine learning"],
        core_concepts=["linear regression", "statistics", "classification", "probability", "model evaluation"],
        adjacent_concepts=["machine learning"],
        quality_concerns=["accuracy", "validation"],
    )
    results = service.search_books_for_role("Data Analyst", brief, {}, 2)
    assert results[0]["chunk_id"] == "core"
    assert results[0]["core_concept_matches"] > results[1]["core_concept_matches"]
    assert not RagService._concept_present("NoSQL databases manage records and queries.", "SQL querying")
    assert not RagService._concept_present("Machine learning models process data.", "statistical analysis")


def test_core_book_concept_reaches_question_planner_before_adjacent_topic():
    profile = {"technical_skills": [], "projects": []}
    core = ["linear regression"]
    adjacent = ["machine learning"]
    passages = [
        {"source_id": "B1", "text": "Machine learning algorithms train predictive models and estimate parameters." , "score": 0.9},
        {"source_id": "B2", "text": "Linear regression models the relationship between variables by estimating coefficients and residual error." , "score": 0.5},
    ]
    relevant = filter_relevant_book_passages(passages, profile, "Data Analyst", [*core, *adjacent])
    plan = build_topic_plan(
        profile, "Data Analyst", "Technical", 1, relevant,
        role_concepts=[*core, *adjacent], core_role_concepts=core,
        adjacent_role_concepts=adjacent,
    )
    assert len(plan) == 1
    assert plan[0].basis == "book"
    assert plan[0].label == "linear regression"
    assert plan[0].evidence_ids == ("B2",)
    full_plan = build_topic_plan(
        profile, "Data Analyst", "Technical", 5, relevant,
        role_concepts=[*core, *adjacent], core_role_concepts=core,
        adjacent_role_concepts=adjacent,
    )
    book_labels = [topic.label for topic in full_plan if topic.basis == "book"]
    assert len(book_labels) == len(set(book_labels))


def test_book_citations_are_limited_to_relevant_explanatory_role_passages():
    profile = {"technical_skills": ["Docker", "Kubernetes"], "projects": ["Unrelated deployment project"]}
    passages = [
        {"source_id": "B1", "text": "SQL joins combine rows from related tables using matching key columns.", "score": 0.7},
        {"source_id": "B2", "text": "Preface: this book introduces the author's background and publication history.", "score": 0.9},
        {"source_id": "B3", "text": "References: SQL relational joins, [1] http://one.test [2] http://two.test [3] http://three.test [4] http://four.test", "score": 0.95},
    ]
    relevant = filter_relevant_book_passages(passages, profile, "Database Analyst", ["SQL joins"])
    assert [item["source_id"] for item in relevant] == ["B1"]
    plan = build_topic_plan(profile, "Database Analyst", "Technical", 5, relevant, role_concepts=[
        "SQL joins", "relational tables", "query optimization", "data quality", "metric design",
    ])
    book_topics = [topic for topic in plan if topic.basis == "book"]
    assert book_topics and book_topics[0].evidence_ids == ("B1",)


def test_semantic_duplicate_detection_uses_embedding_similarity():
    class FakeEmbeddings:
        @staticmethod
        def _embed(_texts):
            return [[1.0, 0.0], [0.99, 0.01]]

    assert _semantic_duplicate("How do retries improve service resilience?", ["How does retry logic increase system resilience?"], FakeEmbeddings())


def test_planned_topic_dedup_checks_concept_and_aspect_meaning():
    class FakeEmbeddings:
        @staticmethod
        def _embed(_texts):
            return [[1.0, 0.0], [0.99, 0.01]]

    existing = QuestionTopic("book:model-tradeoff", "book", "Model complexity trade-offs", ("B1",))
    paraphrase = QuestionTopic("role:model-selection", "role", "Bias variance trade-off in model selection", ("J0",))
    assert _planned_topic_duplicate(paraphrase, [existing], FakeEmbeddings())
    assert _planned_topic_duplicate(existing, [existing], object())


def test_hr_plan_ignores_books_and_mixed_plan_balances_behavioral_and_technical():
    profile = {"work_experience": ["Data Analyst Intern | Acme", "Worked with a team and presented findings."], "projects": []}
    books = [{"source_id": "B1", "text": "Statistical regression estimates relationships between observed variables."}]
    concepts = ["statistical regression", "survival analysis", "sampling", "probability", "study design"]
    hr = build_topic_plan(profile, "Biostatistician", "HR", 5, books, role_concepts=concepts)
    mixed = build_topic_plan(profile, "Biostatistician", "Mixed", 6, books, role_concepts=concepts)
    assert all(topic.basis in {"behavioral", "resume_behavioral"} for topic in hr)
    assert not any(topic.basis == "book" for topic in hr)
    assert sum(topic.basis in {"behavioral", "resume_behavioral"} for topic in mixed) == 3
    assert sum(topic.basis in {"role", "book", "resume_skill", "project"} for topic in mixed) == 3


def test_successful_generation_persists_safe_run_and_attempt_diagnostics(phase5_context):
    client, _, _, _, _, provider = phase5_context
    response = client.post("/api/interview/sessions/1/generate-questions")
    assert response.status_code == 200
    run_id = response.json()["run_id"]
    assert re.fullmatch(r"[0-9a-f]{32}", run_id)
    assert response.headers["x-generation-run-id"] == run_id

    diagnostic_response = client.get(f"/api/interview/generation-runs/{run_id}")
    assert diagnostic_response.status_code == 200
    diagnostic = diagnostic_response.json()
    assert diagnostic["status"] == "succeeded"
    assert diagnostic["final_reason"] == "generation_complete"
    assert diagnostic["requested_question_count"] == 5
    assert diagnostic["accepted_draft_count"] == 5
    assert diagnostic["total_attempts"] == 5
    assert diagnostic["duplicate_count"] == 0
    assert len(diagnostic["attempts"]) == 5
    assert all(attempt["status"] == "accepted" for attempt in diagnostic["attempts"])
    assert all(attempt["topic_id"].startswith("topic:") for attempt in diagnostic["attempts"])
    assert all(attempt["ollama_duration_ms"] is not None for attempt in diagnostic["attempts"])
    assert diagnostic["retrieval_duration_ms"] is not None
    assert diagnostic["role_analysis_duration_ms"] is not None
    assert diagnostic["build_id"].startswith("sha256:")
    assert len(diagnostic["startup_id"]) == 32
    assert all(attempt["citation_validation_status"] == "passed" for attempt in diagnostic["attempts"])

    # The questions endpoint deliberately has no single run associated with
    # already-saved questions; its explicit null is part of the API contract.
    saved_response = client.get("/api/interview/sessions/1/questions")
    assert saved_response.status_code == 200
    assert saved_response.json()["run_id"] is None

    # Diagnostics contain IDs, counters and validator facts only: never prompts,
    # resume contact/profile text, or generated question text.
    persisted_json = json.dumps(diagnostic, ensure_ascii=False)
    assert "candidate@example.test" not in persisted_json
    assert all(question_text not in persisted_json for question_text in provider.generated_question_texts)
    assert "Multi-agent research system using tool calling" not in persisted_json
    assert "multi-agent-research-system" not in persisted_json.lower()


def test_failed_generation_persists_attempt_summary_and_exposes_run_id(phase5_context, monkeypatch):
    client, _, _, _, _, _ = phase5_context

    class MalformedQuestionProvider(FakeProvider):
        def generate(self, prompt):
            if prompt.startswith("ROLE_ANALYSIS_JSON"):
                return super().generate(prompt)
            self.prompts.append(prompt)
            return "not-json-private-model-output"

    provider = MalformedQuestionProvider()
    original_service = main_module.app.state.question_generation_service
    main_module.app.state.question_generation_service = QuestionGenerationService(provider, retry_invalid_output=0)
    try:
        response = client.post("/api/interview/sessions/1/generate-questions")
    finally:
        main_module.app.state.question_generation_service = original_service
    assert response.status_code == 502
    assert "validating 0 of 5 requested questions" in response.json()["detail"]
    assert "No questions were saved" in response.json()["detail"]
    run_id = response.headers["x-generation-run-id"]
    diagnostic = client.get(f"/api/interview/generation-runs/{run_id}").json()
    assert diagnostic["status"] == "failed"
    assert diagnostic["final_reason"] == "invalid_or_incomplete_question_set"
    assert diagnostic["requested_question_count"] == 5
    assert diagnostic["accepted_draft_count"] == 0
    assert diagnostic["total_attempts"] == 1
    assert diagnostic["rejection_counts"] == {"invalid_json": 1}
    assert diagnostic["attempts"][0]["status"] == "rejected"
    assert diagnostic["attempts"][0]["rejection_category"] == "invalid_json"
    assert "not-json-private-model-output" not in json.dumps(diagnostic)
    questions = client.get("/api/interview/sessions/1/questions").json()
    assert questions["generated"] is False and questions["questions"] == []


def test_partial_valid_drafts_are_not_persisted_when_requested_set_cannot_be_completed(phase5_context, monkeypatch):
    client, _, _, _, _, _ = phase5_context

    class PartialThenInvalidProvider(FakeProvider):
        def __init__(self):
            super().__init__()
            self.question_calls = 0

        def generate(self, prompt):
            if prompt.startswith("ROLE_ANALYSIS_JSON"):
                return super().generate(prompt)
            self.question_calls += 1
            if self.question_calls <= 2:
                return super().generate(prompt)
            self.prompts.append(prompt)
            return "private malformed response that must not be persisted"

    provider = PartialThenInvalidProvider()
    original_service = main_module.app.state.question_generation_service
    main_module.app.state.question_generation_service = QuestionGenerationService(provider, retry_invalid_output=4)
    try:
        response = client.post("/api/interview/sessions/1/generate-questions")
    finally:
        main_module.app.state.question_generation_service = original_service

    assert response.status_code == 502
    assert "validating 2 of 5 requested questions" in response.json()["detail"]
    assert "No questions were saved" in response.json()["detail"]
    run_id = response.headers["x-generation-run-id"]
    diagnostic = client.get(f"/api/interview/generation-runs/{run_id}").json()
    assert diagnostic["accepted_draft_count"] == 2
    assert diagnostic["status"] == "failed"
    saved = client.get("/api/interview/sessions/1/questions").json()
    assert saved["generated"] is False
    assert saved["questions"] == []
    assert provider.question_calls <= 5
    assert "private malformed response" not in json.dumps(diagnostic)


def test_provider_exception_is_persisted_as_safe_attempt_failure(phase5_context, monkeypatch):
    client, *_ = phase5_context

    class TimeoutQuestionProvider(FakeProvider):
        def generate(self, prompt):
            if prompt.startswith("ROLE_ANALYSIS_JSON"):
                return super().generate(prompt)
            self.prompts.append(prompt)
            raise ProviderTimeoutError("sensitive provider detail must not be persisted")

    provider = TimeoutQuestionProvider()
    original_service = main_module.app.state.question_generation_service
    main_module.app.state.question_generation_service = QuestionGenerationService(provider, retry_invalid_output=0)
    try:
        response = client.post("/api/interview/sessions/1/generate-questions")
    finally:
        main_module.app.state.question_generation_service = original_service
    assert response.status_code == 504
    run_id = response.headers["x-generation-run-id"]
    diagnostic = client.get(f"/api/interview/generation-runs/{run_id}").json()
    assert diagnostic["status"] == "failed"
    assert diagnostic["final_reason"] == "provider_timeout"
    assert diagnostic["total_attempts"] == 1
    assert diagnostic["attempts"][0]["rejection_category"] == "provider_timeout"
    assert "sensitive provider detail" not in json.dumps(diagnostic)


def test_generation_diagnostic_endpoint_returns_404_for_unknown_run(phase5_context):
    client, *_ = phase5_context
    assert client.get("/api/interview/generation-runs/not-a-run").status_code == 404

