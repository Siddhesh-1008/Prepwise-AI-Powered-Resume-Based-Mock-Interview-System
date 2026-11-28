from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

import app.main as main_module
from app.db.base import Base
from app.db.models.resume import Resume
from app.db.session import get_db


@pytest.fixture
def test_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[TestClient, Path, int], None, None]:
    db_path = tmp_path / "interview-tests.sqlite3"
    engine = create_engine("sqlite:///" + db_path.as_posix(), connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    with Session(engine) as db:
        resume = Resume(
            original_filename="sample-resume.pdf",
            storage_path=str(tmp_path / "uploads" / "sample.pdf"),
            extracted_text="",
            parsed_profile={"full_name": "Jordan Lee"},
            parsing_status="completed",
        )
        db.add(resume)
        db.commit()
        resume_id = resume.id
    monkeypatch.setattr(main_module, "engine", engine)

    def override_get_db() -> Generator[Session, None, None]:
        db = factory()
        try:
            yield db
        finally:
            db.close()

    main_module.app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(main_module.app) as client:
            yield client, db_path, resume_id
    finally:
        main_module.app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def valid_payload(resume_id: int) -> dict[str, object]:
    return {
        "resume_id": resume_id,
        "job_role": "Python Developer",
        "experience_level": "0–2 years",
        "interview_type": "Technical",
        "difficulty": "Medium",
        "question_count": 10,
    }


def test_lists_available_resumes_without_private_paths(test_context):
    client, _, resume_id = test_context
    response = client.get("/api/resume")
    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["id"] == resume_id
    assert response.json()[0]["full_name"] == "Jordan Lee"
    assert isinstance(response.json()[0]["created_at"], str)
    assert "storage_path" not in response.text


def test_creates_valid_interview_session(test_context):
    client, _, resume_id = test_context
    response = client.post("/api/interview/sessions", json=valid_payload(resume_id))
    assert response.status_code == 201
    body = response.json()
    assert body["resume_id"] == resume_id
    assert body["job_role"] == "Python Developer"
    assert body["status"] == "ready"
    assert body["resume"]["original_filename"] == "sample-resume.pdf"


@pytest.mark.parametrize("field,value", [("job_role", "A"), ("question_count", 7), ("difficulty", "Impossible")])
def test_rejects_invalid_configuration(test_context, field, value):
    client, _, resume_id = test_context
    payload = valid_payload(resume_id)
    payload[field] = value
    response = client.post("/api/interview/sessions", json=payload)
    assert response.status_code == 422


def test_rejects_unknown_resume_id(test_context):
    client, _, _ = test_context
    response = client.post("/api/interview/sessions", json=valid_payload(999999))
    assert response.status_code == 404


def test_retrieves_existing_interview_session(test_context):
    client, _, resume_id = test_context
    created = client.post("/api/interview/sessions", json=valid_payload(resume_id)).json()
    response = client.get(f"/api/interview/sessions/{created['id']}")
    assert response.status_code == 200
    assert response.json() == created


def test_session_persists_to_sqlite_file(test_context):
    client, db_path, resume_id = test_context
    created = client.post("/api/interview/sessions", json=valid_payload(resume_id)).json()
    reopened = create_engine("sqlite:///" + db_path.as_posix(), connect_args={"check_same_thread": False})
    try:
        with Session(reopened) as db:
            from app.db.models.interview_session import InterviewSession

            saved = db.get(InterviewSession, created["id"])
            assert saved is not None
            assert saved.job_role == "Python Developer"
            assert saved.question_count == 10
    finally:
        reopened.dispose()
