from collections.abc import Generator
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

import app.main as main_module
from app.db.base import Base
from app.db.models.resume import Resume
from app.db.session import get_db
from app.services.pdf_extractor import extract_pdf_text
from app.services.resume_parser import parse_resume_text


def make_pdf(text: str | None = None) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    if text:
        page.insert_text((72, 72), text, fontsize=11)
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def resume_pdf() -> bytes:
    return make_pdf(
        "\n".join(
            [
                "Alex Johnson",
                "alex.johnson@example.com",
                "+1 (415) 555-0136",
                "Skills",
                "Python, TypeScript, React, FastAPI, Docker, PostgreSQL",
                "Work Experience",
                "Backend Engineer — Northwind Labs (2022 - 2025)",
                "Built REST APIs with Python and FastAPI.",
                "Projects",
                "Interview Practice App - React and FastAPI",
                "Education",
                "M.S. Computer Science - Example University (2021)",
                "Certifications",
                "AWS Certified Developer",
            ]
        )
    )


@pytest.fixture
def test_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[TestClient, Path], None, None]:
    database_path = tmp_path / "resume-tests.sqlite3"
    test_engine = create_engine(
        "sqlite:///" + database_path.as_posix(),
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=test_engine)
    TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(main_module, "engine", test_engine)
    monkeypatch.setattr(main_module.app.state, "upload_dir", upload_dir, raising=False)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    main_module.app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(main_module.app) as client:
            yield client, database_path
    finally:
        main_module.app.dependency_overrides.pop(get_db, None)
        test_engine.dispose()


def upload(client: TestClient, data: bytes | None = None, filename: str = "resume.pdf", content_type: str = "application/pdf"):
    return client.post(
        "/api/resume/upload",
        files={"file": (filename, data if data is not None else resume_pdf(), content_type)},
    )


def test_successful_pdf_upload_extracts_and_persists_profile(test_context):
    client, _ = test_context
    response = upload(client, filename=r"..\private\alex-resume.pdf")

    assert response.status_code == 201
    body = response.json()
    assert body["original_filename"] == "alex-resume.pdf"
    assert body["parsing_status"] == "completed"
    assert body["parsed_profile"]["full_name"] == "Alex Johnson"
    assert body["parsed_profile"]["email"] == "alex.johnson@example.com"
    assert "Python" in body["parsed_profile"]["programming_languages"]
    assert body["parsed_profile"]["work_experience"]
    assert body["parsed_profile"]["projects"]
    assert "storage_path" not in body
    assert "extracted_text" not in body


def test_rejects_invalid_file_type(test_context):
    client, _ = test_context
    response = upload(client, data=b"not a pdf", filename="notes.txt", content_type="text/plain")
    assert response.status_code == 415
    assert "PDF" in response.json()["detail"]


def test_rejects_pdf_larger_than_five_megabytes(test_context):
    client, _ = test_context
    oversized = b"%PDF-1.7\n" + (b"x" * (5 * 1024 * 1024))
    response = upload(client, data=oversized)
    assert response.status_code == 413
    assert "5 MB" in response.json()["detail"]


def test_rejects_corrupted_pdf(test_context):
    client, _ = test_context
    response = upload(client, data=b"%PDF-1.7\nthis is not a valid PDF document")
    assert response.status_code == 422
    assert "corrupted" in response.json()["detail"].lower() or "readable" in response.json()["detail"].lower()


def test_rejects_empty_pdf_with_clear_message(test_context):
    client, _ = test_context
    response = upload(client, data=make_pdf())
    assert response.status_code == 422
    assert "No text" in response.json()["detail"]


def test_identifies_scanned_pdf_as_requiring_ocr(test_context):
    client, _ = test_context
    document = pymupdf.open()
    page = document.new_page()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), 0)
    pixmap.clear_with(240)
    page.insert_image(page.rect, pixmap=pixmap)
    scanned_pdf = document.tobytes()
    document.close()

    response = upload(client, data=scanned_pdf)
    assert response.status_code == 422
    assert "OCR is required" in response.json()["detail"]


def test_extracts_text_across_multiple_pdf_pages():
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Page one: Jordan Lee", fontsize=11)
    document.new_page().insert_text((72, 72), "Page two: Python and FastAPI", fontsize=11)
    content = document.tobytes()
    document.close()

    extracted = extract_pdf_text(content)
    assert "Jordan Lee" in extracted
    assert "Python and FastAPI" in extracted


def test_resume_parser_extracts_only_supported_details():
    parsed = parse_resume_text(
        "\n".join(
            [
                "Jordan Lee",
                "jordan@example.org",
                "Skills",
                "Python, Go, React, Docker, REST APIs",
                "Projects",
                "Built a scheduling dashboard in React.",
            ]
        )
    )
    assert parsed.full_name == "Jordan Lee"
    assert parsed.email == "jordan@example.org"
    assert parsed.phone == ""
    assert parsed.programming_languages == ["Python", "Go"]
    assert parsed.frameworks == ["React"]
    assert parsed.tools == ["Docker"]
    assert parsed.projects == ["Built a scheduling dashboard in React."]
    assert parsed.education == []
    assert parsed.certifications == []


def test_retrieves_existing_resume(test_context):
    client, _ = test_context
    created = upload(client).json()

    response = client.get(f"/api/resume/{created['id']}")
    assert response.status_code == 200
    assert response.json()["id"] == created["id"]
    assert response.json()["parsed_profile"] == created["parsed_profile"]


def test_returns_not_found_for_unknown_resume(test_context):
    client, _ = test_context
    response = client.get("/api/resume/999999")
    assert response.status_code == 404


def test_deletes_resume_record_and_uploaded_file(test_context):
    client, _ = test_context
    created = upload(client).json()
    with Session(main_module.engine) as db:
        stored_path = db.get(Resume, created["id"]).storage_path
    assert Path(stored_path).is_file()

    response = client.delete(f"/api/resume/{created['id']}")
    assert response.status_code == 204
    assert not Path(stored_path).exists()
    assert client.get(f"/api/resume/{created['id']}").status_code == 404


def test_delete_never_unlinks_a_path_outside_upload_directory(test_context, tmp_path):
    client, _ = test_context
    created = upload(client).json()
    outside_file = tmp_path / "keep-this-file.txt"
    outside_file.write_text("not an uploaded resume", encoding="utf-8")
    with Session(main_module.engine) as db:
        record = db.get(Resume, created["id"])
        record.storage_path = str(outside_file)
        db.commit()

    response = client.delete(f"/api/resume/{created['id']}")
    assert response.status_code == 204
    assert outside_file.read_text(encoding="utf-8") == "not an uploaded resume"


def test_resume_record_persists_to_sqlite_file(test_context):
    client, database_path = test_context
    created = upload(client).json()

    reopened_engine = create_engine(
        "sqlite:///" + database_path.as_posix(),
        connect_args={"check_same_thread": False},
    )
    try:
        with Session(reopened_engine) as db:
            persisted = db.get(Resume, created["id"])
            assert persisted is not None
            assert persisted.parsed_profile["full_name"] == "Alex Johnson"
            assert Path(persisted.storage_path).is_file()
    finally:
        reopened_engine.dispose()


def test_profile_edits_are_saved(test_context):
    client, _ = test_context
    created = upload(client).json()
    profile = created["parsed_profile"]
    profile["full_name"] = "Alex J. Johnson"

    response = client.patch(
        f"/api/resume/{created['id']}",
        json={"parsed_profile": profile},
    )
    assert response.status_code == 200
    assert response.json()["parsed_profile"]["full_name"] == "Alex J. Johnson"
