from collections.abc import Generator
import hashlib
import math
from pathlib import Path
import re

import pymupdf
import pytest
from chromadb.errors import InternalError
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

import app.main as main_module
from app.db.base import Base
from app.db.models.resume import Resume
from app.db.session import get_db
from app.services.book_ingestion import BookExtractionError, discover_book_pdfs, extract_book_pdf
from app.services.book_reranker import classify_book_passage
from app.services.query_builder import build_book_search_query, build_project_aware_book_queries
from app.services.rag_service import RagService
from app.services.text_chunker import chunk_pages


class HashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Small deterministic test embedding; production uses Chroma's local MiniLM model."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "prepwise-test-hash"

    @staticmethod
    def build_from_config(config: dict) -> "HashEmbeddingFunction":
        return HashEmbeddingFunction()

    def get_config(self) -> dict:
        return {}

    def __call__(self, input: Documents) -> Embeddings:
        vectors: list[list[float]] = []
        for text in input:
            vector = [0.0] * 1024
            for token in re.findall(r"[a-z0-9]+", text.casefold()):
                digest = hashlib.sha256(token.encode()).digest()
                index = int.from_bytes(digest[:2], "big") % len(vector)
                vector[index] += 1.0
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


def make_pdf(*pages: str) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    result = document.tobytes()
    document.close()
    return result


@pytest.fixture
def test_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[TestClient, RagService, int, int], None, None]:
    db_path = tmp_path / "rag-tests.sqlite3"
    engine = create_engine("sqlite:///" + db_path.as_posix(), connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    books_dir = tmp_path / "Books"
    books_dir.mkdir()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    with Session(engine) as db:
        first = Resume(original_filename="python-resume.pdf", storage_path=str(upload_dir / "a.pdf"), extracted_text="Experienced with Python and machine learning model evaluation.", parsed_profile={"full_name": "Jordan Lee", "programming_languages": ["Python"], "projects": ["Multi-agent research system using large language models, function calling, and retrieval-augmented generation."]}, parsing_status="completed")
        second = Resume(original_filename="design-resume.pdf", storage_path=str(upload_dir / "b.pdf"), extracted_text="Frontend designer experienced with CSS and accessible interface design.", parsed_profile={"full_name": "Sam Rivera", "technical_skills": ["CSS"]}, parsing_status="completed")
        db.add_all([first, second])
        db.commit()
        first_id, second_id = first.id, second.id

    def override_get_db() -> Generator[Session, None, None]:
        db = factory()
        try:
            yield db
        finally:
            db.close()

    service = RagService(books_dir, tmp_path / "chroma", chunk_size=300, chunk_overlap=30, embedding_function=HashEmbeddingFunction())
    monkeypatch.setattr(main_module, "engine", engine)
    monkeypatch.setattr(main_module.app.state, "upload_dir", upload_dir, raising=False)
    monkeypatch.setattr(main_module.app.state, "rag_service", service, raising=False)
    main_module.app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(main_module.app) as client:
            yield client, service, first_id, second_id
    finally:
        main_module.app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def test_discovers_only_pdfs_in_books_folder(tmp_path):
    books = tmp_path / "Books"
    (books / "nested").mkdir(parents=True)
    (books / "one.pdf").write_bytes(make_pdf("Machine learning text"))
    (books / "nested" / "two.PDF").write_bytes(make_pdf("Python reference"))
    (books / "notes.txt").write_text("not a PDF", encoding="utf-8")
    (books / "AI_ML & Backend Intern Assignment.pdf").write_bytes(make_pdf("Assignment instructions, not a technical book."))
    assert [path.relative_to(books).as_posix() for path in discover_book_pdfs(books)] == ["nested/two.PDF", "one.pdf"]


def test_extracts_text_across_pages_and_preserves_page_ranges(tmp_path):
    books = tmp_path / "Books"
    books.mkdir()
    path = books / "multi.pdf"
    path.write_bytes(make_pdf("Python is a programming language.", "Gradient descent optimizes model parameters."))
    book = extract_book_pdf(path, books, chunk_size=300, overlap=30)
    assert len(book.pages) == 2
    assert "Python" in book.pages[0]
    assert "Gradient descent" in book.pages[1]
    assert book.chunks[0].page_start == 1
    assert any(chunk.page_end == 2 for chunk in book.chunks)


def test_chunking_respects_configuration_and_page_metadata():
    chunks = chunk_pages(["A paragraph about Python. " * 30, "A page about neural networks. " * 25], chunk_size=350, overlap=40)
    assert len(chunks) > 2
    assert all(0 < len(chunk.text) <= 350 for chunk in chunks)
    assert any(chunk.page_start == 1 and chunk.page_end == 2 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_book_query_builder_keeps_role_context_concise():
    assert build_book_search_query("  Python\n machine learning  ", " Data   Scientist ") == "Python machine learning Data Scientist"
    assert build_book_search_query("Python machine learning", "Python machine learning") == "Python machine learning"


def test_production_local_minilm_embedding_generation(tmp_path):
    model_cache = Path(__file__).resolve().parents[1] / "data" / "embedding_model"
    service = RagService(tmp_path / "Books", tmp_path / "chroma", embedding_cache_dir=model_cache)
    vectors = service._embed(["Gradient descent optimizes machine learning models."])
    assert len(vectors) == 1
    assert len(vectors[0]) == 384
    assert all(math.isfinite(float(value)) for value in vectors[0])


def test_production_minilm_filters_unrelated_book_matches(tmp_path):
    model_cache = Path(__file__).resolve().parents[1] / "data" / "embedding_model"
    service = RagService(tmp_path / "Books", tmp_path / "chroma", min_relevance_score=0.35, embedding_cache_dir=model_cache)
    service.books_dir.mkdir(parents=True, exist_ok=True)
    (service.books_dir / "python-guide.pdf").write_bytes(make_pdf("Python programming language guide."))
    text = "Python is a programming language used for web APIs and data analysis."
    service.book_collection.add(
        ids=["source-grounding-check"],
        documents=[text],
        embeddings=service._embed([text]),
        metadatas=[{
            "source_type": "book", "book_name": "Python Guide", "file_name": "python-guide.pdf",
            "chunk_id": 0, "page_start": 4, "page_end": 4,
        }],
    )
    relevant = service.search_books("Python programming language", 1)
    unrelated = service.search_books("quantum entanglement baseball archaeology", 1)
    assert relevant and relevant[0]["file_name"] == "python-guide.pdf"
    assert relevant[0]["score"] >= 0.35
    assert unrelated == []

    resume_text = (
        "Candidate resume profile. Technical skills: Python and machine learning. "
        "Projects: built a machine learning model evaluation tool for data analysis."
    )
    service.resume_collection.add(
        ids=["resume-grounding-check"],
        documents=[resume_text],
        embeddings=service._embed([resume_text]),
        metadatas=[{
            "source_type": "resume", "resume_id": 17, "file_name": "candidate-resume.pdf",
            "content_hash": "local-test", "chunk_id": 0,
        }],
    )
    combined_resume_query = "Find machine learning concepts from the books that are relevant to the candidate's projects and skills."
    resume_hits = service.search_resume(combined_resume_query, 17, 5)
    unrelated_resume = service.search_resume("quantum entanglement baseball archaeology", 17, 5)
    assert resume_hits and all(hit["source_type"] == "resume" and hit["resume_id"] == 17 for hit in resume_hits)
    assert resume_hits[0]["score"] >= 0.20
    assert unrelated_resume == []


@pytest.mark.parametrize("content,expected", [(b"broken", "corrupted"), (make_pdf(""), "no extractable text")])
def test_reports_corrupted_and_empty_book_pdfs(tmp_path, content, expected):
    books = tmp_path / "Books"
    books.mkdir()
    path = books / "bad.pdf"
    path.write_bytes(content)
    with pytest.raises(BookExtractionError, match=expected):
        extract_book_pdf(path, books, 1000, 100)


def test_reports_scanned_book_as_requiring_ocr(tmp_path):
    books = tmp_path / "Books"
    books.mkdir()
    document = pymupdf.open()
    page = document.new_page()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 48, 48), 0)
    pixmap.clear_with(235)
    page.insert_image(page.rect, pixmap=pixmap)
    content = document.tobytes()
    document.close()
    path = books / "scan.pdf"
    path.write_bytes(content)
    with pytest.raises(BookExtractionError, match="OCR is required"):
        extract_book_pdf(path, books, 1000, 100)


def test_embedding_generation_and_semantic_book_retrieval(test_context, tmp_path):
    client, service, _, _ = test_context
    (service.books_dir / "Tom Mitchell.pdf").write_bytes(make_pdf("Decision tree learning uses information gain to select tests. Machine learning models can overfit training examples."))
    report = client.post("/api/rag/ingest")
    assert report.status_code == 200
    assert report.json()["indexed"] == 1
    assert report.json()["chunk_count"] > 0
    found = client.post("/api/rag/search", json={"query": "information gain for decision tree learning", "top_k": 3})
    assert found.status_code == 200
    result = found.json()["results"][0]
    assert result["book_name"] == "Tom Mitchell"
    assert result["source_type"] == "book"
    assert result["page_start"] == 1
    assert "information gain" in result["text"].lower()


def test_chroma_persistence_and_duplicate_ingestion(test_context, monkeypatch):
    client, service, _, _ = test_context
    (service.books_dir / "intro.pdf").write_bytes(make_pdf("Supervised learning trains a model from labeled examples."))
    first = client.post("/api/rag/ingest").json()
    count_before = service.book_collection.count()
    import app.services.rag_service as rag_module

    def unexpected_reparse(*_args, **_kwargs):
        raise AssertionError("An unchanged source should not be extracted again.")

    monkeypatch.setattr(rag_module, "extract_book_pdf", unexpected_reparse)
    second = client.post("/api/rag/ingest").json()
    assert first["indexed"] == 1
    assert second["skipped"] == 1
    assert service.book_collection.count() == count_before
    reopened = RagService(service.books_dir, service.chroma_dir, chunk_size=300, chunk_overlap=30, embedding_function=HashEmbeddingFunction())
    assert reopened.book_collection.count() == count_before
    assert reopened.search_books("labeled examples", 2)


def test_changed_book_is_reindexed_without_stale_duplicate_chunks(test_context):
    client, service, _, _ = test_context
    path = service.books_dir / "mutable.pdf"
    path.write_bytes(make_pdf("Python lists are ordered collections."))
    assert client.post("/api/rag/ingest").json()["indexed"] == 1
    old_count = service.book_collection.count()
    path.write_bytes(make_pdf("Java classes define object behavior and fields."))
    response = client.post("/api/rag/ingest").json()
    assert response["indexed"] == 1
    assert service.book_collection.count() == old_count
    results = service.search_books("Java classes object behavior", 3)
    assert results and results[0]["book_name"] == "mutable"
    assert "Java" in results[0]["text"]


def test_book_status_reports_failed_corrupt_pdf(test_context):
    client, service, _, _ = test_context
    (service.books_dir / "broken.pdf").write_bytes(b"not a valid pdf")
    response = client.post("/api/rag/ingest")
    assert response.status_code == 200
    item = next(book for book in response.json()["books"] if book["file_name"] == "broken.pdf")
    assert item["status"] == "error"
    assert "corrupted" in item["message"].lower()
    listed = client.get("/api/rag/books").json()
    assert listed["failed"] == 1


def test_lists_all_books_and_reports_index_counts(test_context):
    client, service, _, _ = test_context
    (service.books_dir / "book.pdf").write_bytes(make_pdf("Supervised and unsupervised learning."))
    listing = client.get("/api/rag/books")
    assert listing.status_code == 200
    assert listing.json() == {
        "discovered": 1, "indexed": 0, "out_of_date": 0, "not_indexed": 1, "failed": 0,
        "books": [{
            "book_name": "book", "file_name": "book.pdf", "file_size": len((service.books_dir / "book.pdf").read_bytes()),
            "status": "not_indexed", "page_count": 0, "chunk_count": 0, "message": None, "indexed_at": None,
        }],
    }


def test_book_only_search_keeps_resume_context_out(test_context):
    client, service, resume_id, _ = test_context
    (service.books_dir / "concepts.pdf").write_bytes(make_pdf("Supervised learning uses labeled examples. Unsupervised learning finds patterns in unlabeled data."))
    assert client.post("/api/rag/ingest").json()["indexed"] == 1
    assert client.post(f"/api/rag/resume/index/{resume_id}").json()["status"] == "indexed"
    response = client.post("/api/rag/search", json={"query": "Explain supervised and unsupervised learning"})
    assert response.status_code == 200
    assert response.json()["results"]
    assert all(item["source_type"] == "book" and item["resume_id"] is None for item in response.json()["results"])
    assert all(item["file_name"] == "concepts.pdf" and item["page_start"] == 1 for item in response.json()["results"])


def test_indexed_role_retrieval_batches_queries_without_materializing_collection_metadata(test_context):
    _, service, _, _ = test_context
    (service.books_dir / "statistics.pdf").write_bytes(make_pdf("Regression estimates relationships between variables."))

    class CountingCollection:
        get_calls = 0
        query_calls = 0

        def count(self):
            return 1

        def get(self, **_kwargs):
            self.get_calls += 1
            raise AssertionError("Retrieval should not materialize all chunk metadata to count results.")

        def query(self, *, query_texts, **_kwargs):
            self.query_calls += 1
            return {
                "ids": [["regression-1"] for _ in query_texts],
                "documents": [["Regression estimates relationships between variables."] for _ in query_texts],
                "metadatas": [[{
                    "source_type": "book", "file_name": "statistics.pdf",
                    "book_name": "Statistics", "page_start": 41, "page_end": 41,
                }] for _ in query_texts],
                "distances": [[0.2] for _ in query_texts],
            }

    collection = CountingCollection()
    results = service._search_many(collection, ["regression", "statistical analysis"], 3, where={"source_type": "book"})
    assert collection.query_calls == 1
    assert collection.get_calls == 0
    assert len(results) == 2
    assert all(item["file_name"] == "statistics.pdf" and item["page_start"] == 41 for item in results)


def test_unindexed_resume_is_reported_without_falling_back_to_books(test_context):
    client, service, _, second_id = test_context
    (service.books_dir / "AI_ML & Backend Intern Assignment.pdf").write_bytes(make_pdf("AI ML backend intern assignment reference resources."))
    assert client.post("/api/rag/ingest").json()["indexed"] == 0
    response = client.post("/api/rag/retrieve", json={
        "query": "What technical skills and projects are mentioned in this candidate's resume?",
        "top_k": 5, "include_books": True, "include_resume": True, "resume_id": second_id,
    })
    assert response.status_code == 409
    assert "not been indexed" in response.json()["detail"]


def test_assignment_pdf_is_never_indexed_or_returned_as_book_or_resume_source(test_context):
    client, service, first_id, _ = test_context
    assignment = "AI_ML & Backend Intern Assignment.pdf"
    (service.books_dir / assignment).write_bytes(make_pdf("AI ML backend intern assignment knowledge-base resources."))
    ingest = client.post("/api/rag/ingest").json()
    assert ingest["discovered"] == 0
    assert ingest["indexed"] == 0
    assert client.post(f"/api/rag/resume/index/{first_id}").json()["status"] == "indexed"

    assignment_metadata = service.book_collection.get(where={"file_name": assignment}, include=["metadatas"])["metadatas"]
    assert assignment_metadata == []
    # Simulate a legacy Chroma row: new retrieval must filter it without
    # deleting historical vector data.
    service.book_collection.add(
        ids=["legacy-assignment"],
        documents=["AI ML backend intern assignment reference resources."],
        metadatas=[{
            "source_type": "book", "file_name": assignment,
            "book_name": "AI_ML & Backend Intern Assignment", "page_start": 1,
            "page_end": 1, "chunk_id": 0,
        }],
    )
    book_response = client.post("/api/rag/retrieve", json={
        "query": "AI ML backend intern assignment reference", "include_books": True,
        "include_resume": False,
    })
    assert book_response.status_code == 200
    assert all(item["file_name"] != assignment for item in book_response.json()["results"])
    assert book_response.json()["results"] == []

    resume_response = client.post("/api/rag/retrieve", json={
        "query": "Python programming skills", "include_books": False,
        "include_resume": True, "resume_id": first_id,
    })
    assert resume_response.status_code == 200
    assert resume_response.json()["results"]
    assert all(item["source_type"] == "resume" and item["resume_id"] == first_id for item in resume_response.json()["results"])
    assert all(item["file_name"] != assignment for item in resume_response.json()["results"])


def test_transient_chroma_hnsw_reader_error_retries_once(test_context, monkeypatch):
    _, service, _, _ = test_context
    original_query = service.book_collection.query
    calls = 0

    def query_with_initial_hnsw_error(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InternalError("Error executing plan: Internal error: Error creating hnsw segment reader: Nothing found on disk")
        return original_query(**kwargs)

    monkeypatch.setattr(service.book_collection, "query", query_with_initial_hnsw_error)
    document = "Python learning systems use measured experiments."
    (service.books_dir / "ready.pdf").write_bytes(make_pdf(document))
    service.book_collection.add(
        ids=["hnsw-retry"], documents=[document], embeddings=service._embed([document]),
        metadatas=[{"source_type": "book", "file_name": "ready.pdf", "book_name": "ready", "chunk_id": 0, "page_start": 1, "page_end": 1}],
    )
    result = service.search_books("Python learning system experiments", 1)
    assert result and result[0]["file_name"] == "ready.pdf"
    assert calls == 2


def test_transient_chroma_hnsw_reader_error_can_retry_twice(test_context, monkeypatch):
    _, service, _, _ = test_context
    original_query = service.book_collection.query
    calls = 0

    def query_with_two_initial_hnsw_errors(**kwargs):
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise InternalError("Error executing plan: Internal error: Error creating hnsw segment reader: Nothing found on disk")
        return original_query(**kwargs)

    monkeypatch.setattr(service.book_collection, "query", query_with_two_initial_hnsw_errors)
    document = "Statistical regression estimates relationships between measured variables."
    (service.books_dir / "ready-twice.pdf").write_bytes(make_pdf(document))
    service.book_collection.add(
        ids=["hnsw-retry-twice"], documents=[document], embeddings=service._embed([document]),
        metadatas=[{"source_type": "book", "file_name": "ready-twice.pdf", "book_name": "ready-twice", "chunk_id": 0, "page_start": 1, "page_end": 1}],
    )
    result = service.search_books("statistical regression measured variables", 1)
    assert result and result[0]["file_name"] == "ready-twice.pdf"
    assert calls == 3


def test_resume_retrieval_isolated_between_candidates(test_context):
    client, _, first_id, second_id = test_context
    assert client.post(f"/api/rag/resume/index/{first_id}").status_code == 200
    assert client.post(f"/api/rag/resume/index/{second_id}").status_code == 200
    expected_sources = {
        first_id: ("python-resume.pdf", "Experienced with Python and machine learning model evaluation."),
        second_id: ("design-resume.pdf", "Frontend designer experienced with CSS and accessible interface design."),
    }
    for resume_id, (filename, supported_text) in expected_sources.items():
        response = client.post("/api/rag/retrieve", json={
            "query": "Python CSS accessible interface machine learning", "include_books": False,
            "include_resume": True, "resume_id": resume_id,
        })
        assert response.status_code == 200
        assert response.json()["results"]
        assert all(result["resume_id"] == resume_id and result["source_type"] == "resume" for result in response.json()["results"])
        assert all(result["file_name"] == filename for result in response.json()["results"])
        normalized = lambda value: " ".join(value.split())
        assert any(normalized(supported_text) in normalized(result["text"]) for result in response.json()["results"])


@pytest.mark.parametrize("payload", [
    {"query": ""},
    {"query": "   "},
    {"query": "x"},
    {"query": "a" * 2001},
    {"query": 42},
])
def test_rejects_empty_or_invalid_search_queries(test_context, payload):
    client, _, _, _ = test_context
    assert client.post("/api/rag/search", json=payload).status_code == 422
    retrieve_payload = {**payload, "include_books": True, "include_resume": False}
    assert client.post("/api/rag/retrieve", json=retrieve_payload).status_code == 422


def test_empty_collection_and_no_relevant_matches_return_empty(test_context):
    client, service, _, _ = test_context
    assert service.book_collection.count() == 0
    assert client.post("/api/rag/search", json={"query": "supervised learning"}).json()["results"] == []
    (service.books_dir / "python.pdf").write_bytes(make_pdf("Python programming language and web development frameworks."))
    assert client.post("/api/rag/ingest").json()["indexed"] == 1
    irrelevant = client.post("/api/rag/search", json={"query": "quantum entanglement baseball archaeology"})
    assert irrelevant.status_code == 200
    assert irrelevant.json()["results"] == []


def test_indexes_and_retrieves_only_selected_resume(test_context):
    client, service, first_id, second_id = test_context
    assert client.post(f"/api/rag/resume/index/{first_id}").json()["status"] == "indexed"
    assert client.post(f"/api/rag/resume/index/{second_id}").json()["status"] == "indexed"
    response = client.post("/api/rag/retrieve", json={"query": "Python machine learning", "include_books": False, "include_resume": True, "resume_id": first_id})
    assert response.status_code == 200
    results = response.json()["results"]
    assert results
    assert all(item["source_type"] == "resume" and item["resume_id"] == first_id for item in results)
    assert all(item["file_name"] == "python-resume.pdf" for item in results)
    normalized = lambda value: " ".join(value.split())
    assert any(normalized("Experienced with Python and machine learning model evaluation.") in normalized(item["text"]) for item in results)
    repeat = client.post(f"/api/rag/resume/index/{first_id}").json()
    assert repeat["status"] == "skipped"


def test_combined_retrieval_keeps_book_and_resume_sources_distinct(test_context):
    client, service, resume_id, _ = test_context
    (service.books_dir / "ML textbook.pdf").write_bytes(make_pdf("Machine learning models learn patterns from data with Python."))
    client.post("/api/rag/ingest")
    client.post(f"/api/rag/resume/index/{resume_id}")
    response = client.post("/api/rag/retrieve", json={"query": "Python machine learning", "resume_id": resume_id, "include_books": True, "include_resume": True, "job_role": "Data Scientist"})
    assert response.status_code == 200
    sources = {item["source_type"] for item in response.json()["results"]}
    assert sources == {"book", "resume"}
    assert all((item["page_start"] is not None) if item["source_type"] == "book" else (item["resume_id"] == resume_id) for item in response.json()["results"])


def test_project_aware_combined_retrieval_ranks_explanations_and_preserves_sources(test_context):
    client, service, resume_id, other_resume_id = test_context
    # The hash embedder is deliberately weak; lower only this fixture's
    # configurable cosine threshold so the test isolates ordering behavior.
    service.min_relevance_score = 0.05
    technical_book = "ml-explanations.pdf"
    (service.books_dir / "preface.pdf").write_bytes(make_pdf(
        "Preface. This book is intended for students and practitioners. The chapters describe the organization and purpose of this book."
    ))
    (service.books_dir / technical_book).write_bytes(make_pdf(
        "Introduction to large language models: an LLM is a neural network that predicts tokens. A multi-agent system coordinates agents, function calling lets a model invoke tools, and retrieval-augmented generation uses retrieved passages as context."
    ))
    (service.books_dir / "references.pdf").write_bytes(make_pdf(
        "References [1] https://example.test/a [2] https://example.test/b [3] https://example.test/c."
    ))
    assert client.post("/api/rag/ingest").json()["indexed"] == 3
    assert client.post(f"/api/rag/resume/index/{resume_id}").status_code == 200
    assert client.post(f"/api/rag/resume/index/{other_resume_id}").status_code == 200
    query = "Find machine learning concepts from the books that are relevant to the candidate's projects and skills."
    response = client.post("/api/rag/retrieve", json={
        "query": query, "top_k": 3, "include_books": True, "include_resume": True,
        "resume_id": resume_id,
    })
    assert response.status_code == 200
    results = response.json()["results"]
    book_results = [item for item in results if item["source_type"] == "book"]
    resume_results = [item for item in results if item["source_type"] == "resume"]
    assert book_results and resume_results
    assert book_results[0]["file_name"] == technical_book, [(item["file_name"], item["score"], classify_book_passage(item["text"])) for item in book_results]
    assert book_results[0]["page_start"] == 1 and book_results[0]["page_end"] == 1
    assert all(item["page_start"] is not None for item in book_results)
    assert all(item["resume_id"] == resume_id for item in resume_results)
    assert not any(item["resume_id"] == other_resume_id for item in results)
    assert "neural network" in book_results[0]["text"].casefold()
    assert all(item["score"] == pytest.approx(1 - item["distance"]) for item in results)


def test_unrelated_combined_query_does_not_expand_from_resume_projects(test_context):
    client, service, resume_id, _ = test_context
    (service.books_dir / "llm.pdf").write_bytes(make_pdf(
        "A large language model predicts the next token using neural network parameters."
    ))
    assert client.post("/api/rag/ingest").json()["indexed"] == 1
    assert client.post(f"/api/rag/resume/index/{resume_id}").status_code == 200
    response = client.post("/api/rag/retrieve", json={
        "query": "quantum entanglement baseball archaeology", "top_k": 3,
        "include_books": True, "include_resume": True, "resume_id": resume_id,
    })
    assert response.status_code == 200
    assert all(item["source_type"] != "book" for item in response.json()["results"])


def test_project_queries_use_actual_projects_and_introductions_can_explain():
    profile = {"projects": ["Multi-agent system using LLM function calling and RAG"]}
    variants, concepts = build_project_aware_book_queries("Find relevant concepts", profile)
    assert "multi-agent systems" in concepts
    assert any("retrieval-augmented generation" in variant for variant in variants)
    unrelated_variants, unrelated_concepts = build_project_aware_book_queries("Explain quantum entanglement", profile)
    assert unrelated_concepts == []
    assert len(unrelated_variants) == 1
    assert classify_book_passage("Introduction: A neural network learns from training examples to predict outcomes.") == "technical_explanation"
    assert classify_book_passage("Preface. This book is organized into six chapters.") == "front_matter"
    assert classify_book_passage("What Are Autoencoders? 147 What Are Variational Autoencoders? 150 What Are GANs? 151 Creating a GAN 153.") == "front_matter"


def test_missing_or_invalid_resume_ids_and_source_configuration(test_context):
    client, _, _, _ = test_context
    assert client.post("/api/rag/resume/index/99999").status_code == 404
    assert client.post("/api/rag/retrieve", json={"query": "Python", "include_books": False, "include_resume": True, "resume_id": 99999}).status_code == 404
    assert client.post("/api/rag/retrieve", json={"query": "Python", "include_books": False, "include_resume": True}).status_code == 422
    assert client.post("/api/rag/retrieve", json={"query": "Python", "include_books": False, "include_resume": False}).status_code == 422


def test_resume_delete_removes_candidate_vector_index(test_context):
    client, service, resume_id, _ = test_context
    client.post(f"/api/rag/resume/index/{resume_id}")
    assert service.resume_collection.get(where={"resume_id": resume_id}, include=["metadatas"])["ids"]
    response = client.delete(f"/api/resume/{resume_id}")
    assert response.status_code == 204
    assert not service.resume_collection.get(where={"resume_id": resume_id}, include=["metadatas"])["ids"]
