import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from time import sleep
from typing import Any, Mapping

import chromadb
from chromadb.errors import InternalError
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.book_index import BookIndex
from app.db.models.resume import Resume
from app.services.book_ingestion import (
    BookExtractionError, discover_book_pdfs, extract_book_pdf, fingerprint_book_pdf,
    is_excluded_book_reference,
)
from app.services.book_reranker import rerank_book_passages
from app.services.query_builder import build_book_search_query, build_project_aware_book_queries
from app.services.role_analysis import RoleBrief, concepts_supported_by_resume, role_query_variants
from app.services.text_chunker import chunk_pages

logger = logging.getLogger(__name__)


class RagServiceError(RuntimeError):
    """Raised when the local vector store or embedding model is unavailable."""


class RagService:
    BOOK_COLLECTION = "book_knowledge"
    RESUME_COLLECTION = "resume_knowledge"

    def __init__(
        self,
        books_dir: Path,
        chroma_dir: Path,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        min_relevance_score: float = 0.35,
        min_resume_relevance_score: float = 0.20,
        embedding_cache_dir: Path | None = None,
        embedding_function: Any | None = None,
        client: Any | None = None,
    ) -> None:
        self.books_dir = Path(books_dir)
        self.chroma_dir = Path(chroma_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_relevance_score = min_relevance_score
        self.min_resume_relevance_score = min_resume_relevance_score
        self.embedding_cache_dir = Path(embedding_cache_dir) if embedding_cache_dir else self.chroma_dir.parent / "embedding_model"
        try:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            # Chroma's ONNX MiniLM helper defaults under the current user's home;
            # redirect its model files into our writable, git-ignored backend data.
            self.embedding_cache_dir.mkdir(parents=True, exist_ok=True)
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = self.embedding_cache_dir.resolve() / "all-MiniLM-L6-v2"
            self.client = client or chromadb.PersistentClient(path=str(self.chroma_dir))
            self.embedding_function = embedding_function or DefaultEmbeddingFunction()
            self.book_collection = self.client.get_or_create_collection(
                name=self.BOOK_COLLECTION,
                embedding_function=self.embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
            self.resume_collection = self.client.get_or_create_collection(
                name=self.RESUME_COLLECTION,
                embedding_function=self.embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            logger.exception("Could not initialize the local ChromaDB store")
            raise RagServiceError("The local vector database could not be initialized.") from exc
        self._lock = RLock()

    def list_books(self, db: Session) -> list[dict[str, Any]]:
        records = {record.file_name: record for record in db.scalars(select(BookIndex)).all()}
        result: list[dict[str, Any]] = []
        for path in discover_book_pdfs(self.books_dir):
            relative = path.relative_to(self.books_dir.resolve()).as_posix()
            stats = path.stat()
            record = records.get(relative)
            status = "not_indexed"
            message = None
            pages = chunks = 0
            indexed_at = None
            if record is not None:
                status = record.status
                message = record.error_message
                pages = record.page_count
                chunks = record.chunk_count
                indexed_at = record.indexed_at
                if record.status == "indexed" and (
                    record.file_size != stats.st_size or record.mtime_ns != stats.st_mtime_ns
                ):
                    status = "out_of_date"
                    message = "The PDF changed since it was last indexed. Re-index books to update it."
            result.append({
                "book_name": path.stem,
                "file_name": relative,
                "file_size": stats.st_size,
                "status": status,
                "page_count": pages,
                "chunk_count": chunks,
                "message": message,
                "indexed_at": indexed_at,
            })
        return result

    def ingest_books(self, db: Session) -> dict[str, Any]:
        paths = discover_book_pdfs(self.books_dir)
        items: list[dict[str, Any]] = []
        for path in paths:
            relative = path.relative_to(self.books_dir.resolve()).as_posix()
            stats = path.stat()
            record = db.get(BookIndex, relative)
            if record is None:
                record = BookIndex(file_name=relative, book_name=path.stem)
                db.add(record)
                db.flush()
            try:
                source_hash, file_size, mtime_ns = fingerprint_book_pdf(path, self.books_dir)
                if record.source_hash == source_hash and record.status == "indexed":
                    with self._lock:
                        current = self.book_collection.get(
                            where={"$and": [{"file_name": relative}, {"source_hash": source_hash}]},
                            include=["metadatas"],
                        )
                    if len(current.get("ids", [])) == record.chunk_count:
                        record.file_size = file_size
                        record.mtime_ns = mtime_ns
                        record.error_message = None
                        items.append(self._ingest_item(path.stem, relative, "skipped", record.page_count, record.chunk_count))
                        continue

                book = extract_book_pdf(path, self.books_dir, self.chunk_size, self.chunk_overlap)
                if not book.chunks:
                    raise BookExtractionError("No text chunks were produced from this PDF.")

                with self._lock:
                    current = self.book_collection.get(
                        where={"$and": [{"file_name": relative}, {"source_hash": book.source_hash}]},
                        include=["metadatas"],
                    )
                    if record.source_hash == book.source_hash and len(current.get("ids", [])) == record.chunk_count:
                        record.status = "indexed"
                        record.file_size = book.file_size
                        record.mtime_ns = book.mtime_ns
                        record.page_count = len(book.pages)
                        record.error_message = None
                        items.append(self._ingest_item(book.book_name, relative, "skipped", len(book.pages), record.chunk_count))
                        continue

                    documents = [chunk.text for chunk in book.chunks]
                    embeddings = self._embed(documents)
                    ids = [
                        hashlib.sha256(f"{relative}:{book.source_hash}:{chunk.chunk_index}".encode("utf-8")).hexdigest()
                        for chunk in book.chunks
                    ]
                    metadatas = [
                        {
                            "source_type": "book",
                            "book_name": book.book_name,
                            "file_name": relative,
                            "source_hash": book.source_hash,
                            "chunk_id": chunk.chunk_index,
                            "page_start": chunk.page_start,
                            "page_end": chunk.page_end,
                        }
                        for chunk in book.chunks
                    ]
                    try:
                        batch_size = 64
                        for offset in range(0, len(ids), batch_size):
                            end = offset + batch_size
                            self.book_collection.upsert(
                                ids=ids[offset:end], documents=documents[offset:end],
                                embeddings=embeddings[offset:end], metadatas=metadatas[offset:end],
                            )
                    except Exception:
                        self.book_collection.delete(where={"$and": [{"file_name": relative}, {"source_hash": book.source_hash}]})
                        raise
                    self.book_collection.delete(where={"$and": [{"file_name": relative}, {"source_hash": {"$ne": book.source_hash}}]})

                record.book_name = book.book_name
                record.source_hash = book.source_hash
                record.file_size = book.file_size
                record.mtime_ns = book.mtime_ns
                record.page_count = len(book.pages)
                record.chunk_count = len(book.chunks)
                record.status = "indexed"
                record.error_message = None
                record.indexed_at = datetime.now(timezone.utc)
                items.append(self._ingest_item(book.book_name, relative, "indexed", len(book.pages), len(book.chunks)))
            except BookExtractionError as exc:
                record.status = "error"
                record.error_message = str(exc)
                items.append(self._ingest_item(path.stem, relative, "error", 0, 0, str(exc)))
            except Exception as exc:
                logger.exception("Book indexing failed for %s", relative)
                record.status = "error"
                record.error_message = "Indexing failed. Check the API logs and local embedding model setup."
                items.append(self._ingest_item(path.stem, relative, "error", 0, 0, record.error_message))
            finally:
                db.commit()

        summary = {
            "discovered": len(paths),
            "indexed": sum(item["status"] == "indexed" for item in items),
            "skipped": sum(item["status"] == "skipped" for item in items),
            "failed": sum(item["status"] == "error" for item in items),
            "page_count": sum(item["page_count"] for item in items),
            "chunk_count": sum(item["chunk_count"] for item in items),
            "books": items,
        }
        return summary

    @staticmethod
    def _ingest_item(book_name: str, file_name: str, status: str, pages: int, chunks: int, message: str | None = None) -> dict[str, Any]:
        return {"book_name": book_name, "file_name": file_name, "status": status, "page_count": pages, "chunk_count": chunks, "message": message}

    def index_resume(self, resume: Resume) -> dict[str, Any]:
        profile = resume.parsed_profile or {}
        profile_lines = [
            f"{label.replace('_', ' ').title()}: {', '.join(value) if isinstance(value, list) else value}"
            for label, value in profile.items()
            if value
        ]
        source_text = "\n".join([
            f"Candidate resume profile for resume ID {resume.id}.",
            "Reviewed structured profile:",
            *profile_lines,
            "Extracted resume document text:",
            resume.extracted_text or "",
        ]).strip()
        if not source_text or source_text.endswith("text:"):
            raise ValueError("This resume has no text or profile content available to index.")
        content_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
        with self._lock:
            existing = self.resume_collection.get(where={"resume_id": resume.id}, include=["metadatas"])
            metadata = existing.get("metadatas") or []
            if metadata and all(item.get("content_hash") == content_hash for item in metadata):
                return {"resume_id": resume.id, "status": "skipped", "chunk_count": len(metadata)}

            chunks = chunk_pages([source_text], chunk_size=self.chunk_size, overlap=self.chunk_overlap)
            if not chunks:
                raise ValueError("No resume text chunks were produced.")
            documents = [chunk.text for chunk in chunks]
            embeddings = self._embed(documents)
            ids = [f"resume-{resume.id}-{content_hash[:16]}-{chunk.chunk_index}" for chunk in chunks]
            metadatas = [
                {
                    "source_type": "resume",
                    "resume_id": resume.id,
                    "file_name": resume.original_filename,
                    "content_hash": content_hash,
                    "chunk_id": chunk.chunk_index,
                }
                for chunk in chunks
            ]
            try:
                self.resume_collection.upsert(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
                self.resume_collection.delete(where={"$and": [{"resume_id": resume.id}, {"content_hash": {"$ne": content_hash}}]})
            except Exception:
                self.resume_collection.delete(where={"$and": [{"resume_id": resume.id}, {"content_hash": content_hash}]})
                raise
        return {"resume_id": resume.id, "status": "indexed", "chunk_count": len(chunks)}

    def delete_resume_index(self, resume_id: int) -> None:
        with self._lock:
            self.resume_collection.delete(where={"resume_id": resume_id})

    def search_books(self, query: str, top_k: int, job_role: str | None = None) -> list[dict[str, Any]]:
        contextual_query = build_book_search_query(query, job_role)
        pool = self._search(self.book_collection, contextual_query, min(30, max(top_k * 4, top_k)), where={"source_type": "book"})
        return rerank_book_passages(pool, [], top_k)

    def search_books_for_resume(
        self, query: str, profile: Mapping[str, object], top_k: int, job_role: str | None = None,
    ) -> list[dict[str, Any]]:
        variants, concepts = build_project_aware_book_queries(query, profile, job_role)
        pool_size = min(30, max(top_k * 4, top_k))
        by_chunk: dict[tuple[str, str], dict[str, Any]] = {}
        for item in self._search_many(self.book_collection, variants, pool_size, where={"source_type": "book"}):
            key = (item["file_name"], str(item["chunk_id"]))
            previous = by_chunk.get(key)
            if previous is None or item["score"] > previous["score"]:
                by_chunk[key] = item
        return rerank_book_passages(list(by_chunk.values()), concepts, top_k)

    def search_books_for_role(
        self, role: str, role_brief: RoleBrief, profile: Mapping[str, object], top_k: int,
    ) -> list[dict[str, Any]]:
        """Search the selected role first; resume-matched probes are secondary."""
        core_concepts = role_brief.core_concepts or role_brief.technical_concepts
        adjacent_concepts = role_brief.adjacent_concepts
        role_concepts = role_brief.prioritized_concepts
        queries = role_query_variants(role, role_brief)
        if not queries:
            return []
        pool_size = min(40, max(top_k * 5, top_k))
        base = self._search_many(self.book_collection, queries, pool_size, where={"source_type": "book"})
        # Resume text can refine ranking only after the role-first retrieval.
        personalized = concepts_supported_by_resume(role_concepts, dict(profile))
        ranked = rerank_book_passages(base, role_concepts, top_k * 2)
        for item in ranked:
            item["core_concept_matches"] = sum(
                self._concept_present(str(item.get("text", "")), concept) for concept in core_concepts
            )
            item["adjacent_concept_matches"] = sum(
                self._concept_present(str(item.get("text", "")), concept) for concept in adjacent_concepts
            )
            item["role_concept_matches"] = sum(
                self._concept_present(str(item.get("text", "")), concept) for concept in role_concepts
            )
            item["resume_concept_matches"] = sum(
                self._concept_present(str(item.get("text", "")), concept) for concept in personalized
            )
        # Concept match and explanatory quality affect ordering only; the public
        # score remains the original cosine similarity from Chroma.
        ranked.sort(key=lambda item: (
            item["core_concept_matches"], item["adjacent_concept_matches"],
            item["resume_concept_matches"], item["score"],
        ), reverse=True)
        return ranked[:top_k]

    @staticmethod
    def _concept_present(text: str, concept: str) -> bool:
        terms = [term for term in re.findall(r"[a-z0-9+#]+", concept.casefold()) if len(term) > 2]
        text_terms = set(re.findall(r"[a-z0-9+#]+", text.casefold()))
        if not terms:
            return False
        overlap = sum(term in text_terms for term in terms)
        # A single concept token must match exactly. For compound concepts,
        # require a substantial token overlap; substring coincidences such as
        # "SQL" inside "NoSQL" cannot make a passage look role-core.
        return overlap >= (1 if len(terms) == 1 else max(2, (2 * len(terms) + 2) // 3))

    def search_resume(self, query: str, resume_id: int, top_k: int) -> list[dict[str, Any]]:
        return self._search(
            self.resume_collection,
            query,
            top_k,
            where={"$and": [{"source_type": "resume"}, {"resume_id": resume_id}]},
            min_score=self.min_resume_relevance_score,
        )

    def has_resume_index(self, resume_id: int) -> bool:
        """Return whether this candidate has source-validated chunks in the resume collection."""
        with self._lock:
            result = self.resume_collection.get(
                where={"$and": [{"source_type": "resume"}, {"resume_id": resume_id}]},
                include=["metadatas"],
            )
        return bool(result.get("ids"))

    def retrieve(
        self, query: str, top_k: int, job_role: str | None, resume_id: int | None,
        resume_profile: Mapping[str, object] | None = None,
    ) -> list[dict[str, Any]]:
        results = (
            self.search_books_for_resume(query, resume_profile, top_k, job_role)
            if resume_id is not None and resume_profile is not None
            else self.search_books(query, top_k, job_role)
        )
        if resume_id is not None:
            results.extend(self.search_resume(query, resume_id, top_k))
        # Keep the independently ranked book list intact, followed by the
        # selected candidate's separately filtered resume evidence.
        return results[:top_k * (2 if resume_id is not None else 1)]

    def _search(
        self,
        collection: Any,
        query: str,
        top_k: int,
        where: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        return self._search_many(collection, [query], top_k, where, min_score)

    def _search_many(
        self,
        collection: Any,
        queries: list[str],
        top_k: int,
        where: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        relevance_threshold = self.min_relevance_score if min_score is None else min_score
        with self._lock:
            # Collection.count() is constant-time metadata-wise; counting a
            # filtered collection via get() materialized every matching chunk
            # before each vector query.
            count = collection.count()
            if count == 0:
                return []
            for attempt in range(3):
                try:
                    response = collection.query(
                        query_texts=queries, n_results=min(top_k, count), where=where,
                        include=["documents", "metadatas", "distances"],
                    )
                    break
                except InternalError as exc:
                    # Chroma can briefly expose an HNSW segment before its
                    # reader file is ready. Retry only that transient condition;
                    # persistent or unrelated index failures still surface.
                    if attempt == 2 or "Error creating hnsw segment reader: Nothing found on disk" not in str(exc):
                        raise
                    logger.warning("Chroma HNSW reader was not ready; retrying the same query attempt=%d", attempt + 1)
                    sleep(0.1 * (attempt + 1))
        output = []
        result_sets = zip(
            response.get("ids", []), response.get("documents", []),
            response.get("metadatas", []), response.get("distances", []), strict=False,
        )
        for ids, documents, metadatas, distances in result_sets:
            for identifier, document, metadata, distance in zip(ids, documents, metadatas, distances, strict=False):
                result = {
                    "chunk_id": metadata.get("chunk_id", identifier),
                    "source_type": metadata.get("source_type", "book"),
                    "book_name": metadata.get("book_name"),
                    "file_name": metadata.get("file_name", ""),
                    "page_start": metadata.get("page_start"),
                    "page_end": metadata.get("page_end"),
                    "resume_id": metadata.get("resume_id"),
                    "text": document,
                    "distance": float(distance),
                    # Chroma cosine distance is 1 - cosine similarity; this
                    # clamped value is a vector score, never answer accuracy.
                    "score": max(0.0, min(1.0, 1 - float(distance))),
                }
                if result["source_type"] == "book":
                    if any(is_excluded_book_reference(reference) for reference in (
                        result["file_name"], result["book_name"],
                    )) or not self._is_current_book_file(result["file_name"]):
                        # Leave stale indexed chunks intact, but never return
                        # missing PDFs or the assignment handout as evidence.
                        continue
                if result["score"] >= relevance_threshold:
                    output.append(result)
        return output

    def _is_current_book_file(self, file_name: str) -> bool:
        root = self.books_dir.resolve()
        candidate = (root / file_name).resolve()
        return (
            candidate.is_relative_to(root)
            and candidate.suffix.casefold() == ".pdf"
            and candidate.is_file()
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            vectors = self.embedding_function(texts)
            if hasattr(vectors, "tolist"):
                vectors = vectors.tolist()
            result = [[float(value) for value in vector] for vector in vectors]
            if len(result) != len(texts) or any(not vector for vector in result):
                raise ValueError("The embedding model returned an unexpected vector count or empty vector.")
            return result
        except Exception as exc:
            logger.exception("Local embedding generation failed")
            raise RagServiceError(
                "Local embedding generation failed. Check that the MiniLM model is available and retry."
            ) from exc
