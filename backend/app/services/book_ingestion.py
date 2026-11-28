import hashlib
from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf

from app.services.text_chunker import TextChunk, chunk_pages


def is_excluded_book_reference(value: str | None) -> bool:
    """Filter the assignment handout, which is not a technical book source."""
    if not value:
        return False
    stem = Path(value).stem.casefold()
    normalized = re.sub(r"[^a-z0-9]+", " ", stem).strip()
    return normalized == "ai ml backend intern assignment"


class BookExtractionError(ValueError):
    """A book PDF could not produce usable selectable text."""


@dataclass(frozen=True)
class BookDocument:
    path: Path
    file_name: str
    book_name: str
    source_hash: str
    file_size: int
    mtime_ns: int
    pages: list[str]
    chunks: list[TextChunk]


def discover_book_pdfs(books_dir: Path) -> list[Path]:
    root = books_dir.resolve()
    if not root.is_dir():
        return []
    discovered: list[Path] = []
    for path in root.rglob("*"):
        if path.suffix.casefold() != ".pdf" or not path.is_file() or is_excluded_book_reference(path.name):
            continue
        resolved = path.resolve()
        if resolved.is_relative_to(root):
            discovered.append(resolved)
    return sorted(discovered, key=lambda item: item.relative_to(root).as_posix().casefold())


def fingerprint_book_pdf(path: Path, books_dir: Path) -> tuple[str, int, int]:
    """Hash a source incrementally so unchanged books can skip PDF parsing and embedding."""
    root = books_dir.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise BookExtractionError("The PDF path is outside the configured Books directory.")
    try:
        before = resolved.stat()
        digest = hashlib.sha256()
        with resolved.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        after = resolved.stat()
    except OSError as exc:
        raise BookExtractionError("The PDF could not be read from the Books directory.") from exc
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise BookExtractionError("The PDF changed while it was being checked. Retry ingestion.")
    return digest.hexdigest(), after.st_size, after.st_mtime_ns


def extract_book_pdf(path: Path, books_dir: Path, chunk_size: int, overlap: int) -> BookDocument:
    root = books_dir.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise BookExtractionError("The PDF path is outside the configured Books directory.")
    try:
        source = resolved.read_bytes()
        document = pymupdf.open(stream=source, filetype="pdf")
    except (OSError, pymupdf.FileDataError, ValueError, RuntimeError) as exc:
        raise BookExtractionError("The PDF is corrupted, unreadable, or could not be opened.") from exc

    try:
        if document.is_encrypted:
            raise BookExtractionError("Password-protected PDFs cannot be indexed.")
        if document.page_count == 0:
            raise BookExtractionError("The PDF contains no pages.")
        pages: list[str] = []
        has_images = False
        for page in document:
            pages.append(page.get_text("text", sort=True))
            has_images = has_images or bool(page.get_image_info()) or bool(page.get_images(full=True))
        if not any(page.strip() for page in pages):
            if has_images:
                raise BookExtractionError("No selectable text was found; OCR is required for this scanned PDF.")
            raise BookExtractionError("The PDF contains no extractable text.")
    except BookExtractionError:
        raise
    except (pymupdf.FileDataError, ValueError, RuntimeError) as exc:
        raise BookExtractionError("Text extraction failed for this PDF.") from exc
    finally:
        document.close()

    relative = resolved.relative_to(root).as_posix()
    stats = resolved.stat()
    content_hash = hashlib.sha256(source).hexdigest()
    return BookDocument(
        path=resolved,
        file_name=relative,
        book_name=resolved.stem,
        source_hash=content_hash,
        file_size=stats.st_size,
        mtime_ns=stats.st_mtime_ns,
        pages=pages,
        chunks=chunk_pages(pages, chunk_size=chunk_size, overlap=overlap),
    )
