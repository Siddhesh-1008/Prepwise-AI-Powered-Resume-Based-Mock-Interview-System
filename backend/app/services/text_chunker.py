from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    text: str
    chunk_index: int
    page_start: int
    page_end: int


def chunk_pages(pages: list[str], chunk_size: int = 1000, overlap: int = 150) -> list[TextChunk]:
    """Pack page text into bounded chunks and preserve the pages each chunk spans."""
    if chunk_size < 100:
        raise ValueError("Chunk size must be at least 100 characters.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    segments: list[tuple[int, str, int, int]] = []
    parts: list[str] = []
    cursor = 0
    for page_number, raw in enumerate(pages, start=1):
        page_text = " ".join(raw.split())
        if not page_text:
            continue
        if parts:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(page_text)
        cursor += len(page_text)
        segments.append((page_number, page_text, start, cursor))

    text = "".join(parts)
    if not text:
        return []

    chunks: list[TextChunk] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer a nearby word/paragraph boundary without creating tiny chunks.
            boundary = max(text.rfind("\n", start + int(chunk_size * 0.75), end), text.rfind(" ", start + int(chunk_size * 0.75), end))
            if boundary > start:
                end = boundary
        body = text[start:end].strip()
        if body:
            touched = [number for number, _page, left, right in segments if left < end and right > start]
            chunks.append(TextChunk(body, len(chunks), min(touched), max(touched)))
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks
