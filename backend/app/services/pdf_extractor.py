import pymupdf


class PdfExtractionError(ValueError):
    """Raised when a PDF cannot provide usable selectable text."""


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text from every page and distinguish blank from scanned PDFs."""
    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (pymupdf.FileDataError, ValueError, RuntimeError) as exc:
        raise PdfExtractionError("The uploaded file is corrupted or is not a readable PDF.") from exc

    try:
        if document.is_encrypted:
            raise PdfExtractionError("Password-protected PDFs are not supported.")
        if document.page_count == 0:
            raise PdfExtractionError("The PDF contains no pages.")

        page_text: list[str] = []
        has_page_images = False
        for page in document:
            page_text.append(page.get_text("text", sort=True))
            has_page_images = (
                has_page_images
                or bool(page.get_image_info())
                or bool(page.get_images(full=True))
            )

        extracted = "\n".join(page_text).strip()
        if extracted:
            return extracted
        if has_page_images:
            raise PdfExtractionError(
                "This PDF appears to contain scanned pages with no selectable text. OCR is required."
            )
        raise PdfExtractionError(
            "No text was found in this PDF. It may be blank; scanned resumes require OCR."
        )
    except PdfExtractionError:
        raise
    except (pymupdf.FileDataError, ValueError, RuntimeError) as exc:
        raise PdfExtractionError("Text could not be extracted from this PDF.") from exc
    finally:
        document.close()
