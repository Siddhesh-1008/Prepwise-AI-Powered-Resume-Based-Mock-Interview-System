"""Small deterministic quality adjustment for book passages.

The adjustment affects ordering only. API ``score`` remains cosine similarity.
"""

import re
from collections.abc import Sequence
from typing import Any


_REFERENCE_CUES = re.compile(r"\b(references|bibliography|works cited|index)\b", re.I)
_FRONT_CUES = re.compile(r"\b(preface|foreword|acknowledg(?:e)?ments|copyright|table of contents)\b", re.I)
_EXPLANATION_CUES = re.compile(
    r"\b(is a|are a|refers to|defined as|works by|consists of|algorithm|training examples|"
    r"learns? from|optimizes?|predicts?|classification|regression|embedding|gradient|"
    r"neural network|model parameters|searches? through|retrieval|generative|language model)\b",
    re.I,
)
_GENERIC_BOOK_CUES = re.compile(r"\b(this book|chapters? \d|we hope|in this chapter|the book is organized)\b", re.I)
_CITATION_CUE = re.compile(r"(?:https?://|\[[0-9]{1,3}\]|\bet al\.)", re.I)
_TOC_ENTRY = re.compile(r"\?\s*\d{1,3}\b")


def classify_book_passage(text: str) -> str:
    """Identify obvious non-explanatory sections without blanket intro suppression."""
    if _REFERENCE_CUES.search(text) or (len(_CITATION_CUE.findall(text)) >= 4 and not _EXPLANATION_CUES.search(text)):
        return "references"
    # Several question-title/page-number pairs are a stronger TOC signal than
    # a single technical word in the heading list.
    if len(_TOC_ENTRY.findall(text)) >= 3:
        return "front_matter"
    if _FRONT_CUES.search(text) and not _EXPLANATION_CUES.search(text):
        return "front_matter"
    if _GENERIC_BOOK_CUES.search(text) and not _EXPLANATION_CUES.search(text):
        return "generic_introduction"
    if _EXPLANATION_CUES.search(text):
        return "technical_explanation"
    return "general"


def _contains_concept(text: str, concept: str) -> bool:
    tokens = re.findall(r"[a-z0-9]+", concept.casefold())
    if not tokens:
        return False
    phrase = r"(?<![a-z0-9])" + r"[\W_]+".join(map(re.escape, tokens)) + r"(?![a-z0-9])"
    if re.search(phrase, text, re.I):
        return True
    aliases = {
        "large language models": ("llm", "gpt"),
        "multi-agent systems": ("multi agent", "agent orchestration"),
        "tool and function calling": ("tool calling", "function calling"),
        "retrieval-augmented generation": ("rag", "retrieval augmented generation"),
        "embedding-based search": ("embeddings", "vector search"),
        "natural language processing": ("nlp",),
        "model evaluation": ("llm evaluation", "rag evaluation"),
        "generative AI": ("genai",),
    }
    return any(re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", text, re.I) for alias in aliases.get(concept, ()))


def rerank_book_passages(
    passages: Sequence[dict[str, Any]], concepts: Sequence[str], limit: int,
) -> list[dict[str, Any]]:
    """Order by cosine + bounded concept/explanation signals - section penalties.

    Concept overlap is +0.08 per distinct concept (capped at +0.24), a technical
    explanation gets +0.04; generic introductions lose 0.08, explicit front matter
    0.28 and references 0.40. These are ordering weights, never reported scores.
    """
    def rank(item: dict[str, Any]) -> tuple[float, float]:
        text = str(item.get("text", ""))
        section = classify_book_passage(text)
        overlap = sum(_contains_concept(text, concept) for concept in concepts)
        bonus = min(0.24, overlap * 0.08)
        if section == "technical_explanation":
            bonus += 0.04
        penalty = {"references": 0.40, "front_matter": 0.28, "generic_introduction": 0.08}.get(section, 0.0)
        return (float(item["score"]) + bonus - penalty, float(item["score"]))

    return sorted(passages, key=rank, reverse=True)[:limit]
