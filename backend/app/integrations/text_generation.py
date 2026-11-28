"""Backend-only text generation provider abstraction and local Ollama adapter."""

from abc import ABC, abstractmethod
import json
import logging
import socket
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


def _response_schema(prompt: str) -> dict | str:
    """Ask Ollama's constrained JSON mode for the exact requested question count."""
    if prompt.startswith("ROLE_ANALYSIS_JSON"):
        return {
            "type": "object",
            "properties": {
                "responsibilities": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 8},
                "core_concepts": {"type": "array", "items": {"type": "string"}, "minItems": 5, "maxItems": 8},
                "adjacent_concepts": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                "quality_concerns": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 8},
            },
            "required": ["responsibilities", "core_concepts", "adjacent_concepts", "quality_concerns"],
            "additionalProperties": False,
        }
    try:
        context = json.loads(prompt.rsplit("Context JSON:\n", 1)[1])
        count = context["configuration"]["question_count"]
        source_ids = [item["source_id"] for item in context["evidence_sources"]]
        topics = context["topic_plan"]
        hard_technical = (
            context.get("configuration", {}).get("interview_type") == "Technical"
            and context.get("configuration", {}).get("difficulty") == "Hard"
            and bool(topics)
            and bool(topics[0].get("label"))
        )
        topic_ids = [item["topic_id"] for item in context["topic_plan"]]
        difficulty_fit = {"Easy": "basic", "Medium": "applied", "Hard": "advanced"}[context["configuration"]["difficulty"]]
    except (IndexError, KeyError, TypeError, json.JSONDecodeError):
        return "json"
    categories = [
        "Technical fundamentals", "Resume-based", "Project deep-dive", "Programming language",
        "Framework and technology", "Practical implementation", "Scenario-based",
        "Problem-solving", "Role-specific conceptual", "Behavioral",
    ]
    if context.get("configuration", {}).get("interview_type") == "Technical":
        categories = [category for category in categories if category != "Behavioral"]
    question_properties = {
        "question": {"type": "string", "minLength": 20, "maxLength": 1000},
        "topic_id": {"type": "string", "enum": topic_ids},
        "difficulty_fit": {"type": "string", "enum": [difficulty_fit]},
        "category": {"type": "string", "enum": categories},
        "related_skill": {"type": ["string", "null"], "maxLength": 120},
        "project_reference": {"type": ["string", "null"], "maxLength": 500},
        "evidence_ids": {
            "type": "array", "minItems": 1, "maxItems": 4, "uniqueItems": True,
            "items": {"type": "string", "enum": source_ids},
        },
        "relevance_explanation": {"type": "string", "minLength": 8, "maxLength": 500},
    }
    question_required = [
        "question", "topic_id", "difficulty_fit", "category", "related_skill", "project_reference",
        "evidence_ids", "relevance_explanation",
    ]
    if hard_technical:
        # The single planned topic is explicit in the structured response and
        # assembled into the final question before the normal validators run.
        question_properties.update({
            "question": {"type": "string", "minLength": 1, "maxLength": 1000},
            "topic_focus": {"type": "string", "enum": [topics[0]["label"]]},
            "scenario": {
                "type": "string", "minLength": 8, "maxLength": 180,
                "description": "A technical problem involving a system, dataset, model, code, process, or technical artifact; never a people-management scenario.",
            },
            "observation": {
                "type": "string", "minLength": 8, "maxLength": 180,
                "description": "A concrete technical condition, measurement, comparison, or observed result tied to the planned topic.",
            },
            "reasoning_action": {
                "type": "string", "minLength": 5, "maxLength": 180,
                "description": "An analytical technical action such as diagnose, interpret, compare, or justify a technical choice.",
            },
            "decision_check": {
                "type": "string", "minLength": 5, "maxLength": 180,
                "description": "A technical decision or evidence check that would validate or change the conclusion.",
            },
        })
        question_required = [
            field for field in question_required if field != "question"
        ] + ["topic_focus", "scenario", "observation", "reasoning_action", "decision_check"]
    return {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array", "minItems": count, "maxItems": count,
                "items": {
                    "type": "object",
                    "properties": question_properties,
                    "required": question_required,
                    "additionalProperties": False,
                },
            },
        },
        "required": ["questions"],
        "additionalProperties": False,
    }


def _requested_count(prompt: str) -> int | None:
    try:
        return int(json.loads(prompt.rsplit("Context JSON:\n", 1)[1])["configuration"]["question_count"])
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


class GenerationProviderError(RuntimeError):
    """Base error for text generation failures."""


class ProviderUnavailableError(GenerationProviderError):
    pass


class ProviderTimeoutError(GenerationProviderError):
    pass


class ProviderResponseError(GenerationProviderError):
    pass


class TextGenerationProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate one text response from a bounded prompt."""


class OllamaProvider(TextGenerationProvider):
    provider_name = "ollama"

    def __init__(self, base_url: str, model_name: str, timeout_seconds: float = 90, retries: int = 1) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.retries = max(0, min(retries, 2))

    def generate(self, prompt: str) -> str:
        started = perf_counter()
        requested_count = _requested_count(prompt)
        # Respect the configured backend deadline for every call. A one-topic
        # HR replacement can take longer than 30 seconds on a local model;
        # applying a separate short cap here bypassed LLM_TIMEOUT_SECONDS.
        call_timeout = self.timeout_seconds
        body = json.dumps({
            "model": self.model_name,
            "stream": False,
            "format": _response_schema(prompt),
            "messages": [
                {"role": "system", "content": "Return only valid JSON matching the requested schema. Do not invent candidate or source details."},
                {"role": "user", "content": prompt},
            ],
            # A bounded output prevents the model from spending minutes on
            # verbose explanations when the session asks for many questions.
            # A modest temperature helps vary question angles while the schema
            # keeps output fields and requested count constrained.
            # Give targeted replacement calls more variety after the prompt
            # already includes the accepted questions to avoid repeating them.
            "options": {
                # Most application calls request a single planned topic. A
                # lower temperature improves topic adherence; each replacement
                # still gets a fresh call and explicit anti-duplicate context.
                "temperature": 0.2 if requested_count == 1 else 0.4,
                # A slot contains one concise question and a short rationale;
                # bound tokens accordingly to avoid multi-minute local calls.
                "num_predict": min(3600, max(512, (requested_count or 20) * 180)),
                "num_ctx": 6144,
            },
        }).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/chat", data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urlopen(request, timeout=call_timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                content = payload.get("message", {}).get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ProviderResponseError("Ollama returned no generated text.")
                logger.info(
                    "Ollama generation completed model=%s elapsed_seconds=%.2f prompt_chars=%d response_chars=%d",
                    self.model_name, perf_counter() - started, len(prompt), len(content),
                )
                return content
            except (TimeoutError, socket.timeout) as exc:
                last_error = exc
                if attempt == self.retries:
                    logger.warning(
                        "Ollama generation timed out model=%s elapsed_seconds=%.2f timeout_seconds=%s",
                        self.model_name, perf_counter() - started, call_timeout,
                    )
                    raise ProviderTimeoutError(
                        f"Ollama did not respond within {call_timeout:g} seconds. Check that the model is running and retry."
                    ) from exc
            except HTTPError as exc:
                detail = exc.read(500).decode("utf-8", errors="replace")
                if exc.code == 404:
                    raise ProviderUnavailableError(
                        f"Ollama model '{self.model_name}' is unavailable. Install it locally with: ollama pull {self.model_name}"
                    ) from exc
                raise ProviderResponseError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
            except URLError as exc:
                last_error = exc
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    if attempt == self.retries:
                        raise ProviderTimeoutError(
                            f"Ollama did not respond within {call_timeout:g} seconds. Check that the model is running and retry."
                        ) from exc
                    continue
                if attempt == self.retries:
                    raise ProviderUnavailableError(
                        "The local Ollama service is unavailable. Install Ollama, start it, and retry question generation."
                    ) from exc
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError, AttributeError) as exc:
                logger.warning("Ollama returned an unreadable response: %s", type(exc).__name__)
                raise ProviderResponseError("Ollama returned an invalid response. Retry generation.") from exc
        raise ProviderUnavailableError("Ollama is unavailable.") from last_error
