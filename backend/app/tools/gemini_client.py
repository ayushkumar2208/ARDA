from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from google import genai
from google.genai import types

from app.config import (
    GOOGLE_API_KEY,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
)


logger = logging.getLogger(__name__)

_CLIENT: genai.Client | None = None


def is_gemini_configured() -> bool:
    """Return True if a Google API key is configured."""
    return bool(GOOGLE_API_KEY and GOOGLE_API_KEY.strip())


def get_gemini_client() -> genai.Client:
    """Create and cache a Gemini client."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT

    if not is_gemini_configured():
        raise RuntimeError(
            "GOOGLE_API_KEY is not configured. Set it in .env to enable Gemini."
        )

    _CLIENT = genai.Client(api_key=GOOGLE_API_KEY.strip())
    return _CLIENT


def extract_json_payload(raw_text: str) -> Any:
    """
    Extract and parse JSON from a Gemini response, tolerating markdown
    code fences or surrounding prose.
    """
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response from Gemini.")

    # Strip ```json ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try locating outermost {...} or [...]
    obj_start = text.find("{")
    arr_start = text.find("[")
    starts = [i for i in (obj_start, arr_start) if i != -1]
    if starts:
        start = min(starts)
        open_ch = text[start]
        close_ch = "}" if open_ch == "{" else "]"
        end = text.rfind(close_ch)
        if end > start:
            return json.loads(text[start : end + 1])

    raise ValueError("Could not parse valid JSON from Gemini output.")


_TRANSIENT_MARKERS = ("503", "unavailable", "429", "resource_exhausted", "timed out", "timeout")
_FALLBACK_MODEL = "gemini-2.5-flash-lite"


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def _call_gemini_with_retry(
    prompt: str,
    config: types.GenerateContentConfig,
) -> str:
    """
    Execute a Gemini generate_content call with bounded retry/backoff on
    transient 503/429 errors and a single fallback-model attempt if 503 persists.
    """
    client = get_gemini_client()
    models_to_try = [LLM_MODEL]
    if LLM_MODEL != _FALLBACK_MODEL:
        models_to_try.append(_FALLBACK_MODEL)

    last_exc: Exception | None = None
    for m_idx, model_name in enumerate(models_to_try):
        max_attempts = 2 if m_idx == 0 else 1
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                text = getattr(response, "text", None) or ""
                if not text.strip():
                    raise RuntimeError("Gemini returned empty text.")
                return text.strip()
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Gemini call failed (model=%s, attempt=%s/%s): %s",
                    model_name,
                    attempt,
                    max_attempts,
                    exc,
                )
                if not _is_transient_error(exc):
                    raise
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)

    assert last_exc is not None
    raise last_exc


def generate_text(
    prompt: str,
    *,
    system_instruction: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> str:
    """
    Run a focused Gemini text generation call.
    Raises RuntimeError on failure so callers can handle gracefully.
    """
    try:
        config = types.GenerateContentConfig(
            temperature=temperature if temperature is not None else LLM_TEMPERATURE,
            max_output_tokens=max_output_tokens or LLM_MAX_OUTPUT_TOKENS,
            system_instruction=system_instruction,
        )
        return _call_gemini_with_retry(prompt, config)
    except Exception as exc:
        logger.warning("Gemini generate_text failed: %s", exc)
        raise RuntimeError(f"Gemini request failed: {exc}") from exc


def generate_json(
    prompt: str,
    *,
    system_instruction: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int | None = None,
    default: Any = None,
) -> Any:
    """
    Run a focused Gemini call expecting JSON output.
    Returns `default` if provided when generation/parsing fails; otherwise raises.
    """
    try:
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens or LLM_MAX_OUTPUT_TOKENS,
            response_mime_type="application/json",
            system_instruction=system_instruction,
        )
        raw = _call_gemini_with_retry(prompt, config)
        return extract_json_payload(raw)
    except Exception as exc:
        logger.warning("Gemini generate_json failed: %s", exc)
        if default is not None:
            return default
        raise RuntimeError(f"Gemini JSON request failed: {exc}") from exc
