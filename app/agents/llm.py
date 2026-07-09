"""
Thin LLM wrapper over LiteLLM so agents never call a specific provider's SDK
directly. This gives us:
  - one call() function used by every agent
  - automatic retry with backoff on transient errors (rate limit / timeout)
  - automatic fallback to a second free provider if the primary fails
  - a single place to swap providers without touching agent code
"""
import json
import re

import litellm
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger(__name__)

litellm.drop_params = True  # ignore provider-unsupported params instead of erroring
litellm.suppress_debug_info = True


class LLMUnavailableError(Exception):
    """Raised when both primary and fallback providers fail."""


def _model_and_key(provider: str, settings) -> tuple[str, str]:
    mapping = {
        "groq": (settings.GROQ_MODEL, settings.GROQ_API_KEY),
        "gemini": (settings.GEMINI_MODEL, settings.GEMINI_API_KEY),
        "anthropic": (settings.ANTHROPIC_MODEL, settings.ANTHROPIC_API_KEY),
    }
    model, key = mapping[provider]
    if not key:
        raise LLMUnavailableError(f"No API key configured for provider '{provider}'")
    return model, key


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(Exception),
)
def _call_once(model: str, api_key: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    resp = litellm.completion(
        model=model,
        api_key=api_key,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=30,
    )
    return resp["choices"][0]["message"]["content"]


def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.4,
    max_tokens: int = 1200,
) -> str:
    """
    Single entry point every agent uses. Tries LLM_PROVIDER first, falls back
    to LLM_FALLBACK_PROVIDER if it errors out after retries. Raises
    LLMUnavailableError only if nothing worked, so the API layer can turn
    that into a clean 503 instead of a stack trace reaching the user.
    """
    settings = get_settings()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    providers_to_try = [settings.LLM_PROVIDER]
    if settings.LLM_FALLBACK_PROVIDER and settings.LLM_FALLBACK_PROVIDER != settings.LLM_PROVIDER:
        providers_to_try.append(settings.LLM_FALLBACK_PROVIDER)

    last_err = None
    for provider in providers_to_try:
        try:
            model, key = _model_and_key(provider, settings)
            logger.info("llm_call_attempt", provider=provider, model=model)
            return _call_once(model, key, messages, temperature, max_tokens)
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning("llm_call_failed", provider=provider, error=str(e))
            continue

    raise LLMUnavailableError(f"All LLM providers failed. Last error: {last_err}")


def extract_json(raw: str) -> dict:
    """Recovers a JSON object even if the LLM wrapped it in prose/fences despite instructions."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in LLM output")
    return json.loads(match.group(0))


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.4,
    max_tokens: int = 1200,
) -> dict:
    """Convenience wrapper: call_llm + extract_json in one call, for agents whose prompts always request JSON."""
    raw = call_llm(system_prompt, user_prompt, temperature=temperature, max_tokens=max_tokens)
    return extract_json(raw)
