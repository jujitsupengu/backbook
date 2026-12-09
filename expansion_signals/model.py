"""The one model call the discovery stages make: one system prompt, one user message, an answer checked against a shape.

extract, draft and tryit keep their own copies for now (their prompts and records are pinned by hash); new stages use this.
"""

from __future__ import annotations

import anthropic
from pydantic import BaseModel

from expansion_signals.schemas import TokenUsage

MAX_TOKENS = 8000  # thinking counts against this, as in the extractor
EFFORT = "high"
MAX_RETRIES = 2  # the SDK's own retries on a lost connection, 429 and 5xx


def client() -> anthropic.Anthropic:
    return anthropic.Anthropic(max_retries=MAX_RETRIES)


def call_model[T: BaseModel](api, model: str, system: str, user: str, shape: type[T]) -> tuple[T | None, str | None, TokenUsage | None]:
    """(answer, error, usage). A refused, cut-off or misshapen answer is an error with its usage still counted.

    A key, permission or spending-limit failure is raised: every later call would fail the same way.
    """
    try:
        response = api.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": anthropic.transform_schema(shape)}},
        )
    except (anthropic.AuthenticationError, anthropic.BadRequestError, anthropic.PermissionDeniedError, anthropic.NotFoundError):
        raise
    except anthropic.APIError as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:200]}", None
    usage = TokenUsage(input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens)
    if response.stop_reason == "refusal":
        return None, "refused", usage
    if response.stop_reason == "max_tokens":
        return None, f"cut off at max_tokens {MAX_TOKENS}", usage
    text = next((block.text for block in response.content if block.type == "text"), "")
    try:
        return shape.model_validate_json(text), None, usage
    except ValueError as exc:
        return None, f"answer did not fit the shape: {str(exc)[:200]}", usage
