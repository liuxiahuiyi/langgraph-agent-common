"""Model construction for the example agent server and the end-to-end suite.

This lives under ``test/`` on purpose: ``langgraph-agent-common`` is an A2A/OpenAI serving
framework. The servers never call a model directly - they run *your* graph - so building a
chat model is the example's concern, not the library's.

Everything is configured through environment variables, so nothing environment-specific has
to be hard-coded:

| Variable                | Required | Default             | Description                                                    |
|-------------------------|----------|---------------------|----------------------------------------------------------------|
| ``OPENAI_API_KEY``      | yes      | -                   | API key of the OpenAI-compatible endpoint                      |
| ``OPENAI_BASE_URL``     | no       | OpenAI official API | Base URL, e.g. ``https://<your-model-endpoint>/v1``             |
| ``MODEL_NAME``          | no       | ``gpt-4o-mini``     | Model name served by the endpoint                              |
| ``MODEL_EXTRA_HEADERS`` | no       | -                   | Extra HTTP headers: ``Name:value`` pairs, comma or newline separated |

``MODEL_EXTRA_HEADERS`` is what makes gateways that require a routing header usable without
editing code::

    export OPENAI_BASE_URL=https://<your-model-endpoint>/v1
    export MODEL_NAME=<your-model-name>
    export MODEL_EXTRA_HEADERS="X-Model-Provider-Id:<your-provider>"
"""

from __future__ import annotations

import os
from typing import Any

DEFAULT_MODEL_NAME = "gpt-4o-mini"

ENV_API_KEY = "OPENAI_API_KEY"
ENV_BASE_URL = "OPENAI_BASE_URL"
ENV_MODEL_NAME = "MODEL_NAME"
ENV_EXTRA_HEADERS = "MODEL_EXTRA_HEADERS"


def parse_extra_headers(raw: str | None) -> dict[str, str]:
    """Parse a ``Name:value`` header list into a dict.

    Pairs are separated by commas or newlines. Only the *first* colon in each pair is the
    separator, so values may contain colons (URLs, for example). Whitespace around names and
    values is trimmed and empty entries are skipped.

    Raises:
        ValueError: if a pair has no colon, or its header name is empty.
    """
    if raw is None:
        return {}
    headers: dict[str, str] = {}
    normalised = raw.replace("\r\n", "\n").replace("\r", "\n")
    for chunk in normalised.replace("\n", ",").split(","):
        entry = chunk.strip()
        if not entry:
            continue
        name, sep, value = entry.partition(":")
        if not sep:
            raise ValueError(
                f"Malformed header entry {entry!r} in {ENV_EXTRA_HEADERS}: expected 'Name:value'"
            )
        name = name.strip()
        if not name:
            raise ValueError(
                f"Malformed header entry {entry!r} in {ENV_EXTRA_HEADERS}: header name is empty"
            )
        headers[name] = value.strip()
    return headers


def extra_headers_from_env(raw: str | None = None) -> dict[str, str]:
    """Read and parse the extra headers. ``raw`` overrides the environment variable."""
    return parse_extra_headers(os.environ.get(ENV_EXTRA_HEADERS) if raw is None else raw)


def build_model_from_env(**overrides: Any):
    """Build a ``BaseChatOpenAI`` from environment variables.

    Keyword arguments are forwarded to ``BaseChatOpenAI`` and take precedence over the
    environment, so a caller can override individual settings
    (for example ``build_model_from_env(temperature=0.7)``).

    Raises:
        RuntimeError: if ``OPENAI_API_KEY`` is not set.
        ValueError: if ``MODEL_EXTRA_HEADERS`` is malformed.
    """
    from langchain_openai.chat_models.base import BaseChatOpenAI

    api_key = os.environ.get(ENV_API_KEY)
    if not api_key:
        raise RuntimeError(
            f"{ENV_API_KEY} is not set. Export the API key of an OpenAI-compatible endpoint "
            f"before starting the example agent server."
        )

    kwargs: dict[str, Any] = {
        "openai_api_key": api_key,
        "model_name": os.environ.get(ENV_MODEL_NAME) or DEFAULT_MODEL_NAME,
        "temperature": 0,
        "top_p": 0.6,
        "request_timeout": 20,
        "max_retries": 3,
    }
    base_url = os.environ.get(ENV_BASE_URL)
    if base_url:
        kwargs["openai_api_base"] = base_url
    extra_headers = extra_headers_from_env()
    if extra_headers:
        kwargs["default_headers"] = extra_headers
    kwargs.update(overrides)
    return BaseChatOpenAI(**kwargs)
