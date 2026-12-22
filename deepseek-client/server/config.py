"""Server configuration for the OpenAI-compatible endpoint.

Environment variables:
    RATE_LIMIT_PER_MINUTE  requests per client IP per sliding minute (default 30)
    DEEPSEEK_SESSION_ID    pin all requests to one DeepSeek chat session
                           (UUID from chat.deepseek.com/a/chat/s/<UUID>)
    HOST / PORT            uvicorn bind address (default 127.0.0.1:8321)
    SERVER_API_KEY         if set, requires ``Authorization: Bearer <key>``

Note on MODEL_MAP: this maps only the *model* axis (OpenAI model name ->
DeepSeek ``model_type``). DeepThink (``thinking``) and web search
(``search``) are orthogonal per-request booleans carried via extra body
fields; they are not part of the model name.
"""

import os

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))

# Pin all requests to one DeepSeek chat session (UUID from
# chat.deepseek.com/a/chat/s/<UUID>). None -> create a fresh chat per request.
DEEPSEEK_SESSION_ID: str | None = os.getenv("DEEPSEEK_SESSION_ID") or None

# Model axis only: OpenAI-style model name -> DeepSeek model_type.
# DeepThink/web-search remain orthogonal per-request booleans.
MODEL_MAP = {"deepseek-chat": "default", "deepseek-expert": "expert"}

DEFAULT_MODEL = "deepseek-chat"

# Upstream prompt-length cap per model (flattened chars). The expert model
# ("v4") rejects prompts above ~180K with finish_reason "input_exceeds_limit";
# the default model ("v3.2"/deepseek-chat) was verified working at 180K, so we
# downgrade expert traffic to it instead of silently returning an empty answer.
# Leave headroom under the observed failure point.
MAX_PROMPT_CHARS = {"expert": 150_000, "default": 210_000}

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8321"))

# If set, require Authorization: Bearer <key>.
SERVER_API_KEY: str | None = os.getenv("SERVER_API_KEY") or None


def is_known_model(name: str) -> bool:
    """Return True if ``name`` maps to a DeepSeek model_type."""
    return name in MODEL_MAP


def resolve_model_type(name: str) -> str:
    """Map an OpenAI model name to a DeepSeek model_type.

    Raises KeyError on unknown names; callers should check
    :func:`is_known_model` first.
    """
    return MODEL_MAP[name]
