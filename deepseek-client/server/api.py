"""FastAPI bridge exposing an OpenAI-compatible chat completions endpoint.

Bridges OpenAI request shapes (:mod:`server.schemas`,
:mod:`server.openai_format`) onto the local
:class:`api_client.DeepSeekChatClient`. Every call into the client's
PoW-gated methods (``stream_turn`` / ``create_session`` / ``_request_pow``)
runs inside a single module-level lock because the wasmtime PoW ``Store``
attached to the client is not reentrant.

Auth failures (expired bearer token) trigger one refresh via
:mod:`refresh_token` plus one retry, with the fresh token swapped into the
existing client in place (same pattern as ``repl.update_client_token``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import threading
import time
import uuid
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
)

import requests
from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, StreamingResponse

from .config import (
    DEEPSEEK_SESSION_ID,
    MAX_PROMPT_CHARS,
    MODEL_MAP,
    RATE_LIMIT_PER_MINUTE,
    SERVER_API_KEY,
    is_known_model,
    resolve_model_type,
)
from .openai_format import (
    _est_tokens,
    completion_response,
    messages_to_prompt,
    parse_tool_calls,
    remap_tool_names,
    stream_chunks,
    suppress_spurious_tool_call,
)
from .ratelimit import RateLimiter, install_rate_limit
from .schemas import ChatCompletionRequest, ChatMessage
from .session_map import SESSIONS, conversation_key, message_hash

if TYPE_CHECKING:
    from api_client import DeepSeekChatClient


logger = logging.getLogger("server.api")

_STREAM_CHUNK_SIZE = 80

# Opt-in diagnostics: DS_SERVER_DEBUG=1 dumps incoming request + flattened
# prompt to /tmp/opencode/ds-debug-request.json; DS_SERVER_DEBUG_SSE=1 prints
# raw upstream SSE events to the server log.
_DEBUG_DUMP = os.getenv("DS_SERVER_DEBUG", "") not in ("", "0", "false")
_DEBUG_SSE = os.getenv("DS_SERVER_DEBUG_SSE", "") not in ("", "0", "false")

# --------------------------------------------------------------------------- #
# Module-level state
# --------------------------------------------------------------------------- #
_client: Optional["DeepSeekChatClient"] = None
_client_lock = threading.Lock()
# All calls into client.stream_turn / create_session / _request_pow must hold
# this lock — the wasmtime PoW Store is not reentrant.
_pow_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Client lifecycle
# --------------------------------------------------------------------------- #
def _build_client() -> "DeepSeekChatClient":
    """Return the shared client, constructing it on first use.

    Reads ``token.txt`` via :data:`refresh_token.TOKEN_PATH`; when missing or
    empty, runs the full refresh pipeline. Raises :class:`RuntimeError` when
    no token can be obtained.
    """
    global _client
    with _client_lock:
        if _client is not None:
            return _client

        refresh_mod = None
        try:
            import refresh_token as refresh_mod  # noqa: PLC0415 - lazy by design
        except ImportError as exc:
            logger.warning("refresh_token module unavailable: %s", exc)

        token: Optional[str] = None
        if refresh_mod is not None:
            try:
                if refresh_mod.TOKEN_PATH.is_file():
                    token = (
                        refresh_mod.TOKEN_PATH.read_text(encoding="utf-8").strip()
                        or None
                    )
            except OSError as exc:
                logger.warning("Failed reading %s: %s", refresh_mod.TOKEN_PATH, exc)
            if not token:
                logger.info("token.txt missing or empty; running refresh pipeline")
                try:
                    token = refresh_mod.refresh()
                except Exception as exc:  # noqa: BLE001 - refresh bugs must not crash init
                    logger.warning("refresh pipeline raised: %s", exc)

        if not token:
            raise RuntimeError(
                "No valid DeepSeek bearer token available. "
                "Run: python run.py --refresh"
            )

        from api_client import DeepSeekChatClient  # noqa: PLC0415 - lazy by design

        _client = DeepSeekChatClient(bearer_token=token, cookies_path=None)
        return _client


def _refresh_client_token(client: "DeepSeekChatClient") -> bool:
    """Refresh the bearer token and swap it into ``client`` in place.

    Returns ``True`` when a fresh token was applied, ``False`` otherwise.
    """
    try:
        import refresh_token  # noqa: PLC0415 - lazy by design
    except ImportError:
        logger.warning("refresh_token unavailable; cannot refresh token")
        return False

    with _client_lock:  # serialize concurrent refreshes (may launch browsers)
        try:
            token = refresh_token.refresh()
        except Exception as exc:  # noqa: BLE001 - refresh bugs must not kill the turn
            logger.warning("token refresh failed: %s", exc)
            token = None

    if not token:
        return False
    client.bearer_token = token
    client.session.headers["authorization"] = f"Bearer {token}"
    logger.info("Bearer token refreshed and applied in place")
    return True


# --------------------------------------------------------------------------- #
# Turn execution (PoW-serialized) with one auth-retry
# --------------------------------------------------------------------------- #
def _is_auth_failure(err: Optional[str], http_status: Optional[int]) -> bool:
    """Return ``True`` for upstream auth-rejection shapes (401/403, 40003...)."""
    if http_status in (401, 403):
        return True
    if err:
        text = str(err)
        if (
            "401" in text
            or "403" in text
            or "40003" in text
            or "Authorization Failed" in text
            or "invalid token" in text.lower()
        ):
            return True
    return False


def _is_session_failure(err: Optional[Any], http_status: Optional[int]) -> bool:
    """Return ``True`` for session-shaped rejects (stale parent id, expired
    or unknown upstream chat session, oversized incremental input)."""
    text = str(err or "")
    if not text:
        return False
    lowered = text.lower()
    if (
        "input_exceeds_limit" in lowered
        or "invalid parent" in lowered
        or "not found" in lowered
        or "session" in lowered
    ):
        return True
    if isinstance(http_status, int) and 400 <= http_status < 500:
        return http_status not in (401, 403)
    return False


def _do_turn(
    client: "DeepSeekChatClient",
    prompt: str,
    chat_session_id: Optional[str],
    model_type: str,
    thinking: bool,
    search: bool,
    parent_message_id: Optional[Any] = None,
    on_thinking: Optional[Callable[[str], None]] = None,
    on_answer: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run one ``stream_turn`` inside ``_pow_lock`` and return its result dict.

    Auth-shaped raised failures (HTTPError 401/403, ``_auth_guard`` ValueError,
    RuntimeError carrying ``40003``/``Authorization Failed``/``invalid token``)
    are normalized into the same ``{"stream_error", "http_status"}`` shape that
    ``stream_turn`` itself returns on failure; other exceptions propagate.
    """
    try:
        with _pow_lock:
            return client.stream_turn(
                prompt,
                chat_session_id=chat_session_id,
                parent_message_id=parent_message_id,
                model_type=model_type,
                thinking_enabled=thinking,
                search_enabled=search,
                on_thinking=on_thinking,
                on_answer=on_answer,
                debug_sse=_DEBUG_SSE,
            )
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        return {"stream_error": f"HTTP {status}: {exc}", "http_status": status}
    except ValueError as exc:
        # _auth_guard: no bearer token configured — treat as auth failure.
        return {"stream_error": str(exc), "http_status": 401}
    except RuntimeError as exc:
        text = str(exc)
        if (
            "40003" in text
            or "Authorization Failed" in text
            or "invalid token" in text.lower()
        ):
            return {"stream_error": text, "http_status": 401}
        raise
    except requests.exceptions.RequestException as exc:
        return {"stream_error": f"upstream error: {exc}"}


def _turn_with_retry(
    client: "DeepSeekChatClient",
    prompt: str,
    chat_session_id: Optional[str],
    model_type: str,
    thinking: bool,
    search: bool,
    parent_message_id: Optional[Any] = None,
    on_thinking: Optional[Callable[[str], None]] = None,
    on_answer: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run a turn; on auth failure refresh the token once and retry once.

    Callbacks belong to the final attempt. Upstream signals auth rejection
    before any SSE content is parsed (non-200 status check precedes
    iteration), so an auth-failed attempt 1 has delivered no deltas and the
    same callbacks can safely drive the retry.
    """
    result = _do_turn(
        client,
        prompt,
        chat_session_id,
        model_type,
        thinking,
        search,
        parent_message_id=parent_message_id,
        on_thinking=on_thinking,
        on_answer=on_answer,
    )
    logger.info(
        "turn: model=%s prompt_chars=%d reasoning_chars=%d answer_chars=%d err=%s",
        model_type,
        len(prompt),
        len(result.get("reasoning") or ""),
        len(result.get("answer") or ""),
        result.get("stream_error"),
    )
    if result.get("stream_error") and _is_auth_failure(
        result.get("stream_error"), result.get("http_status")
    ):
        logger.info("Upstream rejected auth; refreshing token and retrying once")
        if _refresh_client_token(client):
            result = _do_turn(
                client,
                prompt,
                chat_session_id,
                model_type,
                thinking,
                search,
                parent_message_id=parent_message_id,
                on_thinking=on_thinking,
                on_answer=on_answer,
            )
    return result


def _store_session(
    key: str,
    result: Dict[str, Any],
    msg_hashes: List[str],
    model_type: str,
) -> None:
    """Persist the upstream session threaded by a successful turn.

    ``msg_hashes`` must be the FULL request message array (not the suffix) so
    the next request can prefix-match against everything already sent.
    """
    chat_session_id = result.get("chat_session_id")
    if not chat_session_id:
        return
    SESSIONS.store(
        key,
        {
            "chat_session_id": chat_session_id,
            "parent_message_id": result.get("response_message_id"),
            "msg_hashes": msg_hashes,
            "model_type": model_type,
            "last_used": time.time(),
        },
    )


def _resolve_turn(
    client: "DeepSeekChatClient",
    req: ChatCompletionRequest,
    key: str,
    msg_hashes: List[str],
    model_type: str,
    thinking: bool,
    search: bool,
    has_tools: bool,
    prompt: str,
    suffix_prompt: Optional[str],
    entry: Optional[Dict[str, Any]],
    pinned_sid: Optional[str] = None,
    on_thinking: Optional[Callable[[str], None]] = None,
    on_answer: Optional[Callable[[str], None]] = None,
    buffer_first_attempt: bool = False,
) -> Tuple[Dict[str, Any], str, bool]:
    """Run the turn, preferring the incremental suffix path with one fallback.

    Returns ``(result, used_prompt, was_incremental)``. An incremental attempt
    that fails with a session-shaped error (stale parent id, expired/unknown
    upstream session, oversized input) is retried ONCE via the miss path:
    fresh session + full flatten (or the pinned sid when supplied).

    With ``buffer_first_attempt`` (streaming worker) the incremental attempt's
    deltas land in scratch buffers instead of the caller's callbacks: on
    success they are replayed through the callbacks; on session failure they
    are discarded wholesale and the retry runs with the caller's callbacks.
    This guarantees no attempt-1 deltas can leak to the client.
    """
    _ = req, has_tools
    if suffix_prompt is not None and entry is not None:
        if buffer_first_attempt:
            think_parts: List[str] = []
            ans_parts: List[str] = []
            result = _turn_with_retry(
                client,
                suffix_prompt,
                entry.get("chat_session_id"),
                model_type,
                thinking,
                search,
                parent_message_id=entry.get("parent_message_id"),
                on_thinking=think_parts.append,
                on_answer=ans_parts.append,
            )
            if not _is_session_failure(
                result.get("stream_error"), result.get("http_status")
            ):
                if on_thinking:
                    for part in think_parts:
                        on_thinking(part)
                if on_answer:
                    for part in ans_parts:
                        on_answer(part)
                return result, suffix_prompt, True
        else:
            result = _turn_with_retry(
                client,
                suffix_prompt,
                entry.get("chat_session_id"),
                model_type,
                thinking,
                search,
                parent_message_id=entry.get("parent_message_id"),
                on_thinking=on_thinking,
                on_answer=on_answer,
            )
            if not _is_session_failure(
                result.get("stream_error"), result.get("http_status")
            ):
                return result, suffix_prompt, True
        logger.warning(
            "session: fallback to full-flatten (%s)",
            str(result.get("stream_error"))[:120],
        )
    result = _turn_with_retry(
        client,
        prompt,
        pinned_sid,
        model_type,
        thinking,
        search,
        on_thinking=on_thinking,
        on_answer=on_answer,
    )
    return result, prompt, False


# --------------------------------------------------------------------------- #
# Response helpers
# --------------------------------------------------------------------------- #
def _error(
    message: str, status: int = 500, err_type: str = "server_error"
) -> JSONResponse:
    """OpenAI-shaped error response: ``{"error": {"message", "type"}}``."""
    return JSONResponse(
        status_code=status, content={"error": {"message": message, "type": err_type}}
    )


def _require_api_key(request: Request) -> Optional[JSONResponse]:
    """Return a 401 response when SERVER_API_KEY is set and not matched."""
    if not SERVER_API_KEY:
        return None
    header = request.headers.get("authorization", "")
    if header.startswith("Bearer ") and header[len("Bearer "):] == SERVER_API_KEY:
        return None
    return _error(
        "Invalid API key.", status=401, err_type="authentication_error"
    )


class _AnswerStream:
    """Chunk iterator over a buffered answer.

    ``stream_chunks`` reads ``conversation_id`` off the stream object for its
    final frame, so the iterator carries it alongside ~80-char text chunks.
    """

    def __init__(
        self,
        text: str,
        conversation_id: Optional[str],
        chunk_size: int = _STREAM_CHUNK_SIZE,
    ) -> None:
        self._chunks = [
            text[i : i + chunk_size] for i in range(0, len(text), chunk_size)
        ]
        self.conversation_id = conversation_id

    def __iter__(self) -> Iterator[str]:
        return iter(self._chunks)


class _StreamDone:
    """Queue sentinel: the completed turn result plus any buffered answer text."""

    __slots__ = ("result", "buffered_answer", "used_prompt")

    def __init__(
        self,
        result: Dict[str, Any],
        buffered_answer: Optional[str],
        used_prompt: str,
    ) -> None:
        self.result = result
        self.buffered_answer = buffered_answer
        self.used_prompt = used_prompt


def _normalize_usage(raw: Any, prompt: str, answer: str) -> Dict[str, int]:
    """Normalize upstream usage (int, dict, or None) into OpenAI's token triple.

    Upstream's ``accumulated_token_usage`` op may deliver an int, a dict with
    token counts, or nothing; missing fields fall back to ``_est_tokens``.
    """

    def _as_int(value: Any) -> Optional[int]:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
        return None

    def _pick(src: Dict[str, Any], *keys: str) -> Optional[int]:
        for key in keys:
            if key in src:
                got = _as_int(src[key])
                if got is not None:
                    return got
        return None

    pt: Optional[int] = None
    ct: Optional[int] = None
    if isinstance(raw, dict):
        pt = _pick(raw, "prompt_tokens", "prompt_token_count", "input_tokens")
        ct = _pick(
            raw,
            "completion_tokens",
            "completion_token_count",
            "output_tokens",
        )
    elif raw is not None:
        ct = _as_int(raw)

    if pt is None:
        pt = _est_tokens(prompt)
    if ct is None:
        ct = _est_tokens(answer)
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}


async def _stream_response(
    client: "DeepSeekChatClient",
    req: ChatCompletionRequest,
    prompt: str,
    chat_session_id: Optional[str],
    model_type: str,
    thinking: bool,
    search: bool,
    has_tools: bool,
    key: str,
    msg_hashes: List[str],
    suffix_prompt: Optional[str],
    entry: Optional[Dict[str, Any]],
) -> AsyncIterator[str]:
    """Async SSE generator: forwards upstream deltas to the client as they arrive.

    A worker thread runs ``_resolve_turn`` (incremental-first with one
    full-flatten fallback) with ``on_thinking``/``on_answer`` callbacks pushing
    ``("think", text)`` / ``("ans", text)`` tuples onto a queue, ending with a
    :class:`_StreamDone` sentinel holding the full result dict. This generator
    drains the queue and frames each delta as an OpenAI chunk. The tools path
    needs the complete answer for the tag parser, so its answer deltas are
    buffered in the worker and replayed through
    ``_AnswerStream``/``stream_chunks`` after the turn (thinking deltas still
    stream live).
    """
    q: "queue.Queue[Any]" = queue.Queue()
    answer_parts: List[str] = []

    def _on_think(delta: str) -> None:
        q.put(("think", delta))

    def _on_answer(delta: str) -> None:
        if has_tools:
            answer_parts.append(delta)
        q.put(("ans", delta))

    def _worker() -> None:
        try:
            result, used_prompt, _incr = _resolve_turn(
                client,
                req,
                key,
                msg_hashes,
                model_type,
                thinking,
                search,
                has_tools,
                prompt,
                suffix_prompt,
                entry,
                pinned_sid=chat_session_id,
                on_thinking=_on_think,
                on_answer=_on_answer,
                buffer_first_attempt=True,
            )
        except Exception as exc:  # noqa: BLE001 - never drop the stream silently
            result = {"stream_error": f"{type(exc).__name__}: {exc}"}
            used_prompt = prompt
        else:
            if not result.get("stream_error") and (
                result.get("answer")
                or result.get("reasoning")
                or (has_tools and answer_parts)
            ):
                _store_session(key, result, msg_hashes, model_type)
        q.put(
            _StreamDone(
                result, "".join(answer_parts) if has_tools else None, used_prompt
            )
        )

    worker_task = asyncio.ensure_future(run_in_threadpool(_worker))

    cid = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())

    def frame(
        delta: Dict[str, Any],
        finish: Optional[str] = None,
        conversation_id: Optional[str] = None,
        usage: Optional[Dict[str, int]] = None,
    ) -> str:
        obj: Dict[str, Any] = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if conversation_id is not None:
            obj["conversation_id"] = conversation_id
        if usage is not None:
            obj["usage"] = usage
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    yield frame({"role": "assistant", "content": None})

    done: Optional[_StreamDone] = None
    saw_content = False
    while True:
        item = await run_in_threadpool(q.get)
        if isinstance(item, _StreamDone):
            done = item
            break
        kind, text = item  # type: ignore[misc] - ("think"|"ans", str) tuples
        if kind == "think":
            yield frame({"reasoning_content": text})
        else:
            saw_content = True
            yield frame({"content": text})
    await worker_task

    result = done.result
    err = result.get("stream_error")
    if err:
        auth = _is_auth_failure(err, result.get("http_status"))
        payload = {
            "error": {
                "message": f"Upstream error: {err}",
                "type": "authentication_error" if auth else "server_error",
            }
        }
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        return

    conversation_id = result.get("chat_session_id")
    answer = done.buffered_answer
    if answer is None:
        answer = result.get("answer") or ""
    usage = _normalize_usage(result.get("usage"), done.used_prompt, answer)

    if has_tools:
        # Content was already streamed live above; now parse the buffered
        # answer for tool calls and emit them as a structured delta so the
        # client still executes tools. No content is re-emitted.
        if not answer:
            # Upstream occasionally returns only THINK fragments; surface reasoning
            # rather than an empty 200.
            answer = result.get("reasoning") or ""
        cleaned, tool_calls = parse_tool_calls(answer, tools=req.tools)
        cleaned, tool_calls = remap_tool_names(
            cleaned, tool_calls, tools=req.tools
        )
        cleaned, tool_calls = suppress_spurious_tool_call(
            req.messages, cleaned, tool_calls
        )
        if tool_calls:
            for i, tc in enumerate(tool_calls):
                fn = tc["function"]
                yield frame(
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "index": i,
                                "id": tc["id"],
                                "type": "function",
                                "function": {"name": fn["name"], "arguments": ""},
                            }
                        ],
                    }
                )
                yield frame(
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "index": i,
                                "function": {"arguments": fn["arguments"]},
                            }
                        ],
                    }
                )
            yield frame(
                {},
                finish="tool_calls",
                conversation_id=conversation_id,
                usage=usage,
            )
        else:
            yield frame(
                {}, finish="stop", conversation_id=conversation_id, usage=usage
            )
        yield "data: [DONE]\n\n"
        return

    if not saw_content and not answer:
        # Upstream occasionally returns only THINK fragments; surface reasoning
        # rather than an empty 200.
        answer = result.get("reasoning") or ""
        if answer:
            yield frame({"content": answer})
    yield frame({}, finish="stop", conversation_id=conversation_id, usage=usage)
    yield "data: [DONE]\n\n"


# --------------------------------------------------------------------------- #
# App + endpoints
# --------------------------------------------------------------------------- #
app = FastAPI(title="DeepSeek OpenAI-compatible bridge", version="0.2.0")
install_rate_limit(app, RateLimiter(limit=RATE_LIMIT_PER_MINUTE, window=60.0))


@app.get("/healthz")
async def healthz() -> Dict[str, Any]:
    """Liveness probe (open — never rate limited or key gated)."""
    token_present = False
    pipeline = "unavailable"
    try:
        import refresh_token  # noqa: PLC0415 - lazy by design

        pipeline = "available"
        token_present = refresh_token.TOKEN_PATH.is_file() and bool(
            refresh_token.TOKEN_PATH.read_text(encoding="utf-8").strip()
        )
    except (ImportError, OSError):
        pass
    return {
        "status": "ok",
        "token": token_present,
        "refresh_pipeline": pipeline,
    }


@app.get("/v1/models")
async def list_models(request: Request) -> Any:
    """List the model names accepted on /v1/chat/completions."""
    key_error = _require_api_key(request)
    if key_error is not None:
        return key_error
    created = int(time.time())
    data = [
        {
            "id": name,
            "object": "model",
            "created": created,
            "owned_by": "deepseek",
        }
        for name in MODEL_MAP
    ]
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request) -> Any:
    """OpenAI-compatible chat completions backed by the DeepSeek web client."""
    if not req.messages:
        return _error(
            "messages must be a non-empty array",
            status=400,
            err_type="invalid_request_error",
        )
    if not is_known_model(req.model):
        available = ", ".join(sorted(MODEL_MAP))
        return _error(
            f"Unknown model '{req.model}'. Available models: {available}",
            status=404,
            err_type="invalid_request_error",
        )
    key_error = _require_api_key(request)
    if key_error is not None:
        return key_error

    logger.debug(
        "chat.completions model=%s tools=%d stream=%s",
        req.model,
        len(req.tools or []),
        req.stream,
    )

    try:
        client = await run_in_threadpool(_build_client)
    except Exception as exc:  # noqa: BLE001 - build failures => service unavailable
        return _error(f"Client unavailable: {exc}", status=503)

    pinned_sid = req.conversation_id or (DEEPSEEK_SESSION_ID or None)
    effective_sid: Optional[str] = pinned_sid
    prompt, has_tools, _files_inlined = messages_to_prompt(req.messages, tools=req.tools)
    if _DEBUG_DUMP:
        try:
            import pathlib
            payload = {
                "request_messages": [m.model_dump(exclude_none=True) for m in req.messages],
                "request_tool_names": [t.function.name for t in (req.tools or [])],
                "flattened_prompt": prompt,
                "has_tools": has_tools,
            }
            pathlib.Path("/tmp/opencode/ds-debug-request.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2)
            )
        except Exception:  # noqa: BLE001
            logger.warning("debug dump failed")
    model_type = resolve_model_type(req.model)
    # Size guard: the expert model rejects oversized prompts upstream with
    # "input_exceeds_limit" (silently empty under older builds). Downgrade to
    # v3.2 ("default"), whose verified context is larger, instead of failing.
    # If even the default-model limit is exceeded, fail fast with a 413.
    limit = MAX_PROMPT_CHARS.get(model_type)
    if limit is not None and len(prompt) > limit:
        if model_type != "default":
            logger.warning(
                "prompt of %d chars exceeds %s limit (%d); downgrading model_type %s -> default",
                len(prompt),
                model_type,
                limit,
                model_type,
            )
            model_type = "default"
        new_limit = MAX_PROMPT_CHARS.get("default", limit)
        if len(prompt) > new_limit:
            return _error(
                f"Prompt too large for upstream ({len(prompt)} chars > "
                f"{new_limit}). Reduce tool count or system prompt size.",
                status=413,
                err_type="invalid_request_error",
            )

    key = conversation_key(req)
    msg_hashes = [message_hash(m) for m in req.messages]
    # Explicit conversation_id (or the DEEPSEEK_SESSION_ID env pin) bypasses
    # the map lookup and pins the upstream session directly; the result is
    # still stored back under the conversation key.
    entry: Optional[Dict[str, Any]] = None
    suffix_prompt: Optional[str] = None
    if not pinned_sid:
        effective_sid = None
        found = SESSIONS.find(key, msg_hashes)
        if found is not None:
            entry, n_prefix = found
            suffix_msgs: List[ChatMessage] = req.messages[n_prefix:]
            if not suffix_msgs:
                return _error(
                    "duplicate message array",
                    status=400,
                    err_type="invalid_request_error",
                )
            suffix_prompt, _suffix_ht, _suffix_files = messages_to_prompt(
                suffix_msgs, tools=None
            )
            # Suffix-only turns skip the expert size guard (the prefix lives
            # server-side); paranoia-check the suffix against the default cap.
            model_type = entry.get("model_type") or model_type
            default_limit = MAX_PROMPT_CHARS.get("default")
            if default_limit is not None and len(suffix_prompt) > default_limit:
                logger.warning(
                    "session: suffix of %d chars exceeds default limit (%d); full flatten",
                    len(suffix_prompt),
                    default_limit,
                )
                entry = None
                suffix_prompt = None
            else:
                logger.info(
                    "session: hit prefix=%d suffix_msgs=%d suffix_chars=%d",
                    n_prefix,
                    len(suffix_msgs),
                    len(suffix_prompt),
                )
        else:
            logger.info(
                "session: miss msgs=%d prompt_chars=%d", len(msg_hashes), len(prompt)
            )
    thinking = req.thinking
    search = req.search and model_type != "expert"

    if req.stream:
        return StreamingResponse(
            _stream_response(
                client,
                req,
                prompt,
                effective_sid,
                model_type,
                thinking,
                search,
                has_tools,
                key,
                msg_hashes,
                suffix_prompt,
                entry,
            ),
            media_type="text/event-stream",
        )

    try:
        result, used_prompt, _incremental = await run_in_threadpool(
            _resolve_turn,
            client,
            req,
            key,
            msg_hashes,
            model_type,
            thinking,
            search,
            has_tools,
            prompt,
            suffix_prompt,
            entry,
            pinned_sid=effective_sid,
        )
    except Exception as exc:  # noqa: BLE001 - unexpected client bugs => 500
        return _error(f"Upstream error: {type(exc).__name__}: {exc}")

    err = result.get("stream_error")
    if err:
        auth = _is_auth_failure(err, result.get("http_status"))
        return _error(
            f"Upstream error: {err}",
            status=401 if auth else 500,
            err_type="authentication_error" if auth else "server_error",
        )

    content = result.get("answer") or ""
    if not content:
        # Upstream occasionally returns only THINK fragments; surface reasoning
        # rather than an empty 200.
        content = result.get("reasoning") or ""
    tool_calls: Optional[List[Dict[str, Any]]] = None
    if req.tools and has_tools:
        content, tool_calls = parse_tool_calls(content, tools=req.tools)
        content, tool_calls = remap_tool_names(content, tool_calls, tools=req.tools)
        content, tool_calls = suppress_spurious_tool_call(
            req.messages, content, tool_calls
        )

    if content or tool_calls:
        _store_session(key, result, msg_hashes, model_type)

    return completion_response(
        req.model,
        content,
        used_prompt,
        conversation_id=result.get("chat_session_id"),
        tool_calls=tool_calls or None,
        usage=_normalize_usage(result.get("usage"), used_prompt, content),
    )
