"""Production-ready Python client for the DeepSeek chat web API.

This client targets the streaming chat completion endpoint of
``https://chat.deepseek.com``. Authentication is performed with a per-account
Bearer token plus session cookies. Every chat completion request must be
preceded by a Proof-of-Work (PoW) challenge which is solved locally with a
WebAssembly module shipped by the upstream provider.

The hard reverse-engineering of the API and the WASM calling convention is
already done; this module only wraps it in clean, typed Python.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sys
import time
import uuid
from typing import Any, Iterator, Optional

import requests

try:
    import wasmtime
    import numpy
except ImportError as exc:  # pragma: no cover - environment dependency
    raise ImportError(
        "wasmtime and numpy are required for PoW solving "
        "(pip install wasmtime numpy)"
    ) from exc


logger = logging.getLogger("deepseek_client")

DEFAULT_BASE_URL = "https://chat.deepseek.com"
DEFAULT_WASM_PATH = (
    "/home/bld/.local/lib/python3.14/site-packages/"
    "g4f/Provider/needs_auth/deepseek/pow_solver.wasm"
)


# --------------------------------------------------------------------------- #
# Proof-of-Work solver
# --------------------------------------------------------------------------- #
class DeepSeekPowSolver:
    """Local WebAssembly solver for DeepSeek ``DeepSeekHashV1`` PoW challenges.

    The WASM module exposes a ``wasm_solve`` function that, given a challenge
    string, a ``<salt>_<expire_at>_`` prefix, and a floating-point difficulty,
    returns a 64-bit integer answer. The calling convention below mirrors the
    upstream ``g4f`` provider exactly (wasmtime + numpy).
    """

    def __init__(self, wasm_path: str = DEFAULT_WASM_PATH) -> None:
        self.wasm_path = wasm_path
        self._init_wasm()

    def _init_wasm(self) -> None:
        if not os.path.exists(self.wasm_path):
            raise FileNotFoundError(f"WASM file not found: {self.wasm_path}")

        engine = wasmtime.Engine()
        with open(self.wasm_path, "rb") as fh:
            wasm_bytes = fh.read()

        module = wasmtime.Module(engine, wasm_bytes)
        self.store = wasmtime.Store(engine)
        linker = wasmtime.Linker(engine)
        linker.define_wasi()

        self.instance = linker.instantiate(self.store, module)
        exports = self.instance.exports(self.store)
        self.memory = exports["memory"]
        self._alloc = exports["__wbindgen_export_0"]
        self._stack_ptr = exports["__wbindgen_add_to_stack_pointer"]
        self._wasm_solve = exports["wasm_solve"]

    def _write_to_memory(self, text: str) -> tuple[int, int]:
        """Write ``text`` into WASM linear memory, returning ``(ptr, length)``."""
        encoded = text.encode("utf-8")
        length = len(encoded)
        ptr = self._alloc(self.store, length, 1)
        memory_view = self.memory.data_ptr(self.store)
        for i, byte in enumerate(encoded):
            memory_view[ptr + i] = byte
        return ptr, length

    def calculate_hash(
        self,
        algorithm: str,
        challenge: str,
        salt: str,
        difficulty: int,
        expire_at: int,
    ) -> Optional[int]:
        """Solve a single challenge. Returns the integer answer or ``None``.

        A ``None`` result means the WASM solver reported a zero status (no valid
        answer for the supplied inputs) — typically caused by an expired or
        otherwise invalid challenge; the caller should request a fresh one.
        """
        prefix = f"{salt}_{expire_at}_"
        retptr = self._stack_ptr(self.store, -16)
        try:
            challenge_ptr, challenge_len = self._write_to_memory(challenge)
            prefix_ptr, prefix_len = self._write_to_memory(prefix)

            self._wasm_solve(
                self.store,
                retptr,
                challenge_ptr,
                challenge_len,
                prefix_ptr,
                prefix_len,
                float(difficulty),
            )

            memory_view = self.memory.data_ptr(self.store)
            status = int.from_bytes(
                bytes(memory_view[retptr : retptr + 4]),
                byteorder="little",
                signed=True,
            )
            if status == 0:
                return None

            value_bytes = bytes(memory_view[retptr + 8 : retptr + 16])
            value = numpy.frombuffer(value_bytes, dtype=numpy.float64)[0]
            return int(value)
        finally:
            self._stack_ptr(self.store, 16)

    def solve_challenge(self, config: dict[str, Any]) -> str:
        """Solve a challenge dict and return the base64 ``x-ds-pow-response`` value."""
        answer = self.calculate_hash(
            config["algorithm"],
            config["challenge"],
            config["salt"],
            config["difficulty"],
            config["expire_at"],
        )
        if answer is None:
            raise RuntimeError(
                "PoW solver returned no answer (challenge likely expired/invalid)"
            )

        result = {
            "algorithm": config["algorithm"],
            "challenge": config["challenge"],
            "salt": config["salt"],
            "answer": answer,
            "signature": config["signature"],
            "target_path": config.get("target_path", ""),
        }
        return base64.b64encode(json.dumps(result).encode()).decode()


# --------------------------------------------------------------------------- #
# HTTP client
# --------------------------------------------------------------------------- #
class DeepSeekChatClient:
    """Typed client for the DeepSeek chat web API.

    Authentication requires a Bearer token (``bearer_token``). Session cookies
    may optionally be loaded from a ``cookies.json`` file to improve request
    acceptance. Every completion request is gated by a PoW challenge that is
    solved locally via :class:`DeepSeekPowSolver`.
    """

    def __init__(
        self,
        bearer_token: Optional[str] = None,
        cookies_path: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        client_version: str = "2.3.0",
        locale: str = "en_US",
        timezone_offset: int = 3600,
        wasm_path: str = DEFAULT_WASM_PATH,
    ) -> None:
        self.bearer_token = bearer_token
        self.cookies_path = cookies_path
        self.base_url = base_url.rstrip("/")
        self.client_version = client_version
        self.locale = locale
        self.timezone_offset = timezone_offset

        self.pow_solver = DeepSeekPowSolver(wasm_path)
        self.session = self._setup_session()

        # Last completed message identifiers (for conversation continuation).
        self.last_chat_session_id: Optional[str] = None
        self.last_request_message_id: Optional[str] = None
        self.last_response_message_id: Optional[str] = None

    # -- session / headers -------------------------------------------------- #
    def _setup_session(self) -> requests.Session:
        """Build a :class:`requests.Session` with cookies and default headers."""
        session = requests.Session()
        session.headers.update(
            {
                "content-type": "application/json",
                "x-client-bundle-id": "com.deepseek.chat",
                "x-client-platform": "web",
                "x-client-version": self.client_version,
                "x-client-locale": self.locale,
                "x-client-timezone-offset": str(self.timezone_offset),
                "accept": "*/*",
                "origin": self.base_url,
                "referer": f"{self.base_url}/",
            }
        )
        if self.bearer_token:
            session.headers["authorization"] = f"Bearer {self.bearer_token}"
        self._attach_cookies(session, self.cookies_path)
        return session

    @staticmethod
    def _attach_cookies(
        session: requests.Session, cookies_path: Optional[str]
    ) -> None:
        if not cookies_path:
            return
        cookies_path = os.path.expanduser(cookies_path)
        if not os.path.exists(cookies_path):
            logger.warning("Cookies file not found: %s", cookies_path)
            return
        with open(cookies_path, "r", encoding="utf-8") as fh:
            cookies = json.load(fh)
        for cookie in cookies:
            session.cookies.set(
                cookie.get("name", ""),
                cookie.get("value", ""),
                domain=cookie.get("domain"),
                path=cookie.get("path", "/"),
            )
        logger.info("Loaded %d cookies from %s", len(cookies), cookies_path)

    def _auth_guard(self) -> None:
        if not self.session.headers.get("authorization"):
            raise ValueError(
                "Bearer token is required. Pass bearer_token= to the client "
                "(or set the 'authorization' header). The token is per-account "
                "and expires; supply a fresh one when 401 responses occur."
            )

    # -- proof of work ------------------------------------------------------ #
    def _request_pow(self, target_path: str = "/api/v0/chat/completion") -> str:
        """Request a PoW challenge and return the ``x-ds-pow-response`` value."""
        self._auth_guard()
        url = f"{self.base_url}/api/v0/chat/create_pow_challenge"
        resp = self.session.post(url, json={"target_path": target_path}, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        try:
            challenge = payload["data"]["biz_data"]["challenge"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"Unexpected PoW challenge response: {payload}") from exc
        logger.debug(
            "PoW challenge received: algorithm=%s difficulty=%s",
            challenge.get("algorithm"),
            challenge.get("difficulty"),
        )
        return self.pow_solver.solve_challenge(challenge)

    # -- chat session ------------------------------------------------------- #
    def create_session(self) -> str:
        """Create a new chat session and return its id."""
        self._auth_guard()
        url = f"{self.base_url}/api/v0/chat_session/create"
        resp = self.session.post(url, json={}, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        try:
            session_id = payload["data"]["biz_data"]["chat_session"]["id"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"Unexpected session response: {payload}") from exc
        logger.info("Created chat session: %s", session_id)
        self.last_chat_session_id = session_id
        return session_id

    # -- chat completion (streaming) --------------------------------------- #
    def chat_completion(
        self,
        prompt: str,
        chat_session_id: Optional[str] = None,
        parent_message_id: Optional[str] = None,
        model_type: str = "default",
        thinking_enabled: bool = False,
        search_enabled: bool = True,
        action: Optional[str] = None,
        preempt: bool = False,
    ) -> Iterator[str]:
        """Stream a chat completion, yielding text chunks as they arrive.

        The method performs the mandatory PoW handshake, then POSTs to the
        streaming completion endpoint and parses the SSE response. Content
        deltas (APPEND operations on ``.../content`` paths) are yielded as
        strings. The assistant's ``response_message_id`` is stored on the
        client for follow-up messages via ``parent_message_id``.
        """
        self._auth_guard()
        if chat_session_id is None:
            chat_session_id = self.create_session()

        pow_response = self._request_pow("/api/v0/chat/completion")
        self.session.headers["x-ds-pow-response"] = pow_response

        body = {
            "chat_session_id": chat_session_id,
            "parent_message_id": parent_message_id,
            "model_type": model_type,
            "prompt": prompt,
            "ref_file_ids": [],
            "thinking_enabled": thinking_enabled,
            "search_enabled": search_enabled,
            "action": action,
            "preempt": preempt,
        }

        url = f"{self.base_url}/api/v0/chat/completion"
        resp = self.session.post(url, json=body, stream=True, timeout=120)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "text/event-stream" not in content_type.lower():
            raise RuntimeError(
                f"Expected SSE response but got content-type: {content_type}"
            )

        event_name = None
        for raw_line in resp.iter_lines(decode_unicode=True):
            if raw_line is None:
                continue
            line = raw_line.rstrip("\n").rstrip("\r")
            if line.startswith("event:"):
                event_name = line[len("event:"):].strip()
                continue
            if not line.startswith("data:"):
                continue

            data_str = line[len("data:"):].strip()
            if not data_str:
                event_name = None
                continue

            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                logger.debug("Skipping non-JSON data line: %s", data_str[:80])
                event_name = None
                continue

            # ready event -> capture message ids for continuation
            if event_name == "ready" and isinstance(data, dict):
                self.last_request_message_id = data.get("request_message_id")
                self.last_response_message_id = data.get("response_message_id")
                self.last_chat_session_id = chat_session_id
                event_name = None
                continue

            chunk = self._extract_content(data)
            if chunk:
                yield chunk
            event_name = None

    # -- streaming turn (REPL-grade: thinking/answer split) ------------------- #
    def stream_turn(
        self,
        prompt: str,
        chat_session_id: Optional[str] = None,
        parent_message_id: Optional[Any] = None,
        model_type: Optional[str] = None,
        thinking_enabled: bool = False,
        search_enabled: bool = True,
        action: Optional[str] = None,
        preempt: bool = False,
        on_thinking: Optional[Any] = None,
        on_answer: Optional[Any] = None,
        debug_sse: bool = False,
        stream_timeout: float = 300.0,
    ) -> dict[str, Any]:
        """Perform one PoW-gated streaming turn and capture the full output.

        Returns a dict: {reasoning, answer, chat_session_id, request_message_id,
        response_message_id, model_type, usage, stream_error}. ``stream_error``
        is set on transport/HTTP/protocol failure instead of raising.

        Thinking deltas (fragments of type THINK) go to ``on_thinking``;
        answer deltas to ``on_answer`` — both as they arrive.

        Verified live against chat.deepseek.com (2026-08): request body carries
        integer ``parent_message_id``; SSE uses RFC6902-style patch ops where
        ``fragments/-1`` addresses the last fragment, bare ``{"v": "..."}``
        appends to that last fragment, and APPEND onto ``response/fragments``
        with ``type: "THINK"|"RESPONSE"`` switches the active stream.
        """
        self._auth_guard()
        if chat_session_id is None:
            chat_session_id = self.create_session()

        try:
            pow_response = self._request_pow("/api/v0/chat/completion")
        except RuntimeError:
            try:
                pow_response = self._request_pow("/api/v0/chat/completion")
            except Exception as e:
                return {"stream_error": f"PoW solve failed: {e}",
                        "chat_session_id": chat_session_id}
        self.session.headers["x-ds-pow-response"] = pow_response

        body = {
            "chat_session_id": chat_session_id,
            "parent_message_id": parent_message_id,
            "model_type": model_type,
            "prompt": prompt,
            "ref_file_ids": [],
            "thinking_enabled": thinking_enabled,
            "search_enabled": search_enabled,
            "action": action,
            "preempt": preempt,
        }

        url = f"{self.base_url}/api/v0/chat/completion"
        try:
            resp = self.session.post(url, json=body, stream=True, timeout=120)
        except requests.exceptions.RequestException as e:
            return {"stream_error": f"upstream error: {e}",
                    "chat_session_id": chat_session_id}

        if resp.status_code != 200:
            detail = resp.text[:500]
            return {"stream_error": f"HTTP {resp.status_code}: {detail}",
                    "http_status": resp.status_code,
                    "chat_session_id": chat_session_id}
        self.session.headers.pop("x-ds-pow-response", None)

        content_type = resp.headers.get("content-type", "")
        if "text/event-stream" not in content_type.lower():
            return {"stream_error": f"expected SSE, got content-type: {content_type}",
                    "chat_session_id": chat_session_id}

        think_parts: list[str] = []
        ans_parts: list[str] = []
        request_message_id: Optional[Any] = None
        response_message_id: Optional[Any] = None
        resp_model_type: Optional[str] = None
        usage: Optional[int] = None
        stream_error: Optional[str] = None
        mode = "think"  # bare {"v": str} deltas append to the last fragment
        deadline = time.time() + stream_timeout

        def _deliver(text: str) -> None:
            if not text:
                return
            if mode == "think":
                think_parts.append(text)
                if on_thinking is not None:
                    on_thinking(text)
            else:
                ans_parts.append(text)
                if on_answer is not None:
                    on_answer(text)

        try:
            for raw_line in resp.iter_lines(decode_unicode=True):
                if time.time() > deadline:
                    stream_error = "stream exceeded timeout"
                    break
                if raw_line is None:
                    continue
                line = raw_line.rstrip("\r\n")
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if not data_str:
                    continue
                if debug_sse:
                    print(f"\x1b[2m[sse] {data_str}\x1b[0m", file=sys.stderr)
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue

                if "request_message_id" in data:
                    request_message_id = data.get("request_message_id")
                    response_message_id = data.get("response_message_id")
                    resp_model_type = data.get("model_type")
                    continue

                # In-band upstream error, e.g.
                # {"type":"error","content":"Content is too long...",
                #  "clear_response":true,"finish_reason":"input_exceeds_limit"}
                # Surface it instead of returning a silently-empty turn.
                if data.get("type") == "error":
                    content = data.get("content") or "upstream error"
                    finish_reason = data.get("finish_reason")
                    stream_error = (
                        f"upstream error: {content}"
                        + (f" ({finish_reason})" if finish_reason else "")
                    )
                    continue

                if "p" not in data and isinstance(data.get("v"), str):
                    _deliver(data["v"])
                    continue

                path = data.get("p")
                op = data.get("o")
                value = data.get("v")

                if path == "response/fragments" and op == "APPEND" and isinstance(value, list):
                    for frag in value:
                        if isinstance(frag, dict):
                            ftype = (frag.get("type") or "").upper()
                            mode = "think" if ftype == "THINK" else "answer"
                            content = frag.get("content")
                            if isinstance(content, str) and content:
                                _deliver(content)
                    continue

                if "v" in data and isinstance(data["v"], dict):
                    response = data["v"].get("response", {})
                    for frag in response.get("fragments", []) or []:
                        if not isinstance(frag, dict):
                            continue
                        ftype = (frag.get("type") or "").upper()
                        mode = "think" if ftype == "THINK" else "answer"
                        content = frag.get("content")
                        if isinstance(content, str) and content:
                            _deliver(content)
                    continue

                if op == "BATCH" and isinstance(value, list):
                    for item in value:
                        if not isinstance(item, dict):
                            continue
                        if item.get("p") == "accumulated_token_usage":
                            usage = item.get("v")
                        if item.get("p") == "response/status" and item.get("v") == "FINISHED":
                            continue
                        ip = item.get("p")
                        if (
                            isinstance(ip, str)
                            and ip.endswith("/content")
                            and isinstance(item.get("v"), str)
                        ):
                            _deliver(item["v"])
                    continue

                if (
                    isinstance(path, str)
                    and (path.endswith("/content") or path.endswith("fragments/-1/content"))
                    and isinstance(value, str)
                ):
                    _deliver(value)
                    continue

                if path == "response/status" and value == "FINISHED":
                    continue
        except requests.exceptions.RequestException as e:
            stream_error = stream_error or f"stream read error: {e}"
        except Exception as e:  # noqa: BLE001 - never kill the REPL on parse bugs
            stream_error = stream_error or f"stream parse error: {type(e).__name__}: {e}"

        self.last_chat_session_id = chat_session_id
        self.last_request_message_id = request_message_id
        self.last_response_message_id = response_message_id
        return {
            "reasoning": "".join(think_parts).strip() or None,
            "answer": "".join(ans_parts),
            "chat_session_id": chat_session_id,
            "request_message_id": request_message_id,
            "response_message_id": response_message_id,
            "model_type": resp_model_type,
            "usage": usage,
            "stream_error": stream_error,
        }

    @staticmethod
    def _extract_one(data: Any) -> Optional[str]:
        """Extract streamed text from a single parsed SSE data payload."""
        if not isinstance(data, dict):
            return None

        # Initial full snapshot: {"v": {"response": {"fragments": [...]}}}
        if "v" in data and isinstance(data["v"], dict):
            response = data["v"].get("response", {})
            fragments = response.get("fragments", [])
            texts = [
                f.get("content")
                for f in fragments
                if isinstance(f, dict) and isinstance(f.get("content"), str)
            ]
            joined = "".join(t for t in texts if t)
            return joined or None

        # BATCH op: value is a list of sub-operations to merge.
        op = data.get("o")
        value = data.get("v")
        if op == "BATCH" and isinstance(value, list):
            parts = []
            for item in value:
                chunk = DeepSeekChatClient._extract_one(item)
                if chunk:
                    parts.append(chunk)
            return "".join(parts) or None

        # Path-based APPEND/SET deltas (main stream)
        path = data.get("p")
        if (
            isinstance(path, str)
            and path.endswith("/content")
            and op in ("APPEND", "SET")
            and isinstance(value, str)
        ):
            return value

        # Shorthand string value (token deltas arrive as bare {"v": "..."})
        if isinstance(value, str) and "p" not in data:
            return value

        return None

    @staticmethod
    def _extract_content(data: Any) -> Optional[str]:
        """Return streamed text from a parsed SSE ``data`` payload, or ``None``."""
        return DeepSeekChatClient._extract_one(data)

    # -- convenience -------------------------------------------------------- #
    def send_message(
        self,
        prompt: str,
        chat_session_id: Optional[str] = None,
        parent_message_id: Optional[str] = None,
        model_type: str = "default",
        thinking_enabled: bool = False,
        search_enabled: bool = True,
    ) -> dict[str, Any]:
        """Send a message and return the full result as a dict.

        Returns ``{"text", "chat_session_id", "request_message_id",
        "response_message_id"}``. Creates a session automatically when none is
        supplied and reuses ``parent_message_id`` for follow-ups within a
        session.
        """
        parts: list[str] = []
        for chunk in self.chat_completion(
            prompt,
            chat_session_id=chat_session_id,
            parent_message_id=parent_message_id,
            model_type=model_type,
            thinking_enabled=thinking_enabled,
            search_enabled=search_enabled,
        ):
            parts.append(chunk)

        return {
            "text": "".join(parts),
            "chat_session_id": self.last_chat_session_id,
            "request_message_id": self.last_request_message_id,
            "response_message_id": self.last_response_message_id,
        }


# --------------------------------------------------------------------------- #
# CLI smoke test (no network required unless a token is provided)
# --------------------------------------------------------------------------- #
def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="DeepSeek chat client")
    parser.add_argument("--token", default=os.environ.get("DEEPSEEK_TOKEN"))
    parser.add_argument(
        "--cookies",
        default=os.environ.get("DEEPSEEK_COOKIES"),
        help="Path to cookies.json",
    )
    parser.add_argument("--prompt", default="Hello, who are you?")
    parser.add_argument("--wasm", default=DEFAULT_WASM_PATH)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    client = DeepSeekChatClient(
        bearer_token=args.token,
        cookies_path=args.cookies,
        wasm_path=args.wasm,
    )
    print("init ok")

    if not args.token:
        print("No --token / DEEPSEEK_TOKEN provided; skipping live chat test.")
        return

    print(f"User: {args.prompt}")
    result = client.send_message(args.prompt)
    print(f"Assistant: {result['text']}")
    print(f"session={result['chat_session_id']} "
          f"response_message_id={result['response_message_id']}")


if __name__ == "__main__":
    _main()
