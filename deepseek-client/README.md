# DeepSeek Chat API Client

A production-ready Python client for the **DeepSeek chat web API**
(`https://chat.deepseek.com`), focused on the **streaming chat completion**
endpoint. It handles authentication, session management, and the mandatory
**Proof-of-Work (PoW)** handshake (solved locally via WebAssembly).

## Features

- Streaming chat completions (SSE) with incremental text deltas
- Local PoW solving via the upstream `pow_solver.wasm` (no network needed)
- Conversation continuation (`parent_message_id` / `chat_session_id`)
- Typed, documented, logging-equipped `requests`-based client
- Optional session cookies for improved request acceptance

## Installation

```bash
pip install requests wasmtime numpy
```

`wasmtime` and `numpy` are required (the PoW solver runs in a WASM sandbox).
The default WASM path points at the one shipped with `g4f`:

```
/home/bld/.local/lib/python3.14/site-packages/g4f/Provider/needs_auth/deepseek/pow_solver.wasm
```

Override with the `wasm_path=` argument if yours lives elsewhere.

## Obtaining credentials

DeepSeek requires a per-account **Bearer token** plus session cookies.

1. Log into <https://chat.deepseek.com> in your browser.
2. Open DevTools → Network, send a chat message, and inspect any
   `/api/v0/chat/...` request:
   - Copy the `authorization: Bearer <TOKEN>` header value. **This is the
     `bearer_token`.** It is account-bound and expires — refresh it from the
     browser when you start getting `401` responses.
3. Export the cookies for `chat.deepseek.com` as `cookies.json`
   (array of `{name, value, domain, path}` objects), e.g.:

   ```json
   [
     {"name": "aws-waf-token", "value": "...", "domain": "chat.deepseek.com", "path": "/"},
     {"name": "smidV2", "value": "...", "domain": "chat.deepseek.com", "path": "/"},
     {"name": ".thumbcache_6b2e5483f9d858d7c661c5e276b6a6ae", "value": "...", "domain": "chat.deepseek.com", "path": "/"}
   ]
   ```

> The client **requires** `bearer_token`. Cookies are optional but recommended
> (they help pass WAF checks). A token is **not** derivable from cookies — pass
> it explicitly.

## Usage

```python
from api_client import DeepSeekChatClient

client = DeepSeekChatClient(
    bearer_token="YOUR_BEARER_TOKEN",
    cookies_path="cookies.json",
)

# Stream chunks yourself
for chunk in client.chat_completion("Explain quantum entanglement briefly."):
    print(chunk, end="", flush=True)

# Or use the convenience helper (returns full text + message ids)
result = client.send_message("What is 2+2?")
print(result["text"])
print("session:", result["chat_session_id"])
print("response_message_id:", result["response_message_id"])

# Continue the conversation in the same session
followup = client.send_message(
    "Now multiply that by 10.",
    chat_session_id=result["chat_session_id"],
    parent_message_id=result["response_message_id"],
)
print(followup["text"])
```

## Interactive REPL

The REPL (`repl.py` + `run.py`) offers a glm-rev-style terminal experience:
streaming output with thinking/answer split (DeepThink streams dim to stderr),
markdown-lite ANSI rendering, slash commands, conversation memory, readline
history, and transcript export.

```bash
# token: --token <T>, DEEPSEEK_TOKEN env, or token.txt (first match wins)
python3 run.py                      # interactive REPL
python3 run.py --thinking           # REPL with DeepThink enabled
python3 run.py --model expert       # Expert model (no search/files)
python3 run.py --prompt "Hello"     # one-shot mode
python3 run.py --debug-sse          # dump raw SSE events to stderr
```

Key bindings / commands inside the REPL (tab completion available):
`/model`, `/models`, `/new`, `/think`, `/search`, `/status`, `/usage`,
`/history`, `/export`, `/pretty`, `/clear`, `/help`.

Multi-turn memory is maintained via `parent_message_id` (integer id from each
turn's `ready` event); DeepThink tokens stream live to stderr while the answer
renders on stdout.

### CLI smoke test

```bash
export DEEPSEEK_TOKEN="<your bearer token>"
python3 api_client.py --cookies cookies.json --prompt "Hello"
```

Without a token it only verifies that the client (and the WASM PoW solver)
initialises successfully — no network call is made.

## Proof of Work

Every completion goes through:

1. `POST /api/v0/chat/create_pow_challenge`
   body `{"target_path":"/api/v0/chat/completion"}`
   → returns a `DeepSeekHashV1` challenge (`challenge`, `salt`, `signature`,
   `difficulty`, `expire_at`).
2. The WASM solver computes an integer answer for the prefix
   `<salt>_<expire_at>_` using `wasm_solve`, then the result is base64-encoded
   as `{"algorithm","challenge","salt","answer","signature","target_path"}`.
3. The encoded string is sent in the `x-ds-pow-response` header on the
   completion request.

Challenges expire (`expire_after` ~300s); if solving fails the client raises
— request a fresh challenge and retry.

## API summary

| Method | Purpose |
| --- | --- |
| `create_session()` | `POST /api/v0/chat_session/create` → session id |
| `chat_completion(...)` | `POST /api/v0/chat/completion` (SSE) → yields text chunks |
| `send_message(...)` | convenience wrapper → `{text, chat_session_id, request_message_id, response_message_id}` |
| `_request_pow(target_path)` | `POST /api/v0/chat/create_pow_challenge` + solve → header value |

## SSE stream notes

The completion response is `text/event-stream`. The client parses:

- `event: ready` → captures `request_message_id` / `response_message_id`
- `data: {"v": {...}}` → initial snapshot (full fragments)
- `data: {"p":".../content","o":"APPEND","v":"..."}` → incremental text deltas
- `data: {"p":"response/status","o":"SET","v":"FINISHED"}` or
  `{"o":"BATCH",...}` → stream end

## Open issues / caveats

- **Bearer token expiry**: the token is account-bound and expires; supply a
  fresh one on `401`. There is no refresh flow.
- **Cookie scope**: cookies are domain-scoped to `chat.deepseek.com`; the
  `aws-waf-token` in particular is time-limited and may need re-export.
- **PoW `None` answer**: a `None` return from the solver means the challenge
  was invalid/expired; callers should retry with a new challenge.
- The client does **not** perform live network calls on import — only when
  `chat_completion` / `send_message` are invoked.
