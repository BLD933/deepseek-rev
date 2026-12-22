"""DeepSeek REPL — interactive terminal UI (glm-rev style).

Streaming markdown-lite ANSI rendering, thinking/answer split, slash
commands, persistent conversation state, and transcript export.
"""
import os
import re
import sys
import threading
import time

import requests

from api_client import DeepSeekChatClient

SLASH_COMMANDS = ["clear", "export", "help", "history", "model", "models",
                  "new", "pretty", "refresh", "search", "status", "think",
                  "usage"]

ANSI = {
    "reset": "\x1b[0m", "bold": "\x1b[1m", "dim": "\x1b[2m", "underline": "\x1b[4m",
    "green": "\x1b[32m", "yellow": "\x1b[33m", "blue": "\x1b[34m", "cyan": "\x1b[36m",
    "red": "\x1b[31m", "magenta": "\x1b[35m",
}

MODELS = {
    "default": "Instant — daily conversations (default)",
    "expert": "Expert — complex problems, no search/files",
    "vision": "Vision — image understanding (beta)",
}


def _color(enabled, key, text):
    if not enabled:
        return text
    return f"{ANSI[key]}{text}{ANSI['reset']}"


def st_note(msg, enabled=True):
    print(_color(enabled, "dim", msg), file=sys.stderr)


def st_ok(msg, enabled=True):
    print(_color(enabled, "green", msg), file=sys.stderr)


def st_warn(msg, enabled=True):
    print(_color(enabled, "yellow", msg), file=sys.stderr)


def st_err(msg, enabled=True):
    print(_color(enabled, "red", msg), file=sys.stderr)


class working:
    """Progress beacon: prints an elapsed-time line to stderr every `every`
    seconds while a long blocking operation runs, so the UI never looks frozen."""

    def __init__(self, msg, every=10, enabled=True):
        self._msg = msg
        self._every = every
        self._enabled = enabled
        self._stop = threading.Event()
        self._thr = None

    def __enter__(self):
        self._stop.clear()
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=2)

    def stop(self):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=2)

    def _run(self):
        t0 = time.time()
        while not self._stop.wait(self._every):
            st_note(f"[*] {self._msg} - {int(time.time() - t0)}s...")


class MDPrinter:
    """Streaming markdown-lite ANSI renderer — fence-aware across chunk
    boundaries. Falls back to raw passthrough when stdout is not a tty."""

    def __init__(self, enabled=True, header=None):
        self.enabled = enabled and sys.stdout.isatty()
        self._buf = ""
        self._in_code = False
        self._header = header
        self._started = False

    def write(self, chunk):
        if not self.enabled:
            sys.stdout.write(chunk)
            sys.stdout.flush()
            return
        if not self._started and chunk.strip():
            self._started = True
            if self._header:
                print(self._header)
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            print(self._render(line))
        sys.stdout.flush()

    def finish(self):
        if self._buf:
            print(self._render(self._buf))
            self._buf = ""
        sys.stdout.flush()

    def _render(self, line):
        fence = line.strip()
        if not self._in_code and fence.startswith(("```", "~~~")):
            self._in_code = True
            return f"{ANSI['dim']}-- {fence[3:].strip() or 'code'} --{ANSI['reset']}"
        if self._in_code and fence.startswith(("```", "~~~")):
            self._in_code = False
            return f"{ANSI['dim']}{'-' * 12}{ANSI['reset']}"
        if self._in_code:
            return f"{ANSI['cyan']}{line}{ANSI['reset']}"
        if fence.startswith(">"):
            return f"{ANSI['dim']}{line}{ANSI['reset']}"
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            return f"{ANSI['bold']}{ANSI['underline']}{m.group(2)}{ANSI['reset']}"
        line = re.sub(r"^\s*[-*+]\s+", f"{ANSI['green']}*{ANSI['reset']} ", line, count=1)
        line = re.sub(r"\*\*(.+?)\*\*", f"{ANSI['bold']}\\1{ANSI['reset']}", line)
        line = re.sub(r"`([^`]+)`", f"{ANSI['yellow']}\\1{ANSI['reset']}", line)
        return line


class ReasoningStream:
    """Streams thinking deltas to stderr in realtime (dim ANSI, line-buffered).
    `started` is True once the first chunk arrived; call finish() when the
    stream ends to flush the remainder and close the block."""

    def __init__(self):
        self._buf = ""
        self.started = False
        self.finished = False

    def write(self, chunk):
        if not chunk:
            return
        if not self.started:
            self.started = True
            print(f"{ANSI['dim']}-- reasoning --{ANSI['reset']}", file=sys.stderr)
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            print(f"{ANSI['dim']}{line}{ANSI['reset']}", file=sys.stderr)

    def finish(self):
        if not self.started or self.finished:
            return
        self.finished = True
        if self._buf:
            print(f"{ANSI['dim']}{self._buf}{ANSI['reset']}", file=sys.stderr)
            self._buf = ""
        print(f"{ANSI['dim']}{'-' * 14}{ANSI['reset']}", file=sys.stderr)


def print_help():
    print("""
  Commands:
    /model <type>      switch model: default|expert|vision (starts a fresh chat)
    /models            list available models
    /new               start a fresh conversation
    /think on|off      toggle DeepThink (reasoning)
    /search on|off     toggle web search (not available with expert)
    /refresh           force-refresh the bearer token and apply it
    /status            show all options + conversation state
    /usage             show session stats
    /history [n]       show last n exchanges
    /export [file]     write transcript to markdown
    /pretty on|off     toggle colored markdown rendering (default: on, tty)
    /clear             clear on-screen transcript
    /help              show this help
    exit|quit|q        quit
""")


def fmt_status(state):
    s = [f"  model: {state['model_type']} ({MODELS.get(state['model_type'], '')})"]
    s.append(f"  deepthink: {'ON' if state['thinking_enabled'] else 'off'}")
    s.append(f"  search: {'ON' if state['search_enabled'] else 'off'}"
             + (" (unavailable with expert)" if state["model_type"] == "expert" else ""))
    s.append(f"  chat: {state['chat_session_id'] or '(new on first prompt)'}"
             f"  parent_message_id: {state['parent_message_id']}")
    return "\n".join(s)


def update_client_token(client, new_token):
    """Apply a fresh bearer token to an existing client in place (api_client.py
    stores it on ``client.bearer_token`` and sends it as the session
    ``authorization`` header built by ``_setup_session``)."""
    if not new_token:
        return
    client.bearer_token = new_token
    client.session.headers["authorization"] = f"Bearer {new_token}"


def _try_refresh(**kwargs):
    """Lazily import refresh_token.refresh() (built concurrently) and run it.
    Returns the fresh token string or None on failure/unavailability."""
    try:
        import refresh_token
    except ImportError:
        st_note("[*] refresh_token module not available")
        return None
    try:
        return refresh_token.refresh(**kwargs)
    except Exception as e:  # noqa: BLE001 - never kill the REPL on refresh bugs
        st_note(f"[*] token refresh failed: {e}")
        return None


def _is_auth_error(http_status, err):
    if http_status in (401, 403):
        return True
    if err:
        text = str(err)
        if "401" in text or "403" in text:
            return True
    return False


def _attempt_turn(state, prompt, md, debug_sse, on_token):
    """Run a single streaming turn. Returns (ok, error, http_status)."""
    client: DeepSeekChatClient = state["client"]
    rstream = ReasoningStream()
    fired = {"token": False}

    def _first_token(_d):
        if not fired["token"]:
            fired["token"] = True
            if on_token is not None:
                on_token()

    def _on_thinking(d):
        rstream.write(d)
        _first_token(d)

    def _on_answer(d):
        if rstream.started and not rstream.finished:
            rstream.finish()
        md.write(d)
        _first_token(d)

    search_enabled = state["search_enabled"] and state["model_type"] != "expert"

    try:
        res = client.stream_turn(
            prompt,
            chat_session_id=state["chat_session_id"],
            parent_message_id=state["parent_message_id"],
            model_type=None,
            thinking_enabled=state["thinking_enabled"],
            search_enabled=search_enabled,
            on_thinking=_on_thinking,
            on_answer=_on_answer,
            debug_sse=debug_sse,
        )
    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else None
        return False, f"HTTP {code}: {e}", code
    except ValueError as e:
        # _auth_guard: no bearer token configured — treat as an auth failure
        # so send_message can attempt a refresh.
        return False, str(e), 401
    except RuntimeError as e:
        text = str(e)
        if "40003" in text or "Authorization Failed" in text or "invalid token" in text.lower():
            return False, text, 401
        raise

    if res.get("stream_error"):
        err = res["stream_error"]
        status = res.get("http_status")
        if status == 401:
            err += " -> bearer token expired; refresh token.txt / DEEPSEEK_TOKEN and /new"
        elif status in (403, 202):
            err += " -> WAF challenge; re-export cookies.json or hit the site in a browser"
        return False, err, status

    if rstream.started:
        rstream.finish()
    elif res.get("reasoning"):
        rstream.started = True
        rstream._buf = res["reasoning"]
        print(f"{ANSI['dim']}-- reasoning --{ANSI['reset']}", file=sys.stderr)
        print(f"{ANSI['dim']}{res['reasoning']}{ANSI['reset']}", file=sys.stderr)
        print(f"{ANSI['dim']}{'-' * 14}{ANSI['reset']}", file=sys.stderr)

    text = (res.get("answer") or "").strip()
    if not text:
        return False, ("empty response from DeepSeek"
                       + (" (see [sse] lines above)" if debug_sse else "")), None

    if state["chat_session_id"] is None:
        state["chat_session_id"] = res["chat_session_id"]
    state["parent_message_id"] = res.get("response_message_id")
    state["usage"]["prompts"] += 1
    state["usage"]["chars_in"] += len(prompt)
    state["usage"]["chars_out"] += len(text)
    if res.get("usage") is not None:
        state["usage"]["tokens"] = res["usage"]
    state["history"].append({"role": "user", "content": prompt})
    state["history"].append({"role": "assistant", "content": text})
    return True, None, None


def send_message(state, prompt, md, debug_sse=False, on_token=None):
    """Send one prompt in the current conversation, streaming to stdout.
    Returns (ok, error). On a 401/403 (or a raised auth error) the bearer
    token is auto-refreshed and the turn retried once; updates state on
    success (chat_session_id, parent_message_id, history, usage)."""
    ok, err, status = _attempt_turn(state, prompt, md, debug_sse, on_token)
    if ok:
        return True, None
    if not _is_auth_error(status, err):
        return False, err

    st_note("[*] auth rejected (401/403); refreshing token and retrying...")
    new_token = _try_refresh()
    if not new_token:
        return False, err
    update_client_token(state["client"], new_token)
    ok, err, status = _attempt_turn(state, prompt, md, debug_sse, on_token)
    return ok, err


def _reset_session(state):
    state["chat_session_id"] = None
    state["parent_message_id"] = None
    state["history"] = []


def run_repl(token, cookies_path=None, wasm_path=None, start_model="default",
             start_think=False, start_search=True, no_pretty=False,
             debug_sse=False):
    """Interactive REPL loop."""
    kwargs = {}
    if wasm_path:
        kwargs["wasm_path"] = wasm_path
    try:
        client = DeepSeekChatClient(
            bearer_token=token,
            cookies_path=cookies_path,
            **kwargs,
        )
    except Exception as e:
        st_err(f"[!] client init failed: {e}")
        return 1

    state = {
        "client": client,
        "model_type": start_model,
        "thinking_enabled": start_think,
        "search_enabled": start_search,
        "chat_session_id": None,
        "parent_message_id": None,
        "history": [],
        "transcript": [],
        "usage": {"prompts": 0, "chars_in": 0, "chars_out": 0, "tokens": None},
    }

    print()
    print("  +------------------------------------------------------+")
    print("  |  DeepSeek interactive client (chat.deepseek.com)      |")
    print("  +------------------------------------------------------+")

    pretty = not no_pretty
    md = MDPrinter(pretty,
                   header=(f"\n{ANSI['dim']}-- DeepSeek --{ANSI['reset']}" if pretty else None))
    st_ok(f"[+] model: {state['model_type']}   deepthink: "
          f"{'ON' if start_think else 'off'}   search: {'ON' if start_search else 'off'}   "
          f"pretty: {'ON' if pretty else 'off'}")
    st_note("[*] Type /help for commands")
    print()

    try:
        import readline
        HIST = os.path.expanduser("~/.deepseek-rev-history")
        if os.path.exists(HIST):
            readline.read_history_file(HIST)
        readline.set_history_length(1000)
        readline.set_completer(
            lambda text, st: [f"/{c}" for c in SLASH_COMMANDS
                              if text.startswith("/") and c.startswith(text[1:])][st]
            if text.startswith("/") else None)
        readline.parse_and_bind("tab: complete")
    except Exception:
        pass

    while True:
        try:
            you = _color(pretty, "cyan", "You")
            inp = input(f"  {you} > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not inp:
            continue
        if inp.lower() in ("exit", "quit", "q"):
            break

        if inp.startswith("/"):
            parts = inp.split(None, 1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "/help":
                print_help()
            elif cmd == "/models":
                print("\n  Available models:")
                for mid, desc in MODELS.items():
                    marker = " <--" if mid == state["model_type"] else ""
                    print(f"    {mid} - {desc}{marker}")
                print()
            elif cmd == "/model":
                if not arg:
                    print(f"  Current: {state['model_type']}\n  Usage: /model <type> (/models)")
                elif arg not in MODELS:
                    print(f"  [!] unknown model: {arg} (/models)")
                elif arg != state["model_type"]:
                    state["model_type"] = arg
                    _reset_session(state)
                    print(f"  [+] Model -> {arg} (fresh conversation)")
                else:
                    print(f"  [+] Already on {arg}")
            elif cmd == "/new":
                _reset_session(state)
                state["transcript"] = []
                print("  [+] Fresh conversation (memory reset)")
            elif cmd == "/refresh":
                print("  [*] Refreshing token (force)...")
                new_token = _try_refresh(force=True)
                if new_token:
                    update_client_token(state["client"], new_token)
                    print("  [+] Token refreshed and applied")
                else:
                    print("  [!] Token refresh failed (see messages above)")
            elif cmd == "/think":
                if arg.lower() in ("on", "1", "true"):
                    state["thinking_enabled"] = True
                    print("  [+] DeepThink ON")
                elif arg.lower() in ("off", "0", "false"):
                    state["thinking_enabled"] = False
                    print("  [+] DeepThink OFF")
                else:
                    print(f"  DeepThink: {'ON' if state['thinking_enabled'] else 'off'}"
                          f"  Usage: /think on|off")
            elif cmd == "/search":
                if arg.lower() in ("on", "1", "true"):
                    state["search_enabled"] = True
                    print("  [+] Search ON")
                elif arg.lower() in ("off", "0", "false"):
                    state["search_enabled"] = False
                    print("  [+] Search OFF")
                else:
                    print(f"  Search: {'ON' if state['search_enabled'] else 'off'}"
                          f"  Usage: /search on|off")
            elif cmd == "/status":
                print(fmt_status(state))
            elif cmd == "/usage":
                u = state["usage"]
                print(f"  prompts: {u['prompts']}")
                print(f"  chars:   {u['chars_in']} in / {u['chars_out']} out")
                if u["tokens"] is not None:
                    print(f"  tokens:  {u['tokens']} (last accumulated_token_usage)")
            elif cmd == "/history":
                n = int(arg) if arg.isdigit() else 10
                for m in state["transcript"][-2 * n:]:
                    who = "You" if m["role"] == "user" else "DeepSeek"
                    t = m["text"].replace("\n", " ")
                    print(f"  {who}: {t[:300]}{'...' if len(t) > 300 else ''}")
            elif cmd == "/export":
                if not state["transcript"]:
                    print("  (nothing to export yet)")
                else:
                    path = arg or f"deepseek-export-{time.strftime('%Y%m%d-%H%M%S')}.md"
                    with open(path, "w") as f:
                        f.write("# DeepSeek export\n\n")
                        f.write(f"- model: {state['model_type']}\n"
                                f"- chat: {state['chat_session_id'] or '(none)'}\n"
                                f"- exported: {time.strftime('%Y-%m-%d %H:%M')}\n\n")
                        for m in state["transcript"]:
                            who = "You" if m["role"] == "user" else "DeepSeek"
                            f.write(f"## {who}\n\n{m['text']}\n\n")
                    print(f"  [+] exported {len(state['transcript'])} messages -> {path}")
            elif cmd == "/pretty":
                if arg in ("on", "1", "true"):
                    pretty = True
                    md.enabled = pretty and sys.stdout.isatty()
                    print("  [+] pretty output ON")
                elif arg in ("off", "0", "false"):
                    pretty = False
                    md.enabled = False
                    print("  [+] pretty output OFF (raw)")
                else:
                    print(f"  pretty output: {'ON' if md.enabled else 'off'}")
            elif cmd == "/clear":
                state["transcript"] = []
                print("  [+] on-screen transcript cleared (memory kept)")
            else:
                print(f"  Unknown command: {cmd}  (/help)")
            continue

        try:
            with working("waiting for DeepSeek") as beacon:
                ok, err = send_message(state, inp, md, debug_sse=debug_sse,
                                       on_token=beacon.stop)
            if not ok:
                print(f"\n[!] {err}", file=sys.stderr)
            else:
                state["transcript"].append({"role": "user", "text": inp})
                if state["history"] and state["history"][-1].get("role") == "assistant":
                    state["transcript"].append({"role": "assistant",
                                                "text": state["history"][-1]["content"]})
                if pretty:
                    md.finish()
                print()
        except KeyboardInterrupt:
            print("\n[!] interrupted", file=sys.stderr)

    u = state["usage"]
    print(f"[session] {u['prompts']} prompts, {u['chars_in']} in / {u['chars_out']} out chars",
          file=sys.stderr)
    try:
        import readline
        readline.write_history_file(os.path.expanduser("~/.deepseek-rev-history"))
    except Exception:
        pass
    return 0
