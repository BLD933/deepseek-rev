#!/usr/bin/env python3
"""CLI runner / REPL entrypoint for the DeepSeek chat client."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_token(cli_token):
    if cli_token:
        return cli_token.strip()
    env = os.environ.get("DEEPSEEK_TOKEN")
    if env:
        return env.strip()
    token_file = os.path.join(HERE, "token.txt")
    if os.path.exists(token_file):
        tok = open(token_file, encoding="utf-8").read().strip()
        if tok and not tok.startswith("<"):
            return tok
    return None


def load_cookies(cli_cookies):
    if cli_cookies:
        return cli_cookies
    env = os.environ.get("DEEPSEEK_COOKIES")
    if env:
        return env
    cookies_file = os.path.join(HERE, "cookies.json")
    if os.path.exists(cookies_file):
        return cookies_file
    return None


def refresh(via_browser=False):
    """Auto-refresh the bearer token. Lazily imports the (concurrently-built)
    ``refresh_token`` module so ``run.py --help`` works before it lands.
    Returns the fresh token string, or ``None`` if unavailable/failed."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        import refresh_token
    except ImportError:
        return None
    try:
        return refresh_token.refresh(via_browser=via_browser)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="DeepSeek Chat CLI client")
    ap.add_argument("--prompt", help="One-shot prompt (skips the REPL)")
    ap.add_argument("--token", default=None, help="Bearer token (or token.txt / DEEPSEEK_TOKEN)")
    ap.add_argument("--cookies", default=None, help="Path to cookies.json")
    ap.add_argument("--refresh", action="store_true",
                    help="Force-refresh the bearer token before starting")
    ap.add_argument("--via-browser", action="store_true",
                    help="Refresh the token only via the browser/Playwright path")
    ap.add_argument("--model", default="default", choices=["default", "expert", "vision"])
    ap.add_argument("--thinking", dest="thinking", action="store_true", default=False,
                    help="Enable DeepThink")
    ap.add_argument("--no-search", dest="search", action="store_false", default=True,
                    help="Disable web search")
    ap.add_argument("--no-pretty", action="store_true", help="Disable ANSI markdown rendering")
    ap.add_argument("--wasm", default=None, help="Path to pow_solver.wasm")
    ap.add_argument("--debug-sse", action="store_true",
                    help="Print raw SSE events to stderr for every streamed turn")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    import logging
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.WARNING)

    token = load_token(a.token)

    def _fail_refresh_hint():
        print("ERROR: token refresh failed. Make sure credentials.json exists, "
              "then re-run with `run.py --refresh` (or `--via-browser`).",
              file=sys.stderr)
        sys.exit(1)

    if a.via_browser:
        print("[*] refreshing token (via browser)...", file=sys.stderr)
        fresh = refresh(via_browser=True)
        if not fresh:
            _fail_refresh_hint()
        token = fresh.strip()
    elif a.refresh:
        print("[*] refreshing token...", file=sys.stderr)
        fresh = refresh()
        if not fresh:
            _fail_refresh_hint()
        token = fresh.strip()
    elif not token:
        print("[*] refreshing token...", file=sys.stderr)
        fresh = refresh()
        if not fresh:
            _fail_refresh_hint()
        token = fresh.strip()

    sys.path.insert(0, HERE)
    from repl import run_repl, send_message, MDPrinter, ReasoningStream, st_note

    if not token:
        st_note("[*] no token found (pass --token, set DEEPSEEK_TOKEN, or create "
                f"{os.path.join(HERE, 'token.txt')})")
        st_note("[*] starting REPL without auth guard — first request will demand one")
        # still allow REPL init check below; client tolerates missing token

    cookies = load_cookies(a.cookies)

    if not a.prompt:
        sys.exit(run_repl(token, cookies_path=cookies, wasm_path=a.wasm,
                          start_model=a.model, start_think=a.thinking,
                          start_search=a.search, no_pretty=a.no_pretty,
                          debug_sse=a.debug_sse))

    from api_client import DeepSeekChatClient
    kwargs = {}
    if a.wasm:
        kwargs["wasm_path"] = a.wasm
    client = DeepSeekChatClient(bearer_token=token, cookies_path=cookies, **kwargs)
    if not token:
        print("ERROR: bearer token required for one-shot mode", file=sys.stderr)
        return 1
    state = {
        "client": client,
        "model_type": a.model,
        "thinking_enabled": a.thinking,
        "search_enabled": a.search,
        "chat_session_id": None,
        "parent_message_id": None,
        "history": [],
        "transcript": [],
        "usage": {"prompts": 0, "chars_in": 0, "chars_out": 0, "tokens": None},
    }
    md = MDPrinter(enabled=not a.no_pretty and sys.stdout.isatty())
    rs = ReasoningStream()
    ok, err = send_message(state, a.prompt, md, debug_sse=a.debug_sse)
    md.finish()
    if not ok:
        print(f"\nERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    main()
