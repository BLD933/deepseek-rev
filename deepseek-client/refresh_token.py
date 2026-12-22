"""Token refresh orchestrator for the DeepSeek chat client.

The chat API authenticates with a per-account Bearer token that expires after
roughly 24 hours. This module re-derives a valid token through a cascading
pipeline:

1. The existing ``token.txt`` (unless ``force`` is set).
2. Chrome Local Storage LevelDB files (``userToken`` under
   ``https://chat.deepseek.com``), validated via a live PoW probe.
3. A scripted WAF login through the sibling ``waf_solver`` module.
4. A Playwright browser session reading ``localStorage`` directly.

The winning token is written to ``token.txt`` with ``0o600`` permissions.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional


logger = logging.getLogger("refresh_token")

PROJECT_DIR = Path(__file__).resolve().parent
CREDENTIALS_PATH = PROJECT_DIR / "credentials.json"
TOKEN_PATH = PROJECT_DIR / "token.txt"

CHROME_DIR = Path(os.path.expanduser("~/.config/google-chrome"))
_SKIP_PROFILES = {"Guest Profile", "System Profile"}
_LEVELEDB_SUFFIXES = (".ldb", ".log")
_KEY_HINT_RE = re.compile(rb"userToken")
_VALUE_RE = re.compile(rb'"value":"([A-Za-z0-9_-]{20,})"')
_VALUE_RE_UTF16 = re.compile('"value":"([A-Za-z0-9_-]{20,})"'.encode("utf-16-le"))
# Fallback: snappy-compressed blocks back-reference earlier bytes, so the
# literal '"value":"' prefix and closing quote may be absent — grab the first
# exact 64-char alphanumeric run after the marker (DeepSeek tokens are 64
# chars; a trailing adjacent record byte is trimmed by the fixed width).
_TOKEN_RUN_RE = re.compile(rb"([A-Za-z0-9_-]{64})")
_FORWARD_SCAN = 2048
_MAX_CANDIDATE_TRIES = 5

_LOGIN_COOLDOWN_S = 60.0
_LAST_LOGIN_AT: Optional[float] = None


# --------------------------------------------------------------------------- #
# Chrome Local Storage harvesting
# --------------------------------------------------------------------------- #
def harvest_leveldb() -> list[str]:
    """Scan Chrome profile LevelDB files for DeepSeek ``userToken`` values.

    Chrome stores Local Storage entries in each profile's
    ``Local Storage/leveldb/`` directory under the key
    ``_https://chat.deepseek.com\\x00\\x01userToken``; the value region holds
    JSON like ``{"version":0,"value":"<token>"}``. Rather than parsing the
    LevelDB framing, each ``*.ldb``/``*.log`` file is scanned for the
    ``userToken`` marker and the following bytes are searched for the JSON
    value. Candidates are returned newest-first (by file mtime), deduped.
    """
    entries: list[tuple[float, str]] = []
    if not CHROME_DIR.is_dir():
        logger.warning("Chrome user data dir not found: %s", CHROME_DIR)
        return []

    for profile_dir in sorted(CHROME_DIR.iterdir()):
        if not profile_dir.is_dir() or profile_dir.name in _SKIP_PROFILES:
            continue
        leveldb_dir = profile_dir / "Local Storage" / "leveldb"
        if not leveldb_dir.is_dir():
            continue
        for db_file in sorted(leveldb_dir.iterdir()):
            if not db_file.is_file() or db_file.suffix not in _LEVELEDB_SUFFIXES:
                continue
            try:
                data = db_file.read_bytes()
                mtime = db_file.stat().st_mtime
            except OSError as exc:
                logger.debug("Skipping %s: %s", db_file, exc)
                continue
            for match in _KEY_HINT_RE.finditer(data):
                window = data[match.start() : match.start() + _FORWARD_SCAN]
                found: list[str] = []
                for value_match in _VALUE_RE.finditer(window):
                    found.append(value_match.group(1).decode("ascii"))
                for value_match in _VALUE_RE_UTF16.finditer(window):
                    found.append(value_match.group(1).decode("utf-16-le"))
                if not found:
                    run = _TOKEN_RUN_RE.search(window)
                    if run:
                        found.append(run.group(1).decode("ascii"))
                entries.extend((mtime, candidate) for candidate in found)

    entries.sort(key=lambda entry: entry[0], reverse=True)
    seen: set[str] = set()
    ordered: list[str] = []
    for _, token in entries:
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered


# --------------------------------------------------------------------------- #
# Token validation (live PoW probe)
# --------------------------------------------------------------------------- #
def validate_token(token: str) -> bool:
    """Return ``True`` when ``token`` is accepted by the live API.

    Probes by instantiating :class:`api_client.DeepSeekChatClient` with the
    bearer token only and requesting a PoW challenge (HTTP 200 plus solvable
    challenge implies a valid token; auth failures raise). The challenge
    request uses the client's fixed 30s timeout — the constructor exposes no
    timeout knob. Any exception means the token is unusable.
    """
    if not token:
        return False
    try:
        from api_client import DeepSeekChatClient

        client = DeepSeekChatClient(bearer_token=token, cookies_path=None)
        client._request_pow("/api/v0/chat/completion")
        return True
    except Exception as exc:  # noqa: BLE001 - any failure means invalid token
        logger.info("Token validation failed: %s", exc)
        return False


# --------------------------------------------------------------------------- #
# Playwright fallback
# --------------------------------------------------------------------------- #
def _parse_user_token(raw: str) -> Optional[str]:
    """Extract the token from the raw ``userToken`` localStorage string.

    The stored string is JSON (``{"version":0,"value":"<token>"}``); fall back
    to the raw string itself when it does not parse.
    """
    raw = raw.strip()
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if isinstance(payload, dict):
        value = payload.get("value")
        if isinstance(value, str) and value:
            return value
    return raw


def _poll_browser(headless: bool, timeout_s: float) -> Optional[str]:
    """Launch a throwaway chromium session and poll localStorage for the token."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=headless)
        try:
            page = browser.new_page()
            page.goto(
                "https://chat.deepseek.com/",
                wait_until="domcontentloaded",
                timeout=30_000,
            )
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                raw = page.evaluate("() => localStorage.getItem('userToken')")
                if raw:
                    token = _parse_user_token(raw)
                    if token:
                        return token
                time.sleep(2.0)
        finally:
            browser.close()
    return None


def browser_token() -> Optional[str]:
    """Read the ``userToken`` from a fresh chromium session.

    Tries headless first (polling up to 30s for hydration), then retries once
    headful for up to 90s so the user can log in manually if needed. A fresh
    isolated browser is always launched — never the running Chrome profile
    (lock conflict). Returns the token string or ``None`` on any failure.
    """
    try:
        token = _poll_browser(headless=True, timeout_s=30.0)
        if token:
            logger.info("Retrieved token from headless browser session")
            return token
        logger.info("No token in headless session; retrying headful (90s)")
        token = _poll_browser(headless=False, timeout_s=90.0)
        if token:
            logger.info("Retrieved token from headful browser session")
        return token
    except Exception as exc:  # noqa: BLE001 - browser failures must not propagate
        logger.warning("browser_token failed: %s", exc)
        return None


# --------------------------------------------------------------------------- #
# Refresh pipeline
# --------------------------------------------------------------------------- #
def _load_credentials() -> Optional[dict[str, str]]:
    """Load ``{"email", "password"}`` from :data:`CREDENTIALS_PATH` or ``None``."""
    if not CREDENTIALS_PATH.is_file():
        logger.debug("No credentials file at %s", CREDENTIALS_PATH)
        return None
    try:
        payload = json.loads(CREDENTIALS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read credentials: %s", exc)
        return None
    email = payload.get("email")
    password = payload.get("password")
    if email and password:
        return {"email": email, "password": password}
    logger.warning("Credentials file missing email/password fields")
    return None


def refresh(force: bool = False, via_browser: bool = False) -> Optional[str]:
    """Run the full token-refresh pipeline and persist the winner.

    Order: existing ``token.txt`` (skipped when ``force`` or ``via_browser``),
    harvested Chrome tokens (validated, newest-first, up to 5 tries), explicit
    ``via_browser`` attempt, WAF re-login (cooldown-guarded), and a final
    browser fallback. Writes the winning token to :data:`TOKEN_PATH` with
    ``0o600`` permissions and returns it, or ``None`` when every source fails.
    """
    global _LAST_LOGIN_AT

    creds = _load_credentials()
    winner: Optional[str] = None
    source: Optional[str] = None
    browser_tried = False

    if not force and not via_browser and TOKEN_PATH.is_file():
        current = TOKEN_PATH.read_text(encoding="utf-8").strip()
        if current:
            logger.info("Validating existing token from %s", TOKEN_PATH.name)
            if validate_token(current):
                winner, source = current, "existing token.txt"
            else:
                logger.info("Existing token is invalid; refreshing")

    if winner is None and not via_browser:
        candidates = harvest_leveldb()
        logger.info("Harvested %d token candidate(s) from Chrome leveldb", len(candidates))
        for candidate in candidates[:_MAX_CANDIDATE_TRIES]:
            logger.info("Validating leveldb candidate %s...", candidate[:8])
            if validate_token(candidate):
                winner, source = candidate, "chrome leveldb"
                break

    if winner is None and via_browser:
        browser_tried = True
        winner = browser_token()
        if winner:
            source = "browser"

    if winner is None and creds is not None:
        if (
            _LAST_LOGIN_AT is not None
            and time.time() - _LAST_LOGIN_AT < _LOGIN_COOLDOWN_S
        ):
            logger.info("Skipping WAF re-login (last attempt <%.0fs ago)", _LOGIN_COOLDOWN_S)
        else:
            try:
                from waf_solver import login_via_waf
            except ImportError as exc:
                logger.warning("waf_solver unavailable: %s", exc)
            else:
                logger.info("Attempting WAF login as %s", creds["email"])
                _LAST_LOGIN_AT = time.time()
                try:
                    winner = login_via_waf(creds["email"], creds["password"])
                except Exception as exc:  # noqa: BLE001 - solver bugs must not kill refresh
                    logger.warning("login_via_waf raised: %s", exc)
                    winner = None
                if winner:
                    source = "waf_solver"

    if winner is None and not browser_tried:
        browser_tried = True
        winner = browser_token()
        if winner:
            source = "browser fallback"

    if winner:
        TOKEN_PATH.write_text(winner + "\n", encoding="utf-8")
        os.chmod(TOKEN_PATH, 0o600)
        logger.info("Token refreshed via %s; wrote %s", source, TOKEN_PATH)
        return winner

    logger.error(
        "Token refresh failed: no valid token from token.txt/leveldb/waf/browser"
    )
    return None
