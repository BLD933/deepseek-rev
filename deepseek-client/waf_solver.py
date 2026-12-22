"""AWS WAF challenge solver for ``chat.deepseek.com`` plus WAF-aware login.

Direct programmatic POSTs to ``/api/v0/users/login`` are gated by AWS WAF
(HTTP 202 with ``x-amzn-waf-action: challenge``). This module discovers the
challenge endpoint from the site's landing page, solves the PoW
(``HashcashScrypt`` / ``SHA256`` / ``NetworkBandwidth``), replays the browser
fingerprint signal ("Zoey"), and returns the resulting ``aws-waf-token``
cookie value which unblocks the real login request.

Faithful Python port of the working Node.js reference implementation
(``aws-waf-solver.js`` + ``_ensureWaf``/``login`` in ``xbotz-deepseek.js``).
All HTTP uses ``curl_cffi`` with Chrome impersonation so the TLS fingerprint
matches the User-Agent.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import random
import re
import secrets
import time
import uuid
import zlib
from typing import Any, Optional

import curl_cffi.requests as cffi_requests
from Crypto.Cipher import AES


logger = logging.getLogger("waf_solver")

KEY = bytes.fromhex(
    "6f71a512b1e035eaab53d8be73120d3fb68a0ca346b9560aab3e5cdf753d5e98"
)

DEFAULT_SITE = "https://chat.deepseek.com"
LOGIN_URL = "https://chat.deepseek.com/api/v0/users/login"

DEFAULT_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36"
)

TIMEOUT = 30
MAX_POW_ITERATIONS = 2_000_000
POW_LOG_EVERY = 50_000

ENDPOINT = {
    "HashcashScrypt": "verify",
    "SHA256": "verify",
    "NetworkBandwidth": "mp_verify",
}

BWDTH_SIZES = {1: 1024, 2: 10240, 3: 102400, 4: 1048576, 5: 10485760}

BRANDS = {
    0: '"Not/A)Brand";v="8", "Chromium";v="{v}", "Google Chrome";v="{v}"',
    1: '"Not A(Brand";v="24", "Chromium";v="{v}", "Google Chrome";v="{v}"',
    2: '"Chromium";v="{v}", "Not(A:Brand";v="24", "Google Chrome";v="{v}"',
    3: '"Not:A-Brand";v="8", "Chromium";v="{v}", "Google Chrome";v="{v}"',
}

RE_CHAL_SAME = re.compile(r"(\/__challenge_[A-Za-z0-9]+\/[a-f0-9]+\/[a-f0-9]+)")
RE_CHAL_EXT = re.compile(
    r"(https:\/\/[a-z0-9]+\.[a-z0-9]+\.[a-z0-9-]+\.token\.awswaf\.com"
    r"\/[^/\s\"]+\/[^/\s\"]+\/[^/\s\"]+)"
)
RE_CHAL_SDK = re.compile(
    r"(https:\/\/[a-z0-9]+\.edge\.sdk\.awswaf\.com\/[a-z0-9]+\/[a-z0-9]+)"
    r"\/challenge\.js"
)
RE_GOKU = re.compile(r"window\.gokuProps\s*=\s*(\{[^}]+\})")

COLLECTORS = [
    ("fp2", "100", 0.5, 3),
    ("browser", "101", 0, 1),
    ("capabilities", "102", 2, 8),
    ("gpu", "103", 3, 12),
    ("dnt", "104", 0, 1),
    ("math", "105", 0, 1),
    ("screen", "106", 0, 1),
    ("navigator", "107", 0, 1),
    ("auto", "108", 0, 1),
    ("stealth", "undefined", 1, 4),
    ("subtle", "110", 0, 1),
    ("canvas", "111", 80, 200),
    ("formdetector", "112", 0, 3),
    ("be", "undefined", 0, 1),
]

PLUGINS = [
    {"name": "PDF Viewer", "str": "PDF Viewer "},
    {"name": "Chrome PDF Viewer", "str": "Chrome PDF Viewer "},
    {"name": "Chromium PDF Viewer", "str": "Chromium PDF Viewer "},
    {"name": "Microsoft Edge PDF Viewer", "str": "Microsoft Edge PDF Viewer "},
    {"name": "WebKit built-in PDF", "str": "WebKit built-in PDF "},
]

PLUGIN_STR = "".join(p["str"] for p in PLUGINS)
SCREEN = "1920-1080-1080-24-*-*-*"

GPU_POOL = [
    {
        "vendor": "Google Inc. (NVIDIA)",
        "renderer": (
            "ANGLE (NVIDIA, NVIDIA GeForce GTX 1080 Direct3D11 vs_5_0 ps_5_0"
            ", D3D11)"
        ),
    },
    {
        "vendor": "Google Inc. (NVIDIA)",
        "renderer": (
            "ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 Direct3D11 vs_5_0 ps_5_0"
            ", D3D11)"
        ),
    },
    {
        "vendor": "Google Inc. (Intel)",
        "renderer": (
            "ANGLE (Intel, Intel(R) UHD Graphics 630 Direct3D11 vs_5_0 ps_5_0"
            ", D3D11)"
        ),
    },
    {
        "vendor": "Google Inc. (AMD)",
        "renderer": (
            "ANGLE (AMD, AMD Radeon(TM) Graphics Direct3D11 vs_5_0 ps_5_0"
            ", D3D11)"
        ),
    },
]

BASE_BINS = [
    14469, 36, 41, 46, 47, 49, 28, 22, 44, 24, 38, 15, 39, 49, 32, 42,
    31, 29, 22, 33, 32, 27, 40, 28, 47, 12, 31, 32, 42, 20, 27, 35, 118,
    22, 22, 31, 22, 13, 27, 26, 27, 17, 27, 33, 15, 29, 29, 30, 33, 32,
    27, 38, 31, 16, 35, 23, 22, 24, 19, 18, 25, 23, 20, 22, 102, 15, 22,
    13, 19, 19, 18, 24, 13, 26, 10, 15, 26, 16, 14, 19, 16, 20, 18, 26,
    18, 49, 15, 19, 24, 22, 19, 17, 15, 20, 21, 22, 103, 27, 50, 38, 55,
    31, 496, 25, 19, 15, 25, 24, 18, 53, 32, 13, 19, 19, 21, 20, 29, 18,
    28, 30, 19, 15, 14, 23, 28, 12, 33, 131, 41, 35, 33, 29, 8, 15, 13,
    17, 28, 33, 41, 21, 35, 23, 26, 33, 19, 20, 74, 34, 12, 24, 15, 20,
    19, 71, 20, 9, 20, 18, 22, 84, 20, 19, 27, 7, 31, 18, 21, 24, 13, 14,
    40, 20, 39, 16, 27, 24, 29, 17, 18, 27, 16, 14, 16, 26, 13, 17, 14,
    22, 20, 15, 20, 99, 15, 9, 18, 16, 15, 20, 31, 13, 28, 35, 27, 48,
    52, 48, 33, 47, 32, 47, 42, 13, 28, 21, 25, 26, 30, 25, 15, 23, 21,
    27, 24, 115, 41, 30, 16, 20, 26, 17, 24, 36, 24, 32, 24, 60, 28, 33,
    25, 37, 48, 32, 31, 26, 19, 51, 34, 50, 31, 43, 43, 53, 76, 57, 50,
    13659,
]

MATH = {
    "tan": "-1.4214488238747245",
    "sin": "0.8178819121159085",
    "cos": "-0.5753861119575491",
}


# --------------------------------------------------------------------------- #
# Signal encoding / encryption (Zoey fingerprint)
# --------------------------------------------------------------------------- #
def _r(lo: float, hi: float) -> float:
    """Random duration in ``[lo, hi)`` rounded to one decimal (like the JS)."""
    return round(random.random() * (hi - lo) + lo, 1)


def _num(value: Any) -> Any:
    """Render integral floats as ints, matching JS ``JSON.stringify(2.0) == "2"``."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _normalize(value: Any) -> Any:
    """Recursively render integral floats as ints for JS serialization parity."""
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    return _num(value)


def _stringify(obj: Any) -> str:
    """JSON serialization with JS ``JSON.stringify`` spacing (no spaces)."""
    return json.dumps(_normalize(obj), separators=(",", ":"))


def encode(obj: Any) -> str:
    """CRC32-prefixed JSON encoding: ``<8 uppercase hex>#<json>``."""
    raw = _stringify(obj)
    csum = zlib.crc32(raw.encode("utf-8")) & 0xFFFFFFFF
    crc_hex = format(csum, "X").rjust(8, "0")
    return f"{crc_hex}#{raw}"


def encrypt(plaintext: str) -> str:
    """AES-256-GCM encrypt → ``<iv base64>::<tag hex>::<ciphertext hex>``."""
    iv = secrets.token_bytes(12)
    cipher = AES.new(KEY, AES.MODE_GCM, nonce=iv)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext.encode("utf-8"))
    return (
        f"{base64.b64encode(iv).decode()}::"
        f"{tag.hex()}::{ciphertext.hex()}"
    )


# --------------------------------------------------------------------------- #
# Fingerprint signal construction
# --------------------------------------------------------------------------- #
def build_metrics(has_token: bool = False) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build the ``(metrics, fp_metrics)`` pair for one verify round."""
    collectors = [[name, mid, _r(lo, hi)] for name, mid, lo, hi in COLLECTORS]

    fp_metrics = {name: int(value) for name, _, value in collectors}

    enc = _r(0.5, 3)
    crypt = _r(2, 8)
    coll = sum(v for _, _, v in collectors)
    acq = round((coll + enc + crypt + _r(2, 6)) * 10) / 10
    chall = _r(2, 8)
    cookie = _r(0.1, 1)
    total = round((acq + chall + cookie) * 10) / 10

    metrics: list[dict[str, Any]] = [{"name": "2", "value": _num(enc), "unit": "2"}]
    metrics += [
        {"name": mid, "value": _num(v), "unit": "2"} for _, mid, v in collectors
    ]
    metrics += [
        {"name": "3", "value": _num(crypt), "unit": "2"},
        {"name": "7", "value": 1 if has_token else 0, "unit": "4"},
        {"name": "1", "value": _num(acq), "unit": "2"},
        {"name": "4", "value": _num(chall), "unit": "2"},
        {"name": "5", "value": _num(cookie), "unit": "2"},
        {"name": "6", "value": _num(total), "unit": "2"},
        {"name": "8", "value": 1, "unit": "4"},
    ]
    return metrics, fp_metrics


def _rand_canvas() -> dict[str, Any]:
    bins = []
    for v in BASE_BINS:
        if v > 500:
            bins.append(v + random.randint(-200, 200))
        elif v > 80:
            bins.append(v + random.randint(-15, 15))
        else:
            bins.append(max(1, v + random.randint(-3, 3)))
    return {"hash": random.randint(100000000, 999999999), "bins": bins}


def build_signal(site: str, fp_metrics: dict[str, int], ua: str) -> dict[str, Any]:
    """Assemble the full Zoey browser-fingerprint signal dict."""
    now = int(time.time() * 1000)
    gpu = random.choice(GPU_POOL)
    canvas = _rand_canvas()
    return {
        "metrics": fp_metrics,
        "start": now,
        "flashVersion": None,
        "plugins": PLUGINS,
        "dupedPlugins": f"{PLUGIN_STR}||{SCREEN}",
        "screenInfo": SCREEN,
        "referrer": "",
        "userAgent": ua,
        "location": site,
        "webDriver": False,
        "capabilities": {
            "css": {
                "textShadow": 1,
                "WebkitTextStroke": 1,
                "boxShadow": 1,
                "borderRadius": 1,
                "borderImage": 1,
                "opacity": 1,
                "transform": 1,
                "transition": 1,
            },
            "js": {
                "audio": True,
                "geolocation": True,
                "localStorage": "supported",
                "touch": False,
                "video": True,
                "webWorker": True,
            },
            "elapsed": fp_metrics["capabilities"],
        },
        "gpu": gpu,
        "dnt": None,
        "math": MATH,
        "automation": {
            "wd": {"properties": {"document": [], "window": [], "navigator": []}},
            "phantom": {"properties": {"window": []}},
        },
        "stealth": {"t1": 0, "t2": 0, "i": 1, "mte": 0, "mtd": False},
        "crypto": {
            "crypto": 1,
            "subtle": 1,
            "encrypt": True,
            "decrypt": True,
            "wrapKey": True,
            "unwrapKey": True,
            "sign": True,
            "verify": True,
            "digest": True,
            "deriveBits": True,
            "deriveKey": True,
            "getRandomValues": True,
            "randomUUID": True,
        },
        "canvas": {
            "hash": canvas["hash"],
            "emailHash": None,
            "histogramBins": canvas["bins"],
        },
        "formDetected": False,
        "numForms": 0,
        "numFormElements": 0,
        "be": {"si": False},
        "end": now + 1,
        "errors": [],
        "version": "2.4.0",
        "id": str(uuid.uuid4()),
    }


# --------------------------------------------------------------------------- #
# Headers
# --------------------------------------------------------------------------- #
def _parse_ua(ua: str) -> tuple[str, str]:
    m = re.search(r"Chrome/(\d+)", ua)
    ver = m.group(1) if m else "144"
    platform = "Windows" if "windows" in ua.lower() else "Linux"
    brand = BRANDS[int(ver) % 4].replace("{v}", ver)
    return brand, platform


def _nav_headers(ua: str) -> dict[str, str]:
    brand, platform = _parse_ua(ua)
    return {
        "accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "image/avif,image/webp,image/apng,*/*;q=0.8,"
            "application/signed-exchange;v=b3;q=0.7"
        ),
        "accept-language": "en-US,en;q=0.9",
        "sec-ch-ua": brand,
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": f'"{platform}"',
        "sec-fetch-dest": "document",
        "sec-fetch-mode": "navigate",
        "sec-fetch-site": "none",
        "sec-fetch-user": "?1",
        "upgrade-insecure-requests": "1",
        "user-agent": ua,
    }


def _api_headers(site: str, ua: str, same_origin: bool = True) -> dict[str, str]:
    brand, platform = _parse_ua(ua)
    return {
        "accept": "*/*",
        "accept-language": "en-US,en;q=0.9",
        "cache-control": "no-cache",
        "ect": "4g",
        "origin": site,
        "pragma": "no-cache",
        "priority": "u=1, i",
        "referer": f"{site}/",
        "sec-ch-ua": brand,
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": f'"{platform}"',
        "sec-fetch-dest": "empty",
        "sec-fetch-mode": "cors",
        "sec-fetch-site": "same-origin" if same_origin else "cross-site",
        "user-agent": ua,
    }


# --------------------------------------------------------------------------- #
# PoW solvers
# --------------------------------------------------------------------------- #
def _check_zeros(digest: bytes, difficulty: int) -> bool:
    """True when the digest has at least ``difficulty`` leading zero bits."""
    z = 0
    for b in digest:
        if b == 0:
            z += 8
        else:
            for j in range(7, -1, -1):
                if (b & (1 << j)) == 0:
                    z += 1
                else:
                    break
            break
    return z >= difficulty


def _solve_pow(
    challenge_input: str,
    checksum: str,
    difficulty: int,
    ctype: str,
    memory: int = 128,
) -> str:
    """Brute-force the PoW nonce; returns the nonce as a string."""
    if ctype == "HashcashScrypt":
        combined = challenge_input + checksum
        salt = checksum.encode("utf-8")
        for n in range(MAX_POW_ITERATIONS):
            h = hashlib.scrypt(
                f"{combined}{n}".encode("utf-8"),
                salt=salt,
                n=memory,
                r=8,
                p=1,
                dklen=32,
            )
            if _check_zeros(h, difficulty):
                return str(n)
            if n and n % POW_LOG_EVERY == 0:
                logger.info("HashcashScrypt: %d iterations, no solution yet", n)
    elif ctype == "SHA256":
        base = (challenge_input + checksum).encode("utf-8")
        for n in range(MAX_POW_ITERATIONS):
            h = hashlib.sha256(base + str(n).encode("utf-8")).digest()
            if _check_zeros(h, difficulty):
                return str(n)
            if n and n % POW_LOG_EVERY == 0:
                logger.info("SHA256: %d iterations, no solution yet", n)
    logger.warning("no PoW solution found for %s (difficulty=%s)", ctype, difficulty)
    return "0"


def _solve_bandwidth(difficulty: int) -> str:
    """Zero-filled payload, base64'd, sized by the difficulty map."""
    sz = BWDTH_SIZES.get(difficulty, 1024)
    return base64.b64encode(bytes(sz)).decode()


# --------------------------------------------------------------------------- #
# Challenge flow
# --------------------------------------------------------------------------- #
def _merge_cookies(cookies: dict[str, str], resp: Any) -> None:
    try:
        set_cookies = resp.headers.get_list("set-cookie")
    except Exception:
        set_cookies = [resp.headers.get("set-cookie")] if resp.headers.get("set-cookie") else []
    for raw in set_cookies:
        pair = raw.split(";", 1)[0]
        idx = pair.find("=")
        if idx <= 0:
            continue
        name = pair[:idx].strip()
        value = pair[idx + 1 :]
        if name:
            cookies[name] = value


def _get(url: str, headers: dict[str, str], cookies: dict[str, str],
         proxy: Optional[str]) -> Any:
    resp = cffi_requests.get(
        url,
        headers=headers,
        cookies=dict(cookies),
        impersonate="chrome",
        proxy=proxy,
        timeout=TIMEOUT,
    )
    _merge_cookies(cookies, resp)
    return resp


def _post(url: str, body: str, headers: dict[str, str], cookies: dict[str, str],
          proxy: Optional[str]) -> Any:
    resp = cffi_requests.post(
        url,
        data=body.encode("utf-8"),
        headers=headers,
        cookies=dict(cookies),
        impersonate="chrome",
        proxy=proxy,
        timeout=TIMEOUT,
    )
    _merge_cookies(cookies, resp)
    return resp


def _discover(site: str, ua: str, cookies: dict[str, str],
              proxy: Optional[str]) -> tuple[str, bool, Optional[dict[str, Any]]]:
    """GET the site landing page and locate the WAF challenge URL."""
    resp = _get(site, _nav_headers(ua), cookies, proxy)
    html = resp.text

    m = RE_CHAL_SAME.search(html)
    if m:
        return f"{site}{m.group(1)}", True, None

    m = RE_CHAL_EXT.search(html)
    if not m:
        m = RE_CHAL_SDK.search(html)
    if m:
        goku: Optional[dict[str, Any]] = None
        gm = RE_GOKU.search(html)
        if gm:
            try:
                goku = json.loads(gm.group(1))
            except json.JSONDecodeError:
                logger.debug("gokuProps malformed, skipping")
        return m.group(1), False, goku

    raise RuntimeError("challenge URL not found")


def _prepare(site: str, ua: str, has_token: bool) -> dict[str, Any]:
    metrics, fp_metrics = build_metrics(has_token)
    fp = build_signal(f"{site}/", fp_metrics, ua)
    encoded = encode(fp)
    checksum = encoded.split("#")[0]
    encrypted = encrypt(encoded)
    return {"checksum": checksum, "encrypted": encrypted, "metrics": metrics}


def _build_body(
    domain: str,
    challenge: Any,
    solution: str,
    checksum: str,
    encrypted: str,
    metrics: list[dict[str, Any]],
    existing_token: Optional[str] = None,
    goku_props: Optional[dict[str, Any]] = None,
) -> str:
    d: dict[str, Any] = {
        "challenge": challenge,
        "solution": solution,
        "signals": [{"name": "Zoey", "value": {"Present": encrypted}}],
        "checksum": checksum,
        "existing_token": existing_token,
        "client": "Browser",
        "domain": domain,
        "metrics": metrics,
    }
    if goku_props:
        d["goku_props"] = goku_props
    return _stringify(d)


def _build_multipart(
    domain: str,
    challenge: Any,
    solution_data: str,
    checksum: str,
    encrypted: str,
    metrics: list[dict[str, Any]],
    existing_token: Optional[str] = None,
    goku_props: Optional[dict[str, Any]] = None,
) -> tuple[str, str]:
    meta: dict[str, Any] = {
        "challenge": challenge,
        "solution": None,
        "signals": [{"name": "Zoey", "value": {"Present": encrypted}}],
        "checksum": checksum,
        "existing_token": existing_token,
        "client": "Browser",
        "domain": domain,
        "metrics": metrics,
    }
    if goku_props:
        meta["goku_props"] = goku_props

    boundary = "----WebKitFormBoundary" + secrets.token_bytes(8).hex()
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="solution_data"\r\n\r\n{solution_data}',
        f'--{boundary}\r\nContent-Disposition: form-data; name="solution_metadata"\r\n\r\n{_stringify(meta)}',
        f"--{boundary}--\r\n",
    ]
    body = "\r\n".join(parts)
    return body, f"multipart/form-data; boundary={boundary}"


def _do_verify(chal_url: str, endpoint: str, body: str, hdrs: dict[str, str],
               content_type: str, cookies: dict[str, str], proxy: Optional[str]) -> Any:
    headers = {**hdrs, "content-type": content_type}
    resp = _post(f"{chal_url}/{endpoint}", body, headers, cookies, proxy)
    if resp.status_code != 200:
        raise RuntimeError(
            f"verify {endpoint} returned HTTP {resp.status_code}: {resp.text[:200]}"
        )
    return resp.json()


def solve_aws_waf(
    site: str = DEFAULT_SITE,
    ua: str | None = None,
    proxy: str | None = None,
) -> str | None:
    """Solve the AWS WAF challenge for ``site``.

    Returns the ``aws-waf-token`` cookie value, or ``None`` on failure.
    Never raises.
    """
    if ua is None:
        ua = DEFAULT_UA
    site = site.rstrip("/")
    domain = site.split("//")[1].split("/")[0]
    cookies: dict[str, str] = {}

    t0 = time.time()
    try:
        chal_url, same, goku = _discover(site, ua, cookies, proxy)
        logger.info("challenge URL discovered: %s (same-origin=%s)", chal_url, same)

        hdrs = _api_headers(site, ua, same)
        token: Optional[str] = None

        for round_idx in range(2):
            has_token = round_idx > 0
            prepared = _prepare(site, ua, has_token)
            checksum = prepared["checksum"]
            encrypted = prepared["encrypted"]
            metrics = prepared["metrics"]

            t_inp = time.time()
            resp = _get(f"{chal_url}/inputs?client=browser", hdrs, cookies, proxy)
            inp_latency = round((time.time() - t_inp) * 1000 * 10) / 10
            inputs = resp.json()
            challenge = inputs["challenge"]
            decoded = json.loads(base64.b64decode(challenge["input"]).decode("utf-8"))
            ctype = decoded.get("challenge_type") or ""
            difficulty = decoded.get("difficulty") or 1
            memory = decoded.get("memory") or 128
            logger.info(
                "round %d: challenge_type=%s difficulty=%s memory=%s",
                round_idx, ctype or "(unknown)", difficulty, memory,
            )

            if has_token:
                metrics.insert(0, {"name": "0", "value": _num(inp_latency), "unit": "2"})

            endpoint = ENDPOINT.get(ctype, "verify")

            if ctype == "NetworkBandwidth":
                sol_data = _solve_bandwidth(difficulty)
                body, ct = _build_multipart(
                    domain, challenge, sol_data, checksum, encrypted, metrics,
                    None, goku,
                )
                result = _do_verify(chal_url, endpoint, body, hdrs, ct, cookies, proxy)
            else:
                solution = _solve_pow(
                    challenge["input"], checksum, difficulty, ctype, memory
                )
                logger.info("round %d: PoW solution n=%s", round_idx, solution)
                body = _build_body(
                    domain, challenge, solution, checksum, encrypted, metrics,
                    None, goku,
                )
                result = _do_verify(
                    chal_url, endpoint, body, hdrs,
                    "text/plain;charset=UTF-8", cookies, proxy,
                )

            if round_idx == 0:
                token = result.get("token")
            else:
                token = result.get("token") or token

        logger.info(
            "WAF solved for %s in %.1fs (token=%s...)",
            site, time.time() - t0, (token or "")[:24],
        )
        return token
    except Exception as exc:
        logger.error("WAF solve failed for %s: %s", site, exc)
        return None


# --------------------------------------------------------------------------- #
# Login through the solved WAF
# --------------------------------------------------------------------------- #
def login_via_waf(email: str, password: str, proxy: str | None = None) -> str | None:
    """Full login: solve the WAF, POST ``/api/v0/users/login`` with the
    ``aws-waf-token`` cookie injected, and extract the user token.

    Retries once with a fresh WAF solve when the server answers 202 or
    ``x-amzn-waf-action: challenge``. Returns the user token or ``None``.
    Never raises.
    """
    try:
        waf_token = solve_aws_waf(proxy=proxy)
        if not waf_token:
            return None

        body = {
            "email": email,
            "mobile": "",
            "password": password,
            "area_code": "",
            "device_id": "B" + base64.b64encode(secrets.token_bytes(48)).decode(),
            "os": "web",
        }
        headers = {
            "accept": "*/*",
            "user-agent": DEFAULT_UA,
            "origin": DEFAULT_SITE,
            "referer": f"{DEFAULT_SITE}/",
            "accept-language": "en-US,en;q=0.9",
            "x-app-version": "2.0.0",
            "x-client-version": "2.0.0",
            "x-client-platform": "web",
            "x-client-locale": "en_US",
            "x-client-timezone-offset": "25200",
            "content-type": "application/json",
        }

        def _attempt(token: str) -> Any:
            return cffi_requests.post(
                LOGIN_URL,
                json=body,
                headers=headers,
                cookies={"aws-waf-token": token},
                impersonate="chrome",
                proxy=proxy,
                timeout=TIMEOUT,
            )

        resp = _attempt(waf_token)
        if (
            resp.status_code == 202
            or resp.headers.get("x-amzn-waf-action") == "challenge"
        ):
            logger.info("login blocked by WAF (HTTP %s); re-solving", resp.status_code)
            waf_token = solve_aws_waf(proxy=proxy)
            if not waf_token:
                return None
            resp = _attempt(waf_token)

        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            logger.error("login failed: unexpected response: %s", str(payload)[:200])
            return None
        token = (data.get("biz_data") or {}).get("user", {}).get("token")
        if not token:
            token = (data.get("user") or {}).get("token")
        if not token:
            logger.error("login failed: no token in response: %s", str(payload)[:200])
            return None
        return token
    except Exception as exc:
        logger.error("login failed: %s", exc)
        return None


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    print(solve_aws_waf())
