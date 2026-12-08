"""Shared HTTP retry/backoff, read-only credential resolution, and host routing."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from ..detect_env import find_executable


class HostAPIError(RuntimeError):
    """Structured host HTTP error carrying status code and retryability."""

    def __init__(self, message: str, status_code: Optional[int] = None, retryable: bool = True) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def _run_cmd(cmd: List[str], stdin_text: Optional[str] = None, timeout: int = 10) -> Optional[str]:
    try:
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        proc = subprocess.run(
            cmd,
            input=stdin_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        return None
    return None


def resolve_git_credential(base_url: str) -> Optional[str]:
    """Read token from git credential helper (never written to disk)."""
    parsed = urllib.parse.urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        return None
    payload = f"protocol={parsed.scheme}\nhost={parsed.netloc}\n\n"
    out = _run_cmd(["git", "credential", "fill"], stdin_text=payload, timeout=10)
    if not out:
        return None
    for line in out.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1].strip()
    return None


def resolve_host_token(
    host_type: str, base_url: str, source_hint: str = "", allow_anonymous: bool = True
) -> Tuple[str, str]:
    """Resolve a read-only token from CLI login, git credential helper, or env var.

    Returns (token, source_name). Never persists tokens to files.
    When `allow_anonymous` is True and no token is found, returns ("", "anonymous")
    so public repositories work without login.
    """
    host_type = host_type.lower()
    parsed = urllib.parse.urlparse(base_url)
    hostname = parsed.hostname or ("github.com" if host_type == "github" else "gitlab.com")

    if host_type == "github":
        if source_hint in ("", "gh"):
            gh = find_executable("gh")
            if gh:
                tok = _run_cmd([gh, "auth", "token", "--hostname", hostname]) or _run_cmd([gh, "auth", "token"])
                if tok:
                    return tok, "gh"
        if source_hint in ("", "env"):
            for env_name in ("GITHUB_TOKEN", "GH_TOKEN"):
                if os.environ.get(env_name):
                    return os.environ[env_name], f"env:{env_name}"
        if source_hint in ("", "git-credential"):
            tok = resolve_git_credential(base_url)
            if tok:
                return tok, "git-credential"

    elif host_type == "gitlab":
        if source_hint in ("", "glab"):
            glab = find_executable("glab")
            if glab:
                tok = _run_cmd([glab, "config", "get", "token", "--host", hostname])
                if tok:
                    return tok, "glab"
        if source_hint in ("", "env"):
            for env_name in ("GITLAB_TOKEN", "GL_TOKEN"):
                if os.environ.get(env_name):
                    return os.environ[env_name], f"env:{env_name}"
        if source_hint in ("", "git-credential"):
            tok = resolve_git_credential(base_url)
            if tok:
                return tok, "git-credential"

    if allow_anonymous:
        print(
            f"[warn] No {host_type} credentials found for {base_url}; falling back to anonymous API "
            "(strict 60 req/hr rate limit, public repos only). Run `gh auth login` or set GITHUB_TOKEN.",
            file=sys.stderr,
            flush=True,
        )
        return "", "anonymous"

    raise RuntimeError(
        f"No read-only credentials found for {host_type} ({base_url}). "
        f"Sign in with `{'gh auth login' if host_type == 'github' else 'glab auth login'}` "
        "or configure your git credential helper."
    )


def http_get_json(
    url: str,
    headers: Dict[str, str],
    max_retries: int = 5,
    timeout: int = 30,
) -> Tuple[Any, Dict[str, str]]:
    """GET JSON with automatic backoff on HTTP 429 / Retry-After and transient 5xx."""
    attempt = 0
    while True:
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return json.loads(raw) if raw.strip() else {}, resp_headers
        except urllib.error.HTTPError as exc:
            attempt += 1
            status = exc.code
            hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            is_rate_limit_403 = status == 403 and (
                hdrs.get("x-ratelimit-remaining") == "0"
                or "retry-after" in hdrs
            )
            if (status in (429, 500, 502, 503, 504) or is_rate_limit_403) and attempt <= max_retries:
                retry_after = hdrs.get("retry-after")
                reset_ts = hdrs.get("x-ratelimit-reset")
                if retry_after and retry_after.isdigit():
                    delay = min(3600, max(1, int(retry_after)))
                elif reset_ts and reset_ts.isdigit():
                    delay = min(3600, max(1, int(reset_ts) - int(time.time()) + 1))
                else:
                    delay = min(60, 2 ** attempt)
                time.sleep(delay)
                continue
            body = exc.read().decode("utf-8", errors="replace")[:300]
            # Never split date chunks on auth, not-found, or exhausted rate-limit errors.
            non_retryable = status in (401, 403, 404, 429)
            raise HostAPIError(
                f"HTTP {status} GET {url}: {body}",
                status_code=status,
                retryable=not non_retryable,
            ) from exc
        except urllib.error.URLError as exc:
            attempt += 1
            if attempt <= max_retries:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise RuntimeError(f"Network error GET {url}: {exc}") from exc
