"""Detect local AI CLIs, VCS CLIs/logins, git, Python, and folder access."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


EXTRA_BIN_DIRS = [
    os.path.expanduser("~/.local/bin"),
    "/opt/homebrew/bin",
    "/usr/local/bin",
    os.path.expanduser("~/.npm-global/bin"),
    os.path.expanduser("~/.opencode/bin"),
]


def find_executable(name: str) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for d in EXTRA_BIN_DIRS:
        candidate = os.path.join(d, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _run_quick(cmd: List[str], timeout: int = 8) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "code": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {"ok": False, "code": -1, "stdout": "", "stderr": str(exc)}


def detect_llm_harnesses() -> Dict[str, Any]:
    harnesses: Dict[str, Any] = {}
    cli_specs = {
        "claude": {"bin": "claude", "default_model": "haiku"},
        "codex": {"bin": "codex", "default_model": "gpt-5-mini"},
        "pi": {"bin": "pi", "default_model": "", "default_provider": "openrouter"},
        "opencode": {"bin": "opencode", "default_model": ""},
        "gemini": {"bin": "gemini", "default_model": "gemini-2.5-flash"},
        "llm": {"bin": "llm", "default_model": ""},
    }
    for key, spec in cli_specs.items():
        path = find_executable(spec["bin"])
        entry: Dict[str, Any] = {
            "installed": bool(path),
            "path": path,
            "default_model": spec["default_model"],
        }
        if "default_provider" in spec:
            entry["default_provider"] = spec["default_provider"]
        if path:
            ver = _run_quick([path, "--version"])
            entry["version"] = (ver["stdout"] or ver["stderr"]).splitlines()[0] if (ver["stdout"] or ver["stderr"]) else ""
        harnesses[key] = entry

    env_providers = {
        "deepseek": {"env": "DEEPSEEK_API_KEY", "base_url": "https://api.deepseek.com/v1", "default_model": "deepseek-chat"},
        "openrouter": {"env": "OPENROUTER_API_KEY", "base_url": "https://openrouter.ai/api/v1", "default_model": ""},
        "openai": {"env": "OPENAI_API_KEY", "base_url": "https://api.openai.com/v1", "default_model": "gpt-5-mini"},
    }
    http_providers: Dict[str, Any] = {}
    for key, spec in env_providers.items():
        http_providers[key] = {
            "env_var": spec["env"],
            "api_key_present": bool(os.environ.get(spec["env"])),
            "base_url": spec["base_url"],
            "default_model": spec["default_model"],
        }
    return {"cli": harnesses, "openai_compat": http_providers}


def detect_vcs_clis() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    gh = find_executable("gh")
    out["github"] = {"cli": "gh", "installed": bool(gh), "path": gh, "authenticated": False}
    if gh:
        res = _run_quick([gh, "auth", "status"])
        out["github"]["authenticated"] = res["ok"]

    glab = find_executable("glab")
    out["gitlab"] = {"cli": "glab", "installed": bool(glab), "path": glab, "authenticated": False}
    if glab:
        res = _run_quick([glab, "auth", "status"])
        out["gitlab"]["authenticated"] = res["ok"]

    return out


def check_work_dir(work_dir: Optional[str]) -> Dict[str, Any]:
    if not work_dir:
        return {"provided": False}
    p = Path(work_dir).expanduser().resolve()
    inside_git = any((c / ".git").exists() for c in (p, *p.parents))
    writable = os.access(str(p if p.exists() else p.parent), os.W_OK)
    return {
        "provided": True,
        "path": str(p),
        "exists": p.exists(),
        "writable": writable,
        "inside_git_repo": inside_git,
    }


def detect_environment(work_dir: Optional[str] = None) -> Dict[str, Any]:
    git_path = find_executable("git")
    git_ver = _run_quick([git_path, "--version"])["stdout"] if git_path else ""
    return {
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "ok": sys.version_info >= (3, 9),
        },
        "git": {"installed": bool(git_path), "path": git_path, "version": git_ver},
        "vcs": detect_vcs_clis(),
        "llm": detect_llm_harnesses(),
        "work_dir": check_work_dir(work_dir),
    }


def main(argv: Optional[List[str]] = None) -> int:
    work_dir = argv[0] if argv else None
    print(json.dumps(detect_environment(work_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
