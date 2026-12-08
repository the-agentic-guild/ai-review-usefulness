"""Lightweight partial Git clones and exact PR diff checks for git-fix detection.

All Git subprocess calls catch TimeoutExpired and degrade gracefully to
`git_basis=False` instead of crashing the sync.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
SUGGESTION_COMMIT_RE = re.compile(
    r"(?i)^(apply\s+\d+\s+suggestion\(s\)|apply\s+suggestions?\s+from\s+code\s+review)"
)


@dataclass
class GitCmdResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclass
class GitFixResult:
    git_basis: bool
    git_fix: bool
    stale: bool
    fixing_commit_sha: Optional[str] = None
    fixing_commit_at: Optional[str] = None
    diff_snippet: str = ""
    reason: str = ""


def repo_checkout_dir(work_dir: str, repo_slug: str) -> Path:
    safe = repo_slug.strip("/").replace("/", "__")
    return Path(work_dir).expanduser().resolve() / "repos" / safe


def _run_git(args: List[str], cwd: Optional[Path] = None, timeout: int = 120) -> GitCmdResult:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        return GitCmdResult(proc.returncode, proc.stdout, proc.stderr, timed_out=False)
    except subprocess.TimeoutExpired:
        return GitCmdResult(-1, "", f"git {' '.join(args[:2])} timed out after {timeout}s", timed_out=True)


def ensure_partial_clone(
    work_dir: str,
    repo_slug: str,
    clone_url: str,
    git_cfg: Optional[Dict[str, Any]] = None,
) -> Path:
    """Create or update a lightweight partial no-checkout clone."""
    gcfg = git_cfg or {}
    clone_timeout = int(gcfg.get("clone_timeout_seconds") or 300)
    fetch_timeout = int(gcfg.get("fetch_timeout_seconds") or 120)

    dest = repo_checkout_dir(work_dir, repo_slug)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists() and not (dest / "HEAD").exists():
        res = _run_git(
            ["clone", "--filter=blob:none", "--no-checkout", clone_url, str(dest)],
            timeout=clone_timeout,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git clone failed for {repo_slug}: {res.stderr.strip()}")
    else:
        res = _run_git(["fetch", "--filter=blob:none", "--prune", "origin"], cwd=dest, timeout=fetch_timeout)
        if res.returncode != 0 and not res.timed_out:
            raise RuntimeError(f"git fetch failed for {repo_slug}: {res.stderr.strip()}")
    return dest


def has_commit(repo_dir: Path, sha: str, timeout: int = 15) -> Tuple[bool, bool]:
    """Return `(exists, timed_out)` without raising on timeout."""
    if not sha or not repo_dir.exists():
        return False, False
    res = _run_git(["cat-file", "-e", f"{sha}^{{commit}}"], cwd=repo_dir, timeout=timeout)
    return (res.returncode == 0), res.timed_out


def fetch_commits(
    repo_dir: Path,
    shas: Sequence[str],
    git_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    gcfg = git_cfg or {}
    cat_timeout = int(gcfg.get("cat_file_timeout_seconds") or 15)
    fetch_timeout = int(gcfg.get("fetch_timeout_seconds") or 120)
    missing: List[str] = []
    for s in dict.fromkeys(shas):
        if not s:
            continue
        ok, timed_out = has_commit(repo_dir, s, timeout=cat_timeout)
        if not ok and not timed_out:
            missing.append(s)
    if not missing:
        return
    # Batch-fetch missing SHAs up front (best-effort; timeouts do not abort sync).
    for i in range(0, len(missing), 25):
        batch = missing[i : i + 25]
        _run_git(["fetch", "--filter=blob:none", "origin", *batch], cwd=repo_dir, timeout=fetch_timeout)


def parse_changed_old_line_ranges(unified_diff: str) -> List[Tuple[int, int]]:
    """Return inclusive line ranges `[start, end]` in the BEFORE file touched by hunks."""
    ranges: List[Tuple[int, int]] = []
    for line in unified_diff.splitlines():
        m = HUNK_HEADER_RE.match(line)
        if not m:
            continue
        old_start = int(m.group(1))
        old_count = int(m.group(2)) if m.group(2) is not None else 1
        if old_count == 0:
            ranges.append((old_start, old_start))
        else:
            ranges.append((old_start, old_start + old_count - 1))
    return ranges


def ranges_overlap_near(ranges: Sequence[Tuple[int, int]], line: int, near_lines: int) -> bool:
    low = line - near_lines
    high = line + near_lines
    for start, end in ranges:
        if start <= high and end >= low:
            return True
    return False


def diff_file_between(
    repo_dir: Path,
    from_sha: str,
    to_sha: str,
    file_path: str,
    context_lines: int = 3,
    timeout: int = 30,
) -> Tuple[str, bool]:
    """Return `(unified_diff, timed_out)`."""
    res = _run_git(
        ["diff", f"-U{context_lines}", f"{from_sha}..{to_sha}", "--", file_path],
        cwd=repo_dir,
        timeout=timeout,
    )
    if res.timed_out:
        return "", True
    if res.returncode != 0:
        return "", False
    return res.stdout, False


def extract_nearby_diff_snippet(
    unified_diff: str, target_line: Optional[int], near_lines: int = 12, max_chars: int = 2400
) -> str:
    """Return hunks near `target_line` (or the whole file diff if line is unknown), bounded."""
    if not unified_diff.strip():
        return ""
    lines = unified_diff.splitlines()
    if target_line is None:
        return "\n".join(lines)[:max_chars]

    selected: List[str] = []
    in_hunk = False
    keep_hunk = False
    for line in lines:
        m = HUNK_HEADER_RE.match(line)
        if m:
            in_hunk = True
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            old_end = old_start + max(old_count - 1, 0)
            keep_hunk = old_start <= (target_line + near_lines) and old_end >= (target_line - near_lines)
            if keep_hunk:
                selected.append(line)
            continue
        if in_hunk and keep_hunk:
            selected.append(line)
    text = "\n".join(selected).strip()
    if not text:
        return ""
    return text[:max_chars]


def _find_version_for_comment(
    comment_sha: Optional[str],
    comment_created_at: str,
    versions: Sequence[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    if comment_sha:
        for v in versions:
            if v.get("head_sha") == comment_sha:
                return comment_sha, v.get("created_at")
        return comment_sha, None
    chosen_sha = None
    chosen_at = None
    for v in sorted(versions, key=lambda x: x.get("created_at") or ""):
        v_at = v.get("created_at") or ""
        if v_at <= comment_created_at:
            chosen_sha = v.get("head_sha")
            chosen_at = v_at
    return chosen_sha, chosen_at


def first_commit_touching_file(
    repo_dir: Path,
    base_sha: str,
    head_sha: str,
    file_path: str,
    timeout: int = 30,
) -> Tuple[Optional[str], Optional[str]]:
    """Return (sha, committed_at_iso) of the first commit in base..head touching file_path, or (None, None)."""
    res = _run_git(
        ["log", "--reverse", "--format=%H %cI", f"{base_sha}..{head_sha}", "--", file_path],
        cwd=repo_dir,
        timeout=timeout,
    )
    if res is None or res.returncode != 0:
        return None, None
    for line in res.stdout.splitlines():
        parts = line.strip().split(" ", 1)
        if len(parts) == 2 and parts[0]:
            return parts[0], parts[1].strip()
    return None, None


def check_git_fix(
    repo_dir: Optional[Path],
    pr: Dict[str, Any],
    comment: Dict[str, Any],
    near_lines: int = 3,
    git_cfg: Optional[Dict[str, Any]] = None,
) -> GitFixResult:
    """Evaluate exact git fix for a review comment.

    Degrades cleanly to `git_basis=False` if `repo_dir` is None (`--skip-git`)
    or if a Git command times out on a large partial clone.
    """
    gcfg = git_cfg or {}
    cat_timeout = int(gcfg.get("cat_file_timeout_seconds") or 15)
    diff_timeout = int(gcfg.get("diff_timeout_seconds") or 30)

    commits: List[Dict[str, Any]] = sorted(
        pr.get("commits") or [], key=lambda c: c.get("committed_at") or ""
    )
    versions: List[Dict[str, Any]] = pr.get("versions") or []
    comment_at = comment.get("created_at") or ""
    file_path = comment.get("file_path")
    line_num = comment.get("line_number")
    final_sha = pr.get("head_sha") or (commits[-1]["sha"] if commits else None)

    version_sha, version_at = _find_version_for_comment(
        comment.get("commit_sha"), comment_at, versions
    )

    later_commits = [c for c in commits if (c.get("committed_at") or "") > comment_at]

    # 1. Stale check: commits pushed strictly between comment's version and the comment itself
    if version_sha and version_at:
        between = [
            c
            for c in commits
            if version_at < (c.get("committed_at") or "") < comment_at
            and c.get("sha") != version_sha
        ]
        if between:
            return GitFixResult(
                git_basis=True,
                git_fix=False,
                stale=True,
                reason="stale_version",
            )

    # 2. Suggestion commit check
    for c in later_commits:
        raw_t = (c.get("title") or c.get("message") or "").strip()
        title = raw_t.splitlines()[0].strip() if raw_t else ""
        if SUGGESTION_COMMIT_RE.search(title):
            return GitFixResult(
                git_basis=True,
                git_fix=True,
                stale=False,
                fixing_commit_sha=c.get("sha"),
                fixing_commit_at=c.get("committed_at"),
                reason="suggestion_commit",
            )

    # 3. Exact git diff check (skipped completely when repo_dir is None)
    git_timed_out = False
    if repo_dir is not None and version_sha and final_sha and file_path:
        has_v, t1 = has_commit(repo_dir, version_sha, timeout=cat_timeout)
        has_f, t2 = (has_commit(repo_dir, final_sha, timeout=cat_timeout) if (has_v and not t1) else (False, False))
        if t1 or t2:
            git_timed_out = True
        elif has_v and has_f:
            if version_sha == final_sha:
                return GitFixResult(
                    git_basis=True,
                    git_fix=False,
                    stale=False,
                    reason="no_later_version",
                )
            diff_text, t3 = diff_file_between(repo_dir, version_sha, final_sha, file_path, context_lines=0, timeout=diff_timeout)
            if t3:
                git_timed_out = True
            else:
                ranges = parse_changed_old_line_ranges(diff_text)
                snippet_diff, t4 = diff_file_between(repo_dir, version_sha, final_sha, file_path, context_lines=3, timeout=diff_timeout)
                snippet = "" if t4 else extract_nearby_diff_snippet(snippet_diff, line_num)

                if line_num is not None and ranges_overlap_near(ranges, int(line_num), near_lines):
                    fix_sha, fix_at = first_commit_touching_file(
                        repo_dir, version_sha, final_sha, file_path, timeout=diff_timeout
                    )
                    return GitFixResult(
                        git_basis=True,
                        git_fix=True,
                        stale=False,
                        fixing_commit_sha=fix_sha,
                        fixing_commit_at=fix_at,
                        diff_snippet=snippet,
                        reason="near_line_overlap",
                    )
                return GitFixResult(
                    git_basis=True,
                    git_fix=False,
                    stale=False,
                    diff_snippet=snippet,
                    reason="no_near_overlap",
                )

    # 4. Weak fallback when git is skipped, timed out, or lacks the comment's version.
    # Never fabricate git_fix=True or unverified fixing_commit_at without an exact near-line diff basis.
    reason_prefix = "git_timeout_" if git_timed_out else "weak_"
    if later_commits:
        return GitFixResult(
            git_basis=False,
            git_fix=False,
            stale=False,
            fixing_commit_sha=None,
            fixing_commit_at=None,
            reason=f"{reason_prefix}later_commit_unverified",
        )

    return GitFixResult(
        git_basis=False,
        git_fix=False,
        stale=False,
        reason=f"{reason_prefix}no_later_commit",
    )
