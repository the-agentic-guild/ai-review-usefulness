"""Working-PR classifier: separates real engineering PRs from maintenance PRs.

Metrics, trends, and LLM calls run strictly on working PRs.
Excluded PRs keep their header in local storage with an `excluded_reason` so
revert-linking works and the dashboard reports how many maintenance PRs were skipped.
Non-maintenance bot PRs and `<AI_AUTHOR_ACCOUNTS>` PRs remain included unless
they match a maintenance rule below.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence

LOCKFILE_AND_VERSION_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "npm-shrinkwrap.json",
    "poetry.lock",
    "uv.lock",
    "pipfile.lock",
    "pdm.lock",
    "cargo.lock",
    "go.sum",
    "gemfile.lock",
    "composer.lock",
    "flake.lock",
    "packages.lock.json",
    "gradle.lockfile",
    "podfile.lock",
    "version",
    "version.txt",
    "changelog.md",
    "changelog",
    "changes.md",
    "release_notes.md",
}

REVERT_TITLE_RE = re.compile(
    r"(?i)^(revert\b|reverts\b|reverting\b)"
)


def is_lockfile_or_version_file(path: str) -> bool:
    base = os.path.basename(path).lower()
    if base in LOCKFILE_AND_VERSION_FILES:
        return True
    if base.endswith(".lock") or base.endswith(".lockfile"):
        return True
    return False


def classify_working_pr(
    pr: Dict[str, Any],
    filter_cfg: Dict[str, Any],
    ai_author_accounts: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Return None if the PR is a working PR, else a short `excluded_reason` string."""
    title = (pr.get("title") or "").strip()
    author = (pr.get("author") or "").strip().lower()
    source_branch = (pr.get("source_branch") or "").strip()
    target_branch = (pr.get("target_branch") or "").strip()
    labels = {str(lbl).strip().lower() for lbl in (pr.get("labels") or [])}
    changed_files: List[str] = [str(p) for p in (pr.get("changed_files") or [])]

    ai_authors = {a.strip().lower() for a in (ai_author_accounts or []) if a}

    # 1. Backport / cherry-pick target or source branch
    bp_pat = filter_cfg.get("backport_branch_pattern") or ""
    if bp_pat and target_branch and re.search(bp_pat, target_branch):
        return "backport_branch"

    ex_branch_pat = filter_cfg.get("exclude_branch_pattern") or ""
    if ex_branch_pat:
        if (source_branch and re.search(ex_branch_pat, source_branch)) or (
            target_branch and re.search(ex_branch_pat, target_branch)
        ):
            return "maintenance_branch"

    # 2. Explicit exclude labels
    exclude_labels = {
        str(lbl).strip().lower() for lbl in (filter_cfg.get("exclude_labels") or [])
    }
    matched_labels = sorted(labels & exclude_labels)
    if matched_labels:
        return f"exclude_label:{matched_labels[0]}"

    # 3. Revert PRs (still scanned by metrics.py to mark the target PR as reverted)
    if filter_cfg.get("exclude_revert_prs", True):
        if REVERT_TITLE_RE.search(title) or "revert" in labels:
            return "revert_pr"

    # 4. Known dependency/maintenance bot authors (never excludes <AI_AUTHOR_ACCOUNTS>)
    maint_bots = {
        str(b).strip().lower()
        for b in (filter_cfg.get("maintenance_bot_accounts") or [])
        if b
    }
    if author and author not in ai_authors and author in maint_bots:
        return "maintenance_bot"

    # 5. Version bump, release, backport, or branch-sync title patterns
    ex_title_pat = filter_cfg.get("exclude_title_pattern") or ""
    if ex_title_pat and title and re.search(ex_title_pat, title):
        return "maintenance_title"

    # 6. Lockfile / version-only diff
    if filter_cfg.get("exclude_lockfile_only", True) and changed_files:
        if all(is_lockfile_or_version_file(p) for p in changed_files):
            return "lockfile_or_version_only"

    return None
