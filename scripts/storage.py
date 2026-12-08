"""Versioned SQLite storage, validated config, checkpoints, and LLM label cache.

All data lives under `<work_dir>/.review-metrics/` outside any Git repository.
No credentials or tokens are ever stored here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
METRICS_DIR_NAME = ".review-metrics"
DB_FILE_NAME = "metrics.db"
CONFIG_FILE_NAME = "config.json"

AI_REVIEWER_SCHEMA_EXAMPLE = (
    '[{"key": "ai_reviewer", "label": "AI Reviewer", '
    '"author": "ai-reviewer[bot]", "scored_marker": "", '
    '"extra_condition": "inline_only", "skip_markers": []}]'
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def metrics_dir(work_dir: str) -> Path:
    return Path(work_dir).expanduser().resolve() / METRICS_DIR_NAME


def is_inside_git_repo(path: Path) -> bool:
    cur = path.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return True
    return False


def normalize_repo_path(raw: str) -> Tuple[str, Optional[str]]:
    """Normalize a repo URL or `org/repo` slug into `(repo_path, optional_base_url)`.

    Examples:
    - `https://github.com/org/repo` -> `("org/repo", "https://github.com")`
    - `https://github.com/org/repo.git` -> `("org/repo", "https://github.com")`
    - `git@github.com:org/repo.git` -> `("org/repo", "https://github.com")`
    - `org/repo` -> `("org/repo", None)`
    """
    s = (raw or "").strip()
    if not s:
        return "", None
    # SSH form: git@host:org/repo.git
    ssh_m = re.match(r"^[^@\s]+@([^:\s]+):(.+)$", s)
    if ssh_m and "://" not in s:
        host = ssh_m.group(1)
        path = ssh_m.group(2).strip("/")
        if path.endswith(".git"):
            path = path[:-4]
        return path, f"https://{host}"
    if "://" in s:
        parsed = urllib.parse.urlparse(s)
        path = parsed.path.strip("/")
        if path.endswith(".git"):
            path = path[:-4]
        base = f"{parsed.scheme}://{parsed.netloc}" if parsed.netloc else None
        return path, base
    path = s.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    return path, None


def default_config() -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "host": {
            "type": "",               # "github" | "gitlab"
            "base_url": "",           # e.g. "https://github.com" or "https://gitlab.com"
            "credential_source": "",  # "gh" | "glab" | "git-credential" | "env"
        },
        "repos": [],                  # list of repo paths, e.g. ["org/repo"]
        "work_dir": "",               # local folder holding repos/ and .review-metrics/
        "llm": {
            "engine": "",             # claude | codex | pi | opencode | gemini | openai_compat | custom | none
            "model": "",
            "provider": "",           # optional (e.g. openrouter for pi, deepseek for openai_compat)
            "base_url": "",           # for openai_compat
            "api_key_env": "",        # env var name only (never the key itself)
            "custom_cmd": "",         # for custom engine
            "batch_size": 10,
            "prompt_version": "v1",
        },
        "git": {
            "cat_file_timeout_seconds": 15,
            "diff_timeout_seconds": 30,
            "fetch_timeout_seconds": 120,
            "clone_timeout_seconds": 300,
        },
        "reviewers": {
            "ai_reviewers": [],       # [{key, label, scored_marker, extra_condition, skip_markers}]
            "summary_phrases": [
                "review completed",
                "walkthrough",
                "summary of changes",
            ],
            "bot_accounts": [
                "socket-security[bot]",
                "github-actions[bot]",
                "codecov[bot]",
            ],
            "bot_name_pattern": r"(^|[_-])bot([_-]|$)|\[bot\]$",
            "ai_author_accounts": [],
        },
        "working_pr_filter": {
            "maintenance_bot_accounts": [
                "dependabot[bot]",
                "dependabot",
                "renovate[bot]",
                "renovate",
                "snyk-bot",
                "pre-commit-ci[bot]",
                "greenkeeper[bot]",
                "pyup-bot",
            ],
            "backport_branch_pattern": r"^(backport|cherry-pick)[-_/]",
            "exclude_branch_pattern": r"^(backport|cherry-pick)[-_/]",
            "exclude_title_pattern": (
                r"(?i)^(\[?backport\]?|cherry[- ]pick|"
                r"(chore|build|ci)\((deps|deps-dev|release)\)|"
                r"(chore|build|ci)(\([^)]+\))?:\s*(bump|upgrade\s+(deps|dependencies|packages|lockfile)|version bump|prepare release|release\s+v?\d)\b|"
                r"bump\s+(deps|dependencies|version|packages|\S+\s+from\s+\S+)|"
                r"upgrade\s+(deps|dependencies|packages|lockfile)\b|"
                r"version bump|prepare release|"
                r"release\s+v?\d|merge branch\b|sync\s+fork\b|sync\s+branch\b|sync\s+from\s+upstream\b)|"
                r"\bbump\s+\S+\s+from\s+\S+\s+to\s+\S+"
            ),
            "exclude_labels": [
                "backport",
                "dependencies",
                "release",
                "maintenance",
                "automated",
                "no-metrics",
            ],
            "exclude_revert_prs": True,
            "exclude_lockfile_only": True,
        },
        "metrics": {
            "module_root": "modules",
            "near_lines": 3,
            "ai_review_start": "",
            "default_days": 42,
        },
    }


def validate_config(cfg: Dict[str, Any]) -> None:
    """Validate config schema and raise ValueError with actionable instructions on error."""
    if not isinstance(cfg, dict):
        raise ValueError("Invalid config.json: root must be a JSON object.")

    repos = cfg.get("repos")
    if repos is not None:
        if not isinstance(repos, list) or not all(isinstance(r, str) for r in repos):
            raise ValueError('Invalid config.json: "repos" must be a list of strings (e.g. ["org/repo"]).')

    reviewers = cfg.get("reviewers") or {}
    if not isinstance(reviewers, dict):
        raise ValueError('Invalid config.json: "reviewers" must be a JSON object.')

    ai_reviewers = reviewers.get("ai_reviewers")
    if ai_reviewers is not None:
        if not isinstance(ai_reviewers, list):
            raise ValueError(
                'Invalid config.json: "reviewers.ai_reviewers" must be a list of objects, '
                f"for example: {AI_REVIEWER_SCHEMA_EXAMPLE}"
            )
        for idx, item in enumerate(ai_reviewers):
            if not isinstance(item, dict):
                raise ValueError(
                    f'Invalid config.json: "reviewers.ai_reviewers[{idx}]" is {type(item).__name__} ({item!r}), '
                    f"expected an object with {{key, label, scored_marker, extra_condition, skip_markers}}. "
                    f"Example: {AI_REVIEWER_SCHEMA_EXAMPLE}"
                )
            if not isinstance(item.get("key"), str) or not item["key"].strip():
                raise ValueError(
                    f'Invalid config.json: "reviewers.ai_reviewers[{idx}].key" must be a non-empty string.'
                )
            has_marker = isinstance(item.get("scored_marker"), str) and bool(item["scored_marker"].strip())
            has_author = isinstance(item.get("author"), str) and bool(item["author"].strip())
            if not (has_marker or has_author):
                raise ValueError(
                    f'Invalid config.json: "reviewers.ai_reviewers[{idx}]" ({item["key"]!r}) '
                    'must set a non-empty "scored_marker" (or "author") string.'
                )
            skip = item.get("skip_markers")
            if skip is not None and (not isinstance(skip, list) or not all(isinstance(s, str) for s in skip)):
                raise ValueError(
                    f'Invalid config.json: "reviewers.ai_reviewers[{idx}].skip_markers" must be a list of strings.'
                )

    for list_field in ("bot_accounts", "ai_author_accounts", "summary_phrases"):
        val = reviewers.get(list_field)
        if val is not None and (not isinstance(val, list) or not all(isinstance(x, str) for x in val)):
            raise ValueError(f'Invalid config.json: "reviewers.{list_field}" must be a list of strings.')

    git_cfg = cfg.get("git") or {}
    if not isinstance(git_cfg, dict):
        raise ValueError('Invalid config.json: "git" must be a JSON object.')
    for k in ("cat_file_timeout_seconds", "diff_timeout_seconds", "fetch_timeout_seconds", "clone_timeout_seconds"):
        v = git_cfg.get(k)
        if v is not None and (not isinstance(v, (int, float)) or v <= 0):
            raise ValueError(f'Invalid config.json: "git.{k}" must be a positive number.')


def load_config(work_dir: str) -> Dict[str, Any]:
    cfg_path = metrics_dir(work_dir) / CONFIG_FILE_NAME
    if not cfg_path.exists():
        cfg = default_config()
        cfg["work_dir"] = str(Path(work_dir).expanduser().resolve())
        return cfg
    with cfg_path.open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    merged = default_config()
    _deep_merge(merged, loaded)
    validate_config(merged)
    return merged


def save_config(work_dir: str, cfg: Dict[str, Any]) -> Path:
    validate_config(cfg)
    mdir = metrics_dir(work_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    cfg_path = mdir / CONFIG_FILE_NAME
    tmp = cfg_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
    os.replace(tmp, cfg_path)
    return cfg_path


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> None:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


class MetricsStore:
    """SQLite-backed local cache for PRs, comments, versions, checkpoints, and LLM labels."""

    def __init__(self, work_dir: str) -> None:
        self.mdir = metrics_dir(work_dir)
        self.mdir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.mdir / DB_FILE_NAME
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA busy_timeout=30000;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "MetricsStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sync_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,       -- running | ok | error
                range_start TEXT,
                range_end TEXT,
                prs_fetched INTEGER DEFAULT 0,
                comments_labeled INTEGER DEFAULT 0,
                error_message TEXT
            );

            CREATE TABLE IF NOT EXISTS checkpoints (
                repo TEXT PRIMARY KEY,
                cursor_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pull_requests (
                repo TEXT NOT NULL,
                pr_number INTEGER NOT NULL,
                host_type TEXT NOT NULL,
                title TEXT NOT NULL,
                author TEXT NOT NULL,
                source_branch TEXT NOT NULL,
                target_branch TEXT NOT NULL,
                created_at TEXT NOT NULL,
                merged_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                base_sha TEXT,
                head_sha TEXT,
                merge_commit_sha TEXT,
                merge_message TEXT,
                additions INTEGER DEFAULT 0,
                deletions INTEGER DEFAULT 0,
                changed_files_count INTEGER DEFAULT 0,
                changed_files_json TEXT DEFAULT '[]',
                labels_json TEXT DEFAULT '[]',
                commits_json TEXT DEFAULT '[]',
                versions_json TEXT DEFAULT '[]',
                reverted_pr_numbers_json TEXT DEFAULT '[]',
                excluded_reason TEXT,
                raw_hash TEXT,
                PRIMARY KEY (repo, pr_number)
            );

            CREATE TABLE IF NOT EXISTS discussions (
                repo TEXT NOT NULL,
                pr_number INTEGER NOT NULL,
                thread_id TEXT NOT NULL,
                note_id TEXT NOT NULL,
                author TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_inline INTEGER DEFAULT 0,
                is_reply INTEGER DEFAULT 0,
                resolvable INTEGER DEFAULT 0,
                file_path TEXT,
                line_number INTEGER,
                commit_sha TEXT,
                reactions_json TEXT DEFAULT '[]',
                PRIMARY KEY (repo, pr_number, note_id),
                FOREIGN KEY (repo, pr_number) REFERENCES pull_requests(repo, pr_number) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS comment_labels (
                repo TEXT NOT NULL,
                pr_number INTEGER NOT NULL,
                note_id TEXT NOT NULL,
                reviewer_key TEXT NOT NULL,
                label TEXT NOT NULL,          -- U1 | U2 | N1 | N2
                confirmed INTEGER NOT NULL,
                fixed INTEGER NOT NULL,
                rejected INTEGER NOT NULL,
                git_basis INTEGER NOT NULL,
                git_fix INTEGER NOT NULL,
                stale INTEGER NOT NULL,
                fixing_commit_sha TEXT,
                fixing_commit_at TEXT,
                reply_source TEXT,            -- llm | rules | none
                diff_source TEXT,             -- llm | none
                content_hash TEXT NOT NULL,
                label_fingerprint TEXT DEFAULT '',
                labeled_at TEXT NOT NULL,
                PRIMARY KEY (repo, pr_number, note_id)
            );

            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                task_type TEXT NOT NULL,      -- reply | diff
                model TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                answer TEXT NOT NULL,
                quote TEXT NOT NULL,
                verified INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        cur.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        # Safe additive migrations for existing local caches
        pr_cols = {r["name"] for r in cur.execute("PRAGMA table_info(pull_requests)").fetchall()}
        if "reverted_pr_numbers_json" not in pr_cols:
            cur.execute("ALTER TABLE pull_requests ADD COLUMN reverted_pr_numbers_json TEXT DEFAULT '[]'")
        cl_cols = {r["name"] for r in cur.execute("PRAGMA table_info(comment_labels)").fetchall()}
        if "label_fingerprint" not in cl_cols:
            cur.execute("ALTER TABLE comment_labels ADD COLUMN label_fingerprint TEXT DEFAULT ''")
        self.conn.commit()

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self.conn.commit()

    def start_sync_run(self, repo: str, range_start: str, range_end: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO sync_runs(repo, started_at, status, range_start, range_end) VALUES (?, ?, 'running', ?, ?)",
            (repo, utc_now_iso(), range_start, range_end),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def get_repo_sync_cursor(self, repo: str) -> Optional[str]:
        return self.get_meta(f"repo_cursor:{repo}")

    def set_repo_sync_cursor(self, repo: str, iso_ts: str) -> None:
        self.set_meta(f"repo_cursor:{repo}", iso_ts)

    def finish_sync_run(
        self,
        run_id: int,
        status: str,
        prs_fetched: int = 0,
        comments_labeled: int = 0,
        error_message: Optional[str] = None,
        update_last_ok: bool = True,
    ) -> None:
        now = utc_now_iso()
        self.conn.execute(
            """
            UPDATE sync_runs
            SET finished_at = ?, status = ?, prs_fetched = ?, comments_labeled = ?, error_message = ?
            WHERE id = ?
            """,
            (now, status, prs_fetched, comments_labeled, error_message, run_id),
        )
        if status == "ok" and update_last_ok:
            self.set_meta("last_successful_sync", now)
        self.conn.commit()

    def get_last_sync_runs(self, limit: int = 10) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM sync_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def save_checkpoint(self, repo: str, cursor: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO checkpoints(repo, cursor_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(repo) DO UPDATE SET cursor_json=excluded.cursor_json, updated_at=excluded.updated_at
            """,
            (repo, json.dumps(cursor, sort_keys=True), utc_now_iso()),
        )
        self.conn.commit()

    def load_checkpoint(self, repo: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT cursor_json FROM checkpoints WHERE repo = ?", (repo,)
        ).fetchone()
        return json.loads(row["cursor_json"]) if row else None

    def has_checkpoint(self, repo: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM checkpoints WHERE repo = ? OR repo LIKE ? || ':%' LIMIT 1",
            (repo, repo),
        ).fetchone()
        return row is not None

    def clear_checkpoint(self, repo: str) -> None:
        self.conn.execute("DELETE FROM checkpoints WHERE repo = ?", (repo,))
        self.conn.commit()

    def delete_repo(self, repo: str) -> Dict[str, int]:
        """Remove all cached PRs, discussions, labels, checkpoints, and sync runs for a repo."""
        prs = self.conn.execute("DELETE FROM pull_requests WHERE repo = ?", (repo,)).rowcount
        labels = self.conn.execute("DELETE FROM comment_labels WHERE repo = ?", (repo,)).rowcount
        self.conn.execute("DELETE FROM checkpoints WHERE repo = ? OR repo LIKE ? || ':%'", (repo, repo))
        self.conn.execute("DELETE FROM sync_runs WHERE repo = ?", (repo,))
        self.conn.execute("DELETE FROM meta WHERE key = ?", (f"repo_cursor:{repo}",))
        self.conn.commit()
        return {"pull_requests_deleted": prs, "comment_labels_deleted": labels}

    def list_cached_repos(self) -> List[str]:
        rows = self.conn.execute("SELECT DISTINCT repo FROM pull_requests ORDER BY repo ASC").fetchall()
        return [str(r["repo"]) for r in rows]

    def upsert_pull_request(self, pr: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO pull_requests (
                repo, pr_number, host_type, title, author, source_branch, target_branch,
                created_at, merged_at, updated_at, base_sha, head_sha, merge_commit_sha,
                merge_message, additions, deletions, changed_files_count, changed_files_json,
                labels_json, commits_json, versions_json, reverted_pr_numbers_json, excluded_reason, raw_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repo, pr_number) DO UPDATE SET
                title=excluded.title,
                author=excluded.author,
                source_branch=excluded.source_branch,
                target_branch=excluded.target_branch,
                created_at=excluded.created_at,
                merged_at=excluded.merged_at,
                updated_at=excluded.updated_at,
                base_sha=excluded.base_sha,
                head_sha=excluded.head_sha,
                merge_commit_sha=excluded.merge_commit_sha,
                merge_message=excluded.merge_message,
                additions=excluded.additions,
                deletions=excluded.deletions,
                changed_files_count=excluded.changed_files_count,
                changed_files_json=excluded.changed_files_json,
                labels_json=excluded.labels_json,
                commits_json=excluded.commits_json,
                versions_json=excluded.versions_json,
                reverted_pr_numbers_json=excluded.reverted_pr_numbers_json,
                excluded_reason=excluded.excluded_reason,
                raw_hash=excluded.raw_hash
            """,
            (
                pr["repo"],
                int(pr["pr_number"]),
                pr["host_type"],
                pr["title"],
                pr["author"],
                pr.get("source_branch", ""),
                pr.get("target_branch", ""),
                pr["created_at"],
                pr["merged_at"],
                pr.get("updated_at", pr["merged_at"]),
                pr.get("base_sha"),
                pr.get("head_sha"),
                pr.get("merge_commit_sha"),
                pr.get("merge_message", ""),
                int(pr.get("additions", 0)),
                int(pr.get("deletions", 0)),
                int(pr.get("changed_files_count", len(pr.get("changed_files", [])))),
                json.dumps(pr.get("changed_files", [])),
                json.dumps(pr.get("labels", [])),
                json.dumps(pr.get("commits", [])),
                json.dumps(pr.get("versions", [])),
                json.dumps(pr.get("reverted_pr_numbers", [])),
                pr.get("excluded_reason"),
                pr.get("raw_hash", ""),
            ),
        )
        self.conn.commit()

    def replace_discussions(self, repo: str, pr_number: int, notes: List[Dict[str, Any]]) -> None:
        self.conn.execute(
            "DELETE FROM discussions WHERE repo = ? AND pr_number = ?",
            (repo, int(pr_number)),
        )
        for n in notes:
            self.conn.execute(
                """
                INSERT INTO discussions (
                    repo, pr_number, thread_id, note_id, author, body, created_at, updated_at,
                    is_inline, is_reply, resolvable, file_path, line_number, commit_sha, reactions_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    repo,
                    int(pr_number),
                    str(n["thread_id"]),
                    str(n["note_id"]),
                    n["author"],
                    n.get("body", ""),
                    n["created_at"],
                    n.get("updated_at", n["created_at"]),
                    1 if n.get("is_inline") else 0,
                    1 if n.get("is_reply") else 0,
                    1 if n.get("resolvable") else 0,
                    n.get("file_path"),
                    n.get("line_number"),
                    n.get("commit_sha"),
                    json.dumps(n.get("reactions", [])),
                ),
            )
        self.conn.commit()

    def list_pull_requests(
        self,
        repo: Optional[str] = None,
        repos: Optional[Sequence[str]] = None,
        include_excluded: bool = True,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM pull_requests"
        params: List[Any] = []
        clauses: List[str] = []
        if repo:
            clauses.append("repo = ?")
            params.append(repo)
        elif repos is not None:
            repo_list = [r for r in repos if r]
            if not repo_list:
                return []
            placeholders = ",".join("?" for _ in repo_list)
            clauses.append(f"repo IN ({placeholders})")
            params.extend(repo_list)
        if not include_excluded:
            clauses.append("(excluded_reason IS NULL OR excluded_reason = '')")
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY merged_at ASC, pr_number ASC"
        rows = self.conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["changed_files"] = json.loads(d.pop("changed_files_json") or "[]")
            d["labels"] = json.loads(d.pop("labels_json") or "[]")
            d["commits"] = json.loads(d.pop("commits_json") or "[]")
            d["versions"] = json.loads(d.pop("versions_json") or "[]")
            d["reverted_pr_numbers"] = json.loads(d.pop("reverted_pr_numbers_json", "[]") or "[]")
            out.append(d)
        return out

    def list_discussions(self, repo: str, pr_number: int) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM discussions
            WHERE repo = ? AND pr_number = ?
            ORDER BY created_at ASC, note_id ASC
            """,
            (repo, int(pr_number)),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["is_inline"] = bool(d["is_inline"])
            d["is_reply"] = bool(d["is_reply"])
            d["resolvable"] = bool(d["resolvable"])
            d["reactions"] = json.loads(d.pop("reactions_json") or "[]")
            out.append(d)
        return out

    def get_comment_label(self, repo: str, pr_number: int, note_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM comment_labels WHERE repo = ? AND pr_number = ? AND note_id = ?",
            (repo, int(pr_number), str(note_id)),
        ).fetchone()
        return dict(row) if row else None

    def delete_stale_comment_labels(
        self, repo: str, pr_number: int, valid_note_ids: Sequence[str]
    ) -> int:
        """Remove cached labels on a PR for notes that are no longer scored."""
        valid = [str(nid) for nid in valid_note_ids]
        if not valid:
            cur = self.conn.execute(
                "DELETE FROM comment_labels WHERE repo = ? AND pr_number = ?",
                (repo, int(pr_number)),
            )
        else:
            placeholders = ",".join("?" for _ in valid)
            cur = self.conn.execute(
                f"DELETE FROM comment_labels WHERE repo = ? AND pr_number = ? AND note_id NOT IN ({placeholders})",
                [repo, int(pr_number), *valid],
            )
        self.conn.commit()
        return cur.rowcount

    def upsert_comment_label(self, rec: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO comment_labels (
                repo, pr_number, note_id, reviewer_key, label, confirmed, fixed, rejected,
                git_basis, git_fix, stale, fixing_commit_sha, fixing_commit_at,
                reply_source, diff_source, content_hash, label_fingerprint, labeled_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repo, pr_number, note_id) DO UPDATE SET
                reviewer_key=excluded.reviewer_key,
                label=excluded.label,
                confirmed=excluded.confirmed,
                fixed=excluded.fixed,
                rejected=excluded.rejected,
                git_basis=excluded.git_basis,
                git_fix=excluded.git_fix,
                stale=excluded.stale,
                fixing_commit_sha=excluded.fixing_commit_sha,
                fixing_commit_at=excluded.fixing_commit_at,
                reply_source=excluded.reply_source,
                diff_source=excluded.diff_source,
                content_hash=excluded.content_hash,
                label_fingerprint=excluded.label_fingerprint,
                labeled_at=excluded.labeled_at
            """,
            (
                rec["repo"],
                int(rec["pr_number"]),
                str(rec["note_id"]),
                rec["reviewer_key"],
                rec["label"],
                1 if rec["confirmed"] else 0,
                1 if rec["fixed"] else 0,
                1 if rec["rejected"] else 0,
                1 if rec["git_basis"] else 0,
                1 if rec["git_fix"] else 0,
                1 if rec["stale"] else 0,
                rec.get("fixing_commit_sha"),
                rec.get("fixing_commit_at"),
                rec.get("reply_source", "none"),
                rec.get("diff_source", "none"),
                rec["content_hash"],
                rec.get("label_fingerprint", ""),
                rec.get("labeled_at", utc_now_iso()),
            ),
        )
        self.conn.commit()

    def list_comment_labels(
        self, repo: Optional[str] = None, repos: Optional[Sequence[str]] = None
    ) -> List[Dict[str, Any]]:
        if repo:
            rows = self.conn.execute(
                "SELECT * FROM comment_labels WHERE repo = ?", (repo,)
            ).fetchall()
        elif repos is not None:
            repo_list = [r for r in repos if r]
            if not repo_list:
                return []
            placeholders = ",".join("?" for _ in repo_list)
            rows = self.conn.execute(
                f"SELECT * FROM comment_labels WHERE repo IN ({placeholders})",
                repo_list,
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM comment_labels").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for b in ("confirmed", "fixed", "rejected", "git_basis", "git_fix", "stale"):
                d[b] = bool(d[b])
            out.append(d)
        return out

    def get_llm_cache(
        self, task_type: str, input_payload: Dict[str, Any], model: str, prompt_version: str
    ) -> Optional[Dict[str, Any]]:
        key = make_llm_cache_key(task_type, input_payload, model, prompt_version)
        row = self.conn.execute(
            "SELECT * FROM llm_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["verified"] = bool(d["verified"])
        return d

    def put_llm_cache(
        self,
        task_type: str,
        input_payload: Dict[str, Any],
        model: str,
        prompt_version: str,
        answer: str,
        quote: str,
        verified: bool,
    ) -> None:
        key = make_llm_cache_key(task_type, input_payload, model, prompt_version)
        self.conn.execute(
            """
            INSERT INTO llm_cache(cache_key, task_type, model, prompt_version, answer, quote, verified, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                answer=excluded.answer, quote=excluded.quote, verified=excluded.verified, created_at=excluded.created_at
            """,
            (key, task_type, model, prompt_version, answer, quote, 1 if verified else 0, utc_now_iso()),
        )
        self.conn.commit()

    def date_coverage(self, repo: str) -> Tuple[Optional[str], Optional[str]]:
        row = self.conn.execute(
            "SELECT MIN(merged_at) AS min_m, MAX(merged_at) AS max_m FROM pull_requests WHERE repo = ?",
            (repo,),
        ).fetchone()
        if not row:
            return None, None
        return row["min_m"], row["max_m"]


def make_llm_cache_key(
    task_type: str, input_payload: Dict[str, Any], model: str, prompt_version: str
) -> str:
    canonical = json.dumps(
        {
            "task": task_type,
            "model": model,
            "prompt_version": prompt_version,
            "input": input_payload,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
