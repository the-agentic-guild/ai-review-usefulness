"""GitHub collector writing the shared local data schema."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

from ..storage import MetricsStore
from ..working_pr import classify_working_pr
from .common import http_get_json, resolve_host_token

LINK_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"')


class GitHubCollector:
    def __init__(self, base_url: str = "https://github.com", credential_source: str = "") -> None:
        self.base_url = (base_url or "https://github.com").rstrip("/")
        if self.base_url in ("https://github.com", "http://github.com"):
            self.api_base = "https://api.github.com"
        else:
            self.api_base = f"{self.base_url}/api/v3"
        self.token, self.resolved_source = resolve_host_token("github", self.base_url, credential_source)
        self.headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ai-review-usefulness/1.0",
        }
        if self.token:
            self.headers["Authorization"] = f"Bearer {self.token}"

    def clone_url(self, repo_path: str) -> str:
        return f"{self.base_url}/{repo_path.strip('/')}.git"

    def get_latest_merged_at(self, repo_path: str) -> Optional[str]:
        """Return the most recent merged_at timestamp for diagnostics when 0 PRs are fetched."""
        owner_repo = repo_path.strip("/")
        try:
            q = urllib.parse.quote(f"repo:{owner_repo} is:pr is:merged", safe="")
            url = f"{self.api_base}/search/issues?q={q}&sort=updated&order=desc&per_page=1"
            data, _ = http_get_json(url, self.headers)
            items = data.get("items") or [] if isinstance(data, dict) else []
            if items:
                return items[0].get("closed_at") or items[0].get("updated_at")
        except Exception:
            return None
        return None

    def _get_paginated(self, url: str) -> List[Any]:
        out: List[Any] = []
        next_url: Optional[str] = url
        while next_url:
            data, resp_headers = http_get_json(next_url, self.headers)
            if isinstance(data, list):
                out.extend(data)
            link = resp_headers.get("link", "")
            m = LINK_NEXT_RE.search(link)
            next_url = m.group(1) if m else None
        return out

    def sync_repo(
        self,
        store: MetricsStore,
        repo_path: str,
        cfg: Dict[str, Any],
        range_start: str,
        range_end: str,
        updated_after: Optional[str] = None,
        checkpoint_key: Optional[str] = None,
    ) -> Tuple[int, List[str]]:
        """Fetch merged PRs in `[range_start, range_end]` with resumable checkpoints."""
        owner_repo = repo_path.strip("/")
        cp_key = checkpoint_key or repo_path
        checkpoint = store.load_checkpoint(cp_key) or {}
        page = (
            int(checkpoint.get("page", 1))
            if (checkpoint.get("range_start") or "")[:10] == (range_start or "")[:10]
            else 1
        )

        filter_cfg = cfg.get("working_pr_filter") or {}
        ai_authors = (cfg.get("reviewers") or {}).get("ai_author_accounts") or []

        prs_fetched = 0
        shas_needed: List[str] = []
        t0 = time.monotonic()

        while True:
            params = {
                "state": "closed",
                "sort": "updated",
                "direction": "desc",
                "per_page": 50,
                "page": page,
            }
            url = f"{self.api_base}/repos/{owner_repo}/pulls?{urllib.parse.urlencode(params)}"
            prs, resp_headers = http_get_json(url, self.headers)
            if not isinstance(prs, list) or not prs:
                break

            stop_paging = False
            for pr in prs:
                updated_at = pr.get("updated_at") or pr.get("merged_at") or ""
                if updated_after and updated_at and updated_at < updated_after:
                    stop_paging = True
                    break
                if not updated_after and updated_at and updated_at < range_start:
                    stop_paging = True
                    break

                merged_at = pr.get("merged_at")
                if not merged_at:
                    continue
                if merged_at > range_end or merged_at < range_start:
                    continue

                num = int(pr["number"])
                if prs_fetched > 0 and prs_fetched % 10 == 0:
                    elapsed = time.monotonic() - t0
                    rate = prs_fetched / max(elapsed, 0.1)
                    print(
                        f"[sync] {repo_path} [{range_start[:10]}..{range_end[:10]}] "
                        f"page {page}: {prs_fetched} PRs fetched ({rate:.1f} PR/s, {elapsed:.0f}s elapsed)",
                        file=sys.stderr,
                        flush=True,
                    )
                # Fetch changed files
                files_data = self._get_paginated(f"{self.api_base}/repos/{owner_repo}/pulls/{num}/files?per_page=100")
                changed_files = [f.get("filename") for f in files_data if f.get("filename")]
                additions = sum(int(f.get("additions") or 0) for f in files_data)
                deletions = sum(int(f.get("deletions") or 0) for f in files_data)

                # Parse GitHub default revert references in PR body (e.g. "Reverts org/repo#123" or "Reverts #123")
                # Keep only refs targeting this repo (omit cross-repo refs like "Reverts other/repo#N").
                body_text = pr.get("body") or ""
                reverted_refs = sorted(
                    {
                        int(m.group(2))
                        for m in re.finditer(
                            r"(?i)\breverts?\s+(?:([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?#(\d+)",
                            body_text,
                        )
                        if not m.group(1) or m.group(1).lower() == owner_repo.lower()
                    }
                )

                pr_record: Dict[str, Any] = {
                    "repo": repo_path,
                    "pr_number": num,
                    "host_type": "github",
                    "title": pr.get("title") or "",
                    "author": (pr.get("user") or {}).get("login") or "",
                    "source_branch": (pr.get("head") or {}).get("ref") or "",
                    "target_branch": (pr.get("base") or {}).get("ref") or "",
                    "created_at": pr.get("created_at") or merged_at,
                    "merged_at": merged_at,
                    "updated_at": updated_at,
                    "base_sha": (pr.get("base") or {}).get("sha"),
                    "head_sha": (pr.get("head") or {}).get("sha"),
                    "merge_commit_sha": pr.get("merge_commit_sha"),
                    "merge_message": pr.get("title") or "",
                    "additions": additions,
                    "deletions": deletions,
                    "changed_files_count": len(changed_files),
                    "changed_files": changed_files,
                    "labels": [lbl.get("name") for lbl in (pr.get("labels") or []) if lbl.get("name")],
                    "commits": [],
                    "versions": [],
                    "reverted_pr_numbers": reverted_refs,
                }

                excluded_reason = classify_working_pr(pr_record, filter_cfg, ai_author_accounts=ai_authors)
                pr_record["excluded_reason"] = excluded_reason

                notes_out: List[Dict[str, Any]] = []
                if not excluded_reason:
                    raw_commits = self._get_paginated(
                        f"{self.api_base}/repos/{owner_repo}/pulls/{num}/commits?per_page=100"
                    )
                    commits_out: List[Dict[str, Any]] = []
                    versions_map: Dict[str, Dict[str, Any]] = {}
                    for c in raw_commits:
                        sha = c.get("sha")
                        c_info = c.get("commit") or {}
                        c_date = (c_info.get("committer") or {}).get("date") or (c_info.get("author") or {}).get("date") or ""
                        msg = c_info.get("message") or ""
                        commits_out.append(
                            {
                                "sha": sha,
                                "title": msg.splitlines()[0] if msg else "",
                                "message": msg,
                                "committed_at": c_date,
                                "author": (c.get("author") or {}).get("login") or (c_info.get("author") or {}).get("name") or "",
                            }
                        )
                        if sha:
                            versions_map[sha] = {"version_id": sha[:12], "head_sha": sha, "base_sha": pr_record["base_sha"], "created_at": c_date}

                    pr_record["commits"] = commits_out

                    # Inline review comments (threaded via in_reply_to_id)
                    raw_review_comments = self._get_paginated(
                        f"{self.api_base}/repos/{owner_repo}/pulls/{num}/comments?per_page=100"
                    )
                    for rc in raw_review_comments:
                        cid = str(rc.get("id"))
                        parent_id = rc.get("in_reply_to_id")
                        thread_id = str(parent_id) if parent_id else cid
                        is_reply = parent_id is not None
                        orig_sha = rc.get("original_commit_id") or rc.get("commit_id")
                        if orig_sha:
                            shas_needed.append(orig_sha)
                            if orig_sha not in versions_map:
                                versions_map[orig_sha] = {
                                    "version_id": orig_sha[:12],
                                    "head_sha": orig_sha,
                                    "base_sha": pr_record["base_sha"],
                                    "created_at": rc.get("created_at") or "",
                                }

                        reactions: List[Dict[str, str]] = []
                        if not is_reply:
                            raw_rx = self._get_paginated(
                                f"{self.api_base}/repos/{owner_repo}/pulls/comments/{cid}/reactions?per_page=100"
                            )
                            reactions = [
                                {
                                    "name": str(rx.get("content") or ""),
                                    "user": (rx.get("user") or {}).get("login") or "",
                                }
                                for rx in raw_rx
                            ]

                        line_num = rc.get("original_line") or rc.get("line")
                        notes_out.append(
                            {
                                "thread_id": thread_id,
                                "note_id": f"rc_{cid}",
                                "author": (rc.get("user") or {}).get("login") or "",
                                "body": rc.get("body") or "",
                                "created_at": rc.get("created_at") or "",
                                "updated_at": rc.get("updated_at") or rc.get("created_at") or "",
                                "is_inline": True,
                                "is_reply": is_reply,
                                "resolvable": True,
                                "file_path": rc.get("path"),
                                "line_number": int(line_num) if line_num is not None else None,
                                "commit_sha": orig_sha,
                                "reactions": reactions,
                            }
                        )

                    # Top-level issue comments (needed for first_human_note & non-inline AI markers)
                    raw_issue_comments = self._get_paginated(
                        f"{self.api_base}/repos/{owner_repo}/issues/{num}/comments?per_page=100"
                    )
                    for ic in raw_issue_comments:
                        cid = str(ic.get("id"))
                        notes_out.append(
                            {
                                "thread_id": f"ic_{cid}",
                                "note_id": f"ic_{cid}",
                                "author": (ic.get("user") or {}).get("login") or "",
                                "body": ic.get("body") or "",
                                "created_at": ic.get("created_at") or "",
                                "updated_at": ic.get("updated_at") or ic.get("created_at") or "",
                                "is_inline": False,
                                "is_reply": False,
                                "resolvable": False,
                                "file_path": None,
                                "line_number": None,
                                "commit_sha": None,
                                "reactions": [],
                            }
                        )

                    pr_record["versions"] = sorted(
                        versions_map.values(), key=lambda x: x.get("created_at") or ""
                    )
                    if pr_record.get("head_sha"):
                        shas_needed.append(pr_record["head_sha"])

                pr_record["raw_hash"] = hashlib.sha256(
                    json.dumps(pr_record, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                store.upsert_pull_request(pr_record)
                if not excluded_reason:
                    store.replace_discussions(repo_path, num, notes_out)
                prs_fetched += 1

            link = resp_headers.get("link", "")
            if stop_paging or not LINK_NEXT_RE.search(link):
                store.clear_checkpoint(cp_key)
                break
            page += 1
            store.save_checkpoint(cp_key, {"page": page, "range_start": range_start, "range_end": range_end})

        return prs_fetched, shas_needed
