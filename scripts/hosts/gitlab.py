"""GitLab collector writing the shared local data schema."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

from ..storage import MetricsStore
from ..working_pr import classify_working_pr
from .common import http_get_json, resolve_host_token


class GitLabCollector:
    def __init__(self, base_url: str = "https://gitlab.com", credential_source: str = "") -> None:
        self.base_url = (base_url or "https://gitlab.com").rstrip("/")
        self.api_base = f"{self.base_url}/api/v4"
        self.token, self.resolved_source = resolve_host_token(
            "gitlab", self.base_url, credential_source, allow_anonymous=False
        )
        self.headers = {
            "Accept": "application/json",
            "User-Agent": "ai-review-usefulness/1.0",
        }
        if self.token:
            self.headers["PRIVATE-TOKEN"] = self.token

    def clone_url(self, repo_path: str) -> str:
        return f"{self.base_url}/{repo_path.strip('/')}.git"

    def get_latest_merged_at(self, repo_path: str) -> Optional[str]:
        encoded = urllib.parse.quote(repo_path.strip("/"), safe="")
        try:
            url = f"{self.api_base}/projects/{encoded}/merge_requests?state=merged&order_by=updated_at&sort=desc&per_page=1"
            data, _ = http_get_json(url, self.headers)
            if isinstance(data, list) and data:
                return data[0].get("merged_at") or data[0].get("updated_at")
        except Exception:
            return None
        return None

    def _get_paginated(self, path: str, params: Optional[Dict[str, Any]] = None) -> List[Any]:
        out: List[Any] = []
        page = 1
        while True:
            q = dict(params or {})
            q.setdefault("per_page", 100)
            q["page"] = page
            url = f"{self.api_base}{path}?{urllib.parse.urlencode(q)}"
            data, resp_headers = http_get_json(url, self.headers)
            if not isinstance(data, list) or not data:
                break
            out.extend(data)
            next_page = resp_headers.get("x-next-page", "").strip()
            if not next_page:
                break
            page = int(next_page)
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
        """Fetch merged PRs in `[range_start, range_end]` with resumable checkpoints.

        Returns `(prs_fetched, commit_shas_to_fetch)`.
        """
        encoded = urllib.parse.quote(repo_path.strip("/"), safe="")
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

        while True:
            params: Dict[str, Any] = {
                "state": "merged",
                "order_by": "updated_at",
                "sort": "desc",
                "per_page": 50,
                "page": page,
            }
            if updated_after:
                params["updated_after"] = updated_after

            url = f"{self.api_base}/projects/{encoded}/merge_requests?{urllib.parse.urlencode(params)}"
            mrs, resp_headers = http_get_json(url, self.headers)
            if not isinstance(mrs, list) or not mrs:
                break

            stop_paging = False
            for mr in mrs:
                updated_at = mr.get("updated_at") or mr.get("merged_at") or ""
                if not updated_after and updated_at and updated_at < range_start:
                    stop_paging = True
                    break
                merged_at = mr.get("merged_at") or ""
                if not merged_at:
                    continue
                if merged_at > range_end or merged_at < range_start:
                    continue

                iid = int(mr["iid"])
                # Fetch changes/files to evaluate lockfile-only & additions/deletions
                changes_url = f"{self.api_base}/projects/{encoded}/merge_requests/{iid}/changes"
                changes_data, _ = http_get_json(changes_url, self.headers)
                diffs = changes_data.get("changes") or [] if isinstance(changes_data, dict) else []
                changed_files: List[str] = []
                additions = 0
                deletions = 0
                for d in diffs:
                    p = d.get("new_path") or d.get("old_path")
                    if p:
                        changed_files.append(p)
                    for line in (d.get("diff") or "").splitlines():
                        if line.startswith("+") and not line.startswith("+++"):
                            additions += 1
                        elif line.startswith("-") and not line.startswith("---"):
                            deletions += 1

                diff_refs = mr.get("diff_refs") or {}
                pr_record: Dict[str, Any] = {
                    "repo": repo_path,
                    "pr_number": iid,
                    "host_type": "gitlab",
                    "title": mr.get("title") or "",
                    "author": (mr.get("author") or {}).get("username") or "",
                    "source_branch": mr.get("source_branch") or "",
                    "target_branch": mr.get("target_branch") or "",
                    "created_at": mr.get("created_at") or merged_at,
                    "merged_at": merged_at,
                    "updated_at": mr.get("updated_at") or merged_at,
                    "base_sha": diff_refs.get("base_sha"),
                    "head_sha": diff_refs.get("head_sha") or mr.get("sha"),
                    "merge_commit_sha": mr.get("merge_commit_sha") or mr.get("squash_commit_sha"),
                    "merge_message": mr.get("title") or "",
                    "additions": additions,
                    "deletions": deletions,
                    "changed_files_count": len(changed_files),
                    "changed_files": changed_files,
                    "labels": mr.get("labels") or [],
                    "commits": [],
                    "versions": [],
                }

                excluded_reason = classify_working_pr(pr_record, filter_cfg, ai_author_accounts=ai_authors)
                pr_record["excluded_reason"] = excluded_reason

                notes_out: List[Dict[str, Any]] = []
                if not excluded_reason:
                    raw_commits = self._get_paginated(f"/projects/{encoded}/merge_requests/{iid}/commits")
                    pr_record["commits"] = [
                        {
                            "sha": c.get("id"),
                            "title": c.get("title") or "",
                            "message": c.get("message") or "",
                            "committed_at": c.get("committed_date") or c.get("created_at") or "",
                            "author": c.get("author_name") or "",
                        }
                        for c in raw_commits
                    ]

                    raw_versions = self._get_paginated(f"/projects/{encoded}/merge_requests/{iid}/versions")
                    pr_record["versions"] = [
                        {
                            "version_id": str(v.get("id")),
                            "head_sha": v.get("head_commit_sha"),
                            "base_sha": v.get("base_commit_sha"),
                            "created_at": v.get("created_at") or "",
                        }
                        for v in raw_versions
                    ]
                    for v in pr_record["versions"]:
                        if v.get("head_sha"):
                            shas_needed.append(v["head_sha"])
                    if pr_record.get("head_sha"):
                        shas_needed.append(pr_record["head_sha"])

                    discussions = self._get_paginated(f"/projects/{encoded}/merge_requests/{iid}/discussions")
                    for disc in discussions:
                        tid = str(disc.get("id"))
                        d_notes = disc.get("notes") or []
                        for idx, n in enumerate(d_notes):
                            if n.get("system"):
                                continue
                            nid = str(n.get("id"))
                            pos = n.get("position") or {}
                            is_inline = bool(pos.get("new_path") or pos.get("old_path"))
                            file_path = pos.get("new_path") or pos.get("old_path")
                            line_num = pos.get("new_line") or pos.get("old_line")
                            commit_sha = pos.get("head_sha")

                            reactions: List[Dict[str, str]] = []
                            if idx == 0:
                                raw_awards = self._get_paginated(
                                    f"/projects/{encoded}/merge_requests/{iid}/notes/{nid}/award_emoji"
                                )
                                reactions = [
                                    {
                                        "name": str(a.get("name") or ""),
                                        "user": (a.get("user") or {}).get("username") or "",
                                    }
                                    for a in raw_awards
                                ]

                            notes_out.append(
                                {
                                    "thread_id": tid,
                                    "note_id": nid,
                                    "author": (n.get("author") or {}).get("username") or "",
                                    "body": n.get("body") or "",
                                    "created_at": n.get("created_at") or "",
                                    "updated_at": n.get("updated_at") or n.get("created_at") or "",
                                    "is_inline": is_inline,
                                    "is_reply": idx > 0,
                                    "resolvable": bool(n.get("resolvable")),
                                    "file_path": file_path,
                                    "line_number": int(line_num) if line_num is not None else None,
                                    "commit_sha": commit_sha,
                                    "reactions": reactions,
                                }
                            )

                pr_record["raw_hash"] = hashlib.sha256(
                    json.dumps(pr_record, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                store.upsert_pull_request(pr_record)
                if not excluded_reason:
                    store.replace_discussions(repo_path, iid, notes_out)
                prs_fetched += 1

            next_page = resp_headers.get("x-next-page", "").strip()
            if stop_paging or not next_page:
                store.clear_checkpoint(cp_key)
                break
            page = int(next_page)
            store.save_checkpoint(cp_key, {"page": page, "range_start": range_start, "range_end": range_end})

        return prs_fetched, shas_needed
