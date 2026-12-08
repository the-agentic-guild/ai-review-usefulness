"""Generate the self-contained interactive HTML dashboard and CSV exports in `.review-metrics/`.

Strictly scopes queries to the configured repositories (or an explicit `--repo` filter)
so switching repositories never leaves stale data in the dashboard or CSVs.
Never renders demo data. Missing metrics render as an em dash '—'.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .label import classify_note_reviewer
from .metrics import compute_dashboard_summary, enrich_working_prs
from .storage import MetricsStore, metrics_dir

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "template.html"


def _csv_safe(val: Any) -> Any:
    """Prevent spreadsheet formula injection on string cells starting with = + - @ tab or CR."""
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + val
    return val


def _compact_working_pr(pr: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize a working PR into a compact row for fast client-side slider & trend filtering."""
    by_rev: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0])
    # Tuple layout: [total, u1, u2, n1, n2, exact_total, exact_useful, fbh]
    for cl in pr.get("comment_labels") or []:
        rk = cl["reviewer_key"]
        arr = by_rev[rk]
        arr[0] += 1
        lbl = cl["label"]
        if lbl == "U1":
            arr[1] += 1
        elif lbl == "U2":
            arr[2] += 1
        elif lbl == "N1":
            arr[3] += 1
        elif lbl == "N2":
            arr[4] += 1
        if cl.get("git_basis"):
            arr[5] += 1
            if lbl in ("U1", "U2"):
                arr[6] += 1
        if cl.get("fixed_before_human"):
            arr[7] += 1

    ct = pr.get("cycle_time_hours")
    lat = pr.get("ai_review_latency_min")
    return {
        "d": (pr.get("merged_at") or "")[:10],
        "c": round(float(ct), 4) if ct is not None else None,
        "a": round(float(lat), 4) if lat is not None else None,
        "l": int(pr.get("lines_changed") or 0),
        "t": pr.get("tier") or "T0",
        "f": 1 if pr.get("first_review_merge") else 0,
        "v": 1 if pr.get("reverted") else 0,
        "g": 1 if pr.get("opened_by_ai_agent") else 0,
        "o": 1 if pr.get("ai_review_only") else 0,
        "h": 1 if pr.get("has_ai_comments") else 0,
        "r": dict(by_rev),
    }


def build_dashboard_payload(
    store: MetricsStore,
    cfg: Dict[str, Any],
    repo: Optional[str] = None,
    period_mode: str = "auto",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    target_repos = [repo] if repo else list(cfg.get("repos") or [])
    all_prs = store.list_pull_requests(repos=target_repos, include_excluded=True)
    discussions_by_pr: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    labels_by_pr: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}

    reviewers_cfg = cfg.get("reviewers") or {}
    expected_reviewer_by_pr: Dict[Tuple[str, int], Dict[str, str]] = {}
    for pr in all_prs:
        if pr.get("excluded_reason"):
            continue
        key = (pr["repo"], int(pr["pr_number"]))
        notes = store.list_discussions(pr["repo"], int(pr["pr_number"]))
        discussions_by_pr[key] = notes
        threads: Dict[str, List[Dict[str, Any]]] = {}
        for n in notes:
            threads.setdefault(str(n["thread_id"]), []).append(n)
        expected_map: Dict[str, str] = {}
        for t_notes in threads.values():
            t_notes.sort(key=lambda x: (x.get("created_at") or "", str(x.get("note_id"))))
            if t_notes:
                rk = classify_note_reviewer(t_notes[0], pr.get("author") or "", reviewers_cfg)
                if rk:
                    expected_map[str(t_notes[0]["note_id"])] = rk
        expected_reviewer_by_pr[key] = expected_map

    for cl in store.list_comment_labels(repos=target_repos):
        key = (cl["repo"], int(cl["pr_number"]))
        if key not in discussions_by_pr:
            continue  # Excluded or non-working PR
        expected_rk = expected_reviewer_by_pr[key].get(str(cl["note_id"]))
        if not expected_rk or cl.get("reviewer_key") != expected_rk:
            continue  # Stale label or reviewer_key changed in config since last sync
        labels_by_pr.setdefault(key, []).append(cl)

    working_prs, excluded_prs = enrich_working_prs(all_prs, discussions_by_pr, labels_by_pr, cfg)

    ai_keys = [ai["key"] for ai in ((cfg.get("reviewers") or {}).get("ai_reviewers") or [])]
    summary = compute_dashboard_summary(
        working_prs,
        excluded_prs,
        reviewer_order=ai_keys,
        period_mode=period_mode,
    )

    reviewer_labels = {
        ai["key"]: ai.get("label") or ai["key"]
        for ai in ((cfg.get("reviewers") or {}).get("ai_reviewers") or [])
    }
    reviewer_labels["human"] = "Human reviewers"

    compact_prs = [_compact_working_pr(pr) for pr in working_prs]
    compact_excluded = [
        {"d": (pr.get("merged_at") or "")[:10], "reason": pr.get("excluded_reason") or "other"}
        for pr in excluded_prs
    ]

    payload = {
        "last_successful_sync": store.get_meta("last_successful_sync"),
        "repos": target_repos,
        "reviewer_labels": reviewer_labels,
        "reviewer_order": summary["reviewer_order"],
        "default_period": period_mode,
        "prs": compact_prs,
        "excluded_prs": compact_excluded,
        "summary": summary,
    }
    return payload, working_prs


def render_dashboard_and_csv(
    work_dir: str,
    store: MetricsStore,
    cfg: Dict[str, Any],
    repo: Optional[str] = None,
    period_mode: str = "auto",
) -> Dict[str, Path]:
    out_dir = metrics_dir(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload, working_prs = build_dashboard_payload(store, cfg, repo=repo, period_mode=period_mode)

    # 1. Self-contained HTML dashboard (compact JSON, no precomputed window bloat)
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = template.replace("__DASHBOARD_DATA_JSON__", data_json)
    html_path = out_dir / "dashboard.html"
    html_path.write_text(html, encoding="utf-8")

    # 2. PRs CSV
    prs_csv_path = out_dir / "working_prs.csv"
    with prs_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "repo",
                "pr_number",
                "title",
                "author",
                "merged_at",
                "cycle_time_hours",
                "ai_review_latency_min",
                "tier",
                "tier_points",
                "module",
                "lines_changed",
                "first_review_merge",
                "reverted",
                "opened_by_ai_agent",
                "ai_review_only",
                "ai_assisted",
                "scored_comments",
            ]
        )
        for pr in working_prs:
            writer.writerow(
                [
                    _csv_safe(pr["repo"]),
                    pr["pr_number"],
                    _csv_safe(pr["title"]),
                    _csv_safe(pr["author"]),
                    pr["merged_at"],
                    round(pr["cycle_time_hours"], 2) if pr.get("cycle_time_hours") is not None else "",
                    round(pr["ai_review_latency_min"], 2) if pr.get("ai_review_latency_min") is not None else "",
                    pr.get("tier", ""),
                    pr.get("tier_points", ""),
                    _csv_safe(pr.get("module", "")),
                    pr.get("lines_changed", 0),
                    pr.get("first_review_merge", ""),
                    pr.get("reverted", ""),
                    pr.get("opened_by_ai_agent", ""),
                    pr.get("ai_review_only", ""),
                    pr.get("ai_assisted", ""),
                    len(pr.get("comment_labels") or []),
                ]
            )

    # 3. Comments CSV
    comments_csv_path = out_dir / "scored_comments.csv"
    with comments_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "repo",
                "pr_number",
                "note_id",
                "reviewer_key",
                "label",
                "confirmed",
                "fixed",
                "rejected",
                "git_basis",
                "git_fix",
                "stale",
                "fixed_before_human",
                "reply_source",
                "diff_source",
            ]
        )
        for pr in working_prs:
            for cl in pr.get("comment_labels") or []:
                writer.writerow(
                    [
                        _csv_safe(cl["repo"]),
                        cl["pr_number"],
                        _csv_safe(cl["note_id"]),
                        _csv_safe(cl["reviewer_key"]),
                        cl["label"],
                        cl["confirmed"],
                        cl["fixed"],
                        cl["rejected"],
                        cl["git_basis"],
                        cl["git_fix"],
                        cl["stale"],
                        cl.get("fixed_before_human", False),
                        cl.get("reply_source", ""),
                        cl.get("diff_source", ""),
                    ]
                )

    return {
        "html": html_path,
        "prs_csv": prs_csv_path,
        "comments_csv": comments_csv_path,
    }
