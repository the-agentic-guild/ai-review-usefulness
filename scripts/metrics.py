"""PR classifiers, complexity tiers, KPIs, median/P90, pilot gate, and trend series.

Missing denominators return None (rendered as em dash '—', never estimated).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .label import is_bot_account

REVERT_REF_RE = re.compile(
    r"(?i)\brevert(?:s|ing)?\s+(?:mr|pr|merge request|pull request)?\s*[!#](\d+)\b"
)
REVERT_START_RE = re.compile(r"(?i)^revert\b")
AI_ASSISTED_RE = re.compile(
    r"(?i)(co-authored-by:\s*[^\n]*(claude|codex|copilot|gemini|cursor|ai|bot|windsurf|aider|opencode)|"
    r"ai-agent|generated with\s+[^\n]*(claude|codex|copilot|gemini|cursor|ai)|🤖)"
)
T0_TITLE_RE = re.compile(r"(?i)\b(config|i18n|copy|typo)\b")
T5_TITLE_RE = re.compile(r"(?i)\b(migration|concurrency)\b")
TIER_LABEL_RE = re.compile(r"(?i)^t([0-7])$")

TIER_POINTS = {
    "T0": 1,
    "T1": 1,
    "T2": 2,
    "T3": 3,
    "T4": 5,
    "T5": 8,
    "T6": 11,
    "T7": 13,
}


def parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def calc_median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return (float(s[mid - 1]) + float(s[mid])) / 2.0


def calc_p90(values: Sequence[float]) -> Optional[float]:
    """Linear interpolation at (n - 1) * 0.9."""
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    if n == 1:
        return float(s[0])
    pos = (n - 1) * 0.9
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo]) + frac * (float(s[hi]) - float(s[lo]))


def safe_div(num: float, den: float) -> Optional[float]:
    if den == 0:
        return None
    return num / den


def classify_complexity_tier(pr: Dict[str, Any]) -> Tuple[str, int]:
    """First match wins; label t0-t7 overrides; lines = additions + deletions."""
    labels = [str(x).strip().lower() for x in (pr.get("labels") or [])]
    for lbl in labels:
        m = TIER_LABEL_RE.match(lbl)
        if m:
            tier = f"T{m.group(1)}"
            return tier, TIER_POINTS[tier]

    title = pr.get("title") or ""
    lines = int(pr.get("additions") or 0) + int(pr.get("deletions") or 0)
    files = int(pr.get("changed_files_count") or len(pr.get("changed_files") or []))

    if T0_TITLE_RE.search(title) or (lines <= 25 and files <= 2):
        return "T0", TIER_POINTS["T0"]
    if lines <= 60 and files <= 3:
        return "T1", TIER_POINTS["T1"]
    if lines <= 120 and files <= 5:
        return "T2", TIER_POINTS["T2"]
    if lines <= 240 and files <= 8:
        return "T3", TIER_POINTS["T3"]
    if lines <= 400 and files <= 12:
        return "T4", TIER_POINTS["T4"]
    if lines <= 700 or T5_TITLE_RE.search(title):
        return "T5", TIER_POINTS["T5"]
    if lines <= 1200 or ("security" in labels) or ("architecture" in labels):
        return "T6", TIER_POINTS["T6"]
    return "T7", TIER_POINTS["T7"]


def classify_module(changed_files: Sequence[str], module_root: str = "modules") -> str:
    if not changed_files:
        return "—"
    prefix_counts: Counter = Counter()
    root_norm = module_root.strip("/")
    for path in changed_files:
        parts = [p for p in str(path).strip("/").split("/") if p]
        if not parts:
            continue
        if root_norm and parts[0] == root_norm and len(parts) >= 2:
            prefix = f"{root_norm}/{parts[1]}"
        elif len(parts) >= 2:
            prefix = parts[0]
        else:
            prefix = "(root)"
        prefix_counts[prefix] += 1
    if not prefix_counts:
        return "—"
    return prefix_counts.most_common(1)[0][0]


def detect_reverted_pr_numbers(all_prs: Sequence[Dict[str, Any]]) -> Dict[str, set]:
    """Scan ALL PRs (including excluded revert PRs) to find which target PR numbers were reverted."""
    reverted_by_repo: Dict[str, set] = {}
    for pr in all_prs:
        repo = pr["repo"]
        title = pr.get("title") or ""
        for m in REVERT_REF_RE.finditer(title):
            reverted_by_repo.setdefault(repo, set()).add(int(m.group(1)))
        for ref_num in pr.get("reverted_pr_numbers") or []:
            try:
                reverted_by_repo.setdefault(repo, set()).add(int(ref_num))
            except (TypeError, ValueError):
                pass
    return reverted_by_repo


def _is_ai_reviewer_note(note: Dict[str, Any], ai_reviewers: Sequence[Dict[str, Any]]) -> bool:
    """Match an AI reviewer note by scored_marker OR author login (parity with classify_note_reviewer)."""
    body = note.get("body") or ""
    author_l = (note.get("author") or "").strip().lower()
    for ai in ai_reviewers:
        marker = ai.get("scored_marker") or ""
        ai_author = (ai.get("author") or "").strip().lower()
        if marker and marker in body:
            return True
        if ai_author and author_l == ai_author:
            return True
    return False


def enrich_working_prs(
    all_prs: Sequence[Dict[str, Any]],
    discussions_by_pr: Dict[Tuple[str, int], List[Dict[str, Any]]],
    labels_by_pr: Dict[Tuple[str, int], List[Dict[str, Any]]],
    cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (enriched_working_prs, excluded_prs).

    Computes all PR classifiers on working PRs.
    """
    reviewers_cfg = cfg.get("reviewers") or {}
    ai_reviewers = reviewers_cfg.get("ai_reviewers") or []
    ai_authors = {str(a).strip().lower() for a in (reviewers_cfg.get("ai_author_accounts") or []) if a}
    module_root = (cfg.get("metrics") or {}).get("module_root", "modules")

    reverted_map = detect_reverted_pr_numbers(all_prs)

    working: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []

    for pr in all_prs:
        if pr.get("excluded_reason"):
            excluded.append(pr)
            continue

        key = (pr["repo"], int(pr["pr_number"]))
        notes = discussions_by_pr.get(key, [])
        clabels = labels_by_pr.get(key, [])
        pr_author_l = (pr.get("author") or "").strip().lower()

        created_dt = parse_iso(pr.get("created_at"))
        merged_dt = parse_iso(pr.get("merged_at"))
        cycle_time_h: Optional[float] = None
        if created_dt and merged_dt and merged_dt >= created_dt:
            cycle_time_h = (merged_dt - created_dt).total_seconds() / 3600.0

        # First AI-reviewer note latency (min)
        ai_note_times: List[datetime] = []
        human_note_times: List[datetime] = []
        for n in notes:
            n_dt = parse_iso(n.get("created_at"))
            if not n_dt:
                continue
            author_l = (n.get("author") or "").strip().lower()
            if _is_ai_reviewer_note(n, ai_reviewers):
                ai_note_times.append(n_dt)
            elif author_l != pr_author_l and not is_bot_account(author_l, reviewers_cfg):
                human_note_times.append(n_dt)

        ai_latency_min: Optional[float] = None
        if created_dt and ai_note_times:
            first_ai = min(ai_note_times)
            if first_ai >= created_dt:
                ai_latency_min = (first_ai - created_dt).total_seconds() / 60.0

        first_human_dt = min(human_note_times) if human_note_times else None

        # First-review merge: no commit after first human note (PRs with no human note -> True)
        commits = pr.get("commits") or []
        if first_human_dt is None:
            first_review_merge = True
        else:
            first_review_merge = not any(
                (parse_iso(c.get("committed_at")) or datetime.min.replace(tzinfo=timezone.utc)) > first_human_dt
                for c in commits
                if c.get("committed_at")
            )

        # Comment-level fixed_before_human annotation
        enriched_labels: List[Dict[str, Any]] = []
        ai_comment_count = 0
        human_comment_count = 0
        for cl in clabels:
            c_copy = dict(cl)
            if c_copy["reviewer_key"] == "human":
                human_comment_count += 1
            else:
                ai_comment_count += 1
            fix_dt = parse_iso(c_copy.get("fixing_commit_at"))
            if c_copy.get("fixed"):
                if first_human_dt is None:
                    fbh = True
                elif fix_dt is not None:
                    fbh = fix_dt <= first_human_dt
                else:
                    fbh = False
            else:
                fbh = False
            c_copy["fixed_before_human"] = fbh
            enriched_labels.append(c_copy)

        # AI-assisted check
        pr_labels_l = {str(x).strip().lower() for x in (pr.get("labels") or [])}
        commit_text = "\n".join(
            [str(c.get("message") or c.get("title") or "") for c in commits]
            + [str(pr.get("merge_message") or "")]
        )
        ai_assisted = ("ai-assisted" in pr_labels_l) or bool(AI_ASSISTED_RE.search(commit_text))

        tier, tier_pts = classify_complexity_tier(pr)
        lines_changed = int(pr.get("additions") or 0) + int(pr.get("deletions") or 0)

        enriched = dict(pr)
        enriched.update(
            {
                "cycle_time_hours": cycle_time_h,
                "ai_review_latency_min": ai_latency_min,
                "first_human_note_at": first_human_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if first_human_dt else None,
                "first_review_merge": first_review_merge,
                "reverted": int(pr["pr_number"]) in reverted_map.get(pr["repo"], set()),
                "opened_by_ai_agent": pr_author_l in ai_authors,
                "ai_review_only": ai_comment_count > 0 and human_comment_count == 0,
                "has_ai_comments": ai_comment_count > 0,
                "ai_assisted": ai_assisted,
                "module": classify_module(pr.get("changed_files") or [], module_root=module_root),
                "tier": tier,
                "tier_points": tier_pts,
                "lines_changed": lines_changed,
                "comment_labels": enriched_labels,
            }
        )
        working.append(enriched)

    return working, excluded


def compute_reviewer_kpis(comments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute per-reviewer comment KPIs and pilot gate."""
    c = len(comments)
    counts = Counter(cl["label"] for cl in comments)
    u1 = counts["U1"]
    u2 = counts["U2"]
    n1 = counts["N1"]
    n2 = counts["N2"]

    useful_rate = safe_div(u1 + u2, c)
    n2_share = safe_div(n2, c)

    exact_comments = [cl for cl in comments if cl.get("git_basis")]
    exact_useful = sum(1 for cl in exact_comments if cl["label"] in ("U1", "U2"))
    fbh = sum(1 for cl in comments if cl.get("fixed_before_human"))

    pilot_gate: Optional[str] = None
    if c > 0 and useful_rate is not None and n2_share is not None:
        pilot_gate = "PASS" if (useful_rate > 0.50 and n2_share < 0.10) else "FAIL"

    return {
        "comments": c,
        "U1": u1,
        "U2": u2,
        "N1": n1,
        "N2": n2,
        "useful_rate": useful_rate,
        "u1_share": safe_div(u1, c),
        "u2_share": safe_div(u2, c),
        "n1_share": safe_div(n1, c),
        "n2_share": n2_share,
        "useful_exact_only": safe_div(exact_useful, len(exact_comments)),
        "checked_exactly": safe_div(len(exact_comments), c),
        "fixed_before_human_rate": safe_div(fbh, c),
        "pilot_gate": pilot_gate,
    }


def choose_trend_period(start_dt: Optional[datetime], end_dt: Optional[datetime], mode: str = "auto") -> str:
    if mode in ("day", "week", "month", "year"):
        return mode
    if not start_dt or not end_dt:
        return "day"
    span_days = max(0, (end_dt - start_dt).days)
    if span_days <= 31:
        return "day"
    if span_days <= 140:
        return "week"
    if span_days <= 1100:
        return "month"
    return "year"


def period_bucket_key(dt: datetime, period: str) -> str:
    if period == "day":
        return dt.strftime("%Y-%m-%d")
    if period == "week":
        monday = dt - timedelta(days=dt.weekday())
        return monday.strftime("%Y-%m-%d")
    if period == "month":
        return dt.strftime("%Y-%m")
    return dt.strftime("%Y")


def compute_dashboard_summary(
    working_prs: Sequence[Dict[str, Any]],
    excluded_prs: Sequence[Dict[str, Any]],
    reviewer_order: Optional[Sequence[str]] = None,
    period_mode: str = "auto",
) -> Dict[str, Any]:
    """Compute overall KPIs, per-reviewer KPIs (never merged), and trend series."""
    n = len(working_prs)
    all_comments: List[Dict[str, Any]] = []
    reviewed_prs: List[Dict[str, Any]] = []

    for pr in working_prs:
        cls = pr.get("comment_labels") or []
        all_comments.extend(cls)
        if len(cls) >= 1:
            reviewed_prs.append(pr)

    r = len(reviewed_prs)

    # Reviewer keys discovered (keep configured order first, then any others, human last)
    found_keys = list(dict.fromkeys(cl["reviewer_key"] for cl in all_comments))
    ordered_keys: List[str] = []
    for k in (reviewer_order or []):
        if k in found_keys and k not in ordered_keys:
            ordered_keys.append(k)
    for k in found_keys:
        if k != "human" and k not in ordered_keys:
            ordered_keys.append(k)
    if "human" in found_keys:
        ordered_keys.append("human")

    by_reviewer: Dict[str, Dict[str, Any]] = {}
    for rk in ordered_keys:
        rk_comments = [cl for cl in all_comments if cl["reviewer_key"] == rk]
        by_reviewer[rk] = compute_reviewer_kpis(rk_comments)

    overall_comments = compute_reviewer_kpis(all_comments)
    ai_only_comments = [cl for cl in all_comments if cl["reviewer_key"] != "human"]
    ai_overall_comments = compute_reviewer_kpis(ai_only_comments)
    # Pilot gate applies strictly to AI reviewers (never pool human comments into pilot_gate).
    overall_comments["pilot_gate"] = ai_overall_comments["pilot_gate"]
    overall_comments["ai_useful_rate"] = ai_overall_comments["useful_rate"]
    overall_comments["ai_n2_share"] = ai_overall_comments["n2_share"]
    overall_comments["ai_comments"] = ai_overall_comments["comments"]
    overall_comments["ai_useful_exact_only"] = ai_overall_comments["useful_exact_only"]

    # PR-level KPIs
    cycle_times = [pr["cycle_time_hours"] for pr in working_prs if pr.get("cycle_time_hours") is not None]
    ai_latencies = [
        pr["ai_review_latency_min"]
        for pr in reviewed_prs
        if pr.get("ai_review_latency_min") is not None
    ]

    frm_in_r = sum(1 for pr in reviewed_prs if pr.get("first_review_merge"))
    reverted_in_r = sum(1 for pr in reviewed_prs if pr.get("reverted"))

    one_shot_per_tier: Dict[str, Optional[float]] = {}
    for t in ("T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7"):
        tier_r = [pr for pr in reviewed_prs if pr.get("tier") == t]
        one_shot_per_tier[t] = safe_div(
            sum(1 for pr in tier_r if pr.get("first_review_merge")),
            len(tier_r),
        )

    agent_prs = [pr for pr in working_prs if pr.get("opened_by_ai_agent")]
    total_lines = sum(int(pr.get("lines_changed") or 0) for pr in working_prs)
    agent_lines = sum(int(pr.get("lines_changed") or 0) for pr in agent_prs)

    prs_with_ai = [pr for pr in working_prs if pr.get("has_ai_comments")]
    ai_only_prs = [pr for pr in prs_with_ai if pr.get("ai_review_only")]

    excluded_breakdown = dict(Counter(pr.get("excluded_reason") or "other" for pr in excluded_prs))

    # Trend series (Section 5)
    merged_dts = [parse_iso(pr.get("merged_at")) for pr in working_prs]
    valid_dts = [d for d in merged_dts if d is not None]
    period = choose_trend_period(min(valid_dts) if valid_dts else None, max(valid_dts) if valid_dts else None, period_mode)

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for pr in working_prs:
        dt = parse_iso(pr.get("merged_at"))
        if not dt:
            continue
        bk = period_bucket_key(dt, period)
        buckets.setdefault(bk, []).append(pr)

    sorted_periods = sorted(buckets.keys())
    raw_lines_series = [sum(int(pr.get("lines_changed") or 0) for pr in buckets[p]) for p in sorted_periods]
    lines_p90 = calc_p90([float(x) for x in raw_lines_series]) if raw_lines_series else None
    lines_clip_top = (lines_p90 * 1.4) if lines_p90 is not None else None

    trends: List[Dict[str, Any]] = []
    for p, raw_lines in zip(sorted_periods, raw_lines_series):
        b_prs = buckets[p]
        b_cycles = [pr["cycle_time_hours"] for pr in b_prs if pr.get("cycle_time_hours") is not None]
        rev_series: Dict[str, Dict[str, Optional[float]]] = {}
        for rk in ordered_keys:
            rk_c = [cl for pr in b_prs for cl in (pr.get("comment_labels") or []) if cl["reviewer_key"] == rk]
            if len(rk_c) >= 1:
                u = sum(1 for cl in rk_c if cl["label"] in ("U1", "U2"))
                n2 = sum(1 for cl in rk_c if cl["label"] == "N2")
                rev_series[rk] = {
                    "comments": len(rk_c),
                    "useful_rate": u / len(rk_c),
                    "wrong_rate": n2 / len(rk_c),
                }
            else:
                rev_series[rk] = {"comments": 0, "useful_rate": None, "wrong_rate": None}

        clipped_lines = raw_lines
        was_clipped = False
        if lines_clip_top is not None and lines_clip_top > 0 and raw_lines > lines_clip_top:
            clipped_lines = int(round(lines_clip_top))
            was_clipped = True

        trends.append(
            {
                "period": p,
                "prs_merged": len(b_prs),
                "median_cycle_time_h": calc_median(b_cycles) if len(b_prs) >= 10 else None,
                "lines_changed": raw_lines,
                "lines_changed_clipped": clipped_lines,
                "lines_clipped": was_clipped,
                "reviewers": rev_series,
            }
        )

    return {
        "counts": {
            "working_prs": n,
            "reviewed_prs": r,
            "scored_comments": len(all_comments),
            "excluded_prs": len(excluded_prs),
            "excluded_breakdown": excluded_breakdown,
        },
        "overall": {
            **overall_comments,
            "coverage": safe_div(r, n),
            "first_review_merge_rate": safe_div(frm_in_r, r),
            "one_shot_per_tier": one_shot_per_tier,
            "revert_rate": safe_div(reverted_in_r, r),
            "median_cycle_time_h": calc_median(cycle_times),
            "p90_cycle_time_h": calc_p90(cycle_times),
            "ai_review_latency_median_min": calc_median(ai_latencies),
            "opened_by_ai_agent_pr_share": safe_div(len(agent_prs), n),
            "opened_by_ai_agent_line_share": safe_div(agent_lines, total_lines),
            "ai_review_only_share": safe_div(len(ai_only_prs), len(prs_with_ai)),
        },
        "reviewers": by_reviewer,
        "reviewer_order": ordered_keys,
        "trend_period": period,
        "lines_clip_top": lines_clip_top,
        "trends": trends,
    }
