"""Auto-detect bots, AI reviewer markers, AI author accounts, exclusions, and base branches."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List

from .storage import MetricsStore

HTML_COMMENT_MARKER_RE = re.compile(r"(<!--\s*[A-Za-z0-9_.:/-]{3,60}\s*-->)")
BOT_NAME_RE = re.compile(r"(^|[_-])bot([_-]|$)|\[bot\]$", re.IGNORECASE)

# Known AI reviewer presets: empty; discover suggests reviewers generically and the user confirms each bot.
KNOWN_AI_REVIEWER_BOTS: Dict[str, Dict[str, Any]] = {}


# Known non-review utility bots (excluded from human reviewers, not scored as AI review)
KNOWN_PLAIN_BOTS = {
    "socket-security[bot]",
    "github-actions[bot]",
    "codecov[bot]",
    "vercel[bot]",
    "netlify[bot]",
    "dependabot[bot]",
    "renovate[bot]",
    "pre-commit-ci[bot]",
}


def _looks_like_ai_reviewer(account: str, inline_count: int, markers: Counter) -> bool:
    """Generic guess: a bot login containing "review" that posts inline comments with an HTML marker."""
    return "review" in account.lower() and inline_count > 0 and bool(markers)


def _generic_ai_reviewer(account: str, markers: Counter) -> Dict[str, Any]:
    base = re.sub(r"\[bot\]$", "", account, flags=re.IGNORECASE)
    key = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_") or "ai_reviewer"
    label = " ".join(w.capitalize() for w in re.split(r"[^A-Za-z0-9]+", base) if w) or account
    return {
        "key": key,
        "label": label,
        "scored_marker": markers.most_common(1)[0][0],
        "author": account,
        "extra_condition": "inline_only",
        "skip_markers": [],
    }


def discover_settings(store: MetricsStore, repo: str, max_samples: int = 3) -> Dict[str, Any]:
    """Inspect cached PRs and discussions to propose ready-to-paste config entries."""
    prs = store.list_pull_requests(repo=repo, include_excluded=True)
    bot_authors: Counter = Counter()
    marker_counts: Counter = Counter()
    marker_samples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    bot_note_samples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    bot_markers: Dict[str, Counter] = defaultdict(Counter)
    bot_inline_counts: Counter = Counter()
    excluded_samples: List[Dict[str, Any]] = []
    exclusion_breakdown: Counter = Counter()
    base_branch_counts: Counter = Counter()
    pr_author_counts: Counter = Counter()

    for pr in prs:
        base_branch_counts[pr.get("target_branch") or "(unknown)"] += 1
        pr_author_counts[pr.get("author") or "(unknown)"] += 1

        reason = pr.get("excluded_reason")
        if reason:
            exclusion_breakdown[reason] += 1
            if len(excluded_samples) < 8:
                excluded_samples.append(
                    {
                        "pr_number": pr["pr_number"],
                        "title": pr["title"],
                        "author": pr["author"],
                        "target_branch": pr["target_branch"],
                        "reason": reason,
                    }
                )
            continue

        notes = store.list_discussions(repo, int(pr["pr_number"]))
        for n in notes:
            if n.get("is_reply"):
                continue
            author = n.get("author") or ""
            body = n.get("body") or ""
            found_markers = HTML_COMMENT_MARKER_RE.findall(body)

            if BOT_NAME_RE.search(author) or author.lower() in KNOWN_AI_REVIEWER_BOTS or author.lower() in KNOWN_PLAIN_BOTS:
                bot_authors[author] += 1
                if n.get("is_inline"):
                    bot_inline_counts[author] += 1
                for m in found_markers:
                    bot_markers[author][m] += 1
                if len(bot_note_samples[author]) < max_samples:
                    bot_note_samples[author].append(
                        {
                            "pr_number": pr["pr_number"],
                            "author": author,
                            "is_inline": n.get("is_inline"),
                            "excerpt": body.strip().replace("\n", " ")[:180],
                        }
                    )

            for m in found_markers:
                marker_counts[m] += 1
                if len(marker_samples[m]) < max_samples:
                    marker_samples[m].append(
                        {
                            "pr_number": pr["pr_number"],
                            "author": author,
                            "is_inline": n.get("is_inline"),
                            "excerpt": body.strip().replace("\n", " ")[:180],
                        }
                    )

    total_prs = len(prs)
    excluded_count = sum(exclusion_breakdown.values())
    working_count = total_prs - excluded_count
    excluded_pct = (excluded_count / total_prs) if total_prs > 0 else 0.0

    warnings: List[str] = []
    if total_prs > 0 and excluded_pct > 0.30:
        warnings.append(
            f"{excluded_count} of {total_prs} PRs ({excluded_pct * 100:.1f}%) were excluded by the working-PR filter. "
            "Inspect exclusion_breakdown and base_branch_distribution, and confirm filter rules before full sync."
        )

    # Build ready-to-paste suggested_ai_reviewers and suggested_bot_accounts
    suggested_ai_reviewers: List[Dict[str, Any]] = []
    suggested_bot_accounts: List[str] = []
    unclassified_bots: List[Dict[str, Any]] = []

    for acct, cnt in bot_authors.most_common(20):
        acct_l = acct.lower()
        if acct_l in KNOWN_AI_REVIEWER_BOTS:
            preset = dict(KNOWN_AI_REVIEWER_BOTS[acct_l])
            if not preset.get("scored_marker") and bot_markers[acct]:
                preset["scored_marker"] = bot_markers[acct].most_common(1)[0][0]
            suggested_ai_reviewers.append(preset)
        elif acct_l in KNOWN_PLAIN_BOTS:
            suggested_bot_accounts.append(acct)
        elif _looks_like_ai_reviewer(acct, bot_inline_counts[acct], bot_markers[acct]):
            suggested_ai_reviewers.append(_generic_ai_reviewer(acct, bot_markers[acct]))
        else:
            unclassified_bots.append(
                {
                    "account": acct,
                    "count": cnt,
                    "top_markers": [m for m, _ in bot_markers[acct].most_common(3)],
                    "samples": bot_note_samples[acct],
                }
            )

    # Suggest potential AI coding agent PR authors from observed PR authors
    suggested_ai_author_accounts = [
        {"account": auth, "pr_count": cnt}
        for auth, cnt in pr_author_counts.most_common(25)
        if BOT_NAME_RE.search(auth) or any(tok in auth.lower() for tok in ("agent", "ai-", "-ai"))
    ]

    detected_markers = [
        {"marker": m, "count": cnt, "samples": marker_samples[m]}
        for m, cnt in marker_counts.most_common(10)
    ]
    detected_bots = [
        {
            "account": b,
            "count": cnt,
            "suggested_role": (
                "ai_reviewer"
                if b.lower() in KNOWN_AI_REVIEWER_BOTS
                or _looks_like_ai_reviewer(b, bot_inline_counts[b], bot_markers[b])
                else ("plain_bot" if b.lower() in KNOWN_PLAIN_BOTS else "ask_user")
            ),
            "samples": bot_note_samples[b],
        }
        for b, cnt in bot_authors.most_common(20)
    ]

    return {
        "repo": repo,
        "total_prs_scanned": total_prs,
        "working_prs_scanned": working_count,
        "excluded_prs_found": excluded_count,
        "excluded_share": round(excluded_pct, 4),
        "warnings": warnings,
        "exclusion_breakdown": dict(exclusion_breakdown.most_common()),
        "base_branch_distribution": [
            {"branch": b, "count": cnt} for b, cnt in base_branch_counts.most_common(15)
        ],
        "ready_to_paste_config": {
            "ai_reviewers": suggested_ai_reviewers,
            "bot_accounts": suggested_bot_accounts,
            "ai_author_accounts_candidates": suggested_ai_author_accounts,
        },
        "unclassified_bots_to_confirm": unclassified_bots,
        "detected_ai_markers": detected_markers,
        "detected_bot_accounts": detected_bots,
        "excluded_pr_samples": excluded_samples,
    }
