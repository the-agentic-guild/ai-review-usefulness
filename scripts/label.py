"""Comment scoring and U1/U2/N1/N2 labeling."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .git_ops import check_git_fix
from .llm import LLMRunner
from .storage import MetricsStore, utc_now_iso

# Bump when the deterministic rules change so stored labels are relabeled.
RULES_VERSION = "2"

# Positive reactions by the PR author count as "confirms". GitHub and GitLab names.
POSITIVE_REACTION_NAMES = {
    "+1",
    "thumbsup",
    "thumbs_up",
    "👍",
    "heart",
    "❤️",
    "❤",
    "hooray",
    "tada",
    "🎉",
    "rocket",
    "🚀",
}
# Backwards-compatible alias.
THUMBS_UP_NAMES = POSITIVE_REACTION_NAMES
# Negative reactions (by anyone) mean "rejected" -> N2.
NEGATIVE_REACTION_NAMES = {"-1", "thumbsdown", "thumbs_down", "confused", "👎", "😕"}

# Template phrases. A reply "confirms" when it starts with one of these.
CONFIRMS_PREFIXES = (
    "fair point",
    "good catch",
    "great catch",
    "nice catch",
    "good point",
    "good idea",
    "great point",
    "you're right",
    "youre right",
    "you are right",
    "agreed",
    "agree",
    "makes sense",
    "sounds good",
    "will fix",
    "will do",
    "fixed",
    "fix",
    "done",
    "thanks",
    "thank you",
    "thx",
    "lgtm",
    "okay",
    "ok",
    "sure",
    "indeed",
    "true",
    "yes",
    "yep",
    "ack",
)

# A reply "rejects" when it has one of these and does not start with agreement.
REJECTS_PHRASES = (
    "false positive",
    "not a bug",
    "not an issue",
    "not a problem",
    "not needed",
    "not necessary",
    "not applicable",
    "not relevant",
    "irrelevant",
    "won't fix",
    "wont fix",
    "will not fix",
    "won't do",
    "wont do",
    "by design",
    "intended behavior",
    "intended behaviour",
    "expected behavior",
    "expected behaviour",
    "works as intended",
    "working as intended",
    "intentional",
    "disagree",
    "hallucinat",
    "incorrect suggestion",
    "wrong suggestion",
)

# A reply "says fixed" when its first 80 characters have one of these and no negation.
SAYS_FIXED_WORDS = (
    "fixed",
    "done",
    "addressed",
    "applied",
    "resolved",
    "updated",
    "changed",
    "removed",
    "added",
    "pushed",
    "implemented",
    "corrected",
    "handled",
)

NEGATION_WORDS = (
    "not",
    "n't",
    "never",
    "no longer",
    "won't",
    "can't",
)

_LEADING_NOISE_RE = re.compile(r"^[\s\W_]+")
_SEVERITY_GLYPH_RE = re.compile(r"(🔴|🟠|🟡|🟢|🔵|⚠️|❗|🚨|\[(?:critical|high|medium|low|blocker|major|minor)\])", re.I)


def is_bot_account(username: str, reviewers_cfg: Dict[str, Any]) -> bool:
    u = (username or "").strip().lower()
    if not u:
        return False
    bots = {str(b).strip().lower() for b in (reviewers_cfg.get("bot_accounts") or []) if b}
    if u in bots:
        return True
    pat = reviewers_cfg.get("bot_name_pattern") or ""
    if pat and re.search(pat, u, flags=re.IGNORECASE):
        return True
    return False


def classify_note_reviewer(
    note: Dict[str, Any],
    pr_author: str,
    reviewers_cfg: Dict[str, Any],
) -> Optional[str]:
    """Return reviewer key (`<ai_key>` or `'human'`) if the note is a scored comment, else None.

    Rules:
    - Replies are never scored.
    - Notes matching `<SUMMARY_PHRASES>` or `<SKIP_MARKERS>` are never scored.
    - AI reviewer: body contains its `<SCORED_MARKER>` and meets `extra_condition` (if configured).
    - Human: first note of a thread, on a file line (`is_inline`), author != PR author,
      not in `<BOT_ACCOUNTS>`, not matching `<BOT_NAME_PATTERN>`, and no AI marker.
    """
    if note.get("is_reply"):
        return None

    body = note.get("body") or ""
    body_lower = body.lower()

    for phrase in reviewers_cfg.get("summary_phrases") or []:
        if phrase and phrase.lower() in body_lower:
            return None

    ai_reviewers = reviewers_cfg.get("ai_reviewers") or []
    note_author_l = (note.get("author") or "").strip().lower()
    for ai in ai_reviewers:
        if not isinstance(ai, dict):
            raise ValueError(
                f"Invalid reviewers.ai_reviewers entry {ai!r}: expected an object with "
                "{key, label, scored_marker, extra_condition, skip_markers}."
            )
        marker = ai.get("scored_marker") or ""
        ai_author = (ai.get("author") or "").strip().lower()
        matched = (bool(marker) and marker in body) or (bool(ai_author) and note_author_l == ai_author)
        if matched:
            for skip in ai.get("skip_markers") or []:
                if skip and skip.lower() in body_lower:
                    return None
            extra = (ai.get("extra_condition") or "").strip().lower()
            if extra == "resolvable_diff_note":
                if not (note.get("is_inline") and note.get("resolvable")):
                    return None
            elif extra == "inline_only":
                if not note.get("is_inline"):
                    return None
            elif extra == "severity_glyph":
                if not _SEVERITY_GLYPH_RE.search(body):
                    return None
            elif extra.startswith("regex:"):
                pattern = ai.get("extra_condition")[6:]
                if not re.search(pattern, body):
                    return None
            return str(ai["key"])

    # Also skip any AI reviewer's skip_markers even if scored_marker wasn't present
    for ai in ai_reviewers:
        for skip in ai.get("skip_markers") or []:
            if skip and skip.lower() in body_lower:
                return None

    # Human reviewer check
    author = (note.get("author") or "").strip()
    if not note.get("is_inline"):
        return None
    if author.lower() == (pr_author or "").strip().lower():
        return None
    if is_bot_account(author, reviewers_cfg):
        return None
    return "human"


def apply_english_reply_rules(reply_text: str) -> Dict[str, bool]:
    """Stage 1 English template-phrase rules for one author reply."""
    text = (reply_text or "").strip()
    lower = text.lower()
    trimmed = _LEADING_NOISE_RE.sub("", lower)

    confirms = any(
        trimmed.startswith(prefix)
        and (len(trimmed) == len(prefix) or not trimmed[len(prefix)].isalnum())
        for prefix in CONFIRMS_PREFIXES
    )

    rejects = (not confirms) and any(phrase in lower for phrase in REJECTS_PHRASES)

    head80 = lower[:80]
    has_fix_word = any(re.search(rf"\b{re.escape(w)}\b", head80) for w in SAYS_FIXED_WORDS)
    has_negation = any(
        (neg in head80 if "'" in neg or " " in neg else bool(re.search(rf"\b{re.escape(neg)}\b", head80)))
        for neg in NEGATION_WORDS
    )
    says_fixed = has_fix_word and not has_negation

    return {"confirms": confirms, "rejects": rejects, "says_fixed": says_fixed}


def compute_comment_label(
    *,
    has_negative_reaction: bool,
    author_thumbs_up: bool,
    reply_confirms: bool,
    reply_rejects: bool,
    reply_says_fixed: bool,
    git_fix: bool,
    diff_answer: Optional[str],
) -> Tuple[str, bool, bool, bool]:
    """Exact U1/U2/N1/N2 decision table.

    Returns (label, confirmed, fixed, rejected).
    """
    rejected = bool(has_negative_reaction or reply_rejects)
    confirmed = bool(author_thumbs_up or reply_confirms)
    fixed = bool(reply_says_fixed or git_fix or (diff_answer in ("addressed", "partly")))

    if rejected:
        return "N2", confirmed, fixed, True
    if fixed and confirmed:
        return "U1", True, True, False
    if fixed and not confirmed:
        return "U2", False, True, False
    return "N1", confirmed, False, False


def _extract_reactions(note: Dict[str, Any], pr_author: str) -> Tuple[bool, bool]:
    """Return (author_positive_reaction, has_negative_reaction).

    Positive: +1 / thumbs up, heart, hooray / tada, rocket by the PR author.
    Negative: -1 / thumbs down or confused by anyone.
    """
    author_up = False
    has_neg = False
    pr_author_l = (pr_author or "").strip().lower()
    for r in note.get("reactions") or []:
        name = str(r.get("name") or "").strip().lower()
        user = str(r.get("user") or "").strip().lower()
        if name in NEGATIVE_REACTION_NAMES:
            has_neg = True
        if name in POSITIVE_REACTION_NAMES and (user == pr_author_l or not pr_author_l):
            author_up = True
    return author_up, has_neg


def apply_rule_stage(
    root: Dict[str, Any],
    author_replies: Sequence[Dict[str, Any]],
    pr_author: str,
    git_fix: bool,
    diff_available: bool,
) -> Dict[str, Any]:
    """Stage 1: deterministic rules (reactions, reply template phrases, git fix). No LLM.

    Also decides which leftovers go to the Stage 2 LLM:
    - reply LLM: the thread has author replies and no reply gave a rule signal;
    - diff LLM: git found no fix, a nearby diff snippet exists, and no reply gave a rule signal.
    A negative reaction already makes the label N2, so it sends nothing to the LLM.
    """
    author_up, has_neg = _extract_reactions(root, pr_author)
    confirms = rejects = says_fixed = False
    for rep in author_replies:
        flags = apply_english_reply_rules(rep.get("body", ""))
        confirms = confirms or flags["confirms"]
        rejects = rejects or flags["rejects"]
        says_fixed = says_fixed or flags["says_fixed"]
    reply_rule_signal = confirms or rejects or says_fixed
    return {
        "author_positive_reaction": author_up,
        "has_negative_reaction": has_neg,
        "reply_confirms": confirms,
        "reply_rejects": rejects,
        "reply_says_fixed": says_fixed,
        "reply_rule_signal": reply_rule_signal,
        "needs_reply_llm": bool(author_replies) and not reply_rule_signal and not has_neg,
        "needs_diff_llm": (not git_fix) and bool(diff_available) and not reply_rule_signal and not has_neg,
    }


def split_reviewer_counts(by_key: Dict[str, int]) -> Dict[str, Any]:
    """Split per-reviewer-key counts into AI and human totals."""
    human = int(by_key.get("human", 0))
    ai_by_key = {k: int(v) for k, v in sorted(by_key.items()) if k != "human"}
    return {
        "total": human + sum(ai_by_key.values()),
        "ai": sum(ai_by_key.values()),
        "human": human,
        "ai_by_reviewer": ai_by_key,
    }


def _content_hash(note: Dict[str, Any], replies: Sequence[Dict[str, Any]], head_sha: Optional[str]) -> str:
    payload = {
        "body": note.get("body", ""),
        "reactions": note.get("reactions", []),
        "replies": [{"id": r["note_id"], "body": r.get("body", ""), "author": r.get("author", "")} for r in replies],
        "head_sha": head_sha or "",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def compute_label_fingerprint(
    cfg: Dict[str, Any],
    llm: Optional[LLMRunner],
    has_git_basis: bool,
) -> str:
    """Fingerprint of labeling mode + reviewer/filter config so mode or config changes trigger relabeling."""
    payload = {
        "llm_engine": llm.engine if (llm and llm.enabled) else "none",
        "llm_model": llm.cache_model_id if (llm and llm.enabled) else "",
        "prompt_version": llm.prompt_version if (llm and llm.enabled) else "",
        "rules_version": RULES_VERSION,
        "has_git_basis": bool(has_git_basis),
        "reviewers": cfg.get("reviewers") or {},
        "working_pr_filter": cfg.get("working_pr_filter") or {},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def label_pr_comments_with_stats(
    pr: Dict[str, Any],
    discussions: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
    repo_dir: Optional[Path],
    llm: Optional[LLMRunner],
    store: Optional[MetricsStore] = None,
    force: bool = False,
    scored_by_reviewer: Optional[Dict[str, int]] = None,
) -> Tuple[List[Dict[str, Any]], int, int, int]:
    """Label all scored comments on a single working PR.

    Returns `(newly_labeled_records, skipped_cached_count, total_scored_count, llm_failures_count)`.
    Counts include AI and human reviewer comments. Pass `scored_by_reviewer` (a dict) to get
    the scored count per reviewer key added to it.
    Never called for excluded/maintenance PRs.
    """
    if pr.get("excluded_reason"):
        if store is not None:
            store.delete_stale_comment_labels(pr["repo"], int(pr["pr_number"]), [])
        return [], 0, 0, 0

    reviewers_cfg = cfg.get("reviewers") or {}
    near_lines = int((cfg.get("metrics") or {}).get("near_lines", 3))
    git_cfg = cfg.get("git") or {}
    pr_author = pr.get("author") or ""
    pr_author_l = pr_author.strip().lower()
    fingerprint = compute_label_fingerprint(cfg, llm, has_git_basis=repo_dir is not None)

    # Group notes by thread_id
    threads: Dict[str, List[Dict[str, Any]]] = {}
    for n in discussions:
        threads.setdefault(str(n["thread_id"]), []).append(n)
    for t_notes in threads.values():
        t_notes.sort(key=lambda x: (x.get("created_at") or "", str(x.get("note_id"))))

    candidates: List[Dict[str, Any]] = []
    reply_llm_items: List[Dict[str, Any]] = []
    diff_llm_items: List[Dict[str, Any]] = []
    scored_note_ids: List[str] = []
    skipped_cached = 0
    total_scored = 0
    llm_failures = 0

    for thread_id, t_notes in threads.items():
        if not t_notes:
            continue
        root = t_notes[0]
        reviewer_key = classify_note_reviewer(root, pr_author, reviewers_cfg)
        if not reviewer_key:
            continue
        total_scored += 1
        if scored_by_reviewer is not None:
            scored_by_reviewer[reviewer_key] = scored_by_reviewer.get(reviewer_key, 0) + 1
        scored_note_ids.append(str(root["note_id"]))

        author_replies = [
            n
            for n in t_notes[1:]
            if (n.get("author") or "").strip().lower() == pr_author_l
            and (n.get("created_at") or "") >= (root.get("created_at") or "")
        ]
        chash = _content_hash(root, author_replies, pr.get("head_sha"))

        if not force and store is not None:
            existing = store.get_comment_label(pr["repo"], int(pr["pr_number"]), str(root["note_id"]))
            if (
                existing
                and existing.get("content_hash") == chash
                and existing.get("label_fingerprint") == fingerprint
            ):
                skipped_cached += 1
                continue

        git_res = check_git_fix(repo_dir, pr, root, near_lines=near_lines, git_cfg=git_cfg)
        item_id = f"{pr['repo']}#{pr['pr_number']}:{root['note_id']}"

        # Stage 1: deterministic rules. Stage 2 gets only what the rules leave open.
        rules = apply_rule_stage(
            root,
            author_replies,
            pr_author,
            git_fix=git_res.git_fix,
            diff_available=bool(git_res.diff_snippet),
        )

        candidates.append(
            {
                "item_id": item_id,
                "root": root,
                "reviewer_key": reviewer_key,
                "author_replies": author_replies,
                "content_hash": chash,
                "git_res": git_res,
                "rules": rules,
            }
        )

        if rules["needs_reply_llm"]:
            reply_llm_items.append(
                {
                    "id": item_id,
                    "comment": root.get("body", ""),
                    "replies": [r.get("body", "") for r in author_replies],
                }
            )
        if rules["needs_diff_llm"]:
            diff_llm_items.append(
                {
                    "id": item_id,
                    "comment": root.get("body", ""),
                    "diff_snippet": git_res.diff_snippet,
                }
            )

    # Purge any cached labels for notes that are no longer scored on this PR
    if store is not None:
        store.delete_stale_comment_labels(pr["repo"], int(pr["pr_number"]), scored_note_ids)

    reply_llm_out = llm.classify_replies_batch(reply_llm_items, store=store) if (llm and llm.enabled and reply_llm_items) else {}
    diff_llm_out = llm.classify_diffs_batch(diff_llm_items, store=store) if (llm and llm.enabled and diff_llm_items) else {}

    labeled: List[Dict[str, Any]] = []
    for c in candidates:
        root = c["root"]
        author_replies = c["author_replies"]
        git_res = c["git_res"]
        item_id = c["item_id"]

        rules = c["rules"]

        # If LLM was enabled and failed to return a response for this item, skip persisting
        # so the next sync retries it instead of locking in a partial label.
        if llm and llm.enabled:
            llm_r_chk = reply_llm_out.get(item_id) if rules["needs_reply_llm"] else None
            llm_d_chk = diff_llm_out.get(item_id) if rules["needs_diff_llm"] else None
            if (llm_r_chk and llm_r_chk.get("error")) or (llm_d_chk and llm_d_chk.get("error")):
                llm_failures += 1
                continue

        author_up = rules["author_positive_reaction"]
        has_neg = rules["has_negative_reaction"]

        # Stage 1 result (rules).
        reply_confirms = rules["reply_confirms"]
        reply_rejects = rules["reply_rejects"]
        reply_says_fixed = rules["reply_says_fixed"]
        reply_source = "rules" if rules["reply_rule_signal"] else "none"

        # Stage 2 result (LLM leftovers). Counts only with a verified verbatim quote.
        if rules["needs_reply_llm"]:
            llm_r = reply_llm_out.get(item_id)
            if llm_r and llm_r.get("verified"):
                reply_source = "llm"
                ans = llm_r["answer"]
                if ans == "confirms":
                    reply_confirms = True
                elif ans == "rejects":
                    reply_rejects = True
                elif ans == "says_fixed":
                    reply_says_fixed = True
                elif ans == "confirms_and_fixed":
                    reply_confirms = True
                    reply_says_fixed = True

        diff_answer: Optional[str] = None
        diff_source = "none"
        if rules["needs_diff_llm"] and item_id in diff_llm_out:
            llm_d = diff_llm_out[item_id]
            if llm_d.get("verified"):
                diff_answer = llm_d["answer"]
                diff_source = "llm"

        label, confirmed, fixed, rejected = compute_comment_label(
            has_negative_reaction=has_neg,
            author_thumbs_up=author_up,
            reply_confirms=reply_confirms,
            reply_rejects=reply_rejects,
            reply_says_fixed=reply_says_fixed,
            git_fix=git_res.git_fix,
            diff_answer=diff_answer,
        )

        rec = {
            "repo": pr["repo"],
            "pr_number": int(pr["pr_number"]),
            "note_id": str(root["note_id"]),
            "reviewer_key": c["reviewer_key"],
            "label": label,
            "confirmed": confirmed,
            "fixed": fixed,
            "rejected": rejected,
            "git_basis": git_res.git_basis,
            "git_fix": git_res.git_fix,
            "stale": git_res.stale,
            "fixing_commit_sha": git_res.fixing_commit_sha,
            "fixing_commit_at": git_res.fixing_commit_at,
            "reply_source": reply_source,
            "diff_source": diff_source,
            "content_hash": c["content_hash"],
            "label_fingerprint": fingerprint,
            "labeled_at": utc_now_iso(),
        }
        if store is not None:
            store.upsert_comment_label(rec)
        labeled.append(rec)

    return labeled, skipped_cached, total_scored, llm_failures


def label_pr_comments(
    pr: Dict[str, Any],
    discussions: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
    repo_dir: Optional[Path],
    llm: Optional[LLMRunner],
    store: Optional[MetricsStore] = None,
    force: bool = False,
) -> List[Dict[str, Any]]:
    """Backwards-compatible wrapper returning only the newly labeled records."""
    labeled, _, _, _ = label_pr_comments_with_stats(
        pr=pr,
        discussions=discussions,
        cfg=cfg,
        repo_dir=repo_dir,
        llm=llm,
        store=store,
        force=force,
    )
    return labeled
