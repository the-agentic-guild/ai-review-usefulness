"""CLI entry point for setup, config editing, chunked/parallel sync, status, dashboard, and cleanup.

All API fetching, git operations, and labeling run locally in Python; API payloads
never pass through the assistant model.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .dashboard import render_dashboard_and_csv
from .discover import discover_settings
from .git_ops import check_git_fix, ensure_partial_clone, fetch_commits, repo_checkout_dir
from .hosts.common import HostAPIError
from .hosts.github import GitHubCollector
from .hosts.gitlab import GitLabCollector
from .label import (
    _content_hash,
    apply_rule_stage,
    classify_note_reviewer,
    compute_label_fingerprint,
    label_pr_comments_with_stats,
    split_reviewer_counts,
)
from .llm import LLMRunner, estimate_llm_cost
from .metrics import parse_iso
from .storage import (
    MetricsStore,
    default_config,
    is_inside_git_repo,
    load_config,
    metrics_dir,
    normalize_repo_path,
    save_config,
    utc_now_iso,
)


def _iso_days_ago(days: int) -> str:
    dt = datetime.now(timezone.utc) - timedelta(days=days)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_collector(cfg: Dict[str, Any]) -> Any:
    host_cfg = cfg.get("host") or {}
    htype = (host_cfg.get("type") or "").strip().lower()
    base_url = host_cfg.get("base_url") or ""
    cred_src = host_cfg.get("credential_source") or ""
    if htype == "gitlab":
        return GitLabCollector(base_url=base_url or "https://gitlab.com", credential_source=cred_src)
    if htype == "github":
        return GitHubCollector(base_url=base_url or "https://github.com", credential_source=cred_src)
    raise RuntimeError(f"Unsupported host type: {htype!r}. Supported: github, gitlab.")


def _parse_repo_list(raw_repos: str) -> Tuple[List[str], Optional[str]]:
    repos: List[str] = []
    inferred_base: Optional[str] = None
    for part in raw_repos.split(","):
        slug, base = normalize_repo_path(part)
        if slug:
            repos.append(slug)
            if base and not inferred_base:
                inferred_base = base
    return repos, inferred_base


def _split_date_chunks(range_start: str, range_end: str, chunk_days: int) -> List[Tuple[str, str]]:
    start_dt = parse_iso(range_start)
    end_dt = parse_iso(range_end)
    if not start_dt or not end_dt or chunk_days <= 0 or end_dt <= start_dt:
        return [(range_start, range_end)]
    chunks: List[Tuple[str, str]] = []
    cur = start_dt
    step = timedelta(days=chunk_days)
    while cur < end_dt:
        nxt = min(cur + step, end_dt)
        chunks.append((cur.strftime("%Y-%m-%dT%H:%M:%SZ"), nxt.strftime("%Y-%m-%dT%H:%M:%SZ")))
        cur = nxt
    return chunks


def cmd_init(args: argparse.Namespace) -> int:
    wdir = Path(args.work_dir).expanduser().resolve()
    if wdir.name == ".review-metrics":
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"Working folder {wdir} looks like the .review-metrics data subfolder. "
                        f"Pass the parent folder ({wdir.parent}) instead; it will contain .review-metrics/ and repos/."
                    ),
                }
            )
        )
        return 2
    if is_inside_git_repo(wdir):
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"Working folder {wdir} is inside a Git repository. Choose a folder outside any Git repo.",
                }
            )
        )
        return 2
    wdir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(wdir)) if (metrics_dir(str(wdir)) / "config.json").exists() else default_config()
    cfg["work_dir"] = str(wdir)
    if args.host:
        cfg["host"]["type"] = args.host.lower()
    if args.repos:
        repos, inferred_base = _parse_repo_list(args.repos)
        cfg["repos"] = repos
        if inferred_base and not args.base_url and not cfg["host"].get("base_url"):
            if inferred_base not in ("https://github.com", "https://gitlab.com"):
                cfg["host"]["base_url"] = inferred_base
    if args.base_url:
        cfg["host"]["base_url"] = args.base_url.rstrip("/")
    if args.llm_engine:
        cfg["llm"]["engine"] = args.llm_engine
    if args.llm_model:
        cfg["llm"]["model"] = args.llm_model
    if args.llm_provider:
        cfg["llm"]["provider"] = args.llm_provider
    if args.llm_base_url:
        cfg["llm"]["base_url"] = args.llm_base_url
    if args.llm_api_key_env:
        cfg["llm"]["api_key_env"] = args.llm_api_key_env
    if args.llm_custom_cmd:
        cfg["llm"]["custom_cmd"] = args.llm_custom_cmd

    cfg_path = save_config(str(wdir), cfg)
    with MetricsStore(str(wdir)):
        pass
    print(json.dumps({"ok": True, "config_path": str(cfg_path), "work_dir": str(wdir), "repos": cfg["repos"]}, indent=2))
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    wdir = str(Path(args.work_dir).expanduser().resolve())
    cfg = load_config(wdir)

    if args.config_action == "show":
        print(json.dumps(cfg, indent=2))
        return 0

    if args.config_action == "set":
        keys = [k for k in args.key.split(".") if k]
        if not keys:
            raise ValueError("Empty config key.")
        try:
            value = json.loads(args.value)
        except json.JSONDecodeError:
            value = args.value
        node: Any = cfg
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                node[k] = {}
            node = node[k]
        node[keys[-1]] = value
        save_config(wdir, cfg)
        print(json.dumps({"ok": True, "updated": args.key, "value": value}, indent=2))
        return 0

    if args.config_action == "set-repos":
        repos, inferred_base = _parse_repo_list(args.repos)
        cfg["repos"] = repos
        if inferred_base and inferred_base not in ("https://github.com", "https://gitlab.com"):
            cfg["host"]["base_url"] = inferred_base
        save_config(wdir, cfg)
        print(json.dumps({"ok": True, "repos": repos}, indent=2))
        return 0

    if args.config_action == "add-ai-reviewer":
        entry = {
            "key": args.key.strip(),
            "label": (args.label or args.key).strip(),
            "scored_marker": args.marker or "",
            "extra_condition": args.extra_condition or "inline_only",
            "skip_markers": [s.strip() for s in (args.skip_markers or "").split(",") if s.strip()],
        }
        if args.author:
            entry["author"] = args.author.strip()
        existing = [r for r in cfg["reviewers"]["ai_reviewers"] if r.get("key") != entry["key"]]
        existing.append(entry)
        cfg["reviewers"]["ai_reviewers"] = existing
        save_config(wdir, cfg)
        print(json.dumps({"ok": True, "ai_reviewers": cfg["reviewers"]["ai_reviewers"]}, indent=2))
        return 0

    if args.config_action == "add-bot":
        acct = args.account.strip()
        if acct and acct not in cfg["reviewers"]["bot_accounts"]:
            cfg["reviewers"]["bot_accounts"].append(acct)
        save_config(wdir, cfg)
        print(json.dumps({"ok": True, "bot_accounts": cfg["reviewers"]["bot_accounts"]}, indent=2))
        return 0

    if args.config_action == "add-ai-author":
        acct = args.account.strip()
        if acct and acct not in cfg["reviewers"]["ai_author_accounts"]:
            cfg["reviewers"]["ai_author_accounts"].append(acct)
        save_config(wdir, cfg)
        print(json.dumps({"ok": True, "ai_author_accounts": cfg["reviewers"]["ai_author_accounts"]}, indent=2))
        return 0

    return 2


def cmd_remove_repo(args: argparse.Namespace) -> int:
    wdir = str(Path(args.work_dir).expanduser().resolve())
    slug, _ = normalize_repo_path(args.repo)
    cfg = load_config(wdir)
    if slug in cfg.get("repos", []):
        cfg["repos"] = [r for r in cfg["repos"] if r != slug]
        save_config(wdir, cfg)
    with MetricsStore(wdir) as store:
        deleted = store.delete_repo(slug)
        render_dashboard_and_csv(wdir, store, cfg)
    print(json.dumps({"ok": True, "repo": slug, **deleted, "remaining_repos": cfg.get("repos", [])}, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    wdir = str(Path(args.work_dir).expanduser().resolve())
    cfg = load_config(wdir)
    configured = set(cfg.get("repos") or [])
    with MetricsStore(wdir) as store:
        runs = store.get_last_sync_runs(limit=10)
        last_ok = store.get_meta("last_successful_sync")
        repo_stats = {}
        for r in cfg.get("repos") or []:
            min_m, max_m = store.date_coverage(r)
            all_prs = store.list_pull_requests(repo=r, include_excluded=True)
            working = sum(1 for p in all_prs if not p.get("excluded_reason"))
            excluded = sum(1 for p in all_prs if p.get("excluded_reason"))
            repo_stats[r] = {
                "working_prs": working,
                "excluded_prs": excluded,
                "earliest_merged_at": min_m,
                "latest_merged_at": max_m,
                "has_checkpoint": store.has_checkpoint(r),
            }
        cached_repos = store.list_cached_repos()
        stale_cached_repos = [r for r in cached_repos if r not in configured]
        last_error = next((x for x in runs if x["status"] == "error"), None)
        print(
            json.dumps(
                {
                    "work_dir": wdir,
                    "host": cfg.get("host"),
                    "llm": cfg.get("llm"),
                    "last_successful_sync": last_ok,
                    "last_failed_run": last_error,
                    "repos": repo_stats,
                    "stale_cached_repos_not_in_config": stale_cached_repos,
                    "dashboard_path": str(metrics_dir(wdir) / "dashboard.html"),
                },
                indent=2,
            )
        )
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    wdir = str(Path(args.work_dir).expanduser().resolve())
    cfg = load_config(wdir)
    if args.repo:
        slug, _ = normalize_repo_path(args.repo)
        repos = [slug]
    else:
        repos = cfg.get("repos") or []
    out = []
    with MetricsStore(wdir) as store:
        for r in repos:
            out.append(discover_settings(store, r))
    print(json.dumps(out, indent=2))
    return 0


def cmd_estimate_cost(args: argparse.Namespace) -> int:
    """Estimate LLM calls for scored, not-yet-labeled comments that Stage 1 rules leave open."""
    wdir = str(Path(args.work_dir).expanduser().resolve())
    cfg = load_config(wdir)
    reviewers_cfg = cfg.get("reviewers") or {}
    batch_size = int((cfg.get("llm") or {}).get("batch_size") or 10)
    repos = cfg.get("repos") or []

    total_scored = 0
    already_labeled = 0
    reply_items = 0
    diff_items = 0
    rules_only = 0
    pending_to_label_llm = 0
    est_scored_by_reviewer: Dict[str, int] = {}
    diff_upper_bound = False
    near_lines = int((cfg.get("metrics") or {}).get("near_lines", 3))
    git_cfg = cfg.get("git") or {}
    clone_dirs: Dict[str, Optional[Path]] = {}
    for r in repos:
        cdir = repo_checkout_dir(wdir, r)
        clone_dirs[r] = cdir if (cdir / ".git").exists() or (cdir / "HEAD").exists() else None
    llm = LLMRunner(cfg.get("llm") or {})
    expected_fp = compute_label_fingerprint(cfg, llm, has_git_basis=True)

    with MetricsStore(wdir) as store:
        for pr in store.list_pull_requests(repos=repos, include_excluded=False):
            notes = store.list_discussions(pr["repo"], int(pr["pr_number"]))
            threads: Dict[str, List[Dict[str, Any]]] = {}
            for n in notes:
                threads.setdefault(str(n["thread_id"]), []).append(n)
            for t_notes in threads.values():
                t_notes.sort(key=lambda x: (x.get("created_at") or "", str(x.get("note_id"))))

            pr_author = pr.get("author") or ""
            pr_author_l = pr_author.strip().lower()

            for t_notes in threads.values():
                if not t_notes:
                    continue
                root = t_notes[0]
                rk = classify_note_reviewer(root, pr_author, reviewers_cfg)
                if not rk:
                    continue
                total_scored += 1
                est_scored_by_reviewer[rk] = est_scored_by_reviewer.get(rk, 0) + 1
                author_replies = [
                    n
                    for n in t_notes[1:]
                    if (n.get("author") or "").strip().lower() == pr_author_l
                    and (n.get("created_at") or "") >= (root.get("created_at") or "")
                ]
                chash = _content_hash(root, author_replies, pr.get("head_sha"))
                existing = store.get_comment_label(pr["repo"], int(pr["pr_number"]), str(root["note_id"]))
                if (
                    existing
                    and existing.get("content_hash") == chash
                    and existing.get("label_fingerprint") == expected_fp
                ):
                    already_labeled += 1
                    continue
                # Stage 1 rules run here too, so only Stage 2 leftovers are counted.
                rdir = clone_dirs.get(pr["repo"])
                git_res = check_git_fix(rdir, pr, root, near_lines=near_lines, git_cfg=git_cfg)
                if rdir is not None and git_res.git_basis:
                    diff_available = bool(git_res.diff_snippet)
                else:
                    # No local clone yet: any inline comment may get a nearby diff (upper bound).
                    diff_available = bool(root.get("is_inline") and root.get("file_path"))
                    diff_upper_bound = True
                plan = apply_rule_stage(
                    root,
                    author_replies,
                    pr_author,
                    git_fix=git_res.git_fix,
                    diff_available=diff_available,
                )
                if plan["needs_reply_llm"] or plan["needs_diff_llm"]:
                    pending_to_label_llm += 1
                else:
                    rules_only += 1
                if plan["needs_reply_llm"]:
                    reply_items += 1
                if plan["needs_diff_llm"]:
                    diff_items += 1

    est = estimate_llm_cost(reply_items, diff_items, batch_size=batch_size)
    est.update(
        {
            "comments_scope": "AI and human reviewer comments",
            "total_scored_comments": total_scored,
            "total_scored_split": split_reviewer_counts(est_scored_by_reviewer),
            "already_labeled": already_labeled,
            "pending_to_label": rules_only + pending_to_label_llm,
            "classified_by_rules": rules_only,
            "pending_llm_comments": pending_to_label_llm,
            "diff_items_upper_bound": diff_upper_bound,
        }
    )
    print(json.dumps(est, indent=2))
    return 0


def _sync_chunk_with_split(
    wdir: str,
    collector: Any,
    repo: str,
    cfg: Dict[str, Any],
    c_start: str,
    c_end: str,
    updated_after: Optional[str],
) -> Tuple[int, List[str]]:
    """Fetch a date chunk; on failure, split in half and retry down to 1-day chunks."""
    cp_key = f"{repo}:{c_start[:10]}..{c_end[:10]}"
    try:
        with MetricsStore(wdir) as store:
            return collector.sync_repo(
                store=store,
                repo_path=repo,
                cfg=cfg,
                range_start=c_start,
                range_end=c_end,
                updated_after=updated_after,
                checkpoint_key=cp_key,
            )
    except Exception as exc:
        if isinstance(exc, HostAPIError) and not exc.retryable:
            raise
        s_dt = parse_iso(c_start)
        e_dt = parse_iso(c_end)
        if s_dt and e_dt and (e_dt - s_dt) > timedelta(days=1):
            mid = s_dt + (e_dt - s_dt) / 2
            mid_iso = mid.strftime("%Y-%m-%dT%H:%M:%SZ")
            print(
                f"[sync] chunk {c_start[:10]}..{c_end[:10]} failed ({exc}); splitting at {mid_iso[:10]}",
                file=sys.stderr,
                flush=True,
            )
            p1, s1 = _sync_chunk_with_split(wdir, collector, repo, cfg, c_start, mid_iso, updated_after)
            p2, s2 = _sync_chunk_with_split(wdir, collector, repo, cfg, mid_iso, c_end, updated_after)
            return p1 + p2, s1 + s2
        raise


def _run_sync(
    wdir: str,
    days: Optional[int] = None,
    range_start: Optional[str] = None,
    range_end: Optional[str] = None,
    skip_llm: bool = False,
    skip_git: bool = False,
    incremental: bool = False,
    chunk_days: int = 0,
    parallel: int = 1,
    advance_cursor: bool = True,
    repo_ranges: Optional[Dict[str, Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    cfg = load_config(wdir)
    repos = cfg.get("repos") or []
    if not repos:
        raise RuntimeError("No repositories configured in config.json.")

    llm = LLMRunner(cfg.get("llm") or {})
    if llm.enabled and not skip_llm:
        ok, msg = llm.preflight()
        if not ok:
            raise RuntimeError(f"LLM preflight failed: {msg}")

    collector = _make_collector(cfg)
    default_days = int((cfg.get("metrics") or {}).get("default_days") or 42)
    default_end = range_end or _iso_now()
    default_start = range_start or _iso_days_ago(days if days is not None else default_days)
    is_forward_full = bool(advance_cursor and not skip_git and not skip_llm)

    summary_out: Dict[str, Any] = {
        "repos": {},
        "errors": {},
        "range_start": default_start,
        "range_end": default_end,
    }

    with MetricsStore(wdir) as store:
        for repo in repos:
            if repo_ranges is not None:
                if repo not in repo_ranges:
                    summary_out["repos"][repo] = {"skipped": True, "reason": "already_covered"}
                    continue
                r_start, r_end = repo_ranges[repo]
            else:
                r_start, r_end = default_start, default_end

            chunks = _split_date_chunks(r_start, r_end, chunk_days) if chunk_days > 0 else [(r_start, r_end)]
            workers = max(1, min(int(parallel or 1), len(chunks)))
            run_started_at = _iso_now()
            # Never fall back to global last_successful_sync; a newly added repo must do a full-range fetch.
            repo_cursor = store.get_repo_sync_cursor(repo) if incremental else None
            run_id = store.start_sync_run(repo, r_start, r_end)
            try:
                prs_fetched = 0
                shas_needed: List[str] = []

                if workers > 1 and len(chunks) > 1:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                        futs = [
                            ex.submit(_sync_chunk_with_split, wdir, collector, repo, cfg, cs, ce, repo_cursor)
                            for cs, ce in chunks
                        ]
                        for fut in concurrent.futures.as_completed(futs):
                            pf, shas = fut.result()
                            prs_fetched += pf
                            shas_needed.extend(shas)
                else:
                    for cs, ce in chunks:
                        pf, shas = _sync_chunk_with_split(wdir, collector, repo, cfg, cs, ce, repo_cursor)
                        prs_fetched += pf
                        shas_needed.extend(shas)

                working_prs = store.list_pull_requests(repo=repo, include_excluded=False)

                # Always keep rdir=None when --skip-git is set so zero git commands execute.
                # Include stored working-PR head/comment SHAs so resumed runs still fetch earlier pages' commits.
                rdir: Optional[Path] = None
                if not skip_git:
                    for pr in working_prs:
                        for sha_key in ("head_sha", "base_sha", "merge_commit_sha"):
                            if pr.get(sha_key):
                                shas_needed.append(str(pr[sha_key]))
                        for n in store.list_discussions(repo, int(pr["pr_number"])):
                            if n.get("commit_sha"):
                                shas_needed.append(str(n["commit_sha"]))
                    rdir = ensure_partial_clone(wdir, repo, collector.clone_url(repo), git_cfg=cfg.get("git"))
                    fetch_commits(rdir, shas_needed, git_cfg=cfg.get("git"))
                newly_labeled = 0
                skipped_cached = 0
                total_scored = 0
                llm_failures = 0
                new_by_reviewer: Dict[str, int] = {}
                scored_by_reviewer: Dict[str, int] = {}
                t_lbl = time.monotonic()

                for idx, pr in enumerate(working_prs, 1):
                    notes = store.list_discussions(repo, int(pr["pr_number"]))
                    labeled, skipped, scored, fail_cnt = label_pr_comments_with_stats(
                        pr=pr,
                        discussions=notes,
                        cfg=cfg,
                        repo_dir=rdir,
                        llm=None if skip_llm else llm,
                        store=store,
                        scored_by_reviewer=scored_by_reviewer,
                    )
                    newly_labeled += len(labeled)
                    for rec in labeled:
                        rk = str(rec.get("reviewer_key") or "")
                        new_by_reviewer[rk] = new_by_reviewer.get(rk, 0) + 1
                    skipped_cached += skipped
                    total_scored += scored
                    llm_failures += fail_cnt

                    if idx % 25 == 0 or idx == len(working_prs):
                        elapsed = time.monotonic() - t_lbl
                        eta = (elapsed / idx) * (len(working_prs) - idx) if idx > 0 else 0.0
                        print(
                            f"[label] {repo}: {idx}/{len(working_prs)} PRs "
                            f"(new={newly_labeled} [ai={newly_labeled - new_by_reviewer.get('human', 0)}, "
                            f"human={new_by_reviewer.get('human', 0)}], cached={skipped_cached}, "
                            f"llm_failures={llm_failures}, eta={eta:.0f}s)",
                            file=sys.stderr,
                            flush=True,
                        )

                store.finish_sync_run(
                    run_id,
                    "ok",
                    prs_fetched=prs_fetched,
                    comments_labeled=newly_labeled,
                    update_last_ok=is_forward_full,
                )
                if is_forward_full:
                    store.set_repo_sync_cursor(repo, run_started_at)

                repo_out: Dict[str, Any] = {
                    "prs_fetched": prs_fetched,
                    "comments_scope": "AI and human reviewer comments",
                    "comments_newly_labeled": newly_labeled,
                    "comments_newly_labeled_split": split_reviewer_counts(new_by_reviewer),
                    "comments_skipped_cached": skipped_cached,
                    "comments_total_scored": total_scored,
                    "comments_total_scored_split": split_reviewer_counts(scored_by_reviewer),
                    "llm_failures": llm_failures,
                }
                if prs_fetched == 0:
                    latest = collector.get_latest_merged_at(repo)
                    repo_out["latest_merged_at"] = latest
                    repo_out["hint"] = (
                        f"0 PRs merged between {r_start[:10]} and {r_end[:10]}. "
                        + (f"Latest merged PR on {repo} was at {latest}. Try a wider --days range." if latest else "Try a wider --days range.")
                    )
                summary_out["repos"][repo] = repo_out
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                store.finish_sync_run(run_id, "error", error_message=err_msg, update_last_ok=False)
                err_log = metrics_dir(wdir) / "last-error.log"
                err_log.write_text(f"{utc_now_iso()} {repo}\n{traceback.format_exc()}", encoding="utf-8")
                summary_out["errors"][repo] = err_msg
                print(f"[error] {repo}: {err_msg}", file=sys.stderr, flush=True)

        # Totals over all repos. Counts include AI and human reviewer comments.
        totals: Dict[str, Any] = {"comments_scope": "AI and human reviewer comments"}
        for field in ("comments_newly_labeled_split", "comments_total_scored_split"):
            agg = {"total": 0, "ai": 0, "human": 0, "ai_by_reviewer": {}}
            for r_out in summary_out["repos"].values():
                part = r_out.get(field) if isinstance(r_out, dict) else None
                if not part:
                    continue
                for k in ("total", "ai", "human"):
                    agg[k] += int(part.get(k, 0))
                for rk, v in (part.get("ai_by_reviewer") or {}).items():
                    agg["ai_by_reviewer"][rk] = agg["ai_by_reviewer"].get(rk, 0) + int(v)
            totals[field] = agg
        summary_out["totals"] = totals

        outputs = render_dashboard_and_csv(wdir, store, cfg)
        summary_out["outputs"] = {k: str(v) for k, v in outputs.items()}

    return summary_out


def cmd_sync(args: argparse.Namespace) -> int:
    wdir = str(Path(args.work_dir).expanduser().resolve())
    res = _run_sync(
        wdir,
        days=args.days,
        range_start=args.start,
        range_end=args.end,
        skip_llm=args.skip_llm,
        skip_git=args.skip_git,
        incremental=args.incremental,
        chunk_days=args.chunk_days,
        parallel=args.parallel,
        advance_cursor=True,
    )
    print(json.dumps(res, indent=2))
    return 1 if res.get("errors") else 0


def cmd_extend_range(args: argparse.Namespace) -> int:
    """Fetch only the missing earlier period back to `--days` days ago, computed per repository."""
    wdir = str(Path(args.work_dir).expanduser().resolve())
    cfg = load_config(wdir)
    repos = cfg.get("repos") or []
    if not repos:
        raise RuntimeError("No repositories configured in config.json.")
    target_start = _iso_days_ago(args.days)
    now_iso = _iso_now()
    repo_ranges: Dict[str, Tuple[str, str]] = {}
    with MetricsStore(wdir) as store:
        for r in repos:
            min_m, _ = store.date_coverage(r)
            if not min_m:
                repo_ranges[r] = (target_start, now_iso)
            elif min_m > target_start:
                repo_ranges[r] = (target_start, min_m)

    if not repo_ranges:
        print(json.dumps({"ok": True, "message": "Requested range is already cached locally for all repos."}))
        return 0
    res = _run_sync(
        wdir,
        range_start=target_start,
        range_end=now_iso,
        skip_llm=args.skip_llm,
        skip_git=args.skip_git,
        chunk_days=args.chunk_days,
        parallel=args.parallel,
        advance_cursor=False,
        repo_ranges=repo_ranges,
    )
    print(json.dumps(res, indent=2))
    return 1 if res.get("errors") else 0


def cmd_render(args: argparse.Namespace) -> int:
    wdir = str(Path(args.work_dir).expanduser().resolve())
    cfg = load_config(wdir)
    repo_filter = None
    if args.repo:
        repo_filter, _ = normalize_repo_path(args.repo)
    with MetricsStore(wdir) as store:
        outputs = render_dashboard_and_csv(wdir, store, cfg, repo=repo_filter, period_mode=args.period)
    print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2))
    return 0


def cmd_delete_all_data(args: argparse.Namespace) -> int:
    if not args.confirm:
        print(json.dumps({"ok": False, "error": "Pass --confirm to delete local .review-metrics/ and repos/."}))
        return 2
    wdir = Path(args.work_dir).expanduser().resolve()
    removed: List[str] = []
    for sub in (wdir / ".review-metrics", wdir / "repos"):
        if sub.exists():
            shutil.rmtree(sub)
            removed.append(str(sub))
    print(json.dumps({"ok": True, "removed": removed}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sync.py", description="AI Review Usefulness local sync & dashboard CLI")
    p.add_argument("--work-dir", required=True, help="Local working folder outside any Git repo (contains .review-metrics/ and repos/)")
    sub = p.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize or update .review-metrics/config.json")
    p_init.add_argument("--host", choices=["github", "gitlab"])
    p_init.add_argument("--base-url", default="")
    p_init.add_argument("--repos", default="", help="Comma-separated repo paths or full GitHub/GitLab URLs")
    p_init.add_argument("--llm-engine", choices=["claude", "codex", "pi", "opencode", "gemini", "openai_compat", "custom", "none"])
    p_init.add_argument("--llm-model", default="")
    p_init.add_argument("--llm-provider", default="")
    p_init.add_argument("--llm-base-url", default="")
    p_init.add_argument("--llm-api-key-env", default="")
    p_init.add_argument("--llm-custom-cmd", default="")
    p_init.set_defaults(func=cmd_init)

    p_cfg = sub.add_parser("config", help="View or safely edit .review-metrics/config.json")
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)
    cfg_sub.add_parser("show", help="Print current config.json")
    p_cfg_set = cfg_sub.add_parser("set", help="Set a dot-path key (value parsed as JSON if valid, else string)")
    p_cfg_set.add_argument("key")
    p_cfg_set.add_argument("value")
    p_cfg_repos = cfg_sub.add_parser("set-repos", help="Replace configured repositories (accepts URLs or org/repo)")
    p_cfg_repos.add_argument("repos")
    p_cfg_ai = cfg_sub.add_parser("add-ai-reviewer", help="Add or update an AI reviewer entry")
    p_cfg_ai.add_argument("--key", required=True)
    p_cfg_ai.add_argument("--label", default="")
    p_cfg_ai.add_argument("--marker", default="")
    p_cfg_ai.add_argument("--author", default="")
    p_cfg_ai.add_argument("--extra-condition", default="inline_only")
    p_cfg_ai.add_argument("--skip-markers", default="")
    p_cfg_bot = cfg_sub.add_parser("add-bot", help="Add a non-review plain bot account")
    p_cfg_bot.add_argument("account")
    p_cfg_aiauth = cfg_sub.add_parser("add-ai-author", help="Add an AI coding agent PR author account")
    p_cfg_aiauth.add_argument("account")
    p_cfg.set_defaults(func=cmd_config)

    p_rm = sub.add_parser("remove-repo", help="Remove a repository from config and delete its cached data")
    p_rm.add_argument("--repo", required=True, help="Repo path or URL to remove")
    p_rm.set_defaults(func=cmd_remove_repo)

    p_status = sub.add_parser("status", help="Show local cache status and last sync run")
    p_status.set_defaults(func=cmd_status)

    p_disc = sub.add_parser("discover", help="Auto-detect bots, AI markers, exclusions, base branches, and ready-to-paste config")
    p_disc.add_argument("--repo", default="")
    p_disc.set_defaults(func=cmd_discover)

    p_est = sub.add_parser("estimate-cost", help="Estimate pending LLM calls and token cost for scored working-PR comments")
    p_est.set_defaults(func=cmd_estimate_cost)

    p_sync = sub.add_parser("sync", help="Fetch PRs, update partial clones, label working-PR comments, render dashboard")
    p_sync.add_argument("--days", type=int, default=None)
    p_sync.add_argument("--start", default=None)
    p_sync.add_argument("--end", default=None)
    p_sync.add_argument("--incremental", action="store_true")
    p_sync.add_argument("--skip-llm", action="store_true")
    p_sync.add_argument("--skip-git", action="store_true")
    p_sync.add_argument("--chunk-days", type=int, default=7, help="Split fetch into N-day chunks (default 7; 0 disables)")
    p_sync.add_argument("--parallel", type=int, default=3, help="Number of parallel fetch workers (default 3)")
    p_sync.set_defaults(func=cmd_sync)

    p_ext = sub.add_parser("extend-range", help="Extend cached history back to --days ago (missing period only)")
    p_ext.add_argument("--days", type=int, required=True)
    p_ext.add_argument("--skip-llm", action="store_true")
    p_ext.add_argument("--skip-git", action="store_true")
    p_ext.add_argument("--chunk-days", type=int, default=7)
    p_ext.add_argument("--parallel", type=int, default=3)
    p_ext.set_defaults(func=cmd_extend_range)

    for cmd_name in ("render", "dashboard"):
        p_ren = sub.add_parser(cmd_name, help="Re-render HTML dashboard and CSVs from local cache without syncing")
        p_ren.add_argument("--repo", default="", help="Optional single repo filter")
        p_ren.add_argument("--period", default="auto", choices=["auto", "day", "week", "month"])
        p_ren.set_defaults(func=cmd_render)

    p_del = sub.add_parser("delete-all-data", help="Remove .review-metrics/ and repos/ from --work-dir")
    p_del.add_argument("--confirm", action="store_true")
    p_del.set_defaults(func=cmd_delete_all_data)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
