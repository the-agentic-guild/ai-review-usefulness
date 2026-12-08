"""Regression tests for labeling fingerprints, stale purging, cursors, HTTP 403/404, CSV safety, and scheduling."""

import csv
import io
import json
import tempfile
import unittest
import urllib.error
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

from scripts.dashboard import build_dashboard_payload, render_dashboard_and_csv
from scripts.git_ops import check_git_fix
from scripts.hosts.common import HostAPIError, http_get_json
from scripts.hosts.github import GitHubCollector
from scripts.label import compute_label_fingerprint, label_pr_comments_with_stats
from scripts.llm import LLMRunner, estimate_llm_cost
from scripts.metrics import detect_reverted_pr_numbers, enrich_working_prs
from scripts.schedule import build_cron_line, build_launchd_plist
from scripts.storage import MetricsStore, default_config, save_config
from scripts.sync import _run_sync, _sync_chunk_with_split, main as sync_main
from scripts.working_pr import classify_working_pr


class _FakeLLM(LLMRunner):
    def __init__(self, responses, fail_once=False):
        super().__init__({"engine": "claude", "model": "haiku"})
        self._responses = responses
        self._fail_once = fail_once
        self.calls = 0

    def preflight(self):
        return True, "ok"

    def call_raw(self, prompt: str) -> str:
        self.calls += 1
        if self._fail_once and self.calls == 1:
            raise RuntimeError("transient 429 rate limit")
        return json.dumps(self._responses)


class TestReviewRegressions(unittest.TestCase):
    def test_step5_to_step6_fingerprint_relabels_after_config_and_mode_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/demo"]
            cfg["llm"] = {"engine": "claude", "model": "haiku"}
            save_config(tmp, cfg)

            with MetricsStore(tmp) as store:
                store.upsert_pull_request({
                    "repo": "org/demo", "pr_number": 1, "host_type": "github",
                    "title": "Add endpoint", "author": "alice",
                    "source_branch": "feat", "target_branch": "main",
                    "created_at": "2026-11-01T10:00:00Z", "merged_at": "2026-11-01T12:00:00Z",
                    "head_sha": "abc123", "commits": [{"sha": "c2", "committed_at": "2026-11-01T11:00:00Z"}],
                })
                store.replace_discussions("org/demo", 1, [
                    {
                        "thread_id": "t1", "note_id": "n1", "author": "ai-reviewer[bot]",
                        "body": "Please guard null input", "created_at": "2026-11-01T10:10:00Z",
                        "is_inline": True, "file_path": "app.py", "line_number": 10,
                    },
                    {
                        "thread_id": "t1", "note_id": "n2", "author": "alice",
                        "body": "Let me look at the follow-up.", "created_at": "2026-11-01T10:20:00Z",
                        "is_inline": True, "is_reply": True,
                    },
                ])

                # Step 5: --skip-git --skip-llm before configuring AI reviewer
                pr = store.list_pull_requests(repo="org/demo")[0]
                notes = store.list_discussions("org/demo", 1)
                labeled1, skipped1, scored1, fails1 = label_pr_comments_with_stats(
                    pr, notes, cfg, repo_dir=None, llm=None, store=store
                )
                self.assertEqual(scored1, 0)  # bot not configured yet -> ignored as plain bot

                # Configure AI reviewer
                cfg["reviewers"]["ai_reviewers"] = [
                    {"key": "ai_rev", "label": "AI Reviewer", "author": "ai-reviewer[bot]", "extra_condition": "inline_only"}
                ]
                save_config(tmp, cfg)

                # Step 5 re-run rules-only (skip-git, skip-llm)
                labeled2, skipped2, scored2, _ = label_pr_comments_with_stats(
                    pr, notes, cfg, repo_dir=None, llm=None, store=store
                )
                self.assertEqual(len(labeled2), 1)
                self.assertEqual(labeled2[0]["reviewer_key"], "ai_rev")

                # Step 6: estimate-cost MUST see pending_to_label=1 because fingerprint differs for full run (git+LLM)
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = sync_main(["--work-dir", tmp, "estimate-cost"])
                self.assertEqual(rc, 0)
                est = json.loads(buf.getvalue())
                self.assertEqual(est["pending_to_label"], 1)
                self.assertEqual(est["already_labeled"], 0)

                # Step 6: full labeling with LLM invalidates rules-only cache and re-labels
                fake_llm = _FakeLLM([{"id": "org/demo#1:n1", "answer": "confirms_and_fixed", "quote": "Let me look at the follow-up."}])
                labeled3, skipped3, scored3, fails3 = label_pr_comments_with_stats(
                    pr, notes, cfg, repo_dir=None, llm=fake_llm, store=store
                )
                self.assertEqual(len(labeled3), 1)
                self.assertEqual(skipped3, 0)
                self.assertEqual(fails3, 0)
                self.assertEqual(labeled3[0]["reply_source"], "llm")

    def test_stale_labels_purged_and_filtered_after_add_bot(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/demo"]
            with MetricsStore(tmp) as store:
                store.upsert_pull_request({
                    "repo": "org/demo", "pr_number": 2, "host_type": "github",
                    "title": "Fix bug", "author": "alice",
                    "created_at": "2026-11-01T10:00:00Z", "merged_at": "2026-11-01T12:00:00Z",
                })
                store.replace_discussions("org/demo", 2, [
                    {
                        "thread_id": "t1", "note_id": "n1", "author": "noisy-helper",
                        "body": "Check formatting", "created_at": "2026-11-01T10:10:00Z", "is_inline": True,
                    }
                ])
                pr = store.list_pull_requests(repo="org/demo")[0]
                notes = store.list_discussions("org/demo", 2)
                labeled, _, _, _ = label_pr_comments_with_stats(pr, notes, cfg, None, None, store=store)
                self.assertEqual(len(labeled), 1)

                # Mark noisy-helper as a plain bot
                cfg["reviewers"]["bot_accounts"].append("noisy-helper")

                # Even before relabeling, dashboard payload filters out stale labels
                payload, _ = build_dashboard_payload(store, cfg)
                self.assertEqual(payload["summary"]["counts"]["scored_comments"], 0)

                # Relabeling deletes the stale row from SQLite
                label_pr_comments_with_stats(pr, notes, cfg, None, None, store=store)
                self.assertEqual(len(store.list_comment_labels(repo="org/demo")), 0)

    def test_weak_git_fallback_never_fabricates_git_fix_true(self):
        pr = {
            "commits": [{"sha": "c2", "committed_at": "2026-11-02T10:00:00Z"}],
            "head_sha": "c2",
            "merged_at": "2026-11-02T12:00:00Z",
        }
        note = {"created_at": "2026-11-01T10:00:00Z", "file_path": "a.py", "line_number": 5}
        res = check_git_fix(repo_dir=None, pr=pr, comment=note)
        self.assertFalse(res.git_basis)
        self.assertFalse(res.git_fix)

    def test_llm_failure_not_persisted_and_retried_next_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/demo"]
            with MetricsStore(tmp) as store:
                store.upsert_pull_request({
                    "repo": "org/demo", "pr_number": 3, "host_type": "github",
                    "title": "Feature", "author": "alice",
                    "created_at": "2026-11-01T10:00:00Z", "merged_at": "2026-11-01T12:00:00Z",
                })
                store.replace_discussions("org/demo", 3, [
                    {"thread_id": "t1", "note_id": "n1", "author": "bob", "body": "Fix null check", "created_at": "2026-11-01T10:05:00Z", "is_inline": True},
                    {"thread_id": "t1", "note_id": "n2", "author": "alice", "body": "See my follow-up.", "created_at": "2026-11-01T10:10:00Z", "is_reply": True},
                ])
                pr = store.list_pull_requests(repo="org/demo")[0]
                notes = store.list_discussions("org/demo", 3)

                flaky = _FakeLLM([{"id": "org/demo#3:n1", "answer": "says_fixed", "quote": "See my follow-up"}], fail_once=True)
                labeled1, _, _, fails1 = label_pr_comments_with_stats(pr, notes, cfg, None, flaky, store=store)
                self.assertEqual(len(labeled1), 0)
                self.assertEqual(fails1, 1)
                self.assertIsNone(store.get_comment_label("org/demo", 3, "n1"))

                # Retry succeeds and persists
                labeled2, _, _, fails2 = label_pr_comments_with_stats(pr, notes, cfg, None, flaky, store=store)
                self.assertEqual(len(labeled2), 1)
                self.assertEqual(fails2, 0)
                self.assertEqual(labeled2[0]["reply_source"], "llm")

    def test_estimate_llm_cost_zero_items_has_consistent_keys(self):
        res = estimate_llm_cost(0, 0)
        for key in ("items", "reply_items", "diff_items", "batches", "est_input_tokens", "est_output_tokens", "est_usd_reference"):
            self.assertIn(key, res)
        self.assertEqual(res["est_usd_reference"], 0.0)

    def test_default_github_revert_body_and_author_only_ai_latency(self):
        cfg = default_config()
        cfg["reviewers"]["ai_reviewers"] = [
            {"key": "ai_rev", "label": "AI Reviewer", "author": "ai-reviewer[bot]", "extra_condition": "inline_only"}
        ]
        all_prs = [
            {
                "repo": "org/demo", "pr_number": 42, "title": "Add caching", "author": "alice",
                "created_at": "2026-11-01T10:00:00Z", "merged_at": "2026-11-01T12:00:00Z",
                "additions": 30, "deletions": 5, "changed_files": ["cache.py"], "commits": [],
            },
            {
                "repo": "org/demo", "pr_number": 43, "title": 'Revert "Add caching"', "author": "bob",
                "created_at": "2026-11-02T10:00:00Z", "merged_at": "2026-11-02T10:05:00Z",
                "excluded_reason": "revert_pr", "reverted_pr_numbers": [42],
            },
        ]
        reverted = detect_reverted_pr_numbers(all_prs)
        self.assertIn(42, reverted["org/demo"])

        discussions = {
            ("org/demo", 42): [
                {
                    "thread_id": "t1", "note_id": "n1", "author": "ai-reviewer[bot]",
                    "body": "Consider TTL", "created_at": "2026-11-01T10:04:00Z", "is_inline": True,
                }
            ]
        }
        working, excluded = enrich_working_prs(all_prs, discussions, {}, cfg)
        self.assertEqual(len(working), 1)
        self.assertEqual(len(excluded), 1)
        self.assertTrue(working[0]["reverted"])
        self.assertAlmostEqual(working[0]["ai_review_latency_min"], 4.0, places=2)

    def test_http_403_rate_limit_retries_and_404_not_split(self):
        class _FakeResp:
            headers = {"Content-Type": "application/json"}
            def read(self):
                return b'{"ok": true}'
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        err_403_rl = urllib.error.HTTPError(
            "https://api.github.com/test", 403, "Forbidden",
            {"X-RateLimit-Remaining": "0", "Retry-After": "1"}, io.BytesIO(b"rate limit")
        )
        with mock.patch("urllib.request.urlopen", side_effect=[err_403_rl, _FakeResp()]), mock.patch("time.sleep"):
            data, _ = http_get_json("https://api.github.com/test", {}, max_retries=2)
            self.assertEqual(data, {"ok": True})

        # Non-retryable 404 must NOT split chunks recursively
        class _FailCollector:
            calls = 0
            def sync_repo(self, **kwargs):
                self.calls += 1
                raise HostAPIError("HTTP 404 Not Found", status_code=404, retryable=False)

        with tempfile.TemporaryDirectory() as tmp:
            col = _FailCollector()
            with self.assertRaises(HostAPIError):
                _sync_chunk_with_split(
                    tmp, col, "org/missing", default_config(),
                    "2026-10-01T00:00:00Z", "2026-10-15T00:00:00Z", None
                )
            self.assertEqual(col.calls, 1)

    def test_csv_formula_injection_escaped(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/demo"]
            with MetricsStore(tmp) as store:
                store.upsert_pull_request({
                    "repo": "org/demo", "pr_number": 10, "host_type": "github",
                    "title": '=HYPERLINK("http://evil.example","click")', "author": "+attacker",
                    "created_at": "2026-11-01T10:00:00Z", "merged_at": "2026-11-01T12:00:00Z",
                })
                outputs = render_dashboard_and_csv(tmp, store, cfg)
                with outputs["prs_csv"].open("r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(rows[0]["title"], '\'=HYPERLINK("http://evil.example","click")')
                self.assertEqual(rows[0]["author"], "'+attacker")

    def test_schedule_xml_escaping_and_shell_quoting(self):
        skill_root = Path("/tmp/my skills & tools/<dir>")
        work_dir = Path("/tmp/review data & metrics")
        plist_xml = build_launchd_plist(skill_root, work_dir, hour=9, minute=15)
        # Must parse as valid XML
        root = ET.fromstring(plist_xml)
        self.assertEqual(root.tag, "plist")
        cron = build_cron_line(skill_root, work_dir, hour=9, minute=15)
        self.assertIn("'/tmp/my skills & tools/<dir>'", cron)
        self.assertIn("'/tmp/review data & metrics'", cron)

    def test_upgrade_feature_title_stays_working_pr(self):
        cfg = default_config()["working_pr_filter"]
        pr = {
            "title": "Upgrade auth flow to OAuth2",
            "author": "alice",
            "source_branch": "feat/oauth2",
            "target_branch": "main",
            "changed_files": ["src/auth.py"],
            "labels": [],
        }
        self.assertIsNone(classify_working_pr(pr, cfg))

    def test_per_repo_cursor_and_multi_repo_error_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/bad", "org/good"]
            cfg["llm"] = {"engine": "none"}
            save_config(tmp, cfg)

            class _MixedCollector:
                def sync_repo(self, store, repo_path, cfg, range_start, range_end, updated_after=None, checkpoint_key=None):
                    if repo_path == "org/bad":
                        raise HostAPIError("HTTP 404 Not Found", status_code=404, retryable=False)
                    store.upsert_pull_request({
                        "repo": repo_path, "pr_number": 1, "host_type": "github",
                        "title": "Good PR", "author": "alice",
                        "created_at": "2026-11-01T10:00:00Z", "merged_at": "2026-11-01T12:00:00Z",
                    })
                    return 1, []
                def clone_url(self, repo):
                    return f"https://example.com/{repo}.git"
                def get_latest_merged_at(self, repo):
                    return None

            with mock.patch("scripts.sync._make_collector", return_value=_MixedCollector()):
                res = _run_sync(tmp, days=7, skip_git=True, skip_llm=True, advance_cursor=False)
                self.assertIn("org/bad", res["errors"])
                self.assertIn("org/good", res["repos"])
                self.assertTrue(Path(res["outputs"]["html"]).exists())
                # Because skip_git=True / advance_cursor=False, per-repo cursor must NOT be set
                with MetricsStore(tmp) as store:
                    self.assertIsNone(store.get_repo_sync_cursor("org/good"))

    def test_incremental_sync_new_repo_gets_full_fetch_not_global_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/existing", "org/newly-added"]
            cfg["llm"] = {"engine": "none"}
            save_config(tmp, cfg)
            with MetricsStore(tmp) as store:
                store.set_meta("last_successful_sync", "2026-11-18T12:00:00Z")
                store.set_repo_sync_cursor("org/existing", "2026-11-17T08:00:00Z")

            seen_cursors = {}

            class _CursorCollector:
                def sync_repo(self, store, repo_path, cfg, range_start, range_end, updated_after=None, checkpoint_key=None):
                    seen_cursors[repo_path] = updated_after
                    return 0, []
                def clone_url(self, repo):
                    return f"https://example.com/{repo}.git"
                def get_latest_merged_at(self, repo):
                    return None

            with mock.patch("scripts.sync._make_collector", return_value=_CursorCollector()):
                _run_sync(tmp, days=42, skip_git=True, skip_llm=True, incremental=True)
            self.assertEqual(seen_cursors["org/existing"], "2026-11-17T08:00:00Z")
            self.assertIsNone(seen_cursors["org/newly-added"])

    def test_extend_range_computes_missing_window_per_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/early", "org/recent", "org/empty"]
            cfg["llm"] = {"engine": "none"}
            save_config(tmp, cfg)
            with MetricsStore(tmp) as store:
                store.upsert_pull_request({
                    "repo": "org/early", "pr_number": 1, "host_type": "github",
                    "title": "Old", "author": "a",
                    "created_at": "2020-01-01T00:00:00Z", "merged_at": "2020-01-01T00:00:00Z",
                })
                store.upsert_pull_request({
                    "repo": "org/recent", "pr_number": 1, "host_type": "github",
                    "title": "Recent", "author": "a",
                    "created_at": "2026-11-10T00:00:00Z", "merged_at": "2026-11-10T00:00:00Z",
                })

            seen_ranges = {}

            class _RangeCollector:
                def sync_repo(self, store, repo_path, cfg, range_start, range_end, updated_after=None, checkpoint_key=None):
                    seen_ranges[repo_path] = (range_start, range_end)
                    return 0, []
                def clone_url(self, repo):
                    return f"https://example.com/{repo}.git"
                def get_latest_merged_at(self, repo):
                    return None

            buf = io.StringIO()
            with mock.patch("scripts.sync._make_collector", return_value=_RangeCollector()), mock.patch("sys.stdout", buf):
                rc = sync_main(["--work-dir", tmp, "extend-range", "--days", "90", "--skip-git", "--skip-llm", "--chunk-days", "0"])
            self.assertEqual(rc, 0)
            self.assertNotIn("org/early", seen_ranges)  # already covered back to 2020
            self.assertIn("org/recent", seen_ranges)
            self.assertEqual(seen_ranges["org/recent"][1], "2026-11-10T00:00:00Z")
            self.assertIn("org/empty", seen_ranges)
            self.assertNotEqual(seen_ranges["org/empty"][1], "2026-11-10T00:00:00Z")

    def test_github_pagination_link_next_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/demo"]
            calls = []

            def fake_get(url, headers, **kwargs):
                calls.append(url)
                if "/pulls?state=closed" in url and "page=2" not in url:
                    return (
                        [{
                            "number": 10, "title": "PR 10", "user": {"login": "alice"},
                            "head": {"ref": "f10", "sha": "s10"}, "base": {"ref": "main", "sha": "b10"},
                            "created_at": "2026-11-05T10:00:00Z", "merged_at": "2026-11-05T12:00:00Z",
                            "updated_at": "2026-11-05T12:00:00Z", "labels": [], "body": "",
                        }],
                        {"link": '<https://api.github.com/repos/org/demo/pulls?state=closed&page=2>; rel="next"'},
                    )
                if "/pulls?state=closed" in url and "page=2" in url:
                    return (
                        [{
                            "number": 11, "title": "PR 11", "user": {"login": "bob"},
                            "head": {"ref": "f11", "sha": "s11"}, "base": {"ref": "main", "sha": "b11"},
                            "created_at": "2026-11-04T10:00:00Z", "merged_at": "2026-11-04T12:00:00Z",
                            "updated_at": "2026-11-04T12:00:00Z", "labels": [], "body": "",
                        }],
                        {},
                    )
                if "/files" in url and "page=2" not in url:
                    return (
                        [{"filename": "src/app.py", "additions": 10, "deletions": 2}],
                        {"link": '<https://api.github.com/repos/org/demo/pulls/11/files?per_page=100&page=2>; rel="next"'},
                    )
                if "/files" in url and "page=2" in url:
                    return ([{"filename": "src/util.py", "additions": 5, "deletions": 1}], {})
                return ([], {})

            with mock.patch("scripts.hosts.github.resolve_host_token", return_value=("tok", "env")), \
                 mock.patch("scripts.hosts.github.http_get_json", side_effect=fake_get):
                col = GitHubCollector()
                with MetricsStore(tmp) as store:
                    # Save a checkpoint at page 2 for the same range_start -> resume skips page 1
                    store.save_checkpoint("org/demo", {"page": 2, "range_start": "2026-11-01T00:00:00Z"})
                    fetched, _ = col.sync_repo(
                        store, "org/demo", cfg,
                        "2026-11-01T00:00:00Z", "2026-11-10T00:00:00Z",
                    )
                    self.assertEqual(fetched, 1)
                    prs = store.list_pull_requests(repo="org/demo")
                    self.assertEqual([p["pr_number"] for p in prs], [11])
                    # Verify _get_paginated followed Link: rel="next" across both file pages
                    self.assertEqual(prs[0]["changed_files"], ["src/app.py", "src/util.py"])
                    self.assertIsNone(store.load_checkpoint("org/demo"))

                # Full 2-page fetch without checkpoint follows Link: rel="next"
                calls.clear()
                with MetricsStore(tmp) as store:
                    fetched2, _ = col.sync_repo(
                        store, "org/demo", cfg,
                        "2026-11-01T00:00:00Z", "2026-11-10T00:00:00Z",
                    )
                    self.assertEqual(fetched2, 2)
                    nums = sorted(p["pr_number"] for p in store.list_pull_requests(repo="org/demo"))
                    self.assertEqual(nums, [10, 11])

    def test_checkpoint_resume_different_timestamps_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/demo"]
            cfg["llm"] = {"engine": "none"}
            save_config(tmp, cfg)

            with MetricsStore(tmp) as store:
                cp_key = "org/demo:2026-11-01..2026-11-08"
                store.save_checkpoint(cp_key, {"page": 2, "range_start": "2026-11-01T08:00:00Z"})
                self.assertTrue(store.has_checkpoint("org/demo"))

                pages_seen = []
                def fake_get(url, headers, **kwargs):
                    if "/pulls?state=closed" in url:
                        pages_seen.append(url)
                        return ([], {})
                    return ([], {})

                with mock.patch("scripts.hosts.github.resolve_host_token", return_value=("tok", "env")), \
                     mock.patch("scripts.hosts.github.http_get_json", side_effect=fake_get):
                    col = GitHubCollector()
                    # Run at a DIFFERENT timestamp on the same day -> must resume at page=2
                    col.sync_repo(
                        store, "org/demo", cfg,
                        "2026-11-01T14:30:00Z", "2026-11-08T14:30:00Z",
                        checkpoint_key=cp_key,
                    )
                self.assertTrue(any("page=2" in u for u in pages_seen))
                self.assertFalse(any("page=1" in u for u in pages_seen))

                # Save another chunk checkpoint and verify delete_repo cleans it
                store.save_checkpoint(cp_key, {"page": 3, "range_start": "2026-11-01T08:00:00Z"})
                store.delete_repo("org/demo")
                self.assertFalse(store.has_checkpoint("org/demo"))

    def test_dashboard_filters_stale_reviewer_key_and_cross_repo_revert_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/demo"]
            with MetricsStore(tmp) as store:
                store.upsert_pull_request({
                    "repo": "org/demo", "pr_number": 5, "host_type": "github",
                    "title": "Add API", "author": "alice",
                    "created_at": "2026-11-01T10:00:00Z", "merged_at": "2026-11-01T12:00:00Z",
                })
                store.replace_discussions("org/demo", 5, [{
                    "thread_id": "t1", "note_id": "n1", "author": "custom-ai",
                    "body": "Use timeout", "created_at": "2026-11-01T10:05:00Z", "is_inline": True,
                }])
                # Previously labeled as human
                store.upsert_comment_label({
                    "repo": "org/demo", "pr_number": 5, "note_id": "n1",
                    "reviewer_key": "human", "label": "U1",
                    "confirmed": True, "fixed": True, "rejected": False,
                    "git_basis": True, "git_fix": True, "stale": False, "content_hash": "h1",
                })
                # Now reconfigured as ai_reviewer without re-syncing
                cfg["reviewers"]["ai_reviewers"] = [
                    {"key": "ai_rev", "label": "AI Rev", "author": "custom-ai", "extra_condition": "inline_only"}
                ]
                payload, _ = build_dashboard_payload(store, cfg)
                # Stale "human" label must NOT leak under human
                self.assertEqual(payload["summary"]["counts"]["scored_comments"], 0)

            # Cross-repo revert ref in PR body must be ignored; same-repo ref kept
            def fake_get(url, headers, **kwargs):
                if "/pulls?state=closed" in url:
                    return (
                        [{
                            "number": 20, "title": 'Revert "something"', "user": {"login": "bob"},
                            "head": {"ref": "rev", "sha": "s20"}, "base": {"ref": "main", "sha": "b20"},
                            "created_at": "2026-11-05T10:00:00Z", "merged_at": "2026-11-05T12:00:00Z",
                            "updated_at": "2026-11-05T12:00:00Z", "labels": [],
                            "body": "Reverts other-org/other-repo#99 and Reverts org/demo#5",
                        }],
                        {},
                    )
                if "/files" in url:
                    return ([{"filename": "a.py", "additions": 1, "deletions": 1}], {})
                return ([], {})

            with mock.patch("scripts.hosts.github.resolve_host_token", return_value=("tok", "env")), \
                 mock.patch("scripts.hosts.github.http_get_json", side_effect=fake_get):
                col = GitHubCollector()
                with MetricsStore(tmp) as store:
                    col.sync_repo(store, "org/demo", cfg, "2026-11-01T00:00:00Z", "2026-11-10T00:00:00Z")
                    pr20 = [p for p in store.list_pull_requests(repo="org/demo", include_excluded=True) if p["pr_number"] == 20][0]
                    self.assertEqual(pr20["reverted_pr_numbers"], [5])


if __name__ == "__main__":
    unittest.main()
