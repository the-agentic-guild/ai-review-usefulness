import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from scripts.dashboard import render_dashboard_and_csv
from scripts.discover import discover_settings
from scripts.git_ops import check_git_fix
from scripts.storage import MetricsStore, default_config, load_config, normalize_repo_path, save_config, validate_config
from scripts.sync import main as sync_main


class TestSkillImprovements(unittest.TestCase):
    def test_malformed_ai_reviewers_raises_clear_error(self):
        cfg = default_config()
        cfg["reviewers"]["ai_reviewers"] = ["ai-reviewer[bot]"]
        with self.assertRaises(ValueError) as ctx:
            validate_config(cfg)
        self.assertIn("ai_reviewers[0]", str(ctx.exception))
        self.assertIn("scored_marker", str(ctx.exception))

    def test_normalize_repo_path_accepts_urls_and_slugs(self):
        self.assertEqual(normalize_repo_path("https://github.com/org/repo"), ("org/repo", "https://github.com"))
        self.assertEqual(normalize_repo_path("https://github.com/org/repo.git/"), ("org/repo", "https://github.com"))
        self.assertEqual(normalize_repo_path("git@github.com:org/repo.git"), ("org/repo", "https://github.com"))
        self.assertEqual(normalize_repo_path("org/repo"), ("org/repo", None))

    def test_init_rejects_review_metrics_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_dir = str(Path(tmp) / ".review-metrics")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sync_main(["--work-dir", bad_dir, "init", "--host", "github", "--repos", "org/repo"])
            self.assertEqual(rc, 2)
            self.assertIn("data subfolder", buf.getvalue())

    def test_config_cli_and_repo_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Init with repo A via full URL
            with redirect_stdout(io.StringIO()):
                rc = sync_main([
                    "--work-dir", tmp, "init",
                    "--host", "github",
                    "--repos", "https://github.com/org/repo-a",
                    "--llm-engine", "none",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(load_config(tmp)["repos"], ["org/repo-a"])

            # Add AI reviewer, plain bot, AI author via CLI
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    sync_main([
                        "--work-dir", tmp, "config", "add-ai-reviewer",
                        "--key", "ai_reviewer", "--label", "AI Reviewer",
                        "--author", "ai-reviewer[bot]", "--extra-condition", "inline_only",
                    ]),
                    0,
                )
                self.assertEqual(sync_main(["--work-dir", tmp, "config", "add-bot", "ci-bot[bot]"]), 0)
                self.assertEqual(sync_main(["--work-dir", tmp, "config", "add-ai-author", "coding-agent[bot]"]), 0)

            cfg = load_config(tmp)
            self.assertEqual(cfg["reviewers"]["ai_reviewers"][0]["key"], "ai_reviewer")
            self.assertIn("ci-bot[bot]", cfg["reviewers"]["bot_accounts"])
            self.assertIn("coding-agent[bot]", cfg["reviewers"]["ai_author_accounts"])

            # Seed PRs for repo-a and repo-b
            with MetricsStore(tmp) as store:
                for repo_name, num in (("org/repo-a", 1), ("org/repo-b", 2)):
                    store.upsert_pull_request({
                        "repo": repo_name, "pr_number": num, "host_type": "github",
                        "title": f"Feature {num}", "author": "alice",
                        "source_branch": "feat", "target_branch": "release-1.0",
                        "created_at": "2026-11-01T10:00:00Z", "merged_at": "2026-11-01T12:00:00Z",
                        "additions": 20, "deletions": 5, "changed_files": ["src/a.py"],
                    })

            # Switch config to repo-b only and render: repo-a must NOT leak into dashboard or CSV!
            with redirect_stdout(io.StringIO()):
                self.assertEqual(sync_main(["--work-dir", tmp, "config", "set-repos", "org/repo-b"]), 0)
                self.assertEqual(sync_main(["--work-dir", tmp, "render"]), 0)

            csv_text = (Path(tmp) / ".review-metrics" / "working_prs.csv").read_text(encoding="utf-8")
            self.assertIn("org/repo-b", csv_text)
            self.assertNotIn("org/repo-a", csv_text)

            # remove-repo deletes repo-a completely from SQLite
            with redirect_stdout(io.StringIO()):
                self.assertEqual(sync_main(["--work-dir", tmp, "remove-repo", "--repo", "org/repo-a"]), 0)
            with MetricsStore(tmp) as store:
                self.assertEqual(store.list_cached_repos(), ["org/repo-b"])

    def test_git_timeout_degrades_gracefully_and_skip_git_runs_no_git(self):
        pr = {
            "head_sha": "sha2",
            "merged_at": "2026-11-10T12:00:00Z",
            "commits": [{"sha": "sha2", "title": "fix", "committed_at": "2026-11-10T11:00:00Z"}],
            "versions": [{"version_id": "1", "head_sha": "sha1", "created_at": "2026-11-10T09:00:00Z"}],
        }
        comment = {"created_at": "2026-11-10T10:00:00Z", "file_path": "a.py", "line_number": 5, "commit_sha": "sha1"}

        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp)
            with mock.patch("scripts.git_ops.subprocess.run", side_effect=subprocess.TimeoutExpired(["git"], 15)):
                res = check_git_fix(fake_repo, pr, comment)
            self.assertFalse(res.git_basis)
            self.assertFalse(res.git_fix)  # weak fallback must not fabricate git_fix=True
            self.assertTrue(res.reason.startswith("git_timeout_"))

            # repo_dir=None (--skip-git) must not invoke subprocess.run at all
            with mock.patch("scripts.git_ops.subprocess.run", side_effect=AssertionError("git should not run")):
                res_skip = check_git_fix(None, pr, comment)
            self.assertFalse(res_skip.git_basis)

    def test_discover_exclusions_warning_and_known_bots(self):
        with tempfile.TemporaryDirectory() as tmp:
            with MetricsStore(tmp) as store:
                # 2 excluded, 1 working -> 66.7% excluded -> triggers >30% warning
                for i, (branch, reason) in enumerate([("backport/1", "backport_branch"), ("backport/2", "backport_branch"), ("release-1.14", None)], 1):
                    store.upsert_pull_request({
                        "repo": "org/r", "pr_number": i, "host_type": "github",
                        "title": f"PR {i}", "author": "alice", "source_branch": "b", "target_branch": branch,
                        "created_at": "2026-11-01T10:00:00Z", "merged_at": "2026-11-01T12:00:00Z",
                        "excluded_reason": reason,
                    })
                store.replace_discussions("org/r", 3, [
                    {
                        "thread_id": "t1", "note_id": "n1", "author": "ai-reviewer[bot]",
                        "body": "<!-- ai-review --> Fix null check", "created_at": "2026-11-01T11:00:00Z",
                        "is_inline": True, "is_reply": False, "resolvable": True,
                    },
                    {
                        "thread_id": "t2", "note_id": "n2", "author": "socket-security[bot]",
                        "body": "Dependency overview", "created_at": "2026-11-01T11:01:00Z",
                        "is_inline": False, "is_reply": False, "resolvable": False,
                    },
                ])
                disc = discover_settings(store, "org/r")
            self.assertEqual(disc["exclusion_breakdown"], {"backport_branch": 2})
            self.assertTrue(any("excluded" in w for w in disc["warnings"]))
            ai_keys = [x["key"] for x in disc["ready_to_paste_config"]["ai_reviewers"]]
            self.assertIn("ai_reviewer", ai_keys)
            ai_entry = next(x for x in disc["ready_to_paste_config"]["ai_reviewers"] if x["key"] == "ai_reviewer")
            self.assertEqual(ai_entry["author"], "ai-reviewer[bot]")
            self.assertEqual(ai_entry["scored_marker"], "<!-- ai-review -->")
            self.assertIn("socket-security[bot]", disc["ready_to_paste_config"]["bot_accounts"])


if __name__ == "__main__":
    unittest.main()
