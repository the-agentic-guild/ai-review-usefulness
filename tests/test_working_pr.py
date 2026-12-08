import unittest

from scripts.storage import default_config
from scripts.working_pr import classify_working_pr


class TestWorkingPRFilter(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()["working_pr_filter"]

    def test_working_feature_pr_is_included(self):
        pr = {
            "title": "Add retry logic to payment webhook",
            "author": "alice",
            "source_branch": "feat/webhook-retry",
            "target_branch": "main",
            "labels": ["backend"],
            "changed_files": ["src/payments/webhook.py", "tests/test_webhook.py"],
        }
        self.assertIsNone(classify_working_pr(pr, self.cfg))

    def test_backport_branch_excluded_and_release_branch_included(self):
        bp = {
            "title": "Fix null pointer in parser",
            "author": "alice",
            "source_branch": "fix-123",
            "target_branch": "backport/2.4",
            "labels": [],
            "changed_files": ["src/parser.py"],
        }
        self.assertEqual(classify_working_pr(bp, self.cfg), "backport_branch")

        # Feature PRs targeting release-* branches are included as working PRs
        rel = {
            "title": "Add streaming retry support",
            "author": "alice",
            "source_branch": "feat/streaming-retry",
            "target_branch": "release-1.14.0",
            "labels": [],
            "changed_files": ["src/stream.py"],
        }
        self.assertIsNone(classify_working_pr(rel, self.cfg))

    def test_dependency_bot_excluded(self):
        pr = {
            "title": "Update requests to 2.32.0",
            "author": "dependabot[bot]",
            "source_branch": "dependabot/pip/requests-2.32.0",
            "target_branch": "main",
            "labels": [],
            "changed_files": ["requirements.txt"],
        }
        self.assertEqual(classify_working_pr(pr, self.cfg), "maintenance_bot")

    def test_non_maintenance_bot_pr_stays_included(self):
        pr = {
            "title": "Implement OAuth token refresh",
            "author": "codegen-bot",
            "source_branch": "feat/oauth-refresh",
            "target_branch": "main",
            "labels": [],
            "changed_files": ["src/auth/oauth.py"],
        }
        self.assertIsNone(classify_working_pr(pr, self.cfg))

    def test_ai_agent_author_stays_included_even_if_named_like_bot(self):
        pr = {
            "title": "Refactor billing tax calculation",
            "author": "renovate",  # explicitly listed as AI author
            "source_branch": "feat/tax",
            "target_branch": "main",
            "labels": [],
            "changed_files": ["src/billing/tax.py"],
        }
        self.assertIsNone(classify_working_pr(pr, self.cfg, ai_author_accounts=["renovate"]))

    def test_version_bump_and_release_titles_excluded(self):
        for title in (
            "Bump axios from 1.6.0 to 1.7.0",
            "chore(deps): upgrade vite",
            "chore(ci): bump slackapi/slack-github-action from 1.27.1 to 4.0.0",
            "chore(opencode-plugin): bump @opencode/plugin from 2.0.8 to 2.2.5",
            "Release v2.1.0",
            "Merge branch 'main' into staging",
            "Sync fork",
            "[Backport] Fix crash",
        ):
            pr = {
                "title": title,
                "author": "alice",
                "source_branch": "maint",
                "target_branch": "main",
                "labels": [],
                "changed_files": ["src/app.ts"],
            }
            self.assertEqual(classify_working_pr(pr, self.cfg), "maintenance_title", msg=title)

    def test_lockfile_only_excluded_but_mixed_included(self):
        lock_only = {
            "title": "Refresh lockfiles",
            "author": "alice",
            "source_branch": "chore/locks",
            "target_branch": "main",
            "labels": [],
            "changed_files": ["package-lock.json", "CHANGELOG.md"],
        }
        self.assertEqual(classify_working_pr(lock_only, self.cfg), "lockfile_or_version_only")

        mixed = dict(lock_only, changed_files=["package-lock.json", "src/index.ts"])
        self.assertIsNone(classify_working_pr(mixed, self.cfg))

    def test_revert_pr_excluded(self):
        pr = {
            "title": "Revert \"Add caching layer\" (reverts !42)",
            "author": "bob",
            "source_branch": "revert-42",
            "target_branch": "main",
            "labels": [],
            "changed_files": ["src/cache.py"],
        }
        self.assertEqual(classify_working_pr(pr, self.cfg), "revert_pr")

    def test_exclude_label(self):
        pr = {
            "title": "Routine config sync",
            "author": "bob",
            "source_branch": "sync",
            "target_branch": "main",
            "labels": ["Maintenance"],
            "changed_files": ["src/cfg.py"],
        }
        self.assertEqual(classify_working_pr(pr, self.cfg), "exclude_label:maintenance")


if __name__ == "__main__":
    unittest.main()
