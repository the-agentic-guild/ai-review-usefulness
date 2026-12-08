import unittest
from datetime import datetime, timezone

from scripts.metrics import (
    calc_median,
    calc_p90,
    choose_trend_period,
    classify_complexity_tier,
    compute_dashboard_summary,
    compute_reviewer_kpis,
    enrich_working_prs,
)
from scripts.storage import default_config


class TestMetricsAndKPIs(unittest.TestCase):
    def test_median_and_p90(self):
        self.assertIsNone(calc_median([]))
        self.assertEqual(calc_median([10, 2, 6]), 6.0)
        self.assertEqual(calc_median([1, 2, 3, 4]), 2.5)

        self.assertIsNone(calc_p90([]))
        self.assertEqual(calc_p90([5]), 5.0)
        # n=10 -> pos = 9 * 0.9 = 8.1 -> values[8] + 0.1 * (values[9] - values[8]) = 9 + 0.1 = 9.1
        self.assertAlmostEqual(calc_p90([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 9.1, places=6)

    def test_complexity_tiers_and_override(self):
        # Label override wins
        self.assertEqual(
            classify_complexity_tier({"title": "typo", "additions": 1, "deletions": 0, "changed_files_count": 1, "labels": ["T6"]}),
            ("T6", 11),
        )
        # T0 title match (note: bump is no longer T0)
        self.assertEqual(
            classify_complexity_tier({"title": "Fix typo in docs", "additions": 100, "deletions": 0, "changed_files_count": 4, "labels": []}),
            ("T0", 1),
        )
        # T1..T7 progression
        self.assertEqual(classify_complexity_tier({"title": "x", "additions": 20, "deletions": 5, "changed_files_count": 2, "labels": []}), ("T0", 1))
        self.assertEqual(classify_complexity_tier({"title": "x", "additions": 50, "deletions": 10, "changed_files_count": 3, "labels": []}), ("T1", 1))
        self.assertEqual(classify_complexity_tier({"title": "x", "additions": 100, "deletions": 20, "changed_files_count": 5, "labels": []}), ("T2", 2))
        self.assertEqual(classify_complexity_tier({"title": "x", "additions": 200, "deletions": 40, "changed_files_count": 8, "labels": []}), ("T3", 3))
        self.assertEqual(classify_complexity_tier({"title": "x", "additions": 350, "deletions": 50, "changed_files_count": 12, "labels": []}), ("T4", 5))
        self.assertEqual(classify_complexity_tier({"title": "Add concurrency guard", "additions": 800, "deletions": 0, "changed_files_count": 15, "labels": []}), ("T5", 8))
        self.assertEqual(classify_complexity_tier({"title": "x", "additions": 1500, "deletions": 0, "changed_files_count": 20, "labels": ["security"]}), ("T6", 11))
        self.assertEqual(classify_complexity_tier({"title": "x", "additions": 1500, "deletions": 0, "changed_files_count": 20, "labels": []}), ("T7", 13))

    def test_pilot_gate_thresholds(self):
        # Empty -> None
        self.assertIsNone(compute_reviewer_kpis([])["pilot_gate"])

        # 60% useful, 0% N2 -> PASS
        pass_comments = [
            {"label": "U1", "git_basis": True, "fixed_before_human": True},
            {"label": "U2", "git_basis": True, "fixed_before_human": False},
            {"label": "U1", "git_basis": False, "fixed_before_human": True},
            {"label": "N1", "git_basis": True, "fixed_before_human": False},
            {"label": "N1", "git_basis": False, "fixed_before_human": False},
        ]
        k = compute_reviewer_kpis(pass_comments)
        self.assertEqual(k["pilot_gate"], "PASS")
        self.assertAlmostEqual(k["useful_rate"], 0.6)
        self.assertAlmostEqual(k["useful_exact_only"], 2 / 3)
        self.assertAlmostEqual(k["checked_exactly"], 3 / 5)

        # 50% useful exact -> FAIL (must be > 50%)
        borderline = [
            {"label": "U1", "git_basis": True, "fixed_before_human": False},
            {"label": "N1", "git_basis": True, "fixed_before_human": False},
        ]
        self.assertEqual(compute_reviewer_kpis(borderline)["pilot_gate"], "FAIL")

        # 80% useful, 10% N2 exact -> FAIL (must be < 10%)
        n2_border = [{"label": "U1", "git_basis": True, "fixed_before_human": False}] * 9 + [
            {"label": "N2", "git_basis": True, "fixed_before_human": False}
        ]
        self.assertEqual(compute_reviewer_kpis(n2_border)["pilot_gate"], "FAIL")

    def test_revert_linking_from_excluded_revert_pr_and_trends(self):
        cfg = default_config()
        cfg["reviewers"]["ai_reviewers"] = [{"key": "agent_a", "label": "Agent A", "scored_marker": "<!-- a -->"}]
        cfg["reviewers"]["ai_author_accounts"] = ["coder-ai"]

        all_prs = [
            {
                "repo": "org/r",
                "pr_number": 10,
                "title": "Add billing endpoint",
                "author": "coder-ai",
                "created_at": "2026-11-01T10:00:00Z",
                "merged_at": "2026-11-01T14:00:00Z",
                "additions": 100,
                "deletions": 20,
                "changed_files_count": 3,
                "changed_files": ["modules/billing/api.py", "modules/billing/test.py", "README.md"],
                "labels": [],
                "commits": [{"sha": "c1", "title": "init", "committed_at": "2026-11-01T10:30:00Z"}],
                "excluded_reason": None,
            },
            {
                "repo": "org/r",
                "pr_number": 11,
                "title": "Revert PR #10",
                "author": "alice",
                "created_at": "2026-11-02T10:00:00Z",
                "merged_at": "2026-11-02T11:00:00Z",
                "additions": 20,
                "deletions": 100,
                "changed_files_count": 3,
                "changed_files": ["modules/billing/api.py"],
                "labels": [],
                "commits": [],
                "excluded_reason": "revert_pr",
            },
        ]
        discussions = {
            ("org/r", 10): [
                {"author": "ai-bot", "body": "<!-- a --> Check tax", "created_at": "2026-11-01T10:10:00Z"},
                {"author": "bob", "body": "LGTM", "created_at": "2026-11-01T12:00:00Z"},
            ]
        }
        labels = {
            ("org/r", 10): [
                {
                    "reviewer_key": "agent_a",
                    "label": "U1",
                    "fixed": True,
                    "git_basis": True,
                    "fixing_commit_at": "2026-11-01T10:30:00Z",
                }
            ]
        }

        working, excluded = enrich_working_prs(all_prs, discussions, labels, cfg)
        self.assertEqual(len(working), 1)
        self.assertEqual(len(excluded), 1)
        self.assertTrue(working[0]["reverted"])
        self.assertTrue(working[0]["opened_by_ai_agent"])
        self.assertTrue(working[0]["ai_review_only"])
        self.assertEqual(working[0]["module"], "modules/billing")
        self.assertAlmostEqual(working[0]["ai_review_latency_min"], 10.0)

        summary = compute_dashboard_summary(working, excluded, reviewer_order=["agent_a"])
        self.assertEqual(summary["counts"]["working_prs"], 1)
        self.assertEqual(summary["counts"]["excluded_prs"], 1)
        self.assertEqual(summary["overall"]["revert_rate"], 1.0)
        # Fewer than 10 PRs in the period -> median_cycle_time_h in trend is None
        self.assertIsNone(summary["trends"][0]["median_cycle_time_h"])

    def test_auto_trend_period(self):
        t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.assertEqual(choose_trend_period(t0, datetime(2026, 1, 20, tzinfo=timezone.utc)), "day")
        self.assertEqual(choose_trend_period(t0, datetime(2026, 4, 1, tzinfo=timezone.utc)), "week")
        self.assertEqual(choose_trend_period(t0, datetime(2027, 6, 1, tzinfo=timezone.utc)), "month")
        self.assertEqual(choose_trend_period(t0, datetime(2030, 1, 1, tzinfo=timezone.utc)), "year")


if __name__ == "__main__":
    unittest.main()
