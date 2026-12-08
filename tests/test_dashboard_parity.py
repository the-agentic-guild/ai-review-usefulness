"""Verify 100% numeric parity between Python metrics.py and JS engine in dashboard/template.html."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.dashboard import build_dashboard_payload, render_dashboard_and_csv
from scripts.storage import MetricsStore, default_config

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "template.html"
EXTERNAL_FIXTURE = Path(os.environ["ARU_PARITY_FIXTURE"]) if os.environ.get("ARU_PARITY_FIXTURE") else None


def _extract_js_engine() -> str:
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    m = re.search(r"// ENGINE_START([\s\S]*?)// ENGINE_END", html)
    if not m:
        raise AssertionError("Could not find // ENGINE_START .. // ENGINE_END in template.html")
    return m.group(1)


def _run_js_summary(prs, excluded_prs, reviewer_order, start_date, end_date, period_mode):
    engine = _extract_js_engine()
    driver = (
        engine
        + "\nconst input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
        + "const out = computeWindowSummary(input.prs, input.excluded_prs, input.reviewer_order, input.start_date, input.end_date, input.period_mode);\n"
        + "process.stdout.write(JSON.stringify(out));\n"
    )
    payload = json.dumps(
        {
            "prs": prs,
            "excluded_prs": excluded_prs,
            "reviewer_order": reviewer_order,
            "start_date": start_date,
            "end_date": end_date,
            "period_mode": period_mode,
        }
    )
    proc = subprocess.run(
        ["node", "-e", driver],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


@unittest.skipUnless(shutil.which("node"), "node is required for JS/Python parity test")
class TestDashboardParity(unittest.TestCase):
    def test_python_and_js_full_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/demo"]
            cfg["reviewers"]["ai_reviewers"] = [
                {"key": "ai_reviewer", "label": "AI Reviewer", "scored_marker": "<!-- ai -->"}
            ]
            with MetricsStore(tmp) as store:
                for i in range(1, 15):
                    day = f"2026-10-{i:02d}"
                    store.upsert_pull_request({
                        "repo": "org/demo", "pr_number": i, "host_type": "github",
                        "title": f"PR {i}", "author": "alice", "source_branch": "b", "target_branch": "main",
                        "created_at": f"{day}T08:00:00Z", "merged_at": f"{day}T{10 + (i % 10):02d}:00:00Z",
                        "additions": i * 20, "deletions": i * 5, "changed_files": ["src/a.py"],
                    })
                    is_ai = i % 2 == 0
                    store.replace_discussions("org/demo", i, [{
                        "thread_id": f"t{i}", "note_id": f"n{i}",
                        "author": "ai-reviewer[bot]" if is_ai else "bob",
                        "body": "<!-- ai --> check edge case" if is_ai else "please refactor",
                        "created_at": f"{day}T08:30:00Z", "is_inline": True,
                    }])
                    store.upsert_comment_label({
                        "repo": "org/demo", "pr_number": i, "note_id": f"n{i}",
                        "reviewer_key": "ai_reviewer" if is_ai else "human",
                        "label": "U1" if i % 3 == 0 else ("N2" if i == 1 else "U2"),
                        "confirmed": i % 3 == 0, "fixed": i != 1, "rejected": i == 1,
                        "git_basis": True, "git_fix": i != 1, "stale": False,
                        "fixing_commit_at": f"{day}T09:00:00Z",
                        "content_hash": f"h{i}",
                    })

                payload, _ = build_dashboard_payload(store, cfg, period_mode="auto")
                outputs = render_dashboard_and_csv(tmp, store, cfg)
                html_size = Path(outputs["html"]).stat().st_size
                self.assertLess(html_size, 100_000)

            py_sum = payload["summary"]
            js_sum = _run_js_summary(
                payload["prs"],
                payload["excluded_prs"],
                payload["reviewer_order"],
                None,
                None,
                "auto",
            )

            self.assertEqual(js_sum["counts"]["working_prs"], py_sum["counts"]["working_prs"])
            self.assertEqual(js_sum["counts"]["reviewed_prs"], py_sum["counts"]["reviewed_prs"])
            self.assertEqual(js_sum["counts"]["scored_comments"], py_sum["counts"]["scored_comments"])
            self.assertAlmostEqual(js_sum["overall"]["useful_rate"], py_sum["overall"]["useful_rate"], places=6)
            self.assertAlmostEqual(js_sum["overall"]["n2_share"], py_sum["overall"]["n2_share"], places=6)
            self.assertEqual(js_sum["overall"]["pilot_gate"], py_sum["overall"]["pilot_gate"])
            self.assertAlmostEqual(js_sum["overall"]["ai_useful_rate"], py_sum["overall"]["ai_useful_rate"], places=6)
            self.assertAlmostEqual(js_sum["overall"]["median_cycle_time_h"], py_sum["overall"]["median_cycle_time_h"], places=4)
            self.assertAlmostEqual(js_sum["overall"]["p90_cycle_time_h"], py_sum["overall"]["p90_cycle_time_h"], places=4)
            self.assertEqual(js_sum["trend_period"], py_sum["trend_period"])
            self.assertEqual(len(js_sum["trends"]), len(py_sum["trends"]))

            # Test monthly grouping sets partial_month on mid-month window
            js_month = _run_js_summary(
                payload["prs"], payload["excluded_prs"], payload["reviewer_order"],
                "2026-10-03", "2026-10-12", "month",
            )
            self.assertEqual(js_month["trend_period"], "month")
            self.assertTrue(js_month["trends"][0]["partial_month"])

    @unittest.skipUnless(EXTERNAL_FIXTURE and EXTERNAL_FIXTURE.exists(), "optional ARU_PARITY_FIXTURE not set")
    def test_external_fixture_trends_parity(self):
        fix = json.loads(EXTERNAL_FIXTURE.read_text(encoding="utf-8"))
        # Adapt 3-element fixture tuple [total, useful, wrong] -> 8-element engine tuple
        adapted_prs = []
        for p in fix["prs"]:
            r_new = {}
            for rk, arr in (p.get("r") or {}).items():
                tot, use, wrg = arr[0], arr[1], arr[2]
                r_new[rk] = [tot, use, 0, max(0, tot - use - wrg), wrg, tot, use, 0]
            adapted_prs.append({
                "d": p["d"], "c": p["c"], "a": None, "l": p["l"],
                "t": "T1", "f": 1, "v": 0, "g": 0, "o": 0, "h": 0, "r": r_new,
            })

        py_sum = fix["summary"]
        js_sum = _run_js_summary(
            adapted_prs, [], py_sum["reviewer_order"], None, None, "auto"
        )
        self.assertEqual(js_sum["counts"]["working_prs"], py_sum["counts"]["working_prs"])
        self.assertEqual(js_sum["counts"]["scored_comments"], py_sum["counts"]["scored_comments"])
        self.assertEqual(js_sum["trend_period"], py_sum["trend_period"])
        self.assertEqual(len(js_sum["trends"]), len(py_sum["trends"]))
        for jt, pt in zip(js_sum["trends"], py_sum["trends"]):
            self.assertEqual(jt["period"], pt["period"])
            self.assertEqual(jt["prs_merged"], pt["prs_merged"])
            self.assertEqual(jt["lines_changed"], pt["lines_changed"])
            if pt["median_cycle_time_h"] is None:
                self.assertIsNone(jt["median_cycle_time_h"])
            else:
                self.assertAlmostEqual(jt["median_cycle_time_h"], pt["median_cycle_time_h"], places=6)
            for rk in py_sum["reviewer_order"]:
                self.assertEqual(jt["reviewers"][rk]["comments"], pt["reviewers"][rk]["comments"])
                if pt["reviewers"][rk]["useful_rate"] is not None:
                    self.assertAlmostEqual(jt["reviewers"][rk]["useful_rate"], pt["reviewers"][rk]["useful_rate"], places=6)
                if pt["reviewers"][rk]["wrong_rate"] is not None:
                    self.assertAlmostEqual(jt["reviewers"][rk]["wrong_rate"], pt["reviewers"][rk]["wrong_rate"], places=6)


if __name__ == "__main__":
    unittest.main()
