"""Stage 1 rules run first; only leftovers go to the Stage 2 LLM."""

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.label import (
    _extract_reactions,
    apply_english_reply_rules,
    label_pr_comments_with_stats,
    split_reviewer_counts,
)
from scripts.llm import LLMRunner
from scripts.storage import MetricsStore, default_config, save_config
from scripts.sync import _run_sync, main as sync_main


class CountingLLM(LLMRunner):
    def __init__(self, reply_map=None, diff_map=None):
        super().__init__({"engine": "custom", "model": "fake-cheap"})
        self.reply_map = reply_map or {}
        self.diff_map = diff_map or {}
        self.reply_calls = 0
        self.diff_calls = 0

    def call_raw(self, prompt: str, timeout: int = 90) -> str:
        if "diff_snippet" in prompt:
            self.diff_calls += 1
            return json.dumps([{"id": k, **v} for k, v in self.diff_map.items()])
        self.reply_calls += 1
        return json.dumps([{"id": k, **v} for k, v in self.reply_map.items()])


def _cfg():
    cfg = default_config()
    cfg["reviewers"]["ai_reviewers"] = [{"key": "bot1", "label": "Bot 1", "scored_marker": "<!-- bot1 -->"}]
    return cfg


def _pr(commits=None, versions=None, head_sha="sha1"):
    return {
        "repo": "org/repo",
        "pr_number": 9,
        "author": "alice",
        "head_sha": head_sha,
        "merged_at": "2026-11-10T12:00:00Z",
        "commits": commits or [],
        "versions": versions or [],
    }


def _root(reactions=None, line=5, commit_sha=None):
    return {
        "thread_id": "t1",
        "note_id": "n1",
        "author": "ai-bot",
        "body": "<!-- bot1 --> Missing null check",
        "created_at": "2026-11-10T10:30:00Z",
        "is_inline": True,
        "is_reply": False,
        "resolvable": True,
        "file_path": "app.py",
        "line_number": line,
        "commit_sha": commit_sha,
        "reactions": reactions or [],
    }


def _reply(body):
    return {
        "thread_id": "t1",
        "note_id": "n2",
        "author": "alice",
        "body": body,
        "created_at": "2026-11-10T10:40:00Z",
        "is_inline": True,
        "is_reply": True,
        "reactions": [],
    }


class TestRuleStage(unittest.TestCase):
    def test_template_ok_reply_needs_no_llm_call(self):
        for body in ("ok", "Okay, will do.", "LGTM", "Agree", "Done"):
            llm = CountingLLM()
            labeled, _, _, _ = label_pr_comments_with_stats(_pr(), [_root(), _reply(body)], _cfg(), None, llm)
            self.assertEqual(llm.reply_calls + llm.diff_calls, 0, body)
            self.assertEqual(labeled[0]["reply_source"], "rules", body)
            self.assertTrue(labeled[0]["confirmed"], body)

    def test_reject_template_and_negation(self):
        self.assertTrue(apply_english_reply_rules("This is by design.")["rejects"])
        self.assertTrue(apply_english_reply_rules("Won't fix, works as intended")["rejects"])
        self.assertFalse(apply_english_reply_rules("I haven't fixed this yet.")["says_fixed"])
        self.assertFalse(apply_english_reply_rules("Not sure what you mean")["confirms"])

    def test_ambiguous_reply_goes_to_llm(self):
        body = "Let me think about the edge case."
        llm = CountingLLM(reply_map={"org/repo#9:n1": {"answer": "rejects", "quote": "think about the edge case"}})
        labeled, _, _, _ = label_pr_comments_with_stats(_pr(), [_root(), _reply(body)], _cfg(), None, llm)
        self.assertEqual(llm.reply_calls, 1)
        self.assertEqual(labeled[0]["reply_source"], "llm")
        self.assertEqual(labeled[0]["label"], "N2")

    def test_ambiguous_reply_unverified_quote_is_ignored(self):
        llm = CountingLLM(reply_map={"org/repo#9:n1": {"answer": "rejects", "quote": "made-up text"}})
        labeled, _, _, _ = label_pr_comments_with_stats(
            _pr(), [_root(), _reply("Let me think about it.")], _cfg(), None, llm
        )
        self.assertEqual(llm.reply_calls, 1)
        self.assertEqual(labeled[0]["reply_source"], "none")
        self.assertEqual(labeled[0]["label"], "N1")

    def test_positive_heart_reaction_from_author_confirms(self):
        up, neg = _extract_reactions({"reactions": [{"name": "heart", "user": "alice"}]}, "alice")
        self.assertTrue(up)
        self.assertFalse(neg)
        for name in ("+1", "thumbsup", "hooray", "tada", "rocket"):
            self.assertTrue(_extract_reactions({"reactions": [{"name": name, "user": "alice"}]}, "alice")[0], name)
        # Positive reaction from someone else does not count.
        self.assertFalse(_extract_reactions({"reactions": [{"name": "heart", "user": "bob"}]}, "alice")[0])

        pr = _pr(commits=[{"sha": "c2", "title": "Apply 1 suggestion(s) to 1 file(s)", "committed_at": "2026-11-10T11:00:00Z"}])
        root = _root(reactions=[{"name": "heart", "user": "alice"}])
        llm = CountingLLM()
        labeled, _, _, _ = label_pr_comments_with_stats(pr, [root], _cfg(), None, llm)
        self.assertEqual(labeled[0]["label"], "U1")
        self.assertTrue(labeled[0]["confirmed"])
        self.assertEqual(llm.reply_calls + llm.diff_calls, 0)

    def test_negative_reaction_is_n2_without_llm(self):
        root = _root(reactions=[{"name": "confused", "user": "bob"}])
        llm = CountingLLM()
        labeled, _, _, _ = label_pr_comments_with_stats(_pr(), [root, _reply("Hmm, maybe later.")], _cfg(), None, llm)
        self.assertEqual(labeled[0]["label"], "N2")
        self.assertEqual(llm.reply_calls + llm.diff_calls, 0)

    def test_git_fix_skips_diff_llm_and_no_fix_uses_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            run = lambda *a: subprocess.run(list(a), cwd=repo, check=True, stdout=subprocess.DEVNULL)
            run("git", "init")
            run("git", "config", "user.email", "t@example.com")
            run("git", "config", "user.name", "Tester")
            f = repo / "app.py"
            lines = [f"line_{i} = {i}" for i in range(1, 40)]
            f.write_text("\n".join(lines) + "\n", encoding="utf-8")
            run("git", "add", "app.py")
            run("git", "commit", "-m", "v1")
            v1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            lines[11] = "line_12 = 999"
            f.write_text("\n".join(lines) + "\n", encoding="utf-8")
            run("git", "commit", "-am", "edit line 12")
            v2 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            pr = _pr(
                head_sha=v2,
                commits=[
                    {"sha": v1, "title": "v1", "committed_at": "2026-11-10T10:00:00Z"},
                    {"sha": v2, "title": "edit line 12", "committed_at": "2026-11-10T11:00:00Z"},
                ],
                versions=[
                    {"version_id": "1", "head_sha": v1, "created_at": "2026-11-10T10:00:00Z"},
                    {"version_id": "2", "head_sha": v2, "created_at": "2026-11-10T11:00:00Z"},
                ],
            )
            # Near line 12 -> git fix -> no diff LLM call.
            llm = CountingLLM(diff_map={"org/repo#9:n1": {"answer": "addressed", "quote": "line_12 = 999"}})
            labeled, _, _, _ = label_pr_comments_with_stats(pr, [_root(line=11, commit_sha=v1)], _cfg(), repo, llm)
            self.assertTrue(labeled[0]["git_fix"])
            self.assertEqual(llm.diff_calls, 0)
            self.assertEqual(labeled[0]["diff_source"], "none")
            self.assertEqual(labeled[0]["label"], "U2")

            # Line 18: outside near_lines, but a nearby diff exists -> diff LLM.
            llm2 = CountingLLM(diff_map={"org/repo#9:n1": {"answer": "addressed", "quote": "line_12 = 999"}})
            labeled2, _, _, _ = label_pr_comments_with_stats(pr, [_root(line=18, commit_sha=v1)], _cfg(), repo, llm2)
            self.assertFalse(labeled2[0]["git_fix"])
            self.assertEqual(llm2.diff_calls, 1)
            self.assertEqual(labeled2[0]["diff_source"], "llm")
            self.assertEqual(labeled2[0]["label"], "U2")

            # A rule-classified reply also skips the diff LLM.
            llm3 = CountingLLM(diff_map={"org/repo#9:n1": {"answer": "addressed", "quote": "line_12 = 999"}})
            label_pr_comments_with_stats(pr, [_root(line=18, commit_sha=v1), _reply("thanks")], _cfg(), repo, llm3)
            self.assertEqual(llm3.diff_calls + llm3.reply_calls, 0)


class TestCountsSplit(unittest.TestCase):
    def test_split_reviewer_counts(self):
        res = split_reviewer_counts({"human": 148, "ai_a": 400, "ai_b": 23})
        self.assertEqual(res, {"total": 571, "ai": 423, "human": 148, "ai_by_reviewer": {"ai_a": 400, "ai_b": 23}})

    def test_estimate_cost_counts_only_leftovers_with_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg()
            cfg["repos"] = ["org/repo"]
            cfg["llm"] = {"engine": "claude", "model": "haiku"}
            save_config(tmp, cfg)
            with MetricsStore(tmp) as store:
                store.upsert_pull_request({
                    "repo": "org/repo", "pr_number": 9, "host_type": "github", "title": "Feature",
                    "author": "alice", "created_at": "2026-11-10T09:00:00Z", "merged_at": "2026-11-10T12:00:00Z",
                })
                store.replace_discussions("org/repo", 9, [
                    dict(_root(), thread_id="t1", note_id="n1"),
                    dict(_reply("ok"), thread_id="t1", note_id="n2"),
                    dict(_root(), thread_id="t2", note_id="n3"),
                    dict(_reply("Let me think about it."), thread_id="t2", note_id="n4"),
                    {"thread_id": "t3", "note_id": "n5", "author": "bob", "body": "Rename this?",
                     "created_at": "2026-11-10T10:00:00Z", "is_inline": True, "file_path": "b.py", "line_number": 3},
                    dict(_reply("done"), thread_id="t3", note_id="n6"),
                ])
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                self.assertEqual(sync_main(["--work-dir", tmp, "estimate-cost"]), 0)
            est = json.loads(buf.getvalue())
            self.assertEqual(est["total_scored_comments"], 3)
            self.assertEqual(est["total_scored_split"]["ai"], 2)
            self.assertEqual(est["total_scored_split"]["human"], 1)
            self.assertEqual(est["classified_by_rules"], 2)
            self.assertEqual(est["reply_items"], 1)
            # No local clone: the ambiguous AI thread may also get a diff check (upper bound).
            self.assertEqual(est["diff_items"], 1)
            self.assertTrue(est["diff_items_upper_bound"])
            self.assertEqual(est["pending_llm_comments"], 1)

    def test_sync_summary_reports_ai_and_human_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg()
            cfg["repos"] = ["org/repo"]
            cfg["llm"] = {"engine": "none"}
            save_config(tmp, cfg)

            class _Collector:
                def sync_repo(self, store, repo_path, cfg, range_start, range_end, updated_after=None, checkpoint_key=None):
                    store.upsert_pull_request({
                        "repo": repo_path, "pr_number": 9, "host_type": "github", "title": "Feature",
                        "author": "alice", "created_at": "2026-11-10T09:00:00Z", "merged_at": "2026-11-10T12:00:00Z",
                    })
                    store.replace_discussions(repo_path, 9, [
                        dict(_root(), thread_id="t1", note_id="n1"),
                        dict(_root(), thread_id="t2", note_id="n2"),
                        {"thread_id": "t3", "note_id": "n3", "author": "bob", "body": "Rename this?",
                         "created_at": "2026-11-10T10:00:00Z", "is_inline": True, "file_path": "b.py", "line_number": 3},
                    ])
                    return 1, []

                def clone_url(self, repo):
                    return f"https://example.com/{repo}.git"

                def get_latest_merged_at(self, repo):
                    return None

            with mock.patch("scripts.sync._make_collector", return_value=_Collector()):
                res = _run_sync(tmp, days=7, skip_git=True, skip_llm=True, advance_cursor=False)
            r = res["repos"]["org/repo"]
            self.assertEqual(r["comments_scope"], "AI and human reviewer comments")
            self.assertEqual(r["comments_newly_labeled"], 3)
            self.assertEqual(r["comments_newly_labeled_split"], {"total": 3, "ai": 2, "human": 1, "ai_by_reviewer": {"bot1": 2}})
            self.assertEqual(r["comments_total_scored_split"]["ai"], 2)
            self.assertEqual(res["totals"]["comments_newly_labeled_split"]["human"], 1)


if __name__ == "__main__":
    unittest.main()
