import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.git_ops import check_git_fix
from scripts.label import (
    apply_english_reply_rules,
    classify_note_reviewer,
    compute_comment_label,
    label_pr_comments,
)
from scripts.llm import LLMRunner, verify_quote_in_source
from scripts.storage import MetricsStore, default_config


class FakeLLMRunner(LLMRunner):
    def __init__(self, reply_map=None, diff_map=None):
        super().__init__({"engine": "custom", "model": "fake-cheap", "prompt_version": "v1"})
        self._reply_map = reply_map or {}
        self._diff_map = diff_map or {}
        self.calls = 0

    def call_raw(self, prompt: str, timeout: int = 90) -> str:
        import json

        self.calls += 1
        if "diff_snippet" in prompt:
            out = [{"id": k, **v} for k, v in self._diff_map.items()]
        else:
            out = [{"id": k, **v} for k, v in self._reply_map.items()]
        return json.dumps(out)


class TestLabelRules(unittest.TestCase):
    def test_label_precedence(self):
        # N2 overrides fixed + confirmed
        lbl, _, _, rej = compute_comment_label(
            has_negative_reaction=True,
            author_thumbs_up=True,
            reply_confirms=True,
            reply_rejects=False,
            reply_says_fixed=True,
            git_fix=True,
            diff_answer="addressed",
        )
        self.assertEqual(lbl, "N2")
        self.assertTrue(rej)

        # U1: fixed and confirmed
        lbl, conf, fixed, _ = compute_comment_label(
            has_negative_reaction=False,
            author_thumbs_up=True,
            reply_confirms=False,
            reply_rejects=False,
            reply_says_fixed=False,
            git_fix=True,
            diff_answer=None,
        )
        self.assertEqual((lbl, conf, fixed), ("U1", True, True))

        # U2: fixed, not confirmed
        lbl, conf, fixed, _ = compute_comment_label(
            has_negative_reaction=False,
            author_thumbs_up=False,
            reply_confirms=False,
            reply_rejects=False,
            reply_says_fixed=False,
            git_fix=False,
            diff_answer="partly",
        )
        self.assertEqual((lbl, conf, fixed), ("U2", False, True))

        # N1: confirmed only, never fixed
        lbl, conf, fixed, _ = compute_comment_label(
            has_negative_reaction=False,
            author_thumbs_up=True,
            reply_confirms=True,
            reply_rejects=False,
            reply_says_fixed=False,
            git_fix=False,
            diff_answer="not",
        )
        self.assertEqual((lbl, conf, fixed), ("N1", True, False))

    def test_english_reply_rules(self):
        r1 = apply_english_reply_rules("Good catch! Fixed in the latest commit.")
        self.assertTrue(r1["confirms"])
        self.assertTrue(r1["says_fixed"])
        self.assertFalse(r1["rejects"])

        r2 = apply_english_reply_rules("False positive — this is intended behavior.")
        self.assertFalse(r2["confirms"])
        self.assertTrue(r2["rejects"])

        # Negation blocks says_fixed
        r3 = apply_english_reply_rules("I haven't fixed this yet.")
        self.assertFalse(r3["says_fixed"])

        # Agreement prefix prevents reject trigger
        r4 = apply_english_reply_rules("Fair point, not a bug right now though.")
        self.assertTrue(r4["confirms"])
        self.assertFalse(r4["rejects"])

    def test_quote_verification_normalization(self):
        src = "👍 **Good   catch!** I `updated` the check."
        self.assertTrue(verify_quote_in_source("good catch! i updated the check", src))
        self.assertFalse(verify_quote_in_source("completely fabricated quote", src))

    def test_reviewer_classification(self):
        cfg = default_config()["reviewers"]
        cfg["ai_reviewers"] = [
            {
                "key": "agent_a",
                "label": "Agent A",
                "scored_marker": "<!-- agent-a -->",
                "extra_condition": "resolvable_diff_note",
                "skip_markers": ["Review summary"],
            }
        ]
        cfg["bot_accounts"] = ["ci-helper"]

        # Valid AI comment
        ai_note = {
            "author": "ai-bot",
            "body": "<!-- agent-a --> Possible null dereference",
            "is_inline": True,
            "is_reply": False,
            "resolvable": True,
        }
        self.assertEqual(classify_note_reviewer(ai_note, "alice", cfg), "agent_a")

        # Skip marker blocks AI comment
        skip_note = dict(ai_note, body="<!-- agent-a --> Review summary: 3 files")
        self.assertIsNone(classify_note_reviewer(skip_note, "alice", cfg))

        # Reply is never scored
        reply_note = dict(ai_note, is_reply=True)
        self.assertIsNone(classify_note_reviewer(reply_note, "alice", cfg))

        # Human inline comment by non-author, non-bot
        human_note = {
            "author": "bob",
            "body": "Should we guard against empty list here?",
            "is_inline": True,
            "is_reply": False,
            "resolvable": True,
        }
        self.assertEqual(classify_note_reviewer(human_note, "alice", cfg), "human")

        # PR author self-comment ignored
        self.assertIsNone(classify_note_reviewer(human_note, "bob", cfg))

        # Non-inline human note ignored
        self.assertIsNone(classify_note_reviewer(dict(human_note, is_inline=False), "alice", cfg))

        # Bot account ignored
        self.assertIsNone(classify_note_reviewer(dict(human_note, author="ci-helper"), "alice", cfg))

    def test_real_git_diff_near_lines_and_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)

            f = repo / "app.py"
            lines = [f"line_{i} = {i}" for i in range(1, 30)]
            f.write_text("\n".join(lines) + "\n", encoding="utf-8")
            subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "v1"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
            v1_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

            # Modify line 12
            lines[11] = "line_12 = 999  # fixed"
            f.write_text("\n".join(lines) + "\n", encoding="utf-8")
            subprocess.run(["git", "commit", "-am", "fix line 12"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
            v2_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

            pr = {
                "head_sha": v2_sha,
                "merged_at": "2026-11-10T12:00:00Z",
                "commits": [
                    {"sha": v1_sha, "title": "v1", "committed_at": "2026-11-10T10:00:00Z"},
                    {"sha": v2_sha, "title": "fix line 12", "committed_at": "2026-11-10T11:00:00Z"},
                ],
                "versions": [
                    {"version_id": "1", "head_sha": v1_sha, "created_at": "2026-11-10T10:00:00Z"},
                    {"version_id": "2", "head_sha": v2_sha, "created_at": "2026-11-10T11:00:00Z"},
                ],
            }

            # Comment on line 10 (within +-3 of line 12) -> exact git fix
            c_near = {"created_at": "2026-11-10T10:30:00Z", "file_path": "app.py", "line_number": 10, "commit_sha": v1_sha}
            res_near = check_git_fix(repo, pr, c_near, near_lines=3)
            self.assertTrue(res_near.git_basis)
            self.assertTrue(res_near.git_fix)
            self.assertFalse(res_near.stale)

            # Comment on line 25 (far from line 12) -> not a git fix
            c_far = {"created_at": "2026-11-10T10:30:00Z", "file_path": "app.py", "line_number": 25, "commit_sha": v1_sha}
            res_far = check_git_fix(repo, pr, c_far, near_lines=3)
            self.assertTrue(res_far.git_basis)
            self.assertFalse(res_far.git_fix)

            # Comment written AFTER v2 was pushed, still pointing at v1 -> stale!
            c_stale = {"created_at": "2026-11-10T11:30:00Z", "file_path": "app.py", "line_number": 12, "commit_sha": v1_sha}
            res_stale = check_git_fix(repo, pr, c_stale, near_lines=3)
            self.assertTrue(res_stale.stale)
            self.assertFalse(res_stale.git_fix)

    def test_llm_quote_fallback_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["reviewers"]["ai_reviewers"] = [
                {"key": "bot1", "label": "Bot 1", "scored_marker": "<!-- bot1 -->"}
            ]
            pr = {
                "repo": "org/repo",
                "pr_number": 7,
                "author": "alice",
                "head_sha": "sha1",
                "merged_at": "2026-11-10T12:00:00Z",
                "commits": [],
                "versions": [],
            }
            notes = [
                {
                    "thread_id": "t1",
                    "note_id": "n1",
                    "author": "ai-bot",
                    "body": "<!-- bot1 --> Missing null check",
                    "created_at": "2026-11-10T10:00:00Z",
                    "is_inline": True,
                    "is_reply": False,
                    "resolvable": True,
                    "file_path": "a.py",
                    "line_number": 5,
                    "reactions": [],
                },
                {
                    "thread_id": "t1",
                    "note_id": "n2",
                    "author": "alice",
                    "body": "See the follow-up commit.",
                    "created_at": "2026-11-10T10:05:00Z",
                    "is_inline": True,
                    "is_reply": True,
                    "resolvable": True,
                    "reactions": [],
                },
            ]

            # Ambiguous reply -> Stage 2 LLM. Hallucinated quote -> answer ignored -> N1, not cached
            llm = FakeLLMRunner(
                reply_map={"org/repo#7:n1": {"answer": "rejects", "quote": "not in the reply"}}
            )
            with MetricsStore(tmp) as store:
                res = label_pr_comments(pr, notes, cfg, None, llm, store=store)
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0]["label"], "N1")
                self.assertEqual(res[0]["reply_source"], "none")
                self.assertEqual(llm.calls, 1)

                # Verified quote IS cached so force=True hits LLM cache with zero extra LLM calls
                llm_ok = FakeLLMRunner(
                    reply_map={"org/repo#7:n1": {"answer": "confirms_and_fixed", "quote": "See the follow-up commit"}}
                )
                res_ok = label_pr_comments(pr, notes, cfg, None, llm_ok, store=store, force=True)
                self.assertEqual(res_ok[0]["reply_source"], "llm")
                self.assertEqual(res_ok[0]["label"], "U1")
                self.assertEqual(llm_ok.calls, 1)
                res_ok2 = label_pr_comments(pr, notes, cfg, None, llm_ok, store=store, force=True)
                self.assertEqual(len(res_ok2), 1)
                self.assertEqual(llm_ok.calls, 1)


if __name__ == "__main__":
    unittest.main()
