import unittest

from scripts.metrics import AI_ASSISTED_RE


class TestAiAssistedRegex(unittest.TestCase):
    def test_claude_co_author_trailer_is_ai_assisted(self):
        self.assertTrue(AI_ASSISTED_RE.search("Fix parser\n\nCo-authored-by: Claude <noreply@example.com>"))

    def test_human_co_author_trailer_is_not_ai_assisted(self):
        self.assertFalse(AI_ASSISTED_RE.search("Fix parser\n\nCo-authored-by: Jane Doe <jane@example.com>"))


if __name__ == "__main__":
    unittest.main()
