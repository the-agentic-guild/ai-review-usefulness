import tempfile
import unittest
from pathlib import Path

from scripts.dashboard import render_dashboard_and_csv
from scripts.storage import MetricsStore, SCHEMA_VERSION, default_config


class TestStorageAndDashboard(unittest.TestCase):
    def test_schema_checkpoint_and_empty_dashboard_no_demo_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = default_config()
            cfg["repos"] = ["org/repo"]
            with MetricsStore(tmp) as store:
                self.assertEqual(store.get_meta("schema_version"), str(SCHEMA_VERSION))
                store.save_checkpoint("org/repo", {"page": 3})
                self.assertEqual(store.load_checkpoint("org/repo"), {"page": 3})
                store.clear_checkpoint("org/repo")
                self.assertIsNone(store.load_checkpoint("org/repo"))

                outputs = render_dashboard_and_csv(tmp, store, cfg)
                html = Path(outputs["html"]).read_text(encoding="utf-8")
                self.assertIn("PR Review Usefulness", html)
                self.assertIn('"working_prs":0', html)
                self.assertIn('"last_successful_sync":null', html)
                self.assertTrue(Path(outputs["prs_csv"]).exists())
                self.assertTrue(Path(outputs["comments_csv"]).exists())


if __name__ == "__main__":
    unittest.main()
