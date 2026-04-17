from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SKILL_DIR = Path("/Users/liaozhansheng/.codex/skills/check-ui")
GENERATOR = SKILL_DIR / "scripts" / "generate_precision_compare_fixtures.py"
COMPARE = SKILL_DIR / "scripts" / "run_precision_compare.py"


class PrecisionCompareTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory(prefix="check-ui-fixtures-")
        cls.fixtures_root = Path(cls.temp_dir.name) / "fixtures"
        subprocess.run(
            [sys.executable, str(GENERATOR), "--output", str(cls.fixtures_root)],
            check=True,
            capture_output=True,
            text=True,
        )
        cls.desktop_dir = cls.fixtures_root / "desktop-web"
        cls.mobile_dir = cls.fixtures_root / "mobile-ui"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    def run_compare(self, output_name: str, *extra_args: str) -> tuple[dict[str, object], Path]:
        output_dir = Path(self.temp_dir.name) / output_name
        output_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(COMPARE), "--output", str(output_dir), *extra_args]
        subprocess.run(command, check=True, capture_output=True, text=True)
        payload = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
        return payload, output_dir

    def test_desktop_snapshot_outputs_required_artifacts_and_schema(self) -> None:
        payload, output_dir = self.run_compare(
            "desktop-report",
            "--figma-snapshot-json",
            str(self.desktop_dir / "figma_snapshot.json"),
            "--page-snapshot-json",
            str(self.desktop_dir / "page_snapshot.json"),
        )
        self.assertEqual(
            sorted(payload.keys()),
            sorted(["summary", "design_tokens", "mappings", "issues", "meta", "warnings"]),
        )
        for filename in ("overlay.png", "diff.png", "annotated.png", "report.json", "report.html"):
            self.assertTrue((output_dir / filename).exists(), filename)
        self.assertGreater(len(payload["issues"]), 0)
        required_issue_keys = {
            "id",
            "severity",
            "category",
            "property",
            "bbox",
            "expected",
            "actual",
            "delta",
            "mapping_id",
            "confidence",
        }
        self.assertTrue(required_issue_keys.issubset(payload["issues"][0].keys()))

    def test_mapping_priority_and_severity_contract_on_desktop_fixture(self) -> None:
        payload, _ = self.run_compare(
            "desktop-mappings",
            "--figma-snapshot-json",
            str(self.desktop_dir / "figma_snapshot.json"),
            "--page-snapshot-json",
            str(self.desktop_dir / "page_snapshot.json"),
        )
        mapping_by_figma = {item["figma_node_id"]: item for item in payload["mappings"]}
        self.assertEqual(mapping_by_figma["checkout-title"]["status"], "matched")
        self.assertEqual(mapping_by_figma["checkout-title"]["strategy"], "data-ui")
        self.assertEqual(mapping_by_figma["checkout-subtitle"]["status"], "matched")
        self.assertEqual(mapping_by_figma["checkout-subtitle"]["strategy"], "text-exact")
        self.assertIn(mapping_by_figma["support-note"]["status"], {"ambiguous", "unmatched"})

        issues = payload["issues"]
        self.assertTrue(any(issue["property"] == "text" and issue["severity"] == "P0" for issue in issues))
        self.assertTrue(any(issue["property"] == "padding" and issue["severity"] == "P1" for issue in issues))
        self.assertTrue(any(issue["property"] == "border-radius" and issue["severity"] == "P2" for issue in issues))

    def test_html_report_uses_three_pane_viewer_and_hover_data(self) -> None:
        _, output_dir = self.run_compare(
            "desktop-html",
            "--figma-snapshot-json",
            str(self.desktop_dir / "figma_snapshot.json"),
            "--page-snapshot-json",
            str(self.desktop_dir / "page_snapshot.json"),
        )
        html_report = (output_dir / "report.html").read_text(encoding="utf-8")
        self.assertIn("Design Reference", html_report)
        self.assertIn("Pixel Diff", html_report)
        self.assertIn("Implementation", html_report)
        self.assertIn("const issues =", html_report)

    def test_mobile_fixture_runs_with_ios_ignore_regions(self) -> None:
        payload, output_dir = self.run_compare(
            "mobile-report",
            "--figma-snapshot-json",
            str(self.mobile_dir / "figma_snapshot.json"),
            "--page-snapshot-json",
            str(self.mobile_dir / "page_snapshot.json"),
            "--platform",
            "ios",
            "--ignore-system-ui",
            "on",
        )
        self.assertTrue((output_dir / "overlay.png").exists())
        self.assertTrue((output_dir / "diff.png").exists())
        self.assertEqual(payload["meta"]["platform"], "ios")
        self.assertTrue(all(not item["figma_node_id"].startswith("status-bar") for item in payload["mappings"]))
        self.assertGreaterEqual(payload["summary"]["issue_count"], 1)

    def test_image_only_fallback_still_generates_required_outputs(self) -> None:
        payload, output_dir = self.run_compare(
            "fallback-report",
            "--design",
            str(self.desktop_dir / "design.png"),
            "--actual",
            str(self.desktop_dir / "actual.png"),
        )
        self.assertEqual(payload["meta"]["input_mode"], "image-fallback")
        for filename in ("overlay.png", "diff.png", "annotated.png", "report.json", "report.html"):
            self.assertTrue((output_dir / filename).exists(), filename)


if __name__ == "__main__":
    unittest.main()
