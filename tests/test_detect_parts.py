"""img2cad detect, and detection as the first stage of the workflow."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import agent_workflow  # noqa: E402
import detect_parts  # noqa: E402
import test_photo_features as drawn  # noqa: E402  (the module, so that its tests are not collected twice)

CV2 = unittest.skipUnless(drawn.HAS_CV2, "needs OpenCV and scipy")
OBSERVED = {"observed": ["a ring"], "inferred": [], "unknowns": [], "evidence": [{"claim": "a ring", "source": "photo"}]}


def types(found: dict) -> dict[str, int]:
    return detect_parts.counts(found["parts"])


@CV2
class DetectTests(unittest.TestCase):
    def test_ring_with_claws(self) -> None:
        found = detect_parts.detect(drawn.AnalyzeTests.ring("round"))
        count = types(found)
        self.assertEqual((found["kind"], count["stone"], count["claw"], count["finger hole"]), ("jewelry", 1, 4, 1))
        stone = next(p for p in found["parts"] if p["type"] == "stone")
        self.assertLess(np.abs(np.subtract([v.mean() for v in np.nonzero(stone["mask"])], (250, 450))).max(), 8)

    def test_touching_small_stones_are_counted(self) -> None:
        import cv2

        image = drawn.AnalyzeTests.ring("round")
        for i in range(6):  # a row of touching white stones, with facets, on the lower band
            x = 360 + 36 * i
            cv2.circle(image, (x, 740), 18, (235, 235, 235), -1, cv2.LINE_AA)
            for k in range(6):
                a = k * np.pi / 3
                cv2.line(image, (x, 740), (round(x + 15 * np.cos(a)), round(740 + 15 * np.sin(a))), (120, 120, 120), 2, cv2.LINE_AA)
        self.assertAlmostEqual(types(detect_parts.detect(image, "jewelry")).get("small stone", 0), 6, delta=1)

    def test_corrections(self) -> None:
        found = detect_parts.detect(drawn.AnalyzeTests.ring("square"))
        name = next(p["name"] for p in found["parts"] if p["type"] == "stone")
        fixed = detect_parts.correct(found, {"rename": {name: "sapphire"}, "add": [{"name": "side stone", "type": "stone", "ellipse": [210, 520, 20, 15, 0]}]})
        names = [p["name"] for p in fixed["parts"]]
        self.assertIn("sapphire", names)
        self.assertIn("side stone", names)
        with self.assertRaises(ValueError):
            detect_parts.correct(found, {"remove": ["no such part"]})


class WorkflowDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="img2cad-detection-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = self.root / "work"

    def call(self, *argv: str) -> dict:
        """Run the CLI as a user does: errors come back as exceptions."""
        out = io.StringIO()
        before = sys.argv
        sys.argv = ["agent_workflow.py", *map(str, argv)]
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                code = agent_workflow.main()
        finally:
            sys.argv = before
        self.assertEqual(code or 0, 0, out.getvalue())
        return json.loads(out.getvalue()) if out.getvalue().startswith("{") else {}

    def refuse(self, text: str, *argv: str) -> None:
        out = io.StringIO()
        before = sys.argv
        sys.argv = ["agent_workflow.py", *map(str, argv)]
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                try:
                    code = agent_workflow.main()
                except SystemExit as exit_:
                    code = exit_.code
                    out.write(str(code))
        finally:
            sys.argv = before
        self.assertTrue(code)
        self.assertIn(text, out.getvalue())

    def json_file(self, name: str, data: dict) -> Path:
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def start(self, *more: str) -> dict:
        from PIL import Image

        photo = self.root / "ring.png"
        if drawn.HAS_CV2:
            image = drawn.AnalyzeTests.ring("round")[..., ::-1]
        else:
            image = np.full((300, 300, 3), 250, np.uint8)
            image[80:220, 60:240] = (200, 160, 60)
        Image.fromarray(np.ascontiguousarray(image)).save(photo)
        return self.call("init", self.work, "--reference", photo, "--target-type", "visual_approximation", *more)

    def state(self) -> dict:
        return agent_workflow.load_state(self.work)

    @CV2
    def test_init_detects_and_observations_wait(self) -> None:
        begun = self.start()
        self.assertEqual(begun["detection"]["counts"]["claw"], 4)
        for name in ("parts.json", "parts.png", "labels.png", "outline_mask.png"):
            self.assertTrue((self.work / "revisions/r001/detection" / name).is_file(), name)
        seen = self.json_file("observations.json", OBSERVED)
        self.refuse("detection comes first", "observations", self.work, "--file", seen)
        self.refuse("needs --note", "detection", self.work, "--accept")
        self.assertIsNone(agent_workflow.detected_mask(self.work, self.state(), agent_workflow.active(self.state())))
        self.call("detection", self.work, "--accept", "--note", "1 stone and 4 claws, as drawn")
        self.call("observations", self.work, "--file", seen)
        mask = agent_workflow.detected_mask(self.work, self.state(), agent_workflow.active(self.state()))
        self.assertEqual(mask, self.work.resolve() / "revisions/r001/detection/outline_mask.png")
        self.refuse("start a new revision", "detection", self.work, "--accept", "--note", "again")
        mask.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "stale or missing detection"):
            agent_workflow.detected_mask(self.work, self.state(), agent_workflow.active(self.state()))

    @CV2
    def test_correction_confirms(self) -> None:
        self.start()
        fix = self.json_file("fix.json", {"add": [{"name": "side stone", "type": "stone", "ellipse": [210, 520, 20, 15, 0]}], "note": "side stone was missed"})
        self.assertEqual(self.call("detection", self.work, "--correct", fix)["counts"]["stone"], 2)
        self.assertEqual(agent_workflow.active(self.state())["stages"]["detection"]["status"], "confirmed")

    def test_skipping_needs_a_reason(self) -> None:
        self.start("--skip-detection", "a dimensioned drawing")
        stage = agent_workflow.active(self.state())["stages"]["detection"]
        self.assertEqual((stage["status"], stage["reason"]), ("skipped", "a dimensioned drawing"))
        self.refuse("needs a reason", "detection", self.work, "--skip", " ")
        self.call("observations", self.work, "--file", self.json_file("observations.json", OBSERVED))

    def test_workflows_from_before_this_stage_go_on(self) -> None:
        self.start("--skip-detection", "x")
        state = self.state()
        del agent_workflow.active(state)["stages"]["detection"]
        agent_workflow.save_state(self.work, state)
        self.call("observations", self.work, "--file", self.json_file("observations.json", OBSERVED))
        self.assertIn("plan", self.call("status", self.work)["resume_next"])


if __name__ == "__main__":
    unittest.main()
