"""img2cad analyze: elements found in drawn pictures whose sizes are known."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

HAS_CV2 = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("scipy") is not None
GOLD, SHADE = (90, 180, 225), (60, 135, 180)  # BGR


@unittest.skipUnless(HAS_CV2, 'needs OpenCV: pip install opencv-python-headless')
class AnalyzeTests(unittest.TestCase):
    @staticmethod
    def ring(stone: str) -> np.ndarray:
        """A gold ring seen from the front with a blue stone at the top."""
        import cv2

        image = np.full((900, 900, 3), 250, np.uint8)
        cv2.ellipse(image, (450, 520), (290, 250), 0, 0, 360, GOLD, -1, cv2.LINE_AA)
        cv2.ellipse(image, (450, 520), (225, 190), 0, 0, 360, (250, 250, 250), -1, cv2.LINE_AA)
        if stone == "square":
            cv2.rectangle(image, (350, 150), (550, 350), GOLD, -1)
            cv2.rectangle(image, (380, 180), (520, 320), (150, 60, 25), -1)
        else:
            cv2.circle(image, (450, 250), 100, (150, 60, 25), -1, cv2.LINE_AA)
            for turn in (45, 135, 225, 315):
                a = math.radians(turn)
                cv2.circle(image, (round(450 + 100 * math.cos(a)), round(250 - 100 * math.sin(a))), 20, SHADE, -1, cv2.LINE_AA)
        return image

    def found(self, stone: str) -> dict[str, list[dict]]:
        import photo_features

        groups: dict[str, list[dict]] = {}
        for element in photo_features.analyze(self.ring(stone))["elements"]:
            groups.setdefault(element["type"], []).append(element)
        return groups

    def test_square_stone_in_a_bezel(self) -> None:
        found = self.found("square")
        self.assertEqual((len(found["stone"]), found["stone"][0]["shape"], "claw" in found, len(found["bezel"])), (1, "4 straight sides", False, 1))
        corners = np.array(found["stone"][0]["corners"])
        self.assertLess(np.abs(np.sort(corners[:, 0]) - (380, 380, 520, 520)).max(), 4)
        (cx, cy), diameters, _ = found["finger hole"][0]["ellipse"]
        self.assertLess(max(abs(cx - 450), abs(cy - 520), abs(max(diameters) - 450), abs(min(diameters) - 380)), 5)

    def test_round_stone_in_four_claws(self) -> None:
        found = self.found("round")
        self.assertEqual((len(found["stone"]), found["stone"][0]["shape"], "bezel" in found), (1, "round or oval", False))
        self.assertLess(np.abs(np.array(found["stone"][0]["ellipse"][1]) - 200).max(), 6)
        self.assertEqual(len(found["claw"]), 4)

    def test_command_writes_the_report_and_names_curves(self) -> None:
        import cv2

        with tempfile.TemporaryDirectory() as temp:
            photo, out = Path(temp) / "ring.png", Path(temp) / "seen"
            cv2.imencode(".png", self.ring("square"))[1].tofile(photo)
            run = lambda *more: subprocess.run([sys.executable, str(ROOT / "scripts" / "photo_features.py"), str(photo), "--out", str(out), *more],  # noqa: E731
                                               capture_output=True, text=True)
            done = run("--name", "C1=outer edge")
            self.assertEqual(done.returncode, 0, done.stderr)
            report = json.loads((out / "features.json").read_text(encoding="utf-8"))
            self.assertIn(("outer edge", "reader"), [(e["type"], e["named_by"]) for e in report["elements"]])
            for name in ("elements.png", "curves.png", "edges.png", "outline_mask.png", "crop_stone_1.png"):
                self.assertTrue((out / name).is_file(), name)
            self.assertIn("no curve C999", run("--name", "C999=x").stderr)


if __name__ == "__main__":
    unittest.main()
