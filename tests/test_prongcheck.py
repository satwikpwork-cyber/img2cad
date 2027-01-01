"""img2cad prongcheck: the trade's rules, the clear photo that overrules them, and the workflow's use of both."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import agent_workflow  # noqa: E402
import prongcheck  # noqa: E402
import test_agent_workflow as base  # noqa: E402

CAD = unittest.skipUnless(os.environ.get("IMG2CAD_CAD_PYTHON") and importlib.util.find_spec("build123d"), "set IMG2CAD_CAD_PYTHON to build CAD")
SCIPY = unittest.skipUnless(importlib.util.find_spec("scipy"), "needs scipy")


def grip(degrees: float, **change: float) -> dict:
    return {"degrees": degrees, "arc": 21, "width_mm": 0.9, "cover": 0.42, "gap_mm": 0.0, "height": 0.9, "over_table_mm": -0.05, "on_table": False, **change}


def stone(*grips: dict, **change: object) -> dict:
    found = {"size_mm": 6.5, "grips": list(grips), "held_share": 0.24, "open_degrees": 72.0, "seat_share": 0.3, "seat_open_degrees": 70.0, "points": 0, "points_held": 0,
             "center": [0.0, 0.0, 0.0]}
    return {**found, **change}


FOUR = [grip(a) for a in (45, 135, 225, 315)]


def statuses(found: dict, label: str = "diamond, round") -> dict[str, str]:
    return {c["check"]: c["status"] for c in prongcheck.judge(found, label)}


class RuleTests(unittest.TestCase):
    def test_a_proper_head_passes(self) -> None:
        self.assertEqual(set(statuses(stone(*FOUR)).values()), {"pass"})

    def test_each_fault_fails_its_own_rule(self) -> None:
        for name, found in {
            "prong_count": stone(*FOUR[:2]),
            "prong_spacing": stone(*FOUR, open_degrees=240.0),
            "prong_contact": stone(*FOUR[:3], grip(315, gap_mm=0.3)),
            "prong_cover": stone(*FOUR[:3], grip(315, on_table=True)),
            "prong_width": stone(*[grip(a, width_mm=0.3) for a in (45, 135, 225, 315)]),
            "prong_seat": stone(*FOUR, seat_open_degrees=360.0),
            "points_protected": stone(*FOUR, points=4, points_held=0),
        }.items():
            with self.subTest(name):
                self.assertEqual([k for k, v in statuses(found).items() if v == "fail"], [name])

    def test_unusual_but_safe_only_warns(self) -> None:
        self.assertEqual(statuses(stone(*FOUR[:3], grip(315, width_mm=1.6)))["prong_width"], "warn")
        self.assertEqual(statuses(stone(*FOUR[:3], grip(315, over_table_mm=0.9)))["prong_height"], "warn")
        pair = stone(grip(0), grip(180), size_mm=1.1, open_degrees=170.0)
        self.assertEqual(statuses(pair)["prong_count"], "warn")  # a small stone between two beads

    def test_a_bezel_needs_no_prongs(self) -> None:
        self.assertEqual(statuses(stone(grip(0, arc=360, width_mm=20.0), held_share=1.0, open_degrees=3.0))["prong_count"], "pass")

    def test_nothing_over_the_stone_fails(self) -> None:
        self.assertEqual(statuses(stone(held_share=0.0, open_degrees=360.0))["prong_count"], "fail")

    def test_evidence_is_checked(self) -> None:
        good = {"stone": "pear", "box": [0, 0, 9, 9], "prongs": 2}
        self.assertEqual(prongcheck.read_evidence({"stones": [good]}), [good])
        for change, text in (({"box": [1, 2]}, "box"), ({"shows": {"prong_colour": "x"}}, "shows"), ({"shows": {"prong_cover": " "}}, "shows"), ({"prongs": True}, "whole number"),
                             ({"prongs": None}, "say what"), ({"shows": {"prong_count": "two"}}, '"prongs": N')):
            with self.subTest(change), self.assertRaisesRegex(ValueError, text):
                prongcheck.read_evidence({"stones": [{**good, **change}]})
        with self.assertRaisesRegex(ValueError, "needs \"stones\""):
            prongcheck.read_evidence({})


@SCIPY
class PhotoTests(unittest.TestCase):
    @staticmethod
    def photo(blur: float = 0) -> np.ndarray:
        """Crisp facets with noise: what a good close-up has and a blurred one has lost."""
        from scipy import ndimage

        y, x = np.mgrid[:400, :400]
        grey = 90 + 80 * ((x // 9 + y // 13) % 2) + np.random.default_rng(1).normal(0, 6, x.shape)
        grey = ndimage.gaussian_filter(grey, blur) if blur else grey
        return np.repeat(np.clip(grey, 0, 255)[..., None], 3, axis=2).astype(np.uint8)

    def judged(self, entry: dict, image: np.ndarray, found: dict | None = None) -> tuple[dict, dict[str, dict]]:
        found = found or stone(*FOUR[:2], points=1, points_held=0)
        row = {"stone": "sapphire, pear", **found, "checks": prongcheck.judge(found, "sapphire, pear")}
        prongcheck.apply_evidence(row, entry, image)
        return row, {c["check"]: c for c in row["checks"]}

    BARE = {"stone": "sapphire*", "box": [50, 50, 350, 350], "prongs": 2, "shows": {"points_protected": "the point is bare"}}

    def test_a_clear_photo_overrules(self) -> None:
        row, checks = self.judged(self.BARE, self.photo())
        self.assertTrue(row["photo"]["used"], row["photo"])
        self.assertEqual((checks["prong_count"]["status"], checks["points_protected"]["status"]), ("overridden", "overridden"))
        self.assertIn("at least 3", checks["prong_count"]["rule"])  # what the rule said stays in the report

    def test_an_unclear_photo_changes_nothing(self) -> None:
        for image, entry, why in ((self.photo(2), {**self.BARE, "box": [50, 50, 150, 150]}, "blurred"), (self.photo(), {**self.BARE, "box": [50, 50, 80, 80]}, "px wide")):
            with self.subTest(why):
                row, checks = self.judged(entry, image)
                self.assertFalse(row["photo"]["used"])
                self.assertIn(why, " ".join(row["photo"]["why_not"]))
                self.assertEqual((checks["prong_count"]["status"], checks["points_protected"]["status"]), ("fail", "fail"))

    def test_only_what_the_photo_shows_is_overruled(self) -> None:
        _, checks = self.judged({**self.BARE, "shows": {}}, self.photo())
        self.assertEqual((checks["prong_count"]["status"], checks["points_protected"]["status"]), ("overridden", "fail"))

    def test_the_model_must_have_as_many_prongs_as_the_photo(self) -> None:
        _, checks = self.judged({**self.BARE, "prongs": 6, "shows": {}}, self.photo(), stone(*FOUR))
        self.assertEqual(checks["prong_count"]["status"], "fail")
        self.assertIn("the photo shows 6", checks["prong_count"]["detail"])

    def test_enlarging_a_small_photo_does_not_make_it_clear(self) -> None:
        from PIL import Image

        small = Image.fromarray(self.photo()[50:80, 50:80])
        large = np.asarray(small.resize((300, 300), Image.BICUBIC))
        row, _ = self.judged({**self.BARE, "box": [0, 0, 300, 300]}, large)
        self.assertGreater(row["photo"]["prong_px"], 30)
        self.assertFalse(row["photo"]["used"], row["photo"])

    def test_labels_match_as_a_step_file_writes_them(self) -> None:
        rows = [{"stone": "diamond, round 1 10 mm", "center": [0, 0, 0]}, {"stone": "diamond, round 1 10 mm", "center": [5, 0, 0]}]
        entry = {"stone": "Diamond, round 1.10 mm"}
        self.assertIs(prongcheck.evidence_for(rows[1], rows, [entry]), entry)
        self.assertIsNone(prongcheck.evidence_for(rows[1], rows, [{**entry, "at": [0, 0, 0]}]))

    def test_a_box_outside_the_photo_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not lie in the photo"):
            self.judged({**self.BARE, "box": [300, 300, 500, 500]}, self.photo())


@CAD
class SolidTests(unittest.TestCase):
    """Measured on real solids."""

    @staticmethod
    def check(azimuths: tuple[int, ...], cut: str = "round", wire: float = 0.9, **more: object) -> dict:
        from jewelry import claw_head, gem, metal, outline, set_stone

        size = {"round": (6.5,), "pear": (7, 5)}[cut]
        placed = gem(cut, *size)
        head = set_stone(claw_head(outline(cut, *size), claws=azimuths, depth=3, wire_d=wire), placed)
        return prongcheck.prongcheck([metal(head, "18k yellow gold", "head"), placed], **more)

    def test_claw_head(self) -> None:
        report = self.check((45, 135, 225, 315))
        self.assertEqual(report["status"], "pass", report["summary"])
        self.assertEqual(len(report["rows"][0]["grips"]), 4)

    def test_pear_point(self) -> None:
        self.assertEqual(self.check((0, 120, 240), "pear", 0.8)["status"], "pass")
        bare = {line["check"]: line["status"] for line in self.check((60, 180, 300), "pear")["summary"]}
        self.assertEqual([k for k, v in bare.items() if v == "fail"], ["points_protected"])

    def test_bezel_and_loose_stone(self) -> None:
        from jewelry import bezel, gem, metal, outline, set_stone

        placed = gem("round", 5)
        held = prongcheck.prongcheck([metal(set_stone(bezel(outline("round", 5)), placed), "18k yellow gold", "bezel"), placed])
        self.assertEqual((held["status"], held["rows"][0]["setting"]), ("pass", "bezel"))
        from build123d import Box, Pos

        loose = prongcheck.prongcheck([metal(Pos(0, 0, -20) * Box(5, 5, 1), "18k yellow gold", "plate"), placed])
        self.assertEqual((loose["status"], loose["rows"][0]["setting"]), ("fail", "nothing"))

    def test_evidence_must_match_a_stone_and_needs_the_photo(self) -> None:
        entry = [{"stone": "ruby", "box": [0, 0, 50, 50], "prongs": 4}]
        with self.assertRaisesRegex(ValueError, "no stone in the model matches ruby"):
            self.check((45, 135, 225, 315), photo=np.zeros((60, 60, 3), np.uint8), evidence=entry)
        with self.assertRaisesRegex(ValueError, "--photo"):
            self.check((45, 135, 225, 315), evidence=entry)


class WorkflowProngTests(unittest.TestCase):
    """The workflow blocks acceptance while the check fails. CAD is replaced by a stand-in report."""

    # the steps that bring a workflow to a passed geometry gate
    DECOMPOSITION = base.AgentWorkflowTests.DECOMPOSITION
    setUp, tearDown = base.AgentWorkflowTests.setUp, base.AgentWorkflowTests.tearDown
    json_file, pass_stage = base.AgentWorkflowTests.json_file, base.AgentWorkflowTests.pass_stage
    record_inputs, add_geometry_gate = base.AgentWorkflowTests.record_inputs, base.AgentWorkflowTests.add_geometry_gate

    def report(self, status: str, **more: object):
        def run(root, state, step, cad_python, evidence, report_path):  # noqa: ANN001
            report_path.write_text("{}", encoding="utf-8")
            self.evidence = evidence
            checks = [{"check": "prong_count", "status": status, "detail": "2 prongs"}] if status != "pass" else []
            return {"status": status, "stones": 1, "checks": checks, "notes": [], **more}
        return mock.patch.object(agent_workflow, "check_prongs", run)

    def recheck(self, evidence: Path | None = None) -> dict:
        with contextlib.redirect_stdout(io.StringIO()):
            agent_workflow.recheck_prongs(argparse.Namespace(workflow=self.workflow, evidence=evidence, cad_python=None))
        return agent_workflow.active(agent_workflow.load_state(self.workflow))

    def review_file(self) -> Path:
        return self.json_file("review.json", {"reviewer": "agent", "verdict": "acceptable", "source_view": "front", "matches": ["outline"], "mismatches": [], "next_changes": [], "assumptions": []})

    def test_failed_prongs_block_acceptance_until_a_photo_overrules(self) -> None:
        self.add_geometry_gate()
        with self.report("fail"):
            revision = self.recheck()
        self.assertIn("prong check is open", agent_workflow.next_action(revision))
        with self.assertRaisesRegex(ValueError, "prong check is fail .prong_count: 2 prongs"):
            agent_workflow.review(argparse.Namespace(workflow=self.workflow, notes=self.review_file()))
        evidence = self.json_file("prongs.json", {"stones": [{"stone": "diamond", "box": [0, 0, 99, 99], "prongs": 2}]})
        with self.report("overridden"):
            revision = self.recheck(evidence)
        self.assertEqual(self.evidence, self.workflow.resolve() / "revisions/r001/prong_evidence.json")
        self.assertEqual(revision["prongs"]["evidence"], agent_workflow.sha256(evidence))
        agent_workflow.review(argparse.Namespace(workflow=self.workflow, notes=self.review_file()))
        self.assertEqual(agent_workflow.active(agent_workflow.load_state(self.workflow))["stages"]["visual_review"]["status"], "acceptable")
        with self.assertRaisesRegex(ValueError, "already reviewed"):
            self.recheck()

    def test_a_check_that_could_not_run_blocks_too(self) -> None:
        self.add_geometry_gate()
        with self.report("not_checked", error="no build123d"):
            self.recheck()
        with self.assertRaisesRegex(ValueError, "no build123d"):
            agent_workflow.review(argparse.Namespace(workflow=self.workflow, notes=self.review_file()))

    def test_only_labelled_jewelry_is_checked(self) -> None:
        parts = lambda *labels: {"parts": [{"label": label} for label in labels]}  # noqa: E731
        self.assertTrue(agent_workflow.has_set_stones(parts("18k yellow gold ring", "sapphire, pear")))
        self.assertFalse(agent_workflow.has_set_stones(parts("cup", "saucer")))
        self.assertFalse(agent_workflow.has_set_stones({}))


if __name__ == "__main__":
    unittest.main()
