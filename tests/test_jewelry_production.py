"""img2cad fit / castcheck / rhino, and claws made from the stone."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import castcheck  # noqa: E402
import fit_photo  # noqa: E402

CAD = unittest.skipUnless(os.environ.get("IMG2CAD_CAD_PYTHON"), "set IMG2CAD_CAD_PYTHON to build CAD")
RHINO = unittest.skipUnless(importlib.util.find_spec("rhino3dm"), "needs rhino3dm")

MODEL = '''
class Frame:
    def project(self, x, y, z):
        return 10 * x, 10 * z
IMAGE_FRAME = Frame()
SIDE = 2.0  # [1, 4]
RISE = 1.0  # [0, 3]
HIDDEN = 1.5  # [1, 2]
def landmarks():
    return {"claws": [(SIDE, 0, 0), (-SIDE, 0, 0)], "edge": [(-5, 0, RISE), (5, 0, RISE)]}
'''


class FitTests(unittest.TestCase):
    targets = fit_photo.read_targets({"claws": {"points": [[30, 0], None]}, "edge": {"points": [[-20, 22], [7, 22]], "kind": "curve"}})

    def test_distance_per_element(self) -> None:
        rows = {row["element"]: row for row in fit_photo.measure(self.targets, fit_photo.landmarks_px(MODEL, Path("model.py")))}
        self.assertEqual((rows["claws"]["mean_px"], rows["claws"]["points"]), (10, 1))  # the hidden claw is not counted
        self.assertEqual((rows["edge"]["mean_px"], rows["edge"]["points"]), (12, 2))

    def test_wrong_targets_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "no landmark named 'halo'"):
            fit_photo.measure({"halo": self.targets["edge"]}, fit_photo.landmarks_px(MODEL, Path("model.py")))
        with self.assertRaisesRegex(ValueError, "kind"):
            fit_photo.read_targets({"a": {"points": [[1, 2]], "kind": "blob"}})

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "needs scipy")
    def test_fit_finds_the_parameters_and_leaves_the_hidden_one(self) -> None:
        fitted, report = fit_photo.fit(MODEL, Path("model.py"), self.targets, ["SIDE", "RISE", "HIDDEN"], hold=0.05)
        found = {p["name"]: p["to"] for p in report["parameters"]}
        self.assertAlmostEqual(found["SIDE"], 3.0, places=2)
        self.assertAlmostEqual(found["RISE"], 2.2, places=2)
        self.assertAlmostEqual(found["HIDDEN"], 1.5, places=3)
        self.assertLess(max(row["mean_px"] for row in report["elements"]), 0.1)


class PlacesTests(unittest.TestCase):
    def test_one_place_per_neighbourhood(self) -> None:
        points = np.array([[0, 0, 0], [0.1, 0, 0], [5, 0, 0], [9, 0, 0.0]])
        found = castcheck.places(points, np.array([0.3, 0.2, 0.4, 2.0]), limit=0.8)
        self.assertEqual([place["mm"] for place in found], [0.2, 0.4])


def solitaire(claws=(45, 135, 225, 315), wire: float = 0.8, seat: bool = True):
    from build123d import Align, Cylinder, Pos
    from jewelry import gem, metal, prong, set_stone

    stone = gem("round", 5)
    base = Pos(0, 0, -3.6) * Cylinder(3.4, 1.2, align=(Align.CENTER, Align.CENTER, Align.MIN))
    body = base.fuse(*[piece for a in claws for piece in prong(stone, a, wire, depth=3)])
    body = set_stone(body, stone) if seat else body
    return [metal(body, "18k yellow gold", "head"), stone]


@CAD
class CadTests(unittest.TestCase):
    def test_prong_follows_each_cut(self) -> None:
        from jewelry import gem, prong

        for cut, size in (("round", (4,)), ("oval", (6, 4)), ("princess", (4,))):
            for piece in prong(gem(cut, *size), 45, 0.6):
                self.assertTrue(piece.is_valid and len(piece.solids()) == 1, cut)

    def test_thickness_of_known_bodies(self) -> None:
        from build123d import Box, Cylinder, Sphere

        for body, expected in ((Box(1, 1, 8), 1.0), (Cylinder(0.3, 8), 0.6), (Sphere(3) - Sphere(2.6), 0.4)):
            _, thick = castcheck.ball_thickness([castcheck.mesh(body)], samples=1500, cloud=40000)
            self.assertAlmostEqual(float(np.median(thick)), expected, delta=0.06)

    def test_open_part_is_not_closed(self) -> None:
        from build123d import Box, Shell

        box = Box(1, 1, 1)
        self.assertTrue(castcheck.closed(box))
        self.assertFalse(castcheck.closed(Shell(box.faces()[:5])))

    def statuses(self, parts) -> dict[str, str]:
        return {c["check"]: c["status"] for c in castcheck.castcheck(parts)["checks"]}

    def test_a_good_head_passes_and_faults_are_named(self) -> None:
        good = self.statuses(solitaire())
        self.assertNotIn("fail", good.values(), good)
        self.assertEqual(self.statuses(solitaire(seat=False))["stone_overlap"], "fail")
        self.assertEqual(self.statuses(solitaire(claws=(0, 60)))["stones_held"], "fail")
        self.assertEqual(self.statuses(solitaire(wire=0.3))["metal_thickness"], "fail")

    @RHINO
    def test_3dm_holds_closed_nurbs_solids_in_the_same_place(self) -> None:
        import rhino3dm
        from build123d import Box, Cone, Cylinder, Sphere, Torus
        from rhino_export import write_3dm

        parts = [*solitaire(), Sphere(2) - Box(1, 1, 9), Cone(2, 0, 3), Torus(3, 1), Box(4, 4, 4) - Cylinder(1, 9)]
        with tempfile.TemporaryDirectory() as folder:
            report = write_3dm(parts, Path(folder) / "x.3dm")
            objects = list(rhino3dm.File3dm.Read(str(Path(folder) / "x.3dm")).Objects)
        self.assertEqual((report["solids"], report["read_back_as_closed_solids"], report["problems"]), (6, 6, []))
        for part, item in zip(parts, objects):
            self.assertIsInstance(item.Geometry, rhino3dm.Brep)
            self.assertEqual(len(item.Geometry.Faces), len(part.faces()))
            for vertex in part.vertices():
                near = min(np.linalg.norm(np.array(tuple(vertex)) - (v.Location.X, v.Location.Y, v.Location.Z)) for v in item.Geometry.Vertices)
                self.assertLess(near, 1e-4)
        self.assertEqual(objects[0].Attributes.Name, parts[0].label)


if __name__ == "__main__":
    unittest.main()
