"""img2cad jewelry / render."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import jewelry  # noqa: E402
from jewelry_materials import GEMS, METALS, find_material  # noqa: E402

CAD = unittest.skipUnless(os.environ.get("IMG2CAD_CAD_PYTHON"), "set IMG2CAD_CAD_PYTHON to build CAD")


class MaterialTests(unittest.TestCase):
    def test_labels_name_materials(self) -> None:
        for label, expected in (("18k white gold band", "18k white gold"), ("sapphire, square", "sapphire"), ("pink sapphire", "pink sapphire"),
                                ("Yellow_Gold ring", "18k yellow gold"), ("halo diamond 3", "diamond")):
            self.assertEqual(find_material(label)[1], expected, label)
        for label in ("body", "goldfish", ""):
            self.assertIsNone(find_material(label), label)

    def test_every_material_is_complete(self) -> None:
        for name, values in GEMS.items():
            self.assertTrue(values["ior"] > 1.3 and values["density"] > 2 and 0 < min(values["body"]) <= max(values["body"]) <= 1, name)
        for name, values in METALS.items():
            self.assertTrue(0 < min(values["color"]) <= max(values["color"]) <= 1, name)


class OutlineTests(unittest.TestCase):
    def test_outlines_are_convex_and_have_the_given_size(self) -> None:
        for cut in jewelry.CUTS:
            points = jewelry.outline(cut, 8, 6)
            np.testing.assert_allclose(np.ptp(points, axis=0), (8, 6), atol=0.02, err_msg=cut)
            edges = np.roll(points, -1, axis=0) - points
            after = np.roll(edges, -1, axis=0)
            self.assertTrue((edges[:, 0] * after[:, 1] - edges[:, 1] * after[:, 0] > -1e-9).all(), cut)

    def test_offset_moves_every_side(self) -> None:
        np.testing.assert_allclose(np.ptp(jewelry.outline("square", 4, grow=0.5), axis=0), (5, 5))
        self.assertAlmostEqual(np.linalg.norm(jewelry.outline_point(jewelry.outline("round", 6), 33)), 3, places=2)

    def test_bad_sizes_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown cut"):
            jewelry.outline("blob", 5)
        with self.assertRaisesRegex(ValueError, "positive"):
            jewelry.outline("round", 0)


class RenderSetupTests(unittest.TestCase):
    def test_studio_light_follows_the_camera(self) -> None:
        import render

        studio = {"base": 0.0, "below": 0.0, "soft": 1, "boxes": [(80, 100, -10, 10, 5.0)]}  # one box, to the camera's right
        for toward, right in (((0, -1, 0), (1, 0, 0)), ((1, 0, 0), (0, 1, 0))):
            camera = {"toward": np.array(toward, float), "up": np.array((0, 0, 1.0))}
            light = render.environment(studio, camera, np.array((0, 0, 1.0)), rows=64)
            row, column = np.unravel_index(light.argmax(), light.shape)
            lat, lon = ((row + 0.5) / 64 - 0.5) * math.pi, ((column + 0.5) / 128 - 0.5) * 2 * math.pi
            direction = np.array((math.cos(lat) * math.cos(lon), -math.cos(lat) * math.sin(lon), math.sin(lat)))  # Blender's mapping
            self.assertGreater(direction @ np.array(right, float), 0.9)

    @CAD  # img2cad_lib imports build123d
    def test_fitted_camera_frames_the_model(self) -> None:
        import render

        points = np.array([(x, y, z) for x in (0, 30) for y in (-5, 5) for z in (0, 12)], float)
        camera = render.fitted_camera(points, (0.4, -1, 0.5), 0, 800, 600)
        local = points - camera["target"]
        scale = camera["distance"] / (camera["distance"] - local @ camera["toward"])
        x = camera["origin_px"][0] + local @ camera["right"] * scale / camera["mm_per_px"]
        y = camera["origin_px"][1] - local @ camera["up"] * scale / camera["mm_per_px"]
        self.assertTrue(0 < x.min() and x.max() < 800 and 0 < y.min() and y.max() < 600)
        self.assertAlmostEqual(x.min() + x.max(), 800, places=6)

    def test_materials_and_overrides(self) -> None:
        import render

        self.assertEqual(render.material("ruby, oval", None, {}, 0.1)["kind"], "gem")
        self.assertAlmostEqual(render.material("diamond", None, {}, 0.1)["abbe"], 56, delta=2)  # published: about 55
        self.assertEqual(render.material("body", (1, 0, 0, 1), {}, 0.1)["color"], [1, 0, 0])
        self.assertEqual(render.material("body", None, {"body": "platinum"}, 0.1)["name"], "platinum")
        with self.assertRaisesRegex(ValueError, "unknown material"):
            render.material("body", None, {"body": "cheese"}, 0.1)


@CAD
class CadJewelryTests(unittest.TestCase):
    def test_every_cut_is_one_solid_with_flat_facets(self) -> None:
        from build123d import GeomType

        for cut in jewelry.CUTS:
            stone = jewelry.gem(cut, 8, 6)
            size = stone.bounding_box().size
            self.assertTrue(stone.is_valid, cut)
            self.assertEqual({face.geom_type for face in stone.faces()}, {GeomType.PLANE}, cut)
            self.assertAlmostEqual(size.X, 8, delta=0.03, msg=cut)
            self.assertAlmostEqual(size.Y, 6, delta=0.03, msg=cut)
        brilliant = jewelry.gem("round", 6.5)
        self.assertEqual(sum(abs(face.normal_at().Z) > 1e-6 for face in brilliant.faces()), 57)  # 33 crown + 24 pavilion facets
        self.assertAlmostEqual(brilliant.volume * 3.52 / 200, 1.0, delta=0.08)  # a 6.5 mm brilliant is about 1 ct

    def test_facet_table_from_disk(self) -> None:
        cube = {"v": [[x, y, z] for x in (-1, 1) for y in (-2, 2) for z in (-1, 1)],
                "f": [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "gems.json"
            path.write_text(json.dumps({"BLOCK": cube}), encoding="utf-8")
            stone = jewelry.gem_from_mesh(path, "block", 8, stone="ruby")
            self.assertEqual([round(v, 6) for v in stone.bounding_box().size], [8, 4, 4])
            with self.assertRaisesRegex(ValueError, "no cut"):
                jewelry.gem_from_mesh(path, "heart", 8)

    def test_jewelcraft_cuts_load_as_stones(self) -> None:
        for cut in ("round", "heart", "square"):
            stone = jewelry.gem_from_mesh(jewelry.JEWELCRAFT_GEMS, cut, 6)
            self.assertTrue(stone.is_valid and abs(stone.bounding_box().size.X - 6) < 0.01, cut)

    def test_narrow_shoulders_keep_the_rail_and_the_width(self) -> None:
        width = lambda a: jewelry.between(a, 13, 50, 1.25, 2.6)  # noqa: E731
        body = jewelry.cathedral_band(16.5, 11.75, width=width, thickness=1.67, rail=0.65, start=56, end=13, pinch=0.15, foot=0.89,
                                      arm=lambda a: jewelry.between(a, 13, 25, 0.95, 2.3))
        self.assertEqual((body.is_valid, len(body.solids())), (True, 1))
        self.assertAlmostEqual(body.bounding_box().size.Z, 2.6, delta=0.03)

    def test_settings_hold_the_stone_without_overlap(self) -> None:
        for name, cut, setting in (("basket", "oval", {}), ("u", "round", {"style": "u"}), ("u outside", "round", {"style": "u", "bow": 1.38, "sag": 0.5})):
            stone = jewelry.gem(cut, 6)
            head = jewelry.set_stone(jewelry.claw_head(jewelry.outline(cut, 6), **setting), stone)
            self.assertEqual((head.is_valid, len(head.solids())), (True, 1), name)
            self.assertAlmostEqual(self.overlap(head, stone), 0, places=5, msg=name)
        for cut in ("square", "oval"):
            stone = jewelry.gem(cut, 6)
            collar = jewelry.set_stone(jewelry.bezel(jewelry.outline(cut, 6)), stone)
            self.assertEqual((collar.is_valid, len(collar.solids())), (True, 1), cut)

    def test_a_cut_that_misses_is_refused(self) -> None:
        from build123d import Box, Pos

        with self.assertRaisesRegex(ValueError, "seat failed"):
            jewelry.set_stone(Pos(50, 0, 0) * Box(1, 1, 1), jewelry.gem("round", 5))

    def test_a_wire_that_cannot_bend_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot follow a bend"):
            jewelry.claw_head(jewelry.outline("round", 6), wire_d=1.2, style="u", sag=0.2)

    def test_halo_stones_sit_in_the_plate(self) -> None:
        plate, stones = jewelry.halo(jewelry.outline("round", 6), stone_d=1.6)
        self.assertEqual((plate.is_valid, len(plate.solids())), (True, 1))
        self.assertGreater(len(stones), 8)
        self.assertAlmostEqual(self.overlap(plate, stones[0]), 0, places=5)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            jewelry.halo(jewelry.outline("round", 6), stone_d=1.6, count=99)

    def test_bands_keep_the_bore(self) -> None:
        bands = {profile: jewelry.band(16.5, 2.4, 1.6, profile) for profile in ("d", "court", "flat")}
        bands["cathedral"] = jewelry.cathedral_band(16.5, top=11.5)
        for name, ring in bands.items():
            self.assertEqual((ring.is_valid, len(ring.solids())), (True, 1), name)
            radii = [math.hypot(p.X, p.Y) for edge in ring.edges() for p in (edge @ 0, edge @ 0.5, edge @ 1)]
            self.assertGreater(min(radii), 8.249, name)
            self.assertLess(min(radii), 8.45, name)
        self.assertGreater(bands["cathedral"].bounding_box().size.Y, bands["court"].bounding_box().size.Y + 0.5)
        with self.assertRaisesRegex(ValueError, "above the rail"):
            jewelry.cathedral_band(16.5, top=9)

    def test_engraving_cuts_into_the_band(self) -> None:
        ring = jewelry.band(16.5, 3, 1.8, "flat")
        letters = jewelry.engraving("750", 16.5, size=1.2, depth=0.15)
        cut = ring.cut(*letters)
        self.assertEqual((cut.is_valid, len(cut.solids())), (True, 1))
        self.assertLess(cut.volume, ring.volume - 0.05)
        reach = max(math.hypot(v.X, v.Y) for letter in letters for v in letter.vertices())
        self.assertLess(reach, 8.25 + 0.25)

    @unittest.skipUnless(importlib.util.find_spec("bpy"), "needs Blender's bpy module")
    def test_render_draws_metal_and_stone_through_the_photo_camera(self) -> None:
        import render
        from build123d import Box, Pos
        from img2cad_lib import ImageFrame
        from PIL import Image

        bar = jewelry.metal(Pos(-3, 0, 0) * Box(4, 4, 4), "18k yellow gold", "bar")
        ruby = Pos(4, 0, 0) * jewelry.gem("round", 4, stone="ruby")
        ruby.label = "ruby, round"
        frame = ImageFrame(mm_per_px=0.1, origin_px=(70, 40), view=(0, 0, 1))
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "x.png"
            report = render.render([bar, ruby], out, frame=frame, size=(160, 80), samples=16)
            pixels = np.asarray(Image.open(out)).astype(int)
        self.assertEqual(report["materials"], {"18k yellow gold bar": "18k yellow gold", "ruby, round": "ruby"})
        self.assertEqual(pixels[2, 2].tolist(), [255, 255, 255])
        covered = np.flatnonzero((pixels.min(axis=2) < 250).any(axis=0))
        self.assertAlmostEqual(covered.min(), 20, delta=1)  # bar from x = -5: 70 - 50
        self.assertAlmostEqual(covered.max(), 129, delta=1)  # stone to x = 6: 70 + 60
        red, green, blue = pixels[30:50, 100:120].reshape(-1, 3).mean(axis=0)
        self.assertGreater(red, 1.5 * max(green, blue))

    @staticmethod
    def overlap(a, b) -> float:
        shared = a.intersect(b)
        return sum(getattr(s, "volume", 0) for s in shared) if shared else 0.0


if __name__ == "__main__":
    unittest.main()
