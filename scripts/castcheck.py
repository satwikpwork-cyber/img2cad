#!/usr/bin/env python3
"""Can this piece of jewelry be cast and set? Checks a STEP file or model.py whose parts are labelled as metals and stones.

    img2cad castcheck ring.step
    img2cad castcheck ring.step --bore 16.5          # ring axis = Z: also checks the shank and the space under the stones

Checks, each pass, warn or fail:

* `watertight`     every part is a valid closed solid, with no open edge
* `one_casting`    the metal is one connected body (separate metal parts, such as white claw tips, are named)
* `stone_overlap`  no stone runs into the metal or another stone (exact volumes from the CAD kernel)
* `stones_held`    metal lies over the edge of each stone on more than one side, so it cannot lift out
* `stone_spacing`  distance between neighbouring stones
* `metal_thickness`  the thickest ball that fits inside the metal at each place, so corners do not count as thin. Up to 2 %
  of the surface may be under the claw limit: every stone seat ends in a sharp edge
* `shank` and `under_stones`  with --bore: the thinnest place of the band away from the stones, and from each stone's
  lowest point to the finger

The default limits are common published ones, not a promise by your caster: 0.45 mm claws, 0.5 mm other details,
0.15 mm between stones and 0.5 mm under them (Stuller, CAD/CAM production standards), 0.8 mm walls and a 1.0 mm
band (i.materialise, cast gold). Polishing takes off up to another 0.2 mm. Ask your caster and pass theirs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from jewelry_materials import find_material  # noqa: E402
from printcheck import triangle_geometry, weld  # noqa: E402
from render import triangles  # noqa: E402


_MESHES: dict[tuple, tuple] = {}


def mesh(part, tolerance: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    key = id(part), tolerance
    if key not in _MESHES:
        vertices, _, faces = triangles(part, tolerance, 0.15)  # warns about a face too small to mesh and goes on
        _MESHES[key] = part, weld(vertices.astype(float)[faces].reshape(-1, 3))  # keeps the part, so its id stays its own
    return _MESHES[key][1]


def surface_points(vertices: np.ndarray, triangles: np.ndarray, count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spread points on a mesh, with the outward normal at each."""
    normals, areas, _ = triangle_geometry(vertices, triangles)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(triangles), size=count, p=areas / areas.sum())
    a, b = np.sqrt(rng.random(count)), rng.random(count)
    corners = vertices[triangles[pick]]
    return (1 - a)[:, None] * corners[:, 0] + (a * (1 - b))[:, None] * corners[:, 1] + (a * b)[:, None] * corners[:, 2], normals[pick]


def ball_thickness(meshes: list[tuple[np.ndarray, np.ndarray]], samples: int = 5000, cloud: int = 60000) -> tuple[np.ndarray, np.ndarray]:
    """(points, thickness): the diameter of the largest ball inside the metal that reaches each surface point.

    A ball cannot fill a corner, so it also counts for the points within 1.75 radii of its centre: a square bar
    measures its side everywhere, not zero along its edges. Touching bodies are measured as one: the faces where
    they meet are left out.
    """
    from scipy.spatial import cKDTree

    areas = np.array([triangle_geometry(*m)[1].sum() for m in meshes])
    shares = areas / areas.sum()

    def spread(count: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [surface_points(*m, max(50, round(count * share)), seed) for m, share in zip(meshes, shares)]

    around, picked = spread(cloud, 1), spread(samples, 0)
    if len(meshes) > 1:
        near = 1.5 * math.sqrt(areas.sum() / cloud)
        trees = [cKDTree(points) for points, _ in around]

        def outside(own: int, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
            keep = np.ones(len(points), bool)
            for other, tree in enumerate(trees):
                if other != own:
                    gap, index = tree.query(points, distance_upper_bound=near)
                    met = np.isfinite(gap)
                    met[met] = (around[other][1][index[met]] * normals[met]).sum(axis=1) < -0.99
                    keep &= ~met
            return keep

        kept = [[(p[k], n[k]) for i, (p, n) in enumerate(group) for k in [outside(i, p, n)]] for group in (around, picked)]
        around, picked = kept
    around = np.concatenate([p for p, _ in around])
    points, normals = (np.concatenate(part) for part in zip(*picked))
    samples, tree = len(points), cKDTree(around)
    radius = np.full(samples, float(np.ptp(around, axis=0).max()) / 2)
    active = np.arange(samples)
    for _ in range(40):  # shrink each ball that touches its point until no other surface is inside it
        centres = points[active] - normals[active] * radius[active, None]
        gap, near = tree.query(centres)
        inside = gap < radius[active] * (1 - 1e-3) - 1e-4
        active, near = active[inside], near[inside]
        if not len(active):
            break
        across = points[active] - around[near]
        lean = (normals[active] * across).sum(axis=1)
        radius[active] = np.where(lean > 1e-9, np.minimum((across ** 2).sum(axis=1) / np.maximum(2 * lean, 1e-12), 0.999 * radius[active]), 0.5 * radius[active])
    centres = points - normals * radius[:, None]
    thick = 2 * radius
    for start in range(0, samples, 500):
        covered = np.linalg.norm(points[start:start + 500, None] - centres[None], axis=2) <= 1.75 * radius
        thick[start:start + 500] = np.where(covered, 2 * radius, 0).max(axis=1)
    return points, thick


def places(points: np.ndarray, thick: np.ndarray, limit: float, reach: float = 0.8, most: int = 5) -> list[dict[str, Any]]:
    """The thinnest spots, one per neighbourhood."""
    found = []
    for i in np.argsort(thick):
        if thick[i] >= limit or len(found) == most:
            break
        if all(np.linalg.norm(points[i] - np.array(f["at"])) > reach for f in found):
            found.append({"at": [round(float(v), 2) for v in points[i]], "mm": round(float(thick[i]), 2)})
    return found


def closed(part) -> bool:
    """Asked of the CAD itself: a mesh can show hairline gaps at faces narrower than its rounding."""
    from OCP.BRep import BRep_Tool

    solids = part.solids()
    return bool(part.is_valid and solids and len(part.faces()) == sum(len(s.faces()) for s in solids)
                and all(BRep_Tool.IsClosed_s(shell.wrapped) for shell in part.shells()))


def common_volume(one, two) -> float:
    a, b = one.bounding_box(), two.bounding_box()
    if any(getattr(a.max, k) <= getattr(b.min, k) or getattr(b.max, k) <= getattr(a.min, k) for k in "XYZ"):
        return 0.0
    both = one.intersect(two)
    return float(sum(getattr(s, "volume", 0.0) for s in (both if isinstance(both, (list, tuple)) else [both]))) if both else 0.0


def stone_axis(stone) -> np.ndarray:
    """From the culet to the table: the table is the stone's largest flat face."""
    table = max((f for f in stone.faces()), key=lambda f: f.area)
    return np.array(tuple(table.normal_at(table.center())))


def held(stone, metal_mesh: tuple[np.ndarray, np.ndarray]) -> tuple[int, float]:
    """(places with metal over the stone's edge, widest free angle between them in degrees)."""
    from printcheck import ray_hits

    axis = stone_axis(stone)
    points, normals = surface_points(*mesh(stone), 700)
    middle = np.array(tuple(stone.center()))
    flat = points - middle - ((points - middle) @ axis)[:, None] * axis
    far = np.linalg.norm(flat, axis=1)
    edge = (normals @ axis > 0.3) & (far > 0.55 * far.max())  # the crown near the girdle
    points, flat = points[edge], flat[edge]
    near = np.linalg.norm(metal_mesh[0][metal_mesh[1]].mean(axis=1) - middle, axis=1) < 2.5 * far.max()
    hits = ray_hits(points + 1e-3 * axis, np.broadcast_to(axis, points.shape), metal_mesh[0], metal_mesh[1][near]) if near.any() else np.full(len(points), np.inf)
    side = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
    side /= np.linalg.norm(side)
    turn = np.sort(np.degrees(np.arctan2(flat @ np.cross(axis, side), flat @ side))[hits < 0.6] % 360)
    if not len(turn):
        return 0, 360.0
    steps = np.diff(np.append(turn, turn[0] + 360))
    return int((steps > 15).sum()) or 1, float(steps.max())


def castcheck(parts: list, bore: float | None = None, claw: float = 0.45, detail: float = 0.5, wall: float = 0.8, band: float = 1.0,
              spacing: float = 0.15, under: float = 0.5) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, status: str, detail_text: str, **values: Any) -> None:
        checks.append({"check": name, "status": status, "detail": detail_text, **values})

    kinds = [(find_material(part.label or "") or ("",))[0] for part in parts]
    metals, stones = ([p for p, k in zip(parts, kinds) if k == kind] for kind in ("metal", "gem"))
    unknown = [p.label or "unnamed" for p, k in zip(parts, kinds) if not k]
    if not metals:
        raise ValueError("no part is labelled as a metal; name the material in the label, for example '18k yellow gold ring'")
    if unknown:
        check("labels", "warn", f"not checked, no known metal or stone in the label: {', '.join(unknown[:6])}")

    meshes = [mesh(part) for part in metals]
    leaky = [p.label for p in metals + stones if not closed(p)]
    check("watertight", "fail" if leaky else "pass", f"not a closed solid: {', '.join(leaky[:6])}" if leaky else f"all {len(metals) + len(stones)} parts are closed")

    ring = max(metals, key=lambda p: p.volume)
    bodies = sum(len(p.solids()) for p in metals)
    apart = [p.label for p in metals if p is not ring and p.distance_to(ring) > 1e-3]
    check("one_casting", "fail" if apart or len(ring.solids()) > 1 else ("warn" if bodies > 1 else "pass"),
          f"metal that touches nothing: {', '.join(apart[:6])}" if apart else f"{ring.label} is in {len(ring.solids())} pieces" if len(ring.solids()) > 1
          else f"{bodies} metal bodies: join them, or cast and solder them separately" if bodies > 1 else "the metal is one body", bodies=bodies)

    if stones:
        crossing = []
        for i, stone in enumerate(stones):
            for other in metals + stones[i + 1:]:
                volume = common_volume(stone, other)
                if volume > 1e-3 * stone.volume:
                    crossing.append(f"{stone.label} and {other.label} ({volume:.3f} mm3)")
        check("stone_overlap", "fail" if crossing else "pass", "; ".join(crossing[:6]) if crossing else "no stone runs into metal or another stone")

        offsets = np.cumsum([0] + [len(v) for v, _ in meshes])
        whole = np.concatenate([v for v, _ in meshes]), np.concatenate([t + o for (_, t), o in zip(meshes, offsets)])
        loose, grips = [], []
        for stone in stones:
            count, free = held(stone, whole)
            grips.append(count)
            if free > 200:  # two opposite claws leave just under 180 degrees
                loose.append(f"{stone.label} ({count} place{'s' * (count != 1)}, {free:.0f} degrees free)")
        check("stones_held", "fail" if loose else "pass", "can lift out: " + "; ".join(loose[:6]) if loose
              else f"every stone has metal over its edge in {min(grips)} or more places", places=grips)

        if len(stones) > 1:
            gap, pair = min((a.distance_to(b), f"{a.label} and {b.label}") for i, a in enumerate(stones) for b in stones[i + 1:])
            check("stone_spacing", "pass" if gap >= spacing else "fail", f"closest stones are {gap:.2f} mm apart ({pair}); limit {spacing:g} mm", mm=round(gap, 3))

    points, thick = ball_thickness(meshes)
    below = lambda limit: float((thick < limit).mean())  # noqa: E731
    status = "fail" if below(claw) > 0.02 else ("warn" if below(wall) > 0.01 else "pass")
    check("metal_thickness", status, f"thinnest {np.percentile(thick, 1):.2f} mm; {below(claw):.0%} of the surface is under {claw:g} mm (claws), "
          f"{below(detail):.0%} under {detail:g} mm (details), {below(wall):.0%} under {wall:g} mm (walls)",
          thinnest_mm=round(float(np.percentile(thick, 1)), 3), under_claw=round(below(claw), 4), under_detail=round(below(detail), 4),
          under_wall=round(below(wall), 4), thinnest_places=places(points, thick, wall))

    if bore:
        turn = np.arctan2(points[:, 1], points[:, 0])
        middle = [np.array(tuple(s.center())) for s in stones] or [np.array([0.0, -1.0, 0.0])]
        head = np.arctan2(sum(m[1] for m in middle), sum(m[0] for m in middle))
        away = np.abs((turn - head + math.pi) % (2 * math.pi) - math.pi) > math.radians(50)
        shank = float(np.percentile(thick[away], 2))
        at = points[away][np.argmin(np.abs(thick[away] - shank))]
        check("shank", "pass" if shank >= band else "fail", f"the band's thinnest place is {shank:.2f} mm; limit {band:g} mm", mm=round(shank, 3),
              at=[round(float(v), 2) for v in at])
        rooms = [(float(np.linalg.norm(mesh(s)[0][:, :2], axis=1).min()) - bore / 2, s.label) for s in stones]
        if rooms:
            room, label = min(rooms)
            check("under_stones", "pass" if room >= under else "fail", f"{label} comes within {room:.2f} mm of the finger; limit {under:g} mm", mm=round(room, 3))

    order = ("pass", "warn", "fail")
    return {"status": max((c["status"] for c in checks), key=order.index), "metal_volume_mm3": round(float(sum(p.volume for p in metals)), 2), "stones": len(stones),
            "limits_mm": {"claw": claw, "detail": detail, "wall": wall, "band": band, "stone_spacing": spacing, "under_stones": under}, "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="STEP file, or model.py (runs it; read it first)")
    parser.add_argument("--bore", type=float, help="finger hole diameter in mm, for a ring round the Z axis")
    parser.add_argument("--claw", type=float, default=0.45, help="thinnest claw, mm (thinner anywhere fails)")
    parser.add_argument("--detail", type=float, default=0.5, help="thinnest other detail, mm (reported)")
    parser.add_argument("--wall", type=float, default=0.8, help="usual wall, mm (thinner warns)")
    parser.add_argument("--band", type=float, default=1.0, help="thinnest band, mm")
    parser.add_argument("--spacing", type=float, default=0.15, help="least distance between stones, mm")
    parser.add_argument("--under", type=float, default=0.5, help="least distance from a stone to the finger, mm")
    args = parser.parse_args()
    from render import load

    try:
        report = castcheck(load(args.model)[0], args.bore, args.claw, args.detail, args.wall, args.band, args.spacing, args.under)
    except (ValueError, OSError) as error:
        print(f"img2cad castcheck: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 1 if report["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
