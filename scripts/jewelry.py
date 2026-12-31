#!/usr/bin/env python3
"""Jewelry parts as B-rep solids: cut stones, claw heads, bezels, halos, ring bands, engraving.

    img2cad jewelry list
    img2cad jewelry gem --cut oval --length 8 --width 6 --stone emerald --out oval.step

Or from model.py (the worker puts this directory on sys.path):

    from jewelry import gem, claw_head, bezel, halo, band, cathedral_band, engraving, on_ring, set_stone, metal

Conventions
* Millimetres. A ring's axis is Z and the main stone points toward -Y (the front view).
* Stones and settings are built in a stone frame: girdle at z = 0, table toward +Z. `on_ring(height)`
  is the plane that puts them on the ring, with the girdle `height` above the ring centre.
* Labels carry the material ("diamond, round", "18k yellow gold band"), which `img2cad render` reads.

Stones are convex polyhedra: every facet is one flat B-rep face, computed as an intersection of half
spaces. Proportions are typical textbook values (table 56 %, crown 34.5 deg, pavilion 40.8 deg for a
round brilliant), not a grading model: change `table`, `crown` and `pavilion` to match a photo.
`gem_from_mesh` builds a stone from a facet table: JewelCraft's 17 cuts (`JEWELCRAFT_GEMS`, a GPL file) or your own.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Callable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jewelry_materials import GEMS, METALS  # noqa: E402

JEWELCRAFT_GEMS = Path(__file__).resolve().parent / "jewelcraft_gems" / "gem_meshes.json"  # GPL-3.0-or-later, see its NOTICE.md
BRILLIANT = ("round", "oval", "cushion", "pear", "marquise", "trillion")
STEP = ("emerald", "asscher", "square", "baguette")
CUTS = (*BRILLIANT, *STEP, "princess")
# Typical length : width when only one size is given.
RATIO = {"oval": 1.35, "pear": 1.5, "marquise": 2.0, "emerald": 1.4, "baguette": 2.5}


# -- outlines ---------------------------------------------------------------------------------------

def outline(cut: str, length: float, width: float | None = None, grow: float = 0.0, segments: int = 64) -> np.ndarray:
    """The stone's girdle outline as counter-clockwise points (x along the length), grown outward by `grow`."""
    if cut not in CUTS:
        raise ValueError(f"unknown cut {cut!r}; choose from {', '.join(CUTS)}")
    if width is None:
        width = length / RATIO.get(cut, 1.0)
    if not (length > 0 and width > 0):
        raise ValueError("length and width must be positive")
    a, b = length / 2, width / 2
    t = np.arange(segments) * 2 * math.pi / segments
    if cut in ("round", "oval"):
        points = np.column_stack([a * np.cos(t), b * np.sin(t)])
    elif cut == "cushion":  # superellipse
        points = np.column_stack([a * _signed_power(np.cos(t), 0.62), b * _signed_power(np.sin(t), 0.62)])
    elif cut == "marquise":  # two arcs that meet in points
        radius = (a * a + b * b) / (2 * b)
        half = math.asin(a / radius)
        s = np.linspace(-half, half, segments // 2, endpoint=False)
        side = np.column_stack([radius * np.sin(s), radius * (1 - np.cos(s)) - b])
        points = np.vstack([side, -side])
    elif cut == "pear":  # semi-ellipse at -x, two arcs to the point at +x
        nose = -a + b  # centre of the round end
        s = np.linspace(math.pi / 2, 3 * math.pi / 2, segments // 2)
        head = np.column_stack([nose + b * np.cos(s), b * np.sin(s)])
        run = a - nose
        radius = (run * run + b * b) / (2 * b)
        u = np.linspace(0, math.asin(min(1.0, run / radius)), segments // 4 + 1)[1:]
        lower = np.column_stack([nose + radius * np.sin(u), -b + radius * (1 - np.cos(u))])
        points = np.vstack([head, lower, (lower * (1, -1))[-2::-1]])
    elif cut == "trillion":  # rounded triangle, one corner at +x
        r = 1 / (1 + 0.13 * (1 - np.cos(3 * t)))
        points = np.column_stack([r * np.cos(t), r * np.sin(t)])
        low, high = points.min(axis=0), points.max(axis=0)
        points = (points - (low + high) / 2) * (length, width) / (high - low)
    else:
        corner = {"emerald": 0.16, "asscher": 0.29}.get(cut, 0.0) * 2 * min(a, b)
        points = np.array([(a, -b), (a, b), (-a, b), (-a, -b)], dtype=float) if not corner else np.array(
            [(a - corner, -b), (a, -b + corner), (a, b - corner), (a - corner, b), (-a + corner, b), (-a, b - corner),
             (-a, -b + corner), (-a + corner, -b)], dtype=float)
    return offset_outline(points, grow) if grow else points


def _signed_power(value: np.ndarray, power: float) -> np.ndarray:
    return np.sign(value) * np.abs(value) ** power


def offset_outline(points: np.ndarray, distance: float) -> np.ndarray:
    """Move a convex outline outward (positive) or inward by `distance`, mitring the corners."""
    normals = _edge_normals(points)
    heights = (points * normals).sum(axis=1) + distance
    moved = []
    for i in range(len(points)):
        pair = np.array([normals[i - 1], normals[i]])
        if abs(np.linalg.det(pair)) < 1e-9:
            moved.append(points[i] + normals[i] * distance)
        else:
            moved.append(np.linalg.solve(pair, [heights[i - 1], heights[i]]))
    return np.array(moved)


def _edge_normals(points: np.ndarray) -> np.ndarray:
    edges = np.roll(points, -1, axis=0) - points
    return np.column_stack([edges[:, 1], -edges[:, 0]]) / np.linalg.norm(edges, axis=1)[:, None]


def outline_point(points: np.ndarray, azimuth: float) -> np.ndarray:
    """Where the ray at `azimuth` degrees from the centre leaves the outline."""
    ray = np.array([math.cos(math.radians(azimuth)), math.sin(math.radians(azimuth))])
    normals = _edge_normals(points)
    facing = normals @ ray
    ahead = facing > 1e-9
    return ray * ((points * normals).sum(axis=1)[ahead] / facing[ahead]).min()


# -- stones -----------------------------------------------------------------------------------------

def _planes(cut: str, length: float, width: float, table: float, crown: float, pavilion: float, girdle: float) -> list[tuple]:
    """Half spaces (nx, ny, nz, offset) with n . x <= offset."""
    points = outline(cut, length, width)
    half = min(length, width) / 2
    g = girdle * half  # half the girdle thickness
    top, bottom = g + crown * half, g + pavilion * half
    planes = [(0.0, 0.0, 1.0, top)]
    normals = _edge_normals(points)
    planes += [(nx, ny, 0.0, nx * px + ny * py) for (nx, ny), (px, py) in zip(normals, points)]

    def support(azimuth: float) -> float:
        return float((points @ (math.cos(azimuth), math.sin(azimuth))).max())

    def facet(azimuth: float, r1: float, z1: float, r2: float, z2: float) -> None:
        """The plane facing `azimuth` through (r1, z1) and (r2, z2), r measured along the azimuth."""
        n = np.array([z1 - z2, r2 - r1]) if z1 != z2 else np.array([0.0, 1.0])
        if n[0] < 0:
            n = -n
        n = n / np.linalg.norm(n)
        planes.append((n[0] * math.cos(azimuth), n[0] * math.sin(azimuth), n[1], n[0] * r1 + n[1] * z1))

    if cut in STEP:
        c, p = crown * half, pavilion * half
        # (inset from the girdle, height) at each row's far edge: steep near the girdle, flatter further in.
        rows_up = [(0.0, g), (0.36 * (1 - table), g + 0.50 * c), (0.70 * (1 - table), g + 0.82 * c), (1 - table, top)]
        rows_down = [(0.0, -g), (0.24, -g - 0.40 * p), (0.56, -g - 0.74 * p), (1.0, -bottom)]
        for azimuth in np.arctan2(normals[:, 1], normals[:, 0]):
            h = support(azimuth)
            for rows in (rows_up, rows_down):
                for (i1, z1), (i2, z2) in zip(rows, rows[1:]):
                    facet(azimuth, h - i1 * half, z1, h - i2 * half, z2)
        return planes

    if cut == "princess":
        for k in range(4):
            side = k * math.pi / 2
            a = support(side)
            facet(side, a, g, table * a + 0.10 * half, top - 0.25 * crown * half)
            facet(side, table * a + 0.10 * half, top - 0.25 * crown * half, table * a, top)
            facet(side, a, -g, 0.72 * a, -g - 0.42 * pavilion * half)
            for turn, reach in ((9, 0.42), (18, 0.24), (27, 0.10)):  # chevrons fan out from the corners
                for sign in (-1, 1):
                    azimuth = side + sign * math.radians(turn)
                    facet(azimuth, support(azimuth), -g, reach * support(azimuth), -bottom + 0.75 * reach * pavilion * half)
            corner = side + math.pi / 4
            facet(corner, support(corner), g, 0.62 * support(corner), top)
            facet(corner, support(corner), -g, 0.0, -bottom)
        return planes

    mains = 6 if cut == "trillion" else 8
    step = math.pi / mains  # main facet to the neighbouring star
    lengthwise = max(length, width) / min(length, width)

    def azimuth_at(t: float) -> float:
        """Facet direction at outline parameter t: normals of the matching ellipse, so long stones spread evenly."""
        return math.atan2(math.sin(t) * length, math.cos(t) * width) if lengthwise > 1.001 else t

    c, p = crown * half, pavilion * half
    corner = table  # table corners lie on the main facets
    star_in = corner * math.cos(step)
    star_out = star_in + 0.52 * (1 - star_in)
    star_z = top - c * (star_out * math.cos(step) - corner) / (1 - corner)
    low = 0.22  # lower halves reach 78 % of the way to the culet
    low_z = -bottom + p * low * math.cos(step)
    for k in range(mains):
        t = 2 * step * k
        a = azimuth_at(t)
        h = support(a)
        facet(a, h, g, corner * h, top)
        facet(a, h, -g, 0.0, -bottom)
        s = azimuth_at(t + step)
        facet(s, star_in * support(s), top, star_out * support(s), star_z)
        for sign in (-1, 1):
            b = azimuth_at(t + sign * step / 2)
            hb = support(b)
            facet(b, hb, g, star_out * math.cos(step / 2) * hb, star_z)
            facet(b, hb, -g, low * math.cos(step / 2) * hb, low_z)
    return planes


def _polyhedron(planes: Sequence[tuple]) -> list[np.ndarray]:
    """Face polygons (outward, counter-clockwise) of the intersection of half spaces around the origin."""
    from scipy.spatial import HalfspaceIntersection

    array = np.array(planes, dtype=float)
    if (array[:, 3] <= 0).any():
        raise ValueError("stone proportions leave no volume around the girdle plane")
    while True:
        raw = HalfspaceIntersection(np.column_stack([array[:, :3], -array[:, 3]]), np.zeros(3)).intersections
        raw = raw[np.isfinite(raw).all(axis=1)]
        size = np.ptp(raw, axis=0).max()
        vertices = raw[:0]
        for point in raw:
            if not len(vertices) or np.linalg.norm(vertices - point, axis=1).min() > 1e-7 * size:
                vertices = np.vstack([vertices, point])
        polygons, keep = [], []
        for nx, ny, nz, offset in array:
            normal = np.array([nx, ny, nz])
            on = vertices[np.abs(vertices @ normal - offset) < 1e-7 * size]
            if len(on) < 3:
                keep.append(True)  # touches nothing: harmless
                continue
            u = np.cross(normal, (0.0, 0.0, 1.0) if abs(nz) < 0.9 else (1.0, 0.0, 0.0))
            u /= np.linalg.norm(u)
            flat = on - on.mean(axis=0)
            polygon = on[np.argsort(np.arctan2(flat @ np.cross(normal, u), flat @ u))]
            area = 0.5 * np.linalg.norm(np.cross(polygon, np.roll(polygon, -1, axis=0)).sum(axis=0))
            keep.append(area > 2e-6 * size * size)
            polygons.append(polygon)
        if all(keep):
            return polygons
        array = array[keep]  # drop sliver facets and let their neighbours close the gap


def _solid(polygons: Sequence[np.ndarray], tolerance: float = 1e-6):
    """One B-rep solid from closed planar polygons."""
    from build123d import Face, Shell, Solid, Vector, Wire
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from build123d import downcast

    size = np.ptp(np.vstack(polygons), axis=0).max()
    sewing = BRepBuilderAPI_Sewing(tolerance * size)
    for polygon in polygons:
        sewing.Add(Face(Wire.make_polygon([Vector(*map(float, p)) for p in polygon], close=True)).wrapped)
    sewing.Perform()
    explorer = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    if not explorer.More():
        raise ValueError("facets do not close into a stone")
    solid = Solid(Shell(downcast(explorer.Current())))
    if solid.volume < 0:
        solid = Solid(solid.wrapped.Reversed())
    if not solid.is_valid or sewing.NbFreeEdges():
        raise ValueError("facets do not close into a valid stone")
    return solid


def _as_stone(solid, stone: str, cut: str):
    from build123d import Color

    solid.label, solid.color = f"{stone}, {cut}", Color(*GEMS[_known(stone, GEMS)]["display"])
    return solid


def _known(name: str, table: dict) -> str:
    key = name.lower().replace("_", " ")
    if key not in table:
        raise ValueError(f"unknown material {name!r}; choose from {', '.join(table)}")
    return key


def gem(cut: str, length: float, width: float | None = None, stone: str = "diamond", table: float | None = None,
        crown: float | None = None, pavilion: float | None = None, girdle: float = 0.03):
    """A faceted stone, girdle at z = 0 and table up.

    `length` runs along X (the point of a pear or trillion is at +X). `table` is the table width as a
    share of the stone's width; `crown` and `pavilion` are heights as a share of half the width
    (a round brilliant: 0.30 and 0.86); `girdle` is half the girdle thickness on the same scale.
    """
    defaults = {"step": (0.60, 0.30, 0.95), "princess": (0.68, 0.24, 1.15), "brilliant": (0.56, 0.30, 0.86)}
    kind = "step" if cut in STEP else ("princess" if cut == "princess" else "brilliant")
    if width is None:
        width = length / RATIO.get(cut, 1.0)
    table, crown, pavilion = (given if given is not None else usual for given, usual in zip((table, crown, pavilion), defaults[kind]))
    if not (0.2 < table < 0.95 and crown > 0 and pavilion > 0 and girdle > 0):
        raise ValueError("need 0.2 < table < 0.95 and positive crown, pavilion and girdle")
    return _as_stone(_solid(_polyhedron(_planes(cut, length, width, table, crown, pavilion, girdle))), stone, cut)


def gem_from_mesh(path: str | Path, cut: str, length: float, width: float | None = None, stone: str = "diamond"):
    """A stone from a facet table on disk: JSON `{cut: {"v": [[x, y, z], ...], "f": [[i, j, k, ...], ...]}}`.

    Reads the format of JewelCraft-style gem libraries. The table is scaled to `length` x `width`
    (depth follows the width), with z = 0 kept as the girdle. `JEWELCRAFT_GEMS` is the table that comes with
    img2cad: asscher, baguette, cushion, emerald, flanders, heart, marquise, octagon, oval, pear, princess,
    radiant, round, square, triangle, trilliant and trillion, by JewelCraft (GPL-3.0-or-later).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {name.lower(): name for name in data}
    if cut.lower() not in names:
        raise ValueError(f"no cut {cut!r} in {path}; it has {', '.join(sorted(names))}")
    entry = data[names[cut.lower()]]
    vertices = np.array(entry["v"], dtype=float)
    extent = np.ptp(vertices[:, :2], axis=0)
    turned = extent[1] > extent[0] * 1.001  # length belongs on X
    if turned:
        vertices = vertices[:, [1, 0, 2]] * (1, -1, 1)
        extent = extent[::-1]
    if width is None:
        width = length * extent[1] / extent[0]
    vertices = vertices * (length / extent[0], width / extent[1], width / extent[1])
    polygons = []
    for face in entry["f"]:
        ring = vertices[list(face)]
        normal = np.cross(ring, np.roll(ring, -1, axis=0)).sum(axis=0)
        normal /= np.linalg.norm(normal)
        bend = (ring - ring.mean(axis=0)) @ normal
        # Tables are rounded to a few decimals: flatten those facets, and split only the really bent ones.
        polygons += [ring - bend[:, None] * normal] if np.abs(bend).max() < 5e-4 * length else _triangles(ring)
    return _as_stone(_solid(polygons, tolerance=2e-3), stone, cut)


def _triangles(ring: np.ndarray) -> list[np.ndarray]:
    """A slightly bent facet as a fan of triangles, from the corner that avoids slivers."""
    fans = []
    for start in range(len(ring)):
        turned = np.roll(ring, -start, axis=0)
        fan = [turned[[0, i, i + 1]] for i in range(1, len(ring) - 1)]
        fans.append((min(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) for t in fan), fan))
    return max(fans, key=lambda item: item[0])[1]


# -- placing ----------------------------------------------------------------------------------------

def on_ring(height: float, azimuth: float = 0.0, z: float = 0.0):
    """The stone frame on a ring: girdle `height` from the ring axis, `azimuth` degrees round from the main stone."""
    from build123d import Plane

    a = math.radians(azimuth)
    out = (math.sin(a), -math.cos(a), 0.0)
    return Plane(origin=(out[0] * height, out[1] * height, z), x_dir=(math.cos(a), math.sin(a), 0.0), z_dir=out)


def metal(shape, name: str = "18k yellow gold", part: str = "ring"):
    """Give a metal part its label and colour, and unwrap a one-solid compound (the geometry gate wants one solid)."""
    from build123d import Color

    solids = shape.solids()
    if len(solids) == 1:
        shape = solids[0]
    shape.label, shape.color = f"{name} {part}", Color(*METALS[_known(name, METALS)]["display"])
    return shape


def set_stone(body, stone, light_hole: float = 0.0):
    """Cut the stone's seat out of the metal; `light_hole` also drills that diameter down the stone's axis.

    Pass both in the stone frame. The seat is the stone's own shape, so they touch without overlapping. When the
    kernel cannot make a clean cut, the seat gets 0.1 to 0.5 % of clearance instead.
    """
    from build123d import Align, Cylinder, scale

    drill = Cylinder(light_hole / 2, 20, align=(Align.CENTER, Align.CENTER, Align.MAX)).translate((0, 0, stone.bounding_box().min.Z * 0.5)) if light_hole else None
    for grow in (1.0, 1.001, 1.0025, 1.005):
        cut = body.cut(stone if grow == 1.0 else scale(stone, grow))
        # The kernel can drop, keep or tear surfaces that only graze each other, and still call the result valid.
        if len(cut.solids()) != len(body.solids()) or not body.volume - 1.02 * stone.volume < cut.volume < body.volume:
            continue
        if drill:
            cut = cut.cut(drill)
        if _closed(cut):
            return cut
    raise ValueError("cutting the stone's seat failed or split the setting: change the wire, wall or claw sizes slightly")


def _closed(shape) -> bool:
    """Whether the shape is still watertight after a trip through STEP, as `img2cad printcheck` measures it."""
    import tempfile

    from build123d import export_step
    from printcheck import edge_report, load_parts

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "part.step"
        export_step(shape, str(path))
        return not any(any(edge_report(triangles).values()) for _, _, triangles in load_parts(path))


# -- settings ---------------------------------------------------------------------------------------

def wire(points: Sequence[Sequence[float]], radius: float, closed: bool = False):
    """Round wire along a smooth curve through the points."""
    from build123d import Circle, Plane, Spline, sweep

    path = Spline(*[tuple(map(float, p)) for p in points], periodic=closed)
    tightest = _bend_radius(points, closed)
    if tightest < 1.02 * radius:  # the kernel would build a surface that folds through itself and call it valid
        raise ValueError(f"a {2 * radius:.2f} mm wire cannot follow a bend of {tightest:.2f} mm radius: thin it, or give the bend more room")
    return sweep(Plane(origin=path @ 0, z_dir=path % 0) * Circle(radius), path=path)


def _bend_radius(points: Sequence[Sequence[float]], closed: bool = False) -> float:
    """Smallest radius of curvature of the spline `wire` runs along."""
    from build123d import Spline

    curve = Spline(*[tuple(map(float, p)) for p in points], periodic=closed)
    at = np.array([tuple(curve @ t) for t in np.linspace(0, 1, 160)])
    a, b, c = at[:-2], at[1:-1], at[2:]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)  # twice the triangle's area
    sides = np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1) * np.linalg.norm(c - a, axis=1)
    return float((sides / np.maximum(2 * area, 1e-12)).min())


def _fuse(parts: Sequence):
    """Union into one solid. The kernel can silently lose pieces, so the volume is checked and other orders are tried."""
    parts = list(parts)
    if len(parts) == 1:
        return parts[0]
    volumes = [part.volume for part in parts]
    largest, total = max(volumes), sum(volumes)

    def good(body) -> bool:
        return body.is_valid and len(body.solids()) == 1 and max(largest, 0.6 * total) - 1e-6 <= body.volume <= total + 1e-6

    def one_by_one(order):
        body = order[0]
        for part in order[1:]:
            body = body.fuse(part)
        return body

    for attempt in (lambda: parts[0].fuse(*parts[1:]), lambda: one_by_one(parts), lambda: one_by_one(parts[::-1])):
        body = attempt()
        if good(body):
            return body
    raise ValueError("the pieces of this setting do not join into one solid: change the wire, claw or bead sizes slightly")


def soften(shape, edges, radius: float):
    """Fillet `edges`, stepping the radius down when the kernel refuses; warns when it had to give up."""
    from build123d import fillet

    for share in (1.0, 0.75, 0.5, 0.3):
        try:
            rounded = fillet(edges, share * radius)
        except Exception:  # noqa: BLE001 - the kernel reports a radius it cannot build in several ways
            continue
        if rounded.is_valid and len(rounded.solids()) == len(shape.solids()):
            return rounded
    print(f"warning: could not round {len(edges)} edge(s) at {radius:g} mm; left sharp", file=sys.stderr)
    return shape


def claw_head(points: np.ndarray, claws: Sequence[float] = (45, 135, 225, 315), wire_d: float = 0.9, tip_d: float | None = None,
              depth: float = 3.0, crown: float = 0.5, base: float = 0.45, style: str = "basket", rails: Sequence[float] = (0.45,),
              bow: float = 0.80, sag: float = 1.0, over: float = 0.45):
    """Claws that hold a stone with the girdle outline `points` (from `outline`), in the stone frame.

    `claws` are azimuths in degrees. Each claw is a round wire that rises from `depth` below the girdle
    to a rounded tip `crown` above it. style="basket": claws run down to the base (`base` = its size as a
    share of the outline), tied by rails at the given shares of `depth`. style="u": neighbouring claws
    2k and 2k+1 are one bent wire, tied by one rail across the pairs. Its middle hangs `sag` * `depth` below
    the girdle and `bow` times as far out as the straight line between the claws: the defaults pass under the
    stone, bow 1.4 and sag 0.5 run round the outside of the girdle, where the shoulders can meet it.
    `over` moves the tips in over the stone, in wire radii: 0 puts them right above the girdle, less than 0 outside it.
    Cut the stone's seat afterwards with `set_stone`.
    """
    from build123d import Pos, Rot, Sphere

    r = wire_d / 2
    tip_r = (tip_d or 1.2 * wire_d) / 2
    if style not in ("basket", "u"):
        raise ValueError("style must be 'basket' or 'u'")
    if style == "u" and len(claws) % 2:
        raise ValueError("style 'u' needs an even number of claws")
    parts, paths, tips = [], [], []
    for azimuth in claws:
        edge = outline_point(points, azimuth)
        length = np.linalg.norm(edge)
        out = edge / length
        reach = length + max(0.35, -over) * r
        tip = out * (length - over * r)
        side = [(*tip, crown), (*(out * (reach + 0.05 * r)), -0.25 * crown), (*(out * reach * 0.965), -0.30 * depth)]
        paths.append((out, length, side))
        tips.append((*tip, crown))
    if style == "basket":
        ordered = sorted(azimuth % 360 for azimuth in claws)
        gaps = [(b - a, a) for a, b in zip(ordered, ordered[1:] + [ordered[0] + 360])]
        seam = max(gaps)[1] + max(gaps)[0] / 2  # rails start midway between two claws: seams must not meet a claw
        turns = np.arange(0, 360, 15) + seam

        def loop(share: float, scale: float) -> list[tuple]:
            """A rail inside the outline, with corners rounded until the wire can follow them."""
            reach = scale * np.linalg.norm([outline_point(points, a) for a in turns], axis=1)
            for _ in range(40):
                ring = [(d * math.cos(math.radians(a)), d * math.sin(math.radians(a)), -share * depth) for d, a in zip(reach, turns)]
                if _bend_radius(ring, closed=True) > 1.1 * r:
                    break
                reach = (np.roll(reach, 1) + 2 * reach + np.roll(reach, -1)) / 4
            return ring

        ground = loop(0.97, base)
        for (out, length, side), azimuth in zip(paths, claws):
            at = np.interp((azimuth - seam) % 360, np.arange(0, 361, 15), [math.hypot(x, y) for x, y, _ in [*ground, ground[0]]])
            low = [(*(out * (0.55 * at + 0.45 * length)), -0.68 * depth), (*(out * at), -depth)]
            parts.append(wire(side + low, r))
        for share in rails:
            parts.append(wire(loop(share, 0.965 - (0.965 - base) * max(0.0, share - 0.30) / 0.70), 0.85 * r, closed=True))
        parts.append(wire(ground, 0.85 * r, closed=True))
    else:
        for (out1, len1, side1), (out2, len2, side2) in zip(paths[::2], paths[1::2]):
            p1, p2 = out1 * len1, out2 * len2
            foot, hang = bow * (p1 + p2) / 2, sag * depth
            choices = []
            for high in (0.05, 0.25, 0.40):  # a thick wire needs the widest bend there is room for
                for along in (0.3, 0.5, 0.7):
                    for low in (0.60, 0.72, 0.85):
                        half = [[side[0], (*(out * (length + max(0.35, -over) * r)), -high * hang), (*((1 - along) * p + along * foot), -low * hang)]
                                for side, out, length, p in ((side1, out1, len1, p1), (side2, out2, len2, p2))]
                        path = [*half[0], (*foot, -hang), *half[1][::-1]]
                        choices.append((_bend_radius(path), path))
            parts.append(wire(max(choices, key=lambda choice: choice[0])[1], r))
        for i, j in ((1, 2), (3, 0)) if len(paths) == 4 else [(k, (k + 1) % len(paths)) for k in range(1, len(paths), 2)]:
            p1, p2 = paths[i][0] * paths[i][1], paths[j][0] * paths[j][1]
            across = min(1.08 * bow, 1.30) * (p1 + p2) / 2  # outside the girdle at most by a wire
            ends = [(*(0.96 * p), -0.60 * sag * depth) for p in (p1, p2)]
            parts.append(wire([ends[0], (*across, -0.85 * sag * depth), ends[1]], 0.8 * r))
    failure = None
    for twist in (23, 71, 119):  # where a ball's seam lies decides whether the kernel can join it
        balls = [Pos(*tip) * Rot(17, 31, twist + azimuth) * Sphere(tip_r) for tip, azimuth in zip(tips, claws)]
        try:
            return _fuse([*parts, *balls])
        except ValueError as error:
            failure = error
    raise failure


def stone_section(stone, azimuth: float) -> tuple[float, Callable[[float], float]]:
    """(girdle radius, crown height at a distance from the axis) of a stone from `gem`, in the plane at `azimuth` degrees.

    Read from the stone's own facets, so claws and seats follow the stone that is really there.
    """
    from build123d import Axis

    a = math.radians(azimuth)
    away = (math.cos(a), math.sin(a), 0.0)
    girdle = max(abs(point.X * away[0] + point.Y * away[1]) for point, _ in stone.find_intersection_points(Axis((0, 0, 0), away))
                 if point.X * away[0] + point.Y * away[1] > 0)

    def crown(distance: float) -> float:
        hits = stone.find_intersection_points(Axis((distance * away[0], distance * away[1], 0.0), (0, 0, 1)))
        return max((point.Z for point, _ in hits), default=0.0)

    return girdle, crown


def prong(stone, azimuth: float, wire_d: float = 0.5, depth: float = 1.5, cover: float = 0.16, lean: float = 0.18, tip: float = 0.92,
          foot: float | None = None):
    """One claw made for `stone` (from `gem`, girdle at z = 0): (post, tip), two solids that share a flat joint at the girdle.

    The round post stands `lean` * wire_d outside the girdle's edge and runs `depth` below it. Above the girdle the claw bends
    inward and lies on the stone's own crown, ending `cover` mm inside the edge; `tip` is its end's size as a share of wire_d.
    `foot` widens the post toward its lower end. Fuse the two for one metal, or keep them apart for white tips on a yellow post.
    Cut the seat afterwards with `set_stone`: it takes only what the stone needs.
    """
    from build123d import Align, Box, Cone, Cylinder, Plane, Pos, Rot, Sphere

    if not (wire_d > 0 and depth > 0 and 0 <= cover and 0.4 <= tip <= 1.2):
        raise ValueError("need positive wire_d and depth, cover >= 0 and tip from 0.4 to 1.2")
    edge, crown = stone_section(stone, azimuth)
    if cover > 0.6 * edge:
        raise ValueError(f"a claw that covers {cover:g} mm hides most of a stone {2 * edge:g} mm wide")
    r, end_r = wire_d / 2, tip * wire_d / 2
    foot_r = (foot or wire_d) / 2
    start = np.array([edge + lean * wire_d, 0.0])  # (distance from the axis, height)
    inside = edge - cover
    slope = max(0.0, (crown(max(inside - 0.1 * edge, 0.0)) - crown(inside)) / (0.1 * edge))
    lift = 0.62 * end_r * math.sqrt(1 + slope ** 2)  # most of the end stays above the facet it rests on
    end = np.array([inside + 0.35 * end_r, crown(inside) + lift])
    low = Align.CENTER, Align.CENTER, Align.MIN
    taper = lambda r0, r1, height: Cone(r0, r1, height, align=low) if abs(r0 - r1) > 1e-9 else Cylinder(r0, height, align=low)  # noqa: E731
    post = Pos(start[0], 0, -depth) * taper(foot_r, r, depth)
    along = end - start
    length = float(np.linalg.norm(along))
    # The cone that touches both balls, so the claw has no step.
    lean_in = (r - end_r) / length
    if abs(lean_in) >= 0.95:
        raise ValueError("the claw is too thick for this cover; make it thinner or reach further over the stone")
    side = math.sqrt(1 - lean_in ** 2)
    direction = along / length
    p, q = start + direction * r * lean_in, end + direction * end_r * lean_in
    plane = Plane(origin=(p[0], 0, p[1]), x_dir=(0, 1, 0), z_dir=(direction[0], 0, direction[1]))
    bridge = plane * taper(r * side, end_r * side, float(np.linalg.norm(q - p)))
    balls = [Pos(point[0], 0, point[1]) * Rot(17, 31, 40) * Sphere(radius) for point, radius in ((start, r), (end, end_r))]
    bent = _fuse([bridge, *balls])
    size = 20 * wire_d
    bent = bent - Pos(start[0], 0, 0) * Box(size, size, size, align=(Align.CENTER, Align.CENTER, Align.MAX))
    turn = Rot(0, 0, azimuth)
    return turn * post, turn * bent.solids()[0]


def bezel(points: np.ndarray, wall: float = 0.6, above: float = 0.5, below: float = 1.5, corner: float = 0.4,
          rim: float = 0.25, lip: float = 0.10, slope: float = 0.0):
    """A solid collar round the outline `points`, in the stone frame, with a window over the stone.

    `wall` is its thickness, `above`/`below` its extent from the girdle, `slope` how much wider the foot is than
    the rim, `rim` the rounding of the top edge, `lip` how far the metal covers the girdle.
    Cut the stone's seat afterwards with `set_stone`.
    """
    from build123d import Axis, extrude, loft

    cornered = bool(_corners(points))

    def face(distance: float, z: float):
        return outline_face(offset_outline(points, distance), z)

    if slope:
        body = loft([face(wall + slope, -below), face(wall, above)], ruled=True)
    else:
        body = extrude(face(wall, -below), amount=above + below)
    if corner and cornered:
        body = soften(body, [e for e in body.edges() if abs((e @ 0).Z - (e @ 1).Z) > 0.5 * (above + below)], corner)
    if rim:
        body = soften(body, body.faces().sort_by(Axis.Z)[-1].edges(), min(rim, 0.9 * wall))
    return body.cut(extrude(face(-lip, 0.0), amount=above + 1))


def outline_face(points: np.ndarray, z: float = 0.0):
    """A flat face at height z inside an outline: smooth runs become splines, corners and straight sides stay sharp."""
    from build123d import Edge, Face, Vector, Wire

    corners = _corners(points)
    path = [Vector(float(x), float(y), z) for x, y in points]
    if not corners:
        return Face(Wire([Edge.make_spline(path, periodic=True)]))
    edges = []
    for start, end in zip(corners, corners[1:] + [corners[0] + len(path)]):
        run = [path[i % len(path)] for i in range(start, end + 1)]
        edges.append(Edge.make_line(*run) if len(run) == 2 else Edge.make_spline(run))
    return Face(Wire(edges))


def _corners(points: np.ndarray, degrees: float = 25) -> list[int]:
    """Indices of the outline points where it turns by more than `degrees`."""
    normals = _edge_normals(points)
    return [int(i) for i in np.flatnonzero((normals * np.roll(normals, 1, axis=0)).sum(axis=1) < math.cos(math.radians(degrees)))]


def spaced(points: np.ndarray, count: int, start: float = 0.0) -> list[tuple[float, float, float]]:
    """`count` places evenly spaced along a closed outline: (x, y, outward direction in degrees)."""
    ring = np.vstack([points, points[:1]])
    lengths = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    total = np.concatenate([[0], np.cumsum(lengths)])
    normals = _edge_normals(points)
    places = []
    for k in range(count):
        s = (start + k / count) % 1.0 * total[-1]
        i = min(int(np.searchsorted(total, s, side="right")) - 1, len(points) - 1)
        x, y = ring[i] + (ring[i + 1] - ring[i]) * (s - total[i]) / lengths[i]
        places.append((float(x), float(y), math.degrees(math.atan2(normals[i][1], normals[i][0]))))
    return places


def halo(points: np.ndarray, stone_d: float = 1.3, gap: float = 0.15, rim: float = 0.25, thickness: float = 1.1,
         stone: str = "diamond", count: int | None = None):
    """A ring of small round stones round the outline `points`: (metal plate with seats and beads, [stones]).

    In the stone frame of the centre stone, with the small stones' girdles at z = 0. The stones are spread
    evenly; `count` defaults to as many as fit with at least 0.1 mm between them.
    """
    from build123d import Align, Cylinder, Pos, Sphere, extrude

    centre = offset_outline(points, gap + rim + stone_d / 2)
    fits = int(np.linalg.norm(np.roll(centre, -1, axis=0) - centre, axis=1).sum() // (stone_d + 0.1))
    count = count or fits
    if not 3 <= count <= fits:
        raise ValueError(f"{count} stones of {stone_d} mm do not fit; 3 to {fits} do")

    def face(distance: float):
        return outline_face(offset_outline(points, distance), -thickness)

    plate = extrude(face(gap + 2 * rim + stone_d).cut(face(gap)), amount=thickness + 0.05 * stone_d)
    stones, beads, wells = [], [], []
    small = gem("round", stone_d, stone=stone)
    for x, y, _ in spaced(centre, count):
        placed = Pos(x, y, 0) * small
        placed.label, placed.color = small.label, small.color
        stones.append(placed)
        wells.append(Pos(x, y, 0) * Cylinder(stone_d / 2 - 0.02, 1, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    bead = max(0.18, 0.16 * stone_d)
    for x, y, out in spaced(centre, count, start=0.5 / count):
        for side in (-1, 1):
            d = side * 0.33 * stone_d
            beads.append(Pos(x + d * math.cos(math.radians(out)), y + d * math.sin(math.radians(out)), 0.06 * stone_d) * Sphere(bead))
    return _fuse([plate.cut(*wells), *beads]).cut(*stones), stones


# -- bands ------------------------------------------------------------------------------------------

def smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3 - 2 * value)


def between(angle: float, start: float, end: float, at_start: float, at_end: float) -> float:
    """Blend from `at_start` to `at_end` as the angle from the stone goes from `start` to `end` degrees."""
    return at_start + (at_end - at_start) * smoothstep((angle - start) / (end - start))


def _band_section(angle: float, inner: float, thickness: float, half_width: float, profile: str, pinch: float = 0.0,
                  bulge: float | None = None, foot: float = 0.72):
    """Closed section face in the half plane `angle` degrees round from the stone (x = radius, y = ring axis).

    `pinch` (0 to 1) draws the dome in toward a narrow crest and leaves the foot at full width; `bulge` is how
    far a comfort-fit section swells toward the finger (default: a tenth of the thickness), and `foot` the share of the width that lies on the finger side.
    """
    from build123d import BuildLine, BuildSketch, Line, Plane, Spline, ThreePointArc, make_face

    a = math.radians(angle)
    plane = Plane(origin=(0, 0, 0), x_dir=(math.sin(a), -math.cos(a), 0), z_dir=(math.cos(a), math.sin(a), 0))
    b, outer = half_width, inner + thickness
    with BuildSketch(plane) as sketch:
        with BuildLine():
            if profile == "flat":
                e = min(0.25 * thickness, 0.25 * b)  # eased edges
                corners = [(inner, -b + e), (inner, b - e), (inner + e, b), (outer - e, b), (outer, b - e), (outer, -b + e), (outer - e, -b), (inner + e, -b)]
                for p, q in zip(corners, corners[1:] + corners[:1]):
                    Line(p, q)
            else:
                foot = foot * b
                crest = {"d": 0.56, "court": 0.50}[profile] * thickness  # height of the dome above the widest point
                wide = outer - crest
                dome = [(wide + crest * math.cos(p), b * math.sin(p) * (1 - pinch * min(1.0, 1.25 * math.cos(p))))
                        for p in (math.radians(v) for v in range(90, -91, -15))]
                # Below the widest point the edges round off to the foot. Close points keep the curve inside the stated width.
                edge = [(wide - (wide - inner) * math.sin(p), foot + (b - foot) * math.cos(p)) for p in (math.radians(v) for v in (90, 68, 45, 22))]
                Spline(*edge, *dome, *[(r, -z) for r, z in edge[::-1]])
                if profile == "court":  # comfort fit: the inside bulges toward the finger
                    ThreePointArc((inner, -foot), (inner - (0.10 * thickness if bulge is None else bulge), 0), (inner, foot))
                else:
                    Line((inner, -foot), (inner, foot))
        make_face()
    return sketch.sketch


Law = float | Callable[[float], float]


def band(bore: float, width: Law = 2.2, thickness: Law = 1.7, profile: str = "d", stations: int = 19):
    """A ring band with bore diameter `bore`, axis Z, the stone side at -Y.

    `width` and `thickness` are numbers, or functions of the angle from the stone (0 to 180 degrees; see
    `between`), so the band can taper. Each half is lofted through `stations` sections. Profiles: "d" (flat inside, domed outside), "court" (comfort fit), "flat".
    """
    from build123d import Cylinder, loft

    if profile not in ("d", "court", "flat"):
        raise ValueError("profile must be 'd', 'court' or 'flat'")
    at = lambda law, angle: law(angle) if callable(law) else law  # noqa: E731
    overlap = 0.0 if profile == "court" else 0.12  # lofts dip between stations: build inward, then bore true
    inner = bore / 2 + (0.10 * at(thickness, 180) if profile == "court" else 0.0) - overlap

    def half(side: int):
        faces = [_band_section(side * angle, inner, at(thickness, angle) + overlap, at(width, angle) / 2, profile, bulge=0.10 * at(thickness, 180))
                 for angle in np.linspace(0, 180, stations)]
        return loft(faces)

    body = half(1).fuse(half(-1))
    # A comfort-fit band only touches the bore along one line; cutting there would be a tangent boolean, which the kernel gets wrong.
    return body if profile == "court" else body.cut(Cylinder(bore / 2, 100))


def cathedral_band(bore: float, top: float, width: Law = 2.2, thickness: float = 1.6, rail: float = 1.0, arm: Law = 0.85,
                   start: float = 60, end: float = 16, pinch: float = 0.65, profile: str = "court", foot: float = 0.72):
    """A band whose shoulders climb to the head and leave an opening above the finger rail.

    The shoulders start rising `start` degrees from the stone and end `end` degrees from it, `top` from the
    ring axis, `arm` thick (a number, or a function of the angle: more thickness closes the opening sooner) and drawn in to a crest by `pinch` (0 to 1). Under them runs the plain band, `rail`
    thick; `foot` is how much of the width lies on the finger side (less makes the edges rounder). Between -`end` and `end` only the rail is left, so the head must reach the ends of the shoulders.
    """
    from build123d import Cylinder, Edge, Face, Vector, Wire, extrude, loft

    if profile not in ("d", "court"):
        raise ValueError("profile must be 'd' or 'court'")
    at = lambda law, angle: law(angle) if callable(law) else law  # noqa: E731
    if not (0 < end < start < 180 and top > bore / 2 + rail + at(arm, end)):
        raise ValueError("need 0 < end < start < 180 and top above the rail plus the arm thickness")
    overlap = 0.0 if profile == "court" else 0.12
    inner = bore / 2 + (0.10 * thickness if profile == "court" else 0.0) - overlap

    def outer(angle: float) -> float:
        return between(angle, end, start, top, bore / 2 + thickness)

    def half(side: int):
        return loft([_band_section(side * angle, inner, outer(angle) - inner, at(width, angle) / 2, profile, between(angle, end, start, pinch, 0.0), 0.10 * thickness, foot)
                     for angle in np.concatenate([np.linspace(0, start, 13), np.linspace(start, 180, 13)[1:]])])

    body = half(1).fuse(half(-1))
    floor = bore / 2 + rail
    closing = next(a for a in np.arange(end, start, 0.05) if outer(a) - at(arm, a) <= floor)  # where the opening runs out
    if closing <= end + 1:
        raise ValueError("no room for an opening: raise top, or thin the rail or the arm")

    def place(radius: float, angle: float):
        a = math.radians(angle)
        return Vector(radius * math.sin(a), -radius * math.cos(a), -20)

    beyond = top + 3
    for side in (1, -1):
        under = [place(outer(a) - at(arm, a), side * a) for a in np.linspace(end, closing, 12)]
        edge = Face(Wire([Edge.make_line(place(floor, 0), place(beyond, 0)), Edge.make_line(place(beyond, 0), place(beyond, side * end)),
                          Edge.make_line(place(beyond, side * end), under[0]), Edge.make_spline(under),
                          Edge.make_three_point_arc(under[-1], place(floor, side * closing / 2), place(floor, 0))]))
        body = body.cut(extrude(edge, amount=40, dir=(0, 0, 1)))
    full = at(width, start)
    if at(width, end) < 0.98 * full:  # narrowed shoulders: the rail under them still runs through at the band's width
        turns = np.linspace(-start, start, 25)
        rail_part = loft([_band_section(a, inner + 0.04, rail + overlap - 0.06, 0.97 * full / 2, profile, bulge=0.10 * thickness, foot=foot) for a in turns])
        body = _fuse([body, rail_part])
    return body if profile == "court" else body.cut(Cylinder(bore / 2, 100))


def engraving(text: str, bore: float, size: float = 1.2, depth: float = 0.15, angle: float = 180.0, z: float = 0.0, spacing: float = 1.0,
              font: str = "Arial", flip: bool = False):
    """Letters to `cut` from the inside of a band, reading left to right for someone looking in from +Z.

    `angle` is the middle of the text, in degrees round from the stone; `spacing` stretches the gaps;
    `flip` turns the text upside down (read from the other side of the ring).
    """
    from build123d import Align, Plane, Text, extrude

    glyphs = []
    for letter in text:
        shape = None if letter == " " else Text(letter, font_size=size, font=font, align=(Align.CENTER, None))
        glyphs.append((shape, 0.45 * size if shape is None else shape.bounding_box().size.X + 0.14 * size * spacing))
    total = sum(advance for _, advance in glyphs)
    cutters, s = [], -total / 2
    radius = bore / 2
    direction = -1 if flip else 1
    for shape, advance in glyphs:
        if shape is not None:
            # Seen from inside, facing outward with +Z up, the reading direction runs clockwise about Z.
            a = math.radians(angle) - direction * (s + advance / 2) / radius
            out = (math.sin(a), -math.cos(a), 0.0)
            right = (-math.cos(a) * direction, -math.sin(a) * direction, 0.0)
            width = shape.bounding_box().size.X / 2
            sag = radius - math.sqrt(max(radius * radius - width * width, 0.0))
            start = radius - sag - 0.05
            plane = Plane(origin=(out[0] * start, out[1] * start, z), x_dir=right, z_dir=tuple(-v for v in out))
            cutters += (extrude(plane * shape.translate((0, -0.36 * size, 0)), amount=-(depth + sag + 0.05))).solids()
        s += advance
    return cutters


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list cuts, stones and metals")
    make = commands.add_parser("gem", help="write one stone as STEP")
    make.add_argument("--cut", required=True, help=", ".join(CUTS) + "; or any cut in --library")
    make.add_argument("--length", type=float, required=True, help="mm")
    make.add_argument("--width", type=float, help="mm (default: typical for the cut)")
    make.add_argument("--stone", default="diamond", help=", ".join(GEMS))
    make.add_argument("--library", type=Path, help="take the cut from a facet table instead: jewelcraft (included, GPL), or your own JSON file")
    make.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "list":
        print(json.dumps({"cuts": list(CUTS), "stones": list(GEMS), "metals": list(METALS)}, indent=2))
        return 0
    from build123d import export_step

    if args.library and str(args.library) == "jewelcraft":
        args.library = JEWELCRAFT_GEMS
    try:
        stone = gem_from_mesh(args.library, args.cut, args.length, args.width, args.stone) if args.library else gem(args.cut, args.length, args.width, args.stone)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_step(stone, str(args.out))
    size = stone.bounding_box().size
    carat = stone.volume * GEMS[_known(args.stone, GEMS)]["density"] / 200  # g/cm3 = mg/mm3; 1 ct = 200 mg
    print(json.dumps({"file": str(args.out), "label": stone.label, "size_mm": [round(v, 3) for v in (size.X, size.Y, size.Z)],
                      "facets": len(stone.faces()), "volume_mm3": round(stone.volume, 3), "carat": round(carat, 3)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
