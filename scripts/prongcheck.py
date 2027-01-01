#!/usr/bin/env python3
"""Are the prongs made the way a jeweller makes them? Checks every stone in a STEP file or model.py with labelled parts.

    img2cad prongcheck ring.step
    img2cad prongcheck ring.step --photo ring.jpg --evidence prongs.json     # a clear photo may overrule the rules

Rays along each stone's axis find the metal over its crown and under its girdle, whatever the prongs were made from:
claws, beads, shared prongs, a bezel or a channel. Then, for each stone:

* `prong_count`       three prongs or more. A bezel or a channel needs none
* `prong_spacing`     no open side wider than 200 degrees, or the stone tips out
* `prong_contact`     the metal touches the stone (0.06 mm), it does not float above it
* `prong_cover`       how far each prong reaches from the girdle to the table: 33 to 50 % is GIA's figure; below 10 % it
                      barely holds, and it must not lie on the table
* `prong_height`      tip against the height of the table: GIA's figure is 75 to 85 % after finishing
* `prong_width`       not thinner than 0.45 mm, and all prongs of a stone alike
* `prong_seat`        metal under the girdle too, so the stone cannot fall through
* `points_protected`  the sharp points of a pear, marquise, princess, heart or trillion are covered (V prongs)

`fail` means the stone would be lost or damaged; `warn` is outside the trade's usual figures. Sources: GIA / MJSA quality
assurance benchmarks for prongs (contact, height) and Stuller's CAD/CAM standards (0.45 mm prongs, prong over the girdle).
Stones under 2 mm (melee) are held by small beads, so cover, height and likeness are not judged there.

**The photo wins, when it is clear.** If a good photo shows something else (two prongs, a bare point), write it down:

    {"stones": [{"stone": "sapphire, pear", "box": [142, 75, 202, 148], "prongs": 2, "shows": {"points_protected": "the point is bare"}}]}

`stone` is a label (with * if you like) and `at` [x, y, z] picks one of several. `box` is the stone in photo pixels: the
tool measures there whether the photo is large and sharp enough to show a prong, and refuses the evidence if not. With
`prongs` the model must have exactly that many. Checks named in `shows` become `overridden`, and the report keeps what the
rule said: a photo shows how a piece looks, not that it holds the stone.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from jewelry_materials import find_material  # noqa: E402

CHECKS = ("prong_count", "prong_spacing", "prong_contact", "prong_cover", "prong_height", "prong_width", "prong_seat", "points_protected")
LIMITS = {"count": 3, "open_degrees": 200.0, "gap": 0.06, "cover_least": 0.10, "cover_low": 0.25, "cover_high": 0.60, "height_low": 0.50, "height_over": 0.35,
          "width": 0.45, "melee": 2.0, "alike": 1.5}
SHARES = np.array([0.04, 0.10, 0.18, 0.26, 0.34, 0.42, 0.50, 0.60, 0.70, 0.80, 0.90])  # from the girdle (0) to the table (1)
STEP = 3  # degrees between rays


# -- measuring ------------------------------------------------------------------------------------------

def crossings(spots: np.ndarray, corners: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(which spot, height) wherever a line parallel to z through a 2D spot meets a triangle. All lines share one direction,
    so a box test in the plane leaves only a few triangles per line."""
    flat, which, heights = corners[faces], [], []
    low, high = flat[..., :2].min(axis=1), flat[..., :2].max(axis=1)
    use = ((high >= spots.min(axis=0)) & (low <= spots.max(axis=0))).all(axis=1)
    flat, low, high = flat[use], low[use], high[use]
    for start in range(0, len(flat), 4000):
        a, b, c = (flat[start:start + 4000, i] for i in range(3))
        one, two = low[start:start + 4000], high[start:start + 4000]
        tri, spot = np.nonzero((spots[None, :, 0] >= one[:, :1]) & (spots[None, :, 0] <= two[:, :1]) & (spots[None, :, 1] >= one[:, 1:]) & (spots[None, :, 1] <= two[:, 1:]))
        p, a, e, f = spots[spot], a[tri], (b - a)[tri], (c - a)[tri]
        size = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        ok = np.abs(size) > 1e-12
        p, a, e, f, size, spot = p[ok], a[ok], e[ok], f[ok], size[ok], spot[ok]
        d = p - a[:, :2]
        u, v = (d[:, 0] * f[:, 1] - d[:, 1] * f[:, 0]) / size, (e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / size
        inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        which.append(spot[inside])
        heights.append((a[:, 2] + u * e[:, 2] + v * f[:, 2])[inside])
    return (np.concatenate(which), np.concatenate(heights)) if which else (np.zeros(0, int), np.zeros(0))


def reach_along(points: np.ndarray, turns: np.ndarray) -> np.ndarray:
    """Distance from the origin to a convex outline (2D points) in each direction."""
    from scipy.spatial import ConvexHull

    hull = points[ConvexHull(points).vertices]
    a, b = hull, np.roll(hull, -1, axis=0)
    ways = np.column_stack([np.cos(turns), np.sin(turns)])
    edge = b - a
    cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]  # noqa: E731
    below = cross(ways[:, None], edge[None])
    with np.errstate(divide="ignore", invalid="ignore"):
        far = cross(a, edge)[None] / below
        at = cross(a[None], ways[:, None]) / below
    return np.where((at >= -1e-9) & (at <= 1 + 1e-9) & (far > 0), far, np.inf).min(axis=1)


def sharp_points(outline: np.ndarray) -> list[float]:
    """Directions (radians) of the girdle's points: the outline turns by 55 degrees or more within a short stretch."""
    from scipy.spatial import ConvexHull

    hull = outline[ConvexHull(outline).vertices]
    edge = np.roll(hull, -1, axis=0) - hull
    length = np.linalg.norm(edge, axis=1)
    way = np.arctan2(edge[:, 1], edge[:, 0])
    turn = (way - np.roll(way, 1)) % (2 * np.pi)
    around, size = np.cumsum(length) - length, length.sum()
    found: list[tuple[float, int]] = []
    for i in range(len(hull)):
        near = np.abs((around - around[i] + size / 2) % size - size / 2) < 0.02 * size
        if turn[near].sum() > np.radians(55) and turn[i] == turn[near].max():
            found.append((float(turn[near].sum()), i))
    return [float(np.arctan2(hull[i, 1], hull[i, 0])) for _, i in found]


def runs(on: np.ndarray) -> list[np.ndarray]:
    """Consecutive true places round a circle; one missing ray does not split a run."""
    on = on | (np.roll(on, 1) & np.roll(on, -1))
    if on.all():
        return [np.arange(len(on))]
    if not on.any():
        return []
    start = int(np.flatnonzero(~on)[0])
    order = (np.arange(len(on)) + start) % len(on)
    groups, group = [], []
    for i in order:
        if on[i]:
            group.append(i)
        elif group:
            groups.append(np.array(group))
            group = []
    return groups + ([np.array(group)] if group else [])


def measure(stone, metal: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
    """What holds this stone: every grip with its direction, width, cover, height and gap, and the metal under the girdle."""
    from castcheck import mesh, stone_axis

    corners, faces = mesh(stone)
    axis = stone_axis(stone)
    side = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
    side /= np.linalg.norm(side)
    across = np.cross(axis, side)
    middle = np.array(tuple(stone.center()))
    local = np.column_stack([(corners - middle) @ v for v in (side, across, axis)])
    # the girdle's own middle, so that a pear's point and its round end are both seen from inside
    flat = local[:, :2]
    shift = (flat.max(axis=0) + flat.min(axis=0)) / 2
    middle = middle + shift[0] * side + shift[1] * across
    local[:, :2] -= shift
    flat, top = local[:, :2], float(local[:, 2].max())
    turns = np.radians(np.arange(0, 360, STEP))
    points = sharp_points(flat)
    girdle = reach_along(flat, turns)
    table = reach_along(flat[local[:, 2] > top - 1e-3], turns)
    ways = np.column_stack([np.cos(turns), np.sin(turns)])
    size = 2 * float(girdle.max())
    world = lambda p: middle + p[:, :1] * side + p[:, 1:2] * across + p[:, 2:] * axis  # noqa: E731
    near = np.linalg.norm(metal[0][metal[1]].mean(axis=1) - middle, axis=1) < 1.2 * size + 1.0
    metal_local = np.column_stack([(metal[0] - middle) @ v for v in (side, across, axis)])
    metal_faces = metal[1][near]

    def highest(spots: np.ndarray, points: np.ndarray, triangles: np.ndarray, sign: float = 1.0) -> np.ndarray:
        """The outermost height at each spot, upward (1) or downward (-1); nan where there is nothing."""
        which, heights = crossings(spots, points, triangles)
        result = np.full(len(spots), -np.inf)
        np.maximum.at(result, which, sign * heights)
        return np.where(np.isfinite(result), sign * result, np.nan)

    def beyond(spots: np.ndarray, sign: float) -> tuple[np.ndarray, np.ndarray]:
        """(the stone's surface, the gap to the nearest metal beyond it) at each spot, along the axis."""
        surface = highest(spots, local, faces, sign)
        which, heights = crossings(spots, metal_local, metal_faces)
        gap = sign * (heights - surface[which])
        ahead = gap > -0.02  # from just inside the stone, so that touching metal is met too
        result = np.full(len(spots), np.inf)
        np.minimum.at(result, which[ahead], gap[ahead])
        return surface, result

    radii = girdle - SHARES[:, None] * (girdle - table)
    crown, rise = (v.reshape(radii.shape) for v in beyond((ways[None] * radii[..., None]).reshape(-1, 2), 1.0))
    over = rise < 0.25 * size
    on_table = beyond(ways * 0.93 * table[:, None], 1.0)[1] < 0.25 * size
    below = beyond(ways * 0.94 * girdle[:, None], -1.0)[1]
    base = float(np.nanmedian(crown[0]))
    # a prong is as wide as the metal that stands above the girdle there, not only the part that lies over the stone
    lift = base + min(0.1, 0.25 * (top - base))
    rings = np.concatenate([(girdle * f)[None] for f in (0.90, 0.97)] + [(girdle + d)[None] for d in (0.05, 0.12, 0.2, 0.3, 0.45)])
    raised = np.nan_to_num(highest((ways[None] * rings[..., None]).reshape(-1, 2), metal_local, metal_faces).reshape(rings.shape), nan=-np.inf) > lift

    def full_width(centre: int) -> float:
        best = 0.0
        for k, ring in enumerate(rings):
            part = next((r for r in runs(raised[k]) if centre in r), None)
            if part is not None and len(part) * STEP < 150:
                ends = [ways[i] * ring[i] for i in (part[0], part[-1])]
                best = max(best, float(np.linalg.norm(ends[1] - ends[0]) + np.radians(STEP) * ring[centre]))
        return best

    grips = []
    for run in runs(over[0] | over[1]):
        covers = [int(over[:, i].cumprod().sum()) for i in run]
        best = max(covers)
        cover = 0.0 if not best else float(SHARES[best - 1])
        touch = rise[:max(best, 2)][:, run]
        centre = run[len(run) // 2]
        spot = ways[centre] * girdle[centre]
        # the prong's own height: the highest metal over the girdle here
        columns = np.concatenate([ways[run] * (f * girdle[run])[:, None] for f in (0.88, 0.96, 1.02)])
        high = highest(columns, metal_local, metal_faces)
        tip = float(np.nanmax(high)) if np.isfinite(high).any() else base
        edges = [ways[i] * girdle[i] for i in (run[0], run[-1])]
        width = float(np.linalg.norm(edges[1] - edges[0])) + float(np.radians(STEP) * girdle[centre]) if len(run) * STEP < 150 else float(girdle[run].sum() * np.radians(STEP))
        width = max(width, full_width(int(centre)))
        grips.append({"degrees": round(float(np.degrees(turns[centre])), 0), "arc": len(run) * STEP, "width_mm": round(width, 2), "cover": round(cover, 2),
                      "gap_mm": round(float(max(0.0, touch[np.isfinite(touch)].min())) if np.isfinite(touch).any() else 9.0, 3),
                      "height": round((tip - base) / max(top - base, 1e-6), 2), "over_table_mm": round(tip - top, 2), "on_table": bool(on_table[run].any()),
                      "at": [round(float(v), 2) for v in world(np.array([[*spot, base]]))[0]]})
    held = over[:3].any(axis=0)
    seat = below < 0.15
    at_points = []
    for point in points:
        away = np.abs((turns - point + np.pi) % (2 * np.pi) - np.pi)
        at_points.append(bool(held[away < np.radians(9)].any()))

    def widest(on: np.ndarray) -> float:
        where = np.flatnonzero(on)
        return 360.0 if not len(where) else float(np.diff(np.append(where, where[0] + len(on))).max() * STEP)

    return {"size_mm": round(size, 2), "grips": grips, "held_share": round(float(held.mean()), 2), "open_degrees": widest(held), "seat_share": round(float(seat.mean()), 2),
            "seat_open_degrees": widest(seat), "points": len(points), "points_held": sum(at_points), "center": [round(float(v), 2) for v in stone.center()]}


# -- judging --------------------------------------------------------------------------------------------

def setting_type(found: dict[str, Any]) -> str:
    if found["held_share"] > 0.85:
        return "bezel"
    long = [g for g in found["grips"] if g["arc"] >= 50 and g["width_mm"] > 0.45 * found["size_mm"]]
    if len(long) >= 2 and found["open_degrees"] <= 170:
        return "channel or bars"
    return "prongs" if found["grips"] else "nothing"


def judge(found: dict[str, Any], label: str, limits: dict[str, float] = LIMITS) -> list[dict[str, str]]:
    """pass / warn / fail for each rule, for one stone."""
    grips, kind = found["grips"], setting_type(found)
    melee = found["size_mm"] < limits["melee"]
    touching = [g for g in grips if g["gap_mm"] <= limits["gap"]]
    checks: list[dict[str, str]] = []

    def check(name: str, status: str, detail: str) -> None:
        checks.append({"check": name, "status": status, "detail": detail})

    if kind == "nothing":
        check("prong_count", "fail", "no metal reaches over the stone")
    elif kind != "prongs":
        check("prong_count", "pass", f"held by a {kind}, not by prongs")
    else:
        enough = len(touching) >= limits["count"]
        pair = melee and len(touching) == 2 and found["open_degrees"] <= limits["open_degrees"]  # two beads opposite each other
        check("prong_count", "pass" if enough else "warn" if pair else "fail", f"{len(touching)} prong{'s' * (len(touching) != 1)}" + ("" if enough else f"; a prong setting has at least {limits['count']:g}"))
    wide = found["open_degrees"]
    check("prong_spacing", "pass" if wide <= limits["open_degrees"] else "fail", f"the widest open side is {wide:.0f} degrees" + ("" if wide <= limits["open_degrees"] else ": the stone can tip out"))
    if grips:
        loose = [g for g in grips if g not in touching]
        if melee and len(touching) >= limits["count"]:
            loose = []  # a neighbour's claw passing overhead
        check("prong_contact", "fail" if loose else "pass", f"{len(loose)} of {len(grips)} do not touch the stone (up to {max(g['gap_mm'] for g in loose):.2f} mm away)" if loose else "every prong touches the stone")
    if kind == "prongs":
        cover = [g["cover"] for g in grips]
        on_table = any(g["on_table"] for g in grips)
        if melee:
            check("prong_cover", "pass", "small stone: beads only need to reach over the edge")
        else:
            bad = min(cover) < limits["cover_least"] or on_table
            odd = min(cover) < limits["cover_low"] or max(cover) > limits["cover_high"]
            check("prong_cover", "fail" if bad else "warn" if odd else "pass", f"prongs reach {min(cover):.0%} to {max(cover):.0%} of the way to the table"
                  + (", and one lies on the table" if on_table else "") + ("; 33 to 50 % is usual" if bad or odd else ""))
            low, high = min(g["height"] for g in grips), max(g["over_table_mm"] for g in grips)
            proud = max(limits["height_over"], 0.6 * max(g["width_mm"] for g in grips if g["arc"] < 60) if any(g["arc"] < 60 for g in grips) else 0)  # the dome may stand on table level
            check("prong_height", "warn" if low < limits["height_low"] or high > proud else "pass",
                  f"the lowest tip is at {low:.0%} of the table's height" + (f", the highest stands {high:.2f} mm above the table and will catch" if high > proud else ""))
        width = [g["width_mm"] for g in grips]
        thin = min(width) < limits["width"] - 0.05  # rays are spaced: allow their rounding
        uneven = not melee and not found["points"] and max(width) > limits["alike"] * min(width)
        check("prong_width", "fail" if thin else "warn" if uneven else "pass", f"{min(width):.2f} to {max(width):.2f} mm wide" + (f"; limit {limits['width']:g} mm" if thin else "; prongs of one stone should be alike" if uneven else ""))
    seat = found["seat_open_degrees"]
    check("prong_seat", "pass" if seat <= limits["open_degrees"] else "fail", "metal carries the stone from below" if seat <= limits["open_degrees"] else f"nothing under the stone over {seat:.0f} degrees: it can fall through")
    if found["points"]:
        bare = found["points"] - found["points_held"]
        soft = any(word in label.lower() for word in ("baguette", "square", "carre"))  # step cuts often sit between bars with free corners
        check("points_protected", "pass" if not bare else "warn" if soft else "fail", f"{bare} of {found['points']} points of the stone are bare: they chip" if bare else f"all {found['points']} points are covered")
    return checks


# -- the photo --------------------------------------------------------------------------------------------

def photo_clarity(image: np.ndarray, box: list[float], prong_share: float) -> dict[str, Any]:
    """Can prongs be made out in this part of the photo? `prong_share`: a prong's width over the stone's length."""
    from scipy import ndimage

    height, width = image.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"box {box} does not lie in the photo ({width} x {height} px)")
    grey = image[y0:y1, x0:x1].astype(float).mean(axis=-1)
    long = max(x1 - x0, y1 - y0)
    prong_px = prong_share * long
    contrast = float(grey.std())
    # Smoothing once more flattens crisp edges, and hardly changes edges that are already soft (blurred or enlarged photo).
    steepest = lambda picture: float(np.percentile(np.hypot(*np.gradient(picture)), 98))  # noqa: E731
    kept = min(0.999, steepest(ndimage.gaussian_filter(grey, 1.0)) / max(steepest(grey), 1e-6))
    blur = kept / (1 - kept * kept) ** 0.5  # standard deviation of the edges' own softness, px: about 0.5 in a crisp photo
    real_px = prong_px * min(1.0, 0.6 / blur) if blur > 0 else prong_px  # an enlarged photo has more pixels, not more detail
    clipped = float(((grey > 252) | (grey < 3)).mean())
    why = []
    if prong_px < 6:
        why.append(f"a prong is only about {prong_px:.1f} px wide, and 6 are needed")
    elif real_px < 6:
        why.append(f"it is blurred or enlarged: a prong shows only as much detail as {real_px:.1f} sharp px, and 6 are needed")
    if contrast < 12:
        why.append("it has too little contrast")
    if clipped > 0.4:
        why.append("it is over- or underexposed")
    return {"clear": not why, "why_not": why, "prong_px": round(prong_px, 1), "detail_px": round(real_px, 1), "blur_px": round(blur, 2), "contrast": round(contrast, 1)}


def read_evidence(data: dict[str, Any]) -> list[dict[str, Any]]:
    entries = data.get("stones")
    if not isinstance(entries, list) or not entries:
        raise ValueError('evidence needs "stones": a list of {"stone", "box", "prongs" and/or "shows"}')
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("stone"), str):
            raise ValueError("each evidence entry needs the stone's label")
        box, shows, prongs = entry.get("box"), entry.get("shows", {}), entry.get("prongs")
        if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) for v in box):
            raise ValueError(f"{entry['stone']}: box must be [x0, y0, x1, y1] in photo pixels")
        if not isinstance(shows, dict) or set(shows) - set(CHECKS) or any(not isinstance(v, str) or not v.strip() for v in shows.values()):
            raise ValueError(f"{entry['stone']}: shows must say in words what the photo shows, for any of {', '.join(CHECKS)}")
        if "prong_count" in shows:
            raise ValueError(f'{entry["stone"]}: give the count as "prongs": N')
        if prongs is not None and (not isinstance(prongs, int) or isinstance(prongs, bool) or prongs < 0):
            raise ValueError(f"{entry['stone']}: prongs must be a whole number")
        if prongs is None and not shows:
            raise ValueError(f"{entry['stone']}: say what the photo shows, with prongs or shows")
    return entries


def evidence_for(row: dict[str, Any], rows: list[dict[str, Any]], entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    for entry in entries:
        # STEP files write spaces and dots as _, so only letters, digits and wildcards count
        plain = lambda text: re.sub(r"[^a-z0-9*?]+", " ", text.lower()).strip()  # noqa: E731
        same = [r for r in rows if fnmatch.fnmatchcase(plain(r["stone"]), plain(entry["stone"]))]
        if "at" in entry and same:
            same = [min(same, key=lambda r: float(np.linalg.norm(np.subtract(r["center"], entry["at"]))))]
        if any(r is row for r in same):
            return entry
    return None


def apply_evidence(row: dict[str, Any], entry: dict[str, Any], image: np.ndarray) -> None:
    """Let a clear photo overrule the rules for one stone; an unclear one changes nothing."""
    width = min((g["width_mm"] for g in row["grips"]), default=0.15 * row["size_mm"])
    clarity = photo_clarity(image, entry["box"], max(width, 0.1 * row["size_mm"]) / row["size_mm"])
    row["photo"] = {"used": clarity["clear"], **clarity}
    if not clarity["clear"]:
        return
    for check in row["checks"]:
        name = check["check"]
        if name == "prong_count" and entry.get("prongs") is not None:
            have = sum(g["gap_mm"] <= LIMITS["gap"] for g in row["grips"])
            if have == entry["prongs"]:
                if check["status"] != "pass":
                    check.update(status="overridden", rule=check["detail"], detail=f"{have} prongs, as the photo shows")
            else:
                check.update(status="fail", rule=check["detail"], detail=f"the model has {have} prongs and the photo shows {entry['prongs']}")
        elif name in entry.get("shows", {}) and check["status"] != "pass":
            check.update(status="overridden", rule=check["detail"], detail=f"photo: {entry['shows'][name]}")


# -- both ---------------------------------------------------------------------------------------------------

def prongcheck(parts: list, photo: np.ndarray | None = None, evidence: list[dict[str, Any]] | None = None, width: float = LIMITS["width"]) -> dict[str, Any]:
    """Check every stone in `parts` (labelled solids). `photo` is an RGB image and `evidence` what it shows."""
    from castcheck import mesh

    kinds = [(find_material(part.label or "") or ("",))[0] for part in parts]
    metals, stones = ([p for p, k in zip(parts, kinds) if k == kind] for kind in ("metal", "gem"))
    if not stones:
        return {"status": "not_applicable", "stones": 0, "detail": "no part is labelled as a stone", "rows": []}
    if not metals:
        raise ValueError("no part is labelled as a metal; name the material in the label, for example '18k yellow gold ring'")
    meshes = [mesh(part) for part in metals]
    offsets = np.cumsum([0] + [len(v) for v, _ in meshes])
    whole = np.concatenate([v for v, _ in meshes]), np.concatenate([t + o for (_, t), o in zip(meshes, offsets)])
    rows = []
    for stone in stones:
        found = measure(stone, whole)
        label = stone.label.replace("_", " ")  # STEP files store spaces as _
        rows.append({"stone": label, "setting": setting_type(found), **found, "checks": judge(found, label, {**LIMITS, "width": width})})
    notes = []
    if evidence:
        if photo is None:
            raise ValueError("evidence needs the photo it was read from (--photo)")
        used = []
        for row in rows:
            entry = evidence_for(row, rows, evidence)
            if entry:
                used.append(entry)
                apply_evidence(row, entry, photo)
                if not row["photo"]["used"]:
                    note = f"{row['stone']}: the photo is not clear enough to overrule the rules: {'; '.join(row['photo']['why_not'])}"
                    notes.extend([note] if note not in notes else [])
        unused = [e["stone"] for e in evidence if not any(e is u for u in used)]
        if unused:
            raise ValueError(f"no stone in the model matches {', '.join(unused)}; it has {', '.join(sorted({r['stone'] for r in rows}))}")
    status = lambda row: next((s for s in ("fail", "warn", "overridden") if any(c["status"] == s for c in row["checks"])), "pass")  # noqa: E731
    for row in rows:
        row["status"] = status(row)
    overruled = [f"{r['stone']}: {c['check']} ({c['rule']})" for r in rows for c in r["checks"] if c["status"] == "overridden"]
    if overruled:
        notes.append("the photo overruled: " + "; ".join(overruled[:6]) + ". Before casting, ask whether the stone is held")
    worst = next((s for s in ("fail", "warn", "overridden") if any(r["status"] == s for r in rows)), "pass")
    return {"status": worst, "stones": len(rows), "summary": summary(rows), "notes": notes, "rows": rows}


def summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One line per rule over all stones: the worst status, how many stones, and the first example."""
    lines = []
    for name in CHECKS:
        found = [(r, c) for r in rows for c in r["checks"] if c["check"] == name]
        if found:
            worst = next(s for s in ("fail", "warn", "overridden", "pass") if any(c["status"] == s for _, c in found))
            hit = [(r, c) for r, c in found if c["status"] == worst]
            lines.append({"check": name, "status": worst, "stones": len(hit), "of": len(found),
                          "detail": hit[0][1]["detail"] if worst == "pass" and len(rows) == 1 else "all in order" if worst == "pass" else f"{hit[0][0]['stone']} at {hit[0][0]['center']}: {hit[0][1]['detail']}"})
    return lines


def load_photo(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as picture:
        return np.asarray(picture.convert("RGB"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="STEP file, or model.py (runs it; read it first)")
    parser.add_argument("--photo", type=Path, help="the photo the evidence was read from")
    parser.add_argument("--evidence", type=Path, help="JSON: what a clear photo shows that the rules would refuse")
    parser.add_argument("--width", type=float, default=LIMITS["width"], help="thinnest prong, mm")
    parser.add_argument("--full", action="store_true", help="print every stone, not only the summary")
    parser.add_argument("--out", type=Path, help="write the full report here")
    args = parser.parse_args()
    from render import load

    try:
        if args.evidence and not args.photo:
            raise ValueError("--evidence needs --photo")
        evidence = read_evidence(json.loads(args.evidence.read_text(encoding="utf-8"))) if args.evidence else None
        report = prongcheck(load(args.model)[0], load_photo(args.photo) if args.photo else None, evidence, args.width)
    except (ValueError, OSError) as error:
        print(f"img2cad prongcheck: {error}", file=sys.stderr)
        return 2
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report if args.full else {k: v for k, v in report.items() if k != "rows"}, indent=2))
    return 1 if report["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
