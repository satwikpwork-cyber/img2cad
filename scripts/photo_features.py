#!/usr/bin/env python3
"""Read a jewelry photo before modelling it: contours, curves, features and the jewelry elements they form.

    img2cad analyze ring.png --out seen/
    img2cad analyze ring.png --out seen/ --name "C7=shoulder step, left" --name "C12=opening beside the head"

Writes to the output folder:

* `features.json`  everything measured, in photo pixels: outline, stones, ellipses, curves, elements
* `elements.png`   the photo with the jewelry elements drawn on it and named
* `curves.png`     the photo with every numbered curve (C1, C2, ...), longest first
* `model_on_photo.png`  with --model: the model's visible edges (blue) over the seen contours (orange)
* `edges.png`      the raw edge map, and `outline_mask.png` the subject (white)
* `crop_*.png`     an enlarged cut-out of each stone and engraving, to look at

What the rules name themselves: the outline, stones (outline shape), claws or a bezel round each stone, the
finger hole and other ellipses, engraving. They work on colour, texture and shape only, so read `confidence` and
look at the pictures. Shoulders, grooves, openings and anything else stay numbered curves until you name them with
--name. Those entries say `"named_by": "reader"`. The cut of a stone is not decided here: facets are hidden in
reflections, so look at the crop.

It needs OpenCV: pip install opencv-python-headless. Nothing is uploaded.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

COLOURS = {"outline": (255, 160, 0), "stone": (255, 0, 200), "claw": (0, 90, 255), "bezel": (0, 190, 90),
           "finger hole": (0, 200, 255), "engraving": (160, 60, 255), "curve": (255, 90, 90)}


def need_cv2():
    try:
        import cv2
    except ImportError:
        raise SystemExit('error: image analysis needs OpenCV: pip install opencv-python-headless')
    cv2.setRNGSeed(1)
    return cv2


# -- image processing -------------------------------------------------------------------------------

def edge_map(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """Thin edges (255) found in lightness and in both colour channels, after an edge-keeping blur."""
    cv2 = need_cv2()
    lab = cv2.cvtColor(cv2.bilateralFilter(image, 9, 30, 7), cv2.COLOR_BGR2LAB)
    # One gradient per pixel, from its strongest channel: separate edge maps would draw every edge two or three times.
    across, down = (cv2.Sobel(lab, cv2.CV_16S, *order) for order in ((1, 0), (0, 1)))
    strongest = np.argmax(across.astype(np.int32) ** 2 + down.astype(np.int32) ** 2, axis=-1)[..., None]
    pick = [np.ascontiguousarray(np.take_along_axis(d, strongest, axis=-1)[..., 0]) for d in (across, down)]
    return cv2.Canny(*pick, low, high, L2gradient=True)


def one_direction(image: np.ndarray, reach: float) -> np.ndarray:
    """0 where edges run every way (facets) to 1 where they all run one way (grooves, reflections along a band)."""
    cv2 = need_cv2()
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    size = np.sqrt(np.hypot(gx, gy)) + 1e-3  # square root: one strong edge must not outvote the rest
    gx, gy = gx / size, gy / size
    xx, yy, xy = (cv2.GaussianBlur(v, (0, 0), reach) for v in (gx * gx, gy * gy, gx * gy))
    return np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-3)


def regions(image: np.ndarray, edges: np.ndarray, reach: float = 3) -> np.ndarray:
    """Smooth regions (1, 2, ...) grown by watershed from places further than `reach` px from an edge; 0 = borders."""
    from scipy import ndimage

    cv2 = need_cv2()
    seeds, _ = ndimage.label(cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5) > reach)
    sizes = np.bincount(seeds.ravel())
    sizes[0] = 0
    number = np.zeros(len(sizes), np.int32)
    kept = np.flatnonzero(sizes > 1.4e-4 * edges.size)
    number[kept] = np.arange(1, len(kept) + 1)
    gradient = cv2.morphologyEx(cv2.GaussianBlur(image, (0, 0), 1), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return np.maximum(cv2.watershed(gradient, number[seeds].astype(np.int32)), 0)


def largest(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    labels, count = ndimage.label(mask)
    return labels == 1 + np.argmax(np.bincount(labels.ravel())[1:]) if count else mask


def chroma(image: np.ndarray) -> np.ndarray:
    cv2 = need_cv2()
    return cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.5), cv2.COLOR_BGR2LAB)[..., 1:].astype(float) - 128


# -- shapes -----------------------------------------------------------------------------------------

def ellipse_distance(points: np.ndarray, ellipse) -> np.ndarray:
    """Approximate distance in px from each point to an OpenCV ellipse ((cx, cy), (d1, d2), degrees)."""
    (cx, cy), (d1, d2), turn = ellipse
    a = math.radians(turn)
    x, y = points[:, 0] - cx, points[:, 1] - cy
    u, v = (x * math.cos(a) + y * math.sin(a)) / (d1 / 2), (-x * math.sin(a) + y * math.cos(a)) / (d2 / 2)
    value = u * u + v * v - 1
    slope = 2 * np.hypot(u / (d1 / 2), v / (d2 / 2))
    return np.abs(value) / np.maximum(slope, 1e-9)


def ellipse_points(ellipse, count: int = 180) -> np.ndarray:
    (cx, cy), (d1, d2), turn = ellipse
    a, t = math.radians(turn), np.linspace(0, 2 * math.pi, count, endpoint=False)
    x, y = d1 / 2 * np.cos(t), d2 / 2 * np.sin(t)
    return np.column_stack([cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)])


def coverage(points: np.ndarray, ellipse, tolerance: float) -> float:
    """Share of the ellipse's own outline (72 steps) that has a point within `tolerance`."""
    from scipy.spatial import cKDTree

    return float((cKDTree(points).query(ellipse_points(ellipse, 72))[0] < tolerance + 1).mean())


def fit_ellipse(points: np.ndarray, tolerance: float = 2.0, tries: int = 400, seed: int = 1):
    """The ellipse most of the points lie on (RANSAC), or None. Gaps and points off the curve do not matter."""
    cv2 = need_cv2()
    rng, best, best_score = np.random.default_rng(seed), None, 0
    size = np.ptp(points, axis=0).max()
    for _ in range(tries):
        try:
            found = cv2.fitEllipseDirect(points[rng.choice(len(points), 6, replace=False)].astype(np.float32))
        except cv2.error:
            continue
        if not (all(map(math.isfinite, (*found[0], *found[1]))) and 0.15 * size < min(found[1]) and max(found[1]) < 3 * size):
            continue
        score = (ellipse_distance(points, found) < tolerance).sum()
        if score > best_score:
            best, best_score = found, score
    for _ in range(4 if best else 0):
        on = points[ellipse_distance(points, best) < tolerance]
        if len(on) < 6:
            break
        best = cv2.fitEllipseDirect(on.astype(np.float32))
    return best


def curves(edges: np.ndarray, shortest: float) -> list[np.ndarray]:
    """Edge pixels joined into ordered open curves, cut where they branch or turn a sharp corner."""
    from scipy import ndimage

    around = np.ones((3, 3), int)
    line = edges > 0
    for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):  # drop the inner pixel of each stair step, or it looks like a branch
        above, beside = np.roll(line, dy, axis=0), np.roll(line, dx, axis=1)
        behind = np.roll(line, -dy, axis=0) | np.roll(line, -dx, axis=1) | np.roll(line, (-dy, -dx), axis=(0, 1))
        line = line & ~(above & beside & ~behind)
    branch = line & (ndimage.convolve(line.astype(int), around, mode="constant") > 3)
    labels, count = ndimage.label(line & ~branch, around)
    found = []
    for number, box in enumerate(ndimage.find_objects(labels), 1):
        ys, xs = np.nonzero(labels[box] == number)
        if len(xs) < 5:
            continue
        left = {(int(x), int(y)) for x, y in zip(xs + box[1].start, ys + box[0].start)}
        steps = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        ends = [p for p in left if sum((p[0] + dx, p[1] + dy) in left for dx, dy in steps) == 1]
        at = min(ends) if ends else min(left)
        path = [at]
        left.discard(at)
        while True:
            near = [(p[0] + dx, p[1] + dy) for p in (path[-1],) for dx, dy in steps if (p[0] + dx, p[1] + dy) in left]
            if not near:
                break
            path.append(min(near, key=lambda q: abs(q[0] - path[-1][0]) + abs(q[1] - path[-1][1])))
            left.discard(path[-1])
        path, k = np.array(path, float), 8
        cuts = [0]
        if len(path) > 4 * k:
            before, after = path[k:-k] - path[:-2 * k], path[2 * k:] - path[k:-k]
            turn = np.abs(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(axis=1)))
            while turn.max() > math.radians(50):
                cuts.append(int(turn.argmax()) + k)
                turn[max(0, cuts[-1] - 3 * k):cuts[-1] + k] = 0
        cuts = sorted(cuts) + [len(path)]
        found += [path[i:j] for i, j in zip(cuts, cuts[1:]) if j - i >= 5]
    return sorted((c for c in join(found) if len(c) >= shortest), key=len, reverse=True)


def join(pieces: list[np.ndarray], gap: float = 9, bend: float = 30) -> list[np.ndarray]:
    """Join pieces whose ends nearly meet and point the same way, the best matching ends first."""
    from scipy.spatial import cKDTree

    if not pieces:
        return []
    ends, ways = [], []
    for piece in pieces:
        k = min(12, len(piece) - 1)
        ends += [piece[0], piece[-1]]
        ways += [piece[0] - piece[k], piece[-1] - piece[-1 - k]]  # both point out of the piece
    ends, ways = np.array(ends), np.array(ways) / np.linalg.norm(ways, axis=1)[:, None]
    options = []
    for i, j in cKDTree(ends).query_pairs(gap):
        if i // 2 == j // 2:
            continue
        step = ends[j] - ends[i]
        length = np.linalg.norm(step)
        turn = -(ways[i] @ ways[j])
        onward = min(ways[i] @ step, -(ways[j] @ step)) / length if length > 3 else 1.0
        if min(turn, onward) > math.cos(math.radians(bend)):
            options.append((length + 20 * (1 - turn), i, j))
    link: dict[int, int] = {}
    for _, i, j in sorted(options):
        if i not in link and j not in link:
            link[i], link[j] = j, i
    joined, used = [], set()
    # Start at pieces with a free end; what is left afterwards are closed loops.
    for start in sorted(range(len(ends)), key=lambda e: e in link):
        if start // 2 in used:
            continue
        chain, at = [], start
        while at is not None and at // 2 not in used:
            used.add(at // 2)
            chain.append(pieces[at // 2][::-1] if at % 2 else pieces[at // 2])
            at = link.get(at ^ 1)
        joined.append(np.vstack(chain))
    return joined


def simplify(points: np.ndarray, tolerance: float, closed: bool = False) -> list[list[float]]:
    cv2 = need_cv2()
    return np.round(cv2.approxPolyDP(points.astype(np.float32).reshape(-1, 1, 2), tolerance, closed)[:, 0], 1).tolist()


def describe_curve(points: np.ndarray) -> dict:
    """Straight line, elliptic arc or free curve, with its size in px."""
    a, b = points[0], points[-1]
    chord = np.linalg.norm(b - a)
    result = {"length": len(points)}
    if chord > 1:
        off = np.abs((points - a) @ (np.array([-(b - a)[1], (b - a)[0]]) / chord))
        if off.max() < max(1.5, 0.012 * chord):
            return {**result, "type": "line", "from": a.tolist(), "to": b.tolist()}
    return {**result, "type": "curve", "points": simplify(points, 1.0)}


def ellipses(lines: list[np.ndarray], scale: float, tolerance: float = 2.0) -> list[dict]:
    """Large ellipses that several edge curves agree on, best covered first."""
    cv2 = need_cv2()
    long = [c for c in lines if len(c) > 0.10 * scale and describe_curve(c)["type"] == "curve"][:24]
    if not long:
        return []
    everything = np.vstack(lines)
    found = []
    for i, first in enumerate(long):
        for second in [None, *long[i + 1:]]:
            pair = first if second is None else np.vstack([first, second])
            guess = cv2.fitEllipseDirect(pair[::3].astype(np.float32))
            for _ in range(4):
                if not all(map(math.isfinite, (*guess[0], *guess[1]))) or min(guess[1]) < 0.12 * scale or max(guess[1]) > 1.6 * scale:
                    break
                on = everything[ellipse_distance(everything, guess) < tolerance]
                if len(on) < 50:
                    break
                guess = cv2.fitEllipseDirect(on.astype(np.float32))
            else:
                share = coverage(on, guess, tolerance)
                if share > 0.45:
                    found.append((share, guess))
    kept: list[dict] = []
    for share, one in sorted(found, key=lambda item: -item[0]):
        outline = ellipse_points(one)
        if all(ellipse_distance(outline, other["ellipse"]).max() > 6 for other in kept):
            kept.append({"coverage": round(share, 2), "ellipse": one})
    return kept[:8]


# -- jewelry elements ---------------------------------------------------------------------------------

def metal_colour(values: np.ndarray) -> np.ndarray:
    """The metal's colour (a, b): the commonest one, or gold's when a good part of the piece is gold.

    Pave, a soft shadow and highlights are all grey, and together they can outnumber the gold they sit on.
    """
    def commonest(some: np.ndarray) -> np.ndarray:
        bins = np.round(some / 6).astype(int)
        kinds, counts = np.unique(bins, axis=0, return_counts=True)
        return np.median(some[np.abs(bins - kinds[counts.argmax()]).max(axis=1) <= 1], axis=0)

    first = commonest(values)
    if np.linalg.norm(first) < 8:
        turn = np.degrees(np.arctan2(values[:, 1], values[:, 0]))
        gold = (np.linalg.norm(values, axis=1) > 12) & (turn > 15) & (turn < 100)  # rose to yellow
        if gold.mean() > 0.25:
            return commonest(values[gold])
    return first


def find_stones(image, edges, metal_ab, backdrop_ab, subject, scale) -> list[dict]:
    """Areas that are not metal coloured and are either strongly coloured or full of facet edges."""
    from scipy import ndimage

    cv2 = need_cv2()
    ab = chroma(image)
    reach = 0.012 * scale
    texture = cv2.GaussianBlur((edges > 0).astype(np.float32), (0, 0), reach)
    strength = np.linalg.norm(metal_ab)
    if strength < 8:  # white metal
        apart, colourless = np.linalg.norm(ab - metal_ab, axis=-1), np.ones(edges.shape, bool)
    else:  # yellow or rose metal keeps its hue in shade and glare, only its strength changes
        hue = metal_ab / strength
        along = ab @ hue
        across = np.linalg.norm(ab - along[..., None] * hue, axis=-1)
        apart = np.where(across > 0.8 * along, np.linalg.norm(ab, axis=-1), 0)  # further than 39 degrees from the metal's hue
        colourless = cv2.GaussianBlur(along.astype(np.float32), (0, 0), 0.008 * scale) < 0.5 * strength
    close_by = ndimage.binary_dilation(subject, iterations=2)
    tinted = np.minimum(apart, np.linalg.norm(ab - backdrop_ab, axis=-1)) * close_by
    # Dark facets have almost no colour: accept weak colour where it touches strong colour.
    weak, _ = ndimage.label(tinted > 5)
    strong = np.bincount(weak.ravel(), (tinted > 14).ravel()) > 0.15 * np.bincount(weak.ravel())
    strong[0] = False
    coloured = strong[weak]
    lit = (texture > 0.11) & colourless & (one_direction(image, reach) < 0.45)
    found = []
    for kind, mask in (("colour", coloured), ("facets", lit)):
        radius = max(2, round(0.008 * scale))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        mask = cv2.morphologyEx(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, disc), cv2.MORPH_OPEN, disc)
        labels, count = ndimage.label(ndimage.binary_fill_holes(mask))
        for number in range(1, count + 1):
            blob = labels == number
            if blob.sum() < {"colour": 0.002, "facets": 0.006}[kind] * scale * scale:
                continue
            if any((blob & s["mask"]).sum() > 0.3 * blob.sum() for s in found):
                continue
            contour = max(cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
            found.append({"found_by": kind, "mask": blob, "contour": contour})
    return [{**s, **stone_shape(s["contour"])} for s in sorted(found, key=lambda s: -s["mask"].sum())]


def stone_shape(contour: np.ndarray) -> dict:
    """Round-ish outline or straight sided: whichever the contour lies closer to, as seen (not corrected for the view)."""
    cv2 = need_cv2()
    hull = cv2.convexHull(contour.astype(np.float32))[:, 0]
    size = math.sqrt(cv2.contourArea(hull))
    ellipse = fit_ellipse(contour, tolerance=max(1.5, 0.012 * size))
    round_share = float((ellipse_distance(contour, ellipse) < 0.02 * size).mean()) if ellipse else 0.0
    sides = hull
    for share in np.arange(0.01, 0.12, 0.005):
        sides = cv2.approxPolyDP(hull.reshape(-1, 1, 2), share * cv2.arcLength(hull, True), True)[:, 0]
        if len(sides) <= 8:
            break
    if len(sides) > 3:  # one slightly bowed side is not two sides
        before, after = sides - np.roll(sides, 1, axis=0), np.roll(sides, -1, axis=0) - sides
        cosine = (before * after).sum(axis=1) / (np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1))
        if (cosine < math.cos(math.radians(14))).sum() >= 3:
            sides = sides[cosine < math.cos(math.radians(14))]
    straight = polygon_lines(contour, sides, 0.02 * size)
    off = np.min([np.abs((contour - p) @ n) for p, n in straight], axis=0)
    straight_share = float((off < 0.02 * size).mean())
    if straight_share > round_share + 0.05:
        corners = corners_of(straight)
        return {"shape": f"{len(corners)} straight sides", "corners": np.round(corners, 1).tolist(), "confidence": round(straight_share, 2)}
    return {"shape": "round or oval", "ellipse": ellipse, "confidence": round(round_share, 2)}


def polygon_lines(contour, corners, tolerance):
    """(point, normal) of each long side, refitted to the contour pixels along it."""
    lines, longest = [], max(np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1))
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        length = np.linalg.norm(b - a)
        if length < 0.12 * longest:
            continue
        along = (b - a) / length
        normal = np.array([-along[1], along[0]])
        t = (contour - a) @ along
        near = contour[(np.abs((contour - a) @ normal) < 2 * tolerance) & (t > 0.12 * length) & (t < 0.88 * length)]
        if len(near) > 8:
            middle = np.median(near, axis=0)
            direction = np.linalg.svd(near - near.mean(axis=0))[2][0]
            normal = np.array([-direction[1], direction[0]])
            middle = middle + normal * np.median((near - middle) @ normal)
            lines.append((middle, normal))
        else:
            lines.append(((a + b) / 2, normal))
    return lines


def corners_of(lines) -> np.ndarray:
    return np.array([np.linalg.solve(np.array([n1, n2]), [p1 @ n1, p2 @ n2])
                     for (p1, n1), (p2, n2) in zip(lines[-1:] + lines[:-1], lines) if abs(np.linalg.det(np.array([n1, n2]))) > 0.05])


def stone_outline(stone: dict) -> np.ndarray:
    return ellipse_points(stone["ellipse"]) if stone.get("ellipse") else np.array(stone["corners"])


def find_setting(stone: dict, metal: np.ndarray, subject: np.ndarray) -> list[dict]:
    """Claws: separate metal spots that reach over the stone's outline. Bezel: metal all the way round, none over it."""
    from scipy import ndimage

    cv2 = need_cv2()
    outline = stone_outline(stone)
    filled = np.zeros(metal.shape, np.uint8)
    cv2.fillPoly(filled, [np.round(outline).astype(np.int32)], 1)
    size = math.sqrt(filled.sum())
    centre = outline.mean(axis=0)
    inward = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    outward = cv2.distanceTransform(1 - filled, cv2.DIST_L2, 5)
    over = metal & (inward > 0.015 * size) & (inward < 0.22 * size)
    over = ndimage.binary_opening(over, iterations=max(1, round(0.008 * size)))
    labels, count = ndimage.label(over)
    claws = []
    for number in range(1, count + 1):
        spot = labels == number
        # A claw crosses the girdle: it is widest at the outline and goes on outside it.
        if spot.sum() < 0.003 * size * size or inward[spot].min() > 0.05 * size:
            continue
        ys, xs = np.nonzero(spot)
        spread = np.ptp(np.unwrap(np.arctan2(ys - centre[1], xs - centre[0])))
        width = spread * np.hypot(ys - centre[1], xs - centre[0]).mean()
        if spread > 0.9 or inward[spot].max() < max(0.06 * size, 0.45 * width):  # a rail runs along the outline, a claw across it
            continue
        inside = np.array([xs.mean(), ys.mean()])
        out = (inside - centre) / np.linalg.norm(inside - centre)
        yy, xx = np.mgrid[:metal.shape[0], :metal.shape[1]]
        side = np.abs((xx - inside[0]) * -out[1] + (yy - inside[1]) * out[0])
        whole = largest((metal & (inward < 0.22 * size) & (outward < 0.12 * size) & (side < 0.13 * size)
                         & ((xx - centre[0]) * out[0] + (yy - centre[1]) * out[1] > 0)) | spot)
        contour = max(cv2.findContours(whole.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        claws.append({"type": "claw", "center": [round(cx, 1), round(cy, 1)], "diameter": round(2 * radius, 1),
                      "azimuth_px": round(math.degrees(math.atan2(-(cy - centre[1]), cx - centre[0])), 1),
                      "contour": contour.astype(float)})
    ring = (outward > 0.02 * size) & (outward < 0.06 * size)
    around = float((metal & subject)[ring].mean())
    if len(claws) >= 2:
        return sorted(claws, key=lambda claw: claw["azimuth_px"])
    if around > 0.9:
        return [{"type": "bezel", "metal_around": round(around, 2), "contour": outline}]
    return []


def bezel_edges(stone: dict, lines: list[np.ndarray]) -> list[dict]:
    """Straight edges parallel to each side of a straight-sided stone, by distance: rims of the frame round it."""
    corners = np.array(stone["corners"])
    centre, result = corners.mean(axis=0), []
    for number, (a, b) in enumerate(zip(corners, np.roll(corners, -1, axis=0)), 1):
        length = np.linalg.norm(b - a)
        along, normal = (b - a) / length, np.array([-(b - a)[1], (b - a)[0]]) / length
        if (centre - a) @ normal > 0:
            normal = -normal
        distances = np.zeros(int(0.3 * length))
        for curve in lines:
            t, d = (curve - a) @ along, (curve - a) @ normal
            on = (t > 0.1 * length) & (t < 0.9 * length) & (d > 2) & (d < len(distances))
            np.add.at(distances, d[on].astype(int), 1)
        heights = distances + np.roll(distances, 1) + np.roll(distances, -1)
        peaks = [i for i in range(1, len(heights) - 1) if heights[i] > 0.45 * length and heights[i] == heights[max(0, i - 4):i + 5].max()]
        result.append({"side": number, "from": a.tolist(), "to": b.tolist(), "edges_at_px": peaks})
    return result


def find_engraving(image, metal, exclude, scale) -> list[dict]:
    """Rows of small dark marks of one height on smooth metal."""
    from scipy import ndimage

    cv2 = need_cv2()
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    size = max(9, round(0.022 * scale)) | 1
    dark = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    inside = ndimage.binary_erosion(ndimage.binary_closing(metal, iterations=4), iterations=6) & ~exclude
    labels, _ = ndimage.label((dark > 28) & inside, np.ones((3, 3)))
    marks = []
    for number, box in enumerate(ndimage.find_objects(labels), 1):
        h, w = box[0].stop - box[0].start, box[1].stop - box[1].start
        fill = (labels[box] == number).mean()
        if 0.018 * scale < h < 0.08 * scale and 0.15 * h < w < 1.6 * h and fill < 0.72:
            marks.append((box[1].start, box[0].start, w, h))
    marks.sort()
    rows: list[list[tuple]] = []
    for mark in marks:
        for row in rows:
            x, y, w, h = row[-1]
            if mark[0] - (x + w) < 2.2 * h and abs(mark[1] + mark[3] / 2 - y - h / 2) < 0.5 * h and 0.65 < mark[3] / h < 1.5:
                row.append(mark)
                break
        else:
            rows.append([mark])
    found = []
    for row in rows:
        if len(row) < 3:
            continue
        x0, y0 = min(m[0] for m in row), min(m[1] for m in row)
        x1, y1 = max(m[0] + m[2] for m in row), max(m[1] + m[3] for m in row)
        found.append({"type": "engraving", "marks": len(row), "box": [x0, y0, x1, y1], "mark_boxes": [list(map(int, m)) for m in row],
                      "mark_height": float(np.median([m[3] for m in row])), "confidence": round(min(1.0, len(row) / 5), 2)})
    return found


def analyze(image: np.ndarray) -> dict:
    """Everything `img2cad analyze` reports, for a BGR image. Masks and contours stay numpy arrays."""
    from scipy import ndimage

    cv2 = need_cv2()
    fine, strong = edge_map(image, 8, 22), edge_map(image, 15, 40)
    parts = regions(image, fine)
    ab = chroma(image)
    rim = np.concatenate([parts[2], parts[-3], parts[:, 2], parts[:, -3]])
    backdrop = np.bincount(rim[rim > 0]).argmax()
    subject = largest(ndimage.binary_closing(parts != backdrop, iterations=1))
    ys, xs = np.nonzero(subject)
    scale = float(max(np.ptp(xs), np.ptp(ys)))
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(float)
    behind = np.median(lab[parts == backdrop], axis=0)
    # Holes: smooth regions inside the subject that look like the backdrop.
    holes = np.zeros(subject.shape, bool)
    for number in set(np.unique(parts[subject])) - {0, backdrop}:
        region = parts == number
        if region.sum() > 0.004 * scale * scale and np.linalg.norm(np.median(lab[region], axis=0) - behind) < 14 and np.percentile(np.linalg.norm(lab[region] - behind, axis=1), 90) < 24:
            holes |= region
    metal_ab = metal_colour(ab[subject & ~holes])
    backdrop_ab = behind[1:] - 128
    stones = find_stones(image, strong, metal_ab, backdrop_ab, subject, scale)
    for stone in stones:
        shape = np.zeros(subject.shape, np.uint8)
        cv2.fillPoly(shape, [np.round(stone_outline(stone)).astype(np.int32)], 1)
        subject |= shape > 0
        holes &= shape == 0
        stone["area"] = shape > 0
    subject = largest(ndimage.binary_closing(subject | (parts != backdrop), iterations=2) & ~holes)
    # Metal: near the metal's own colour; for a coloured alloy that means its hue, whatever the brightness.
    hue = metal_ab / max(np.linalg.norm(metal_ab), 1e-6)
    metal = (np.linalg.norm(ab - metal_ab, axis=-1) < 12) if np.linalg.norm(metal_ab) < 8 else (ab @ hue > 0.42 * np.linalg.norm(metal_ab))
    metal &= subject
    for stone in stones:
        if stone["found_by"] == "colour":
            metal &= ~stone["mask"]
    lines = curves(fine, 0.03 * scale)
    in_stone = np.zeros(subject.shape, bool)
    for stone in stones:
        in_stone |= ndimage.binary_erosion(stone["area"], iterations=max(1, round(0.006 * scale)))
    near = ndimage.binary_dilation(subject, iterations=6)

    def share(mask, curve):
        return mask[curve[:, 1].astype(int), curve[:, 0].astype(int)].mean()

    lines = [c for c in lines if share(in_stone, c) < 0.5 and share(near, c) > 0.8]
    rounds = ellipses(lines, scale)
    elements = []
    contour = max(cv2.findContours(ndimage.binary_fill_holes(subject).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
    elements.append({"type": "outline", "contour": contour, "size": [float(np.ptp(contour[:, 0])), float(np.ptp(contour[:, 1]))]})
    in_claws = np.zeros(subject.shape, bool)
    for stone in stones:
        element = {"type": "stone", **{k: v for k, v in stone.items() if k not in ("mask", "area")}}
        element["colour_rgb"] = np.median(image[stone["area"] & ~metal | stone["mask"]], axis=0)[::-1].astype(int).tolist()
        elements.append(element)
        setting = find_setting(stone, metal, subject)
        for part in setting:
            if part["type"] == "bezel" and "corners" in stone:
                part["frame"] = bezel_edges(stone, curves(fine, 0.015 * scale))
        elements += setting
    hole = pick_finger_hole(rounds, holes, scale)
    if hole:
        elements.append({"type": "finger hole", **hole})
    elements += find_engraving(image, metal, ndimage.binary_dilation(np.logical_or.reduce([s["area"] for s in stones] or [in_claws]), iterations=round(0.03 * scale)), scale)
    return {"scale": scale, "subject": subject, "holes": holes, "edges": fine, "elements": elements, "ellipses": rounds, "curves": lines,
            "metal_rgb": np.median(image[metal], axis=0)[::-1].astype(int).tolist()}


def pick_finger_hole(rounds: list[dict], holes: np.ndarray, scale: float) -> dict | None:
    """The best covered large ellipse, containing the background seen through the ring where that was recognised."""
    cv2 = need_cv2()
    best, best_score = None, 0.0
    for item in rounds:
        inside = np.zeros(holes.shape, np.uint8)
        cv2.fillPoly(inside, [np.round(ellipse_points(item["ellipse"])).astype(np.int32)], 1)
        if max(item["ellipse"][1]) < 0.3 * scale:
            continue
        contains = (holes & (inside > 0)).sum() / holes.sum() if holes.any() else 1.0
        filled = (holes & (inside > 0)).sum() / inside.sum()  # the band's outer edge is an ellipse too, but holds much metal
        score = item["coverage"] + 0.5 * filled
        if contains > 0.9 and (best is None or score > best_score):
            best, best_score = {**item, "confidence": item["coverage"]}, score
    return best


# -- the model on the photo ----------------------------------------------------------------------------

def model_lines(parts: list, frame, size: tuple[int, int], crease: float = 25) -> tuple[np.ndarray, np.ndarray]:
    """(lines, area): the edges a model shows from the photo's camera, and the pixels it covers.

    A line is where the visible surface jumps in depth, turns by more than `crease` degrees, or changes part.
    """
    cv2 = need_cv2()
    from render import triangles

    _, _, toward = frame.basis()
    corners, normals, owners = [], [], []
    for number, part in enumerate(parts, 1):
        vertices, directions, faces = triangles(part, 0.01, 0.12)
        corners.append(vertices[faces])
        normals.append(directions[faces].mean(axis=1))
        owners.append(np.full(len(faces), number))
    corners, normals, owners = np.concatenate(corners).astype(float), np.concatenate(normals), np.concatenate(owners)
    normals /= np.linalg.norm(normals, axis=1)[:, None] + 1e-9
    centres = corners.mean(axis=1)
    camera = np.array(toward) * (frame.distance or 1e6)
    front = np.flatnonzero((normals * (camera - centres)).sum(axis=1) > 0)
    far = np.linalg.norm(camera - centres, axis=1)
    right, up, toward = map(np.array, frame.basis())
    zoom = frame.distance / (frame.distance - corners @ toward) if frame.distance else np.ones(corners.shape[:2])
    px = np.stack([frame.origin_px[0] + corners @ right * zoom / frame.mm_per_px, frame.origin_px[1] - corners @ up * zoom / frame.mm_per_px], axis=-1)
    seen = np.full((size[1], size[0]), -1, np.int32)
    fixed = np.round(px * 16).astype(np.int32)
    for i in front[np.argsort(-far[front])]:  # far to near: the last one drawn is the visible one
        cv2.fillConvexPoly(seen, fixed[i], int(i), shift=4)
    covered = seen >= 0
    owner = np.where(covered, owners[seen], 0)
    normal = np.where(covered[..., None], normals[seen], 0.0)
    # Depth where each pixel's ray meets its triangle's own plane, so a slanted face is not mistaken for a step.
    flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flat /= np.linalg.norm(flat, axis=1)[:, None] + 1e-12
    yy, xx = np.mgrid[:size[1], :size[0]]
    screen = (xx - frame.origin_px[0])[..., None] * frame.mm_per_px * right - (yy - frame.origin_px[1])[..., None] * frame.mm_per_px * up
    ray = screen - camera if frame.distance else np.broadcast_to(-toward, screen.shape)
    start = camera if frame.distance else screen + camera
    facing = (flat[seen] * ray).sum(axis=-1)
    depth = ((corners[seen, 0] - start) * flat[seen]).sum(axis=-1) / np.where(np.abs(facing) < 1e-9, -1e-9, facing) * np.linalg.norm(ray, axis=-1)
    depth = np.where(covered, np.clip(depth, far[seen] - 3, far[seen] + 3), 0.0)
    slope = np.clip((normal * toward).sum(axis=-1), 0.12, 1)
    lines = np.zeros(seen.shape, bool)
    for axis in (0, 1):
        one, two = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
        if axis:
            one, two = one[::-1], two[::-1]
        both = covered[one] & covered[two]
        step = np.abs(depth[one] - depth[two]) > 3 * frame.mm_per_px + 2 * frame.mm_per_px / np.minimum(slope[one], slope[two])
        turned = (normal[one] * normal[two]).sum(axis=-1) < math.cos(math.radians(crease))
        lines[one] |= (owner[one] != owner[two]) | (both & (step | turned))
    # Rounded edges turn over a few pixels instead of at one: compare the surface 3 px either side.
    whole = cv2.erode(covered.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    for dx, dy in ((3, 0), (0, 3)):
        before, after = (np.roll(normal, (k * dy, k * dx), axis=(0, 1)) for k in (1, -1))
        turn = cv2.GaussianBlur(1 - (before * after).sum(axis=-1).astype(np.float32), (0, 0), 1)
        ridge = turn >= cv2.dilate(turn, np.ones((1, 7) if dx else (7, 1), np.uint8))  # only the middle of the rounding
        lines |= whole & ridge & (turn > 1 - math.cos(math.radians(crease + 15)))
    return lines, covered


def curve_gaps(result: dict, names: dict[str, str], lines: np.ndarray) -> list[dict]:
    """How far each seen contour lies from the nearest line of the model, in px."""
    cv2 = need_cv2()
    away = cv2.distanceTransform((~lines).astype(np.uint8), cv2.DIST_L2, 5)
    seen_away = cv2.distanceTransform((result["edges"] == 0).astype(np.uint8), cv2.DIST_L2, 5)
    rows, claws, kind_of = [], 0, {"finger hole": True, "stone": True}
    for element in result["elements"]:
        kind = element["type"]
        if kind in ("engraving", "bezel"):
            continue
        claws += kind == "claw"
        points = stone_outline(element) if kind == "stone" else ellipse_points(element["ellipse"]) if "ellipse" in element else element["contour"]
        if len(points) < 9:  # corners only: walk along the sides
            points = np.vstack([a + (b - a) * np.linspace(0, 1, 60)[:, None] for a, b in zip(points, np.roll(points, -1, axis=0))])
        rows.append((f"claw {claws}" if kind == "claw" else kind, points))
    rows += [(name, result["curves"][int(key[1:]) - 1]) for key, name in names.items()]
    report = []
    for name, points in rows:
        if kind_of.get(name):  # an ellipse also crosses places where the edge is hidden: use only the seen part
            points = points[seen_away[tuple(np.clip(np.round(points).astype(int), 0, (lines.shape[1] - 1, lines.shape[0] - 1)).T[::-1])] < 3]
        x, y = np.clip(np.round(points).astype(int), 0, (lines.shape[1] - 1, lines.shape[0] - 1)).T
        gap = away[y, x]
        report.append({"name": name, "mean_px": round(float(gap.mean()), 1), "worst_px": round(float(np.percentile(gap, 95)), 1)})
    return report


def check_model(image, result, names, path: Path, scale: float) -> tuple[dict, np.ndarray]:
    """Lay a model.py with IMAGE_FRAME over the photo: seen contours in orange, the model's lines in blue."""
    from dataclasses import replace

    from scipy import ndimage

    cv2 = need_cv2()
    from render import load

    parts, frame = load(path)
    if frame is None:
        raise SystemExit(f"error: {path} has no IMAGE_FRAME; fit one with `img2cad camera`")
    frame = replace(frame, mm_per_px=frame.mm_per_px / scale, origin_px=tuple(scale * v for v in frame.origin_px))
    lines, covered = model_lines(parts, frame, (image.shape[1], image.shape[0]))
    seen, inside = result["subject"], covered
    if not result["holes"].any():  # the finger hole was not told apart from the metal: compare filled outlines
        seen, inside = ndimage.binary_fill_holes(seen), ndimage.binary_fill_holes(covered)
    canvas = cv2.resize((0.4 * image + 0.6 * 255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    thick = cv2.resize(lines.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) > 0
    canvas[thick] = (200, 90, 0)
    for element in result["elements"]:
        if element["type"] in ("outline", "stone", "claw", "finger hole"):
            points = element["contour"] if element["type"] in ("outline", "claw") else stone_outline(element)
            cv2.polylines(canvas, [np.round(points * 2 + 1).astype(np.int32)], True, (0, 120, 255), 2, cv2.LINE_AA)
    for key in names:
        cv2.polylines(canvas, [np.round(result["curves"][int(key[1:]) - 1] * 2 + 1).astype(np.int32)], False, (0, 120, 255), 2, cv2.LINE_AA)
    return {"outline_overlap": round(float((inside & seen).sum() / (inside | seen).sum()), 4), "gaps": curve_gaps(result, names, lines)}, canvas


# -- output -----------------------------------------------------------------------------------------

def plain(value):
    """JSON-ready copy: contours become short polygons, ellipses become named numbers."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "ellipse" and item is not None:
                (cx, cy), (d1, d2), turn = item
                item = {"center": [round(cx, 1), round(cy, 1)], "diameters": [round(d1, 1), round(d2, 1)], "turn_deg": round(turn, 1)}
            elif key == "contour":
                item = simplify(item, 1.0, closed=True)
            result[key] = plain(item)
        return result
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def tag(canvas, text: str, at, colour) -> None:
    cv2 = need_cv2()
    size = canvas.shape[1] / 2800
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * size, max(1, round(2 * size)))
    x = int(min(max(4, at[0]), canvas.shape[1] - w - 8))
    y = int(min(max(h + 8, at[1]), canvas.shape[0] - 8))
    cv2.rectangle(canvas, (x - 5, y - h - 6), (x + w + 5, y + 7), (255, 255, 255), -1)
    cv2.rectangle(canvas, (x - 5, y - h - 6), (x + w + 5, y + 7), colour, max(1, round(2 * size)))
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * size, (30, 30, 30), max(1, round(2 * size)), cv2.LINE_AA)


def draw(image: np.ndarray, result: dict, names: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """(elements.png, curves.png)."""
    cv2 = need_cv2()
    k = 2
    base = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    base = (0.55 * base + 0.45 * 255).astype(np.uint8)
    marked, numbered = base.copy(), base.copy()

    def stroke(canvas, points, colour, closed, width=3):
        cv2.polylines(canvas, [np.round(points * k + k / 2).astype(np.int32)], closed, colour, width, cv2.LINE_AA)

    centre = result["elements"][0]["contour"].mean(axis=0)
    labels, claws = [], 0
    for element in result["elements"]:
        kind, colour = element["type"], COLOURS[element["type"]][::-1]
        if kind == "engraving":
            x0, y0, x1, y1 = element["box"]
            points = np.array([(x0 - 6, y0 - 6), (x1 + 6, y0 - 6), (x1 + 6, y1 + 6), (x0 - 6, y1 + 6)], float)
        elif kind == "stone":
            points = stone_outline(element)
        else:
            points = ellipse_points(element["ellipse"]) if kind == "finger hole" else element["contour"]
        if kind == "bezel":
            for side in element.get("frame", []):
                a, b = np.array(side["from"]), np.array(side["to"])
                normal = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
                normal *= np.sign(normal @ (a - np.mean([s["from"] for s in element["frame"]], axis=0)))
                for distance in side["edges_at_px"]:
                    stroke(marked, np.array([a, b]) + normal * (distance + 0.5), colour, False)
        else:
            stroke(marked, points, colour, True)
        claws += kind == "claw"
        text = {"claw": f"claw {claws}", "stone": f"stone ({element.get('shape')})"}.get(kind, kind)
        out = points.mean(axis=0) - centre
        labels.append((text, points[np.argmax((points - centre) @ (out / (np.linalg.norm(out) + 1e-9) + (0, -0.2)))], colour))
    for number, curve in enumerate(result["curves"], 1):
        shade = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[number * 37 % 180, 230, 190]]]), cv2.COLOR_HSV2BGR)[0, 0])
        stroke(numbered, curve, shade, False)
        name = names.get(f"C{number}")
        if name:
            stroke(marked, curve, COLOURS["curve"][::-1], False)
            labels.append((name, curve[len(curve) // 2], COLOURS["curve"][::-1]))
    for number, curve in enumerate(result["curves"][:60], 1):
        tag(numbered, f"C{number}", curve[len(curve) // 2] * k, (120, 120, 120))
    # Labels in two columns beside the piece, joined to what they name, so they never cover it.
    left_edge, right_edge = result["elements"][0]["contour"][:, 0].min(), result["elements"][0]["contour"][:, 0].max()
    for side in (0, 1):
        column = sorted((item for item in labels if (item[1][0] > centre[0]) == bool(side)), key=lambda item: item[1][1])
        step = min(80, (marked.shape[0] - 80) / max(1, len(column)))
        y = 0.0
        for text, at, colour in column:
            y = max(y + step, min(at[1] * k, marked.shape[0] - 40 - step))
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * marked.shape[1] / 2800, 2)[0][0]
            x = right_edge * k + 60 if side else max(8, left_edge * k - 60 - width)
            x = min(x, marked.shape[1] - width - 10)
            cv2.line(marked, (int(x if side else x + width), int(y - 10)), tuple(int(v * k) for v in at), colour, 2, cv2.LINE_AA)
            tag(marked, text, (x, y), colour)
    return marked, numbered


def crop(image: np.ndarray, points: np.ndarray, margin: float = 0.15) -> np.ndarray:
    cv2 = need_cv2()
    low, high = points.min(axis=0), points.max(axis=0)
    pad = margin * (high - low).max() + 4
    x0, y0 = np.maximum(low - pad, 0).astype(int)
    x1, y1 = np.minimum(high + pad, (image.shape[1], image.shape[0])).astype(int)
    part = image[y0:y1, x0:x1]
    return cv2.resize(part, None, fx=(f := max(1.0, 900 / max(part.shape[:2]))), fy=f, interpolation=cv2.INTER_CUBIC)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--name", action="append", default=[], metavar="C7=NAME", help="name a numbered curve after looking at curves.png (repeatable)")
    parser.add_argument("--model", type=Path, help="model.py with IMAGE_FRAME (runs it; read it first): measure how far its lines are from the photo's contours")
    args = parser.parse_args()
    cv2 = need_cv2()
    data = np.fromfile(args.image, np.uint8) if args.image.is_file() else None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data is not None and len(data) else None
    if image is None:
        parser.error(f"cannot read {args.image}")
    names = {}
    for item in args.name:
        key, _, name = item.partition("=")
        if not name.strip() or not key.strip().upper().startswith("C"):
            parser.error(f'--name needs C<number>=<name>, got "{item}"')
        names[key.strip().upper()] = name.strip()
    shrink = min(1.0, 1600 / max(image.shape[:2]))  # thresholds are tuned for photos of about this size
    seen = image if shrink == 1.0 else cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    result = analyze(seen)
    missing = [key for key in names if not key[1:].isdigit() or not 1 <= int(key[1:]) <= len(result["curves"])]
    if missing:
        parser.error(f"no curve {', '.join(missing)}; this photo has C1 to C{len(result['curves'])}")
    args.out.mkdir(parents=True, exist_ok=True)

    def save(name: str, picture: np.ndarray) -> None:
        cv2.imencode(".png", picture)[1].tofile(args.out / name)

    marked, numbered = draw(seen, result, names)
    save("elements.png", marked)
    save("curves.png", numbered)
    save("edges.png", 255 - result["edges"])
    save("outline_mask.png", result["subject"].astype(np.uint8) * 255)
    counts: dict[str, int] = {}
    for element in result["elements"]:
        if element["type"] in ("stone", "engraving"):
            counts[element["type"]] = number = counts.get(element["type"], 0) + 1
            box = np.array(element["box"], float).reshape(2, 2) if element["type"] == "engraving" else stone_outline(element)
            save(f"crop_{element['type']}_{number}.png", crop(seen, box))
    report = {"image": args.image.name, "size_px": [seen.shape[1], seen.shape[0]], "scaled_by": round(shrink, 4), "metal_rgb": result["metal_rgb"],
              "elements": [{**plain(e), "named_by": "rule"} for e in result["elements"]]
              + [{"type": name, "curve": key, "named_by": "reader", "geometry": plain(describe_curve(result["curves"][int(key[1:]) - 1]))} for key, name in names.items()],
              "ellipses": plain(result["ellipses"]),
              "curves": {f"C{i}": plain(describe_curve(c)) for i, c in enumerate(result["curves"], 1)}}
    if args.model:
        report["model_check"], picture = check_model(seen, result, names, args.model, shrink)
        save("model_on_photo.png", picture)
    (args.out / "features.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for element in report["elements"]:
        extra = element.get("shape") or element.get("ellipse") or element.get("box") or element.get("center") or element.get("size") or element.get("curve") or ""
        print(f"{element['type']:<14}{extra}  {'confidence ' + str(element['confidence']) if 'confidence' in element else ''}".rstrip())
    if args.model:
        print(f"model outline overlap {report['model_check']['outline_overlap']:.1%}; distance from each contour to the model's nearest line:")
        for row in report["model_check"]["gaps"]:
            print(f"  {row['name']:<34} mean {row['mean_px']:5.1f} px   worst {row['worst_px']:5.1f} px")
    print(f"{len(result['curves'])} curves, {len(result['ellipses'])} ellipses -> {args.out / 'features.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
