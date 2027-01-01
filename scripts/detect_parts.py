#!/usr/bin/env python3
"""First step of every image: find the object and its parts, and cut each one out (object detection and segmentation).

    img2cad detect photo.jpg --out detection/
    img2cad detect photo.jpg --out detection/ --correct corrections.json

`img2cad workflow init` runs this by itself. It writes:

* `parts.json`        every part: name, type, centre, box, area and outline in photo pixels, confidence, who found it
* `parts.png`         the photo with each part drawn on it and named. Look at it before you trust anything
* `labels.png`        one number per pixel: which part it belongs to (0 = none), in the order of parts.json
* `outline_mask.png`  the whole object, white, for --reference-mask

Jewelry: large stones, each small stone of a pave or halo row, claws or bezel, finger hole, engraving, metal. Anything else:
the object and its colour areas. Rules on colour, texture and shape find them, so they miss and misname things: stones
that touch are split at an even pitch, which makes their count an estimate. Correct them from what you see:

    {"remove": ["small stone 7"], "rename": {"small stone 1": "halo diamond 1"},
     "add": [{"name": "V claw", "type": "claw", "polygon": [[146, 140], [159, 139], [170, 157], [152, 151]]},
             {"name": "side stone", "type": "stone", "ellipse": [210, 88, 9, 7, 0]}]}

An ellipse is centre x, centre y, half width, half height, and degrees. Needs OpenCV: pip install opencv-python-headless.
Without it only the outline is cut out. Nothing is uploaded.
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

COLOURS = {"stone": (255, 0, 200), "small stone": (0, 130, 255), "claw": (255, 150, 0), "bezel": (0, 170, 80), "finger hole": (0, 170, 200),
           "engraving": (150, 60, 255), "metal": (170, 130, 60), "object": (40, 130, 40), "area": (230, 90, 40)}
WORK = 1200, 1600  # the rules are tuned for photos whose long side is between these


def read_image(path: Path) -> np.ndarray:
    """BGR pixels, without OpenCV if need be."""
    from PIL import Image

    try:
        with Image.open(path) as picture:
            return np.asarray(picture.convert("RGB"))[..., ::-1].copy()
    except OSError as error:
        raise ValueError(f"cannot read the image {path}: {error}") from error


def has_cv2() -> bool:
    try:
        import cv2  # noqa: F401
        import scipy  # noqa: F401
    except ImportError:
        return False
    return True


# -- jewelry ------------------------------------------------------------------------------------------

def join_fragments(stones: list[dict], scale: float, shape: tuple[int, int]) -> list[dict]:
    """A dark or shiny facet splits a coloured stone: pieces that nearly touch are one stone."""
    import cv2
    from photo_features import stone_shape
    from scipy import ndimage

    filled = np.zeros(shape, bool)
    for stone in stones:
        filled |= stone["mask"]
    labels, _ = ndimage.label(ndimage.binary_dilation(filled, iterations=max(1, round(0.015 * scale))))
    joined = []
    for number in range(1, labels.max() + 1):
        points = np.argwhere(filled & (labels == number))[:, ::-1]
        hull = cv2.convexHull(points.astype(np.int32))
        mask = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(mask, hull, 1)
        contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
        joined.append({"mask": mask > 0, "contour": contour, **stone_shape(contour)})
    return joined


def split_touching(mask: np.ndarray, smallest: float) -> list[np.ndarray]:
    """Cut an area of stones that touch into single stones: round ones of the local width, evenly spread."""
    import cv2
    from scipy.spatial import cKDTree

    depth = cv2.GaussianBlur(cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5), (0, 0), max(0.5, 0.22 * smallest))
    rows, columns = np.ogrid[:mask.shape[0], :mask.shape[1]]
    left, centres = depth.copy(), []
    while len(centres) < 400:
        y, x = np.unravel_index(left.argmax(), left.shape)
        if left[y, x] < smallest:
            break
        centres.append((x, y))
        left[(rows - y) ** 2 + (columns - x) ** 2 < (1.7 * depth[y, x]) ** 2] = 0
    if not centres:
        return []
    ys, xs = np.nonzero(mask)
    points, middle = np.column_stack([xs, ys]).astype(float), np.array(centres, float)
    for _ in range(6):  # even out the pitch
        owner = cKDTree(middle).query(points)[1]
        middle = np.array([points[owner == i].mean(axis=0) if (owner == i).any() else middle[i] for i in range(len(middle))])
    owner = cKDTree(middle).query(points)[1]
    found = []
    for i in range(len(middle)):
        own = owner == i
        if own.any():
            piece = np.zeros(mask.shape, bool)
            piece[ys[own], xs[own]] = True
            found.append(piece)
    return found


def jewelry_parts(image: np.ndarray) -> dict[str, Any]:
    import cv2
    import photo_features as seen
    from scipy import ndimage

    result = seen.analyze(image)
    scale, subject = result["scale"], result["subject"]
    size = lambda share: max(1, round(share * scale))  # noqa: E731
    disc = lambda share: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size(share) | 1,) * 2)  # noqa: E731
    ab = seen.chroma(image)
    metal_bgr = np.uint8([[result["metal_rgb"][::-1]]])
    metal_ab = cv2.cvtColor(metal_bgr, cv2.COLOR_BGR2LAB)[0, 0, 1:].astype(float) - 128
    strength = float(np.linalg.norm(metal_ab))
    found = [e for e in result["elements"] if e["type"] == "stone"]
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    window = (size(0.02),) * 2
    contrast = np.sqrt(np.maximum(0, cv2.blur(grey * grey, window) - cv2.blur(grey, window) ** 2))

    def area(stone: dict) -> np.ndarray:
        mask = np.zeros(subject.shape, np.uint8)
        cv2.fillPoly(mask, [np.round(stone["contour"]).astype(np.int32)], 1)
        return mask > 0

    for stone in found:
        stone["mask"] = area(stone)
    vivid = np.linalg.norm(ab, axis=-1)

    def glare(stone: dict) -> bool:
        """A pale reflection on coloured metal keeps some of the metal's hue."""
        tint = np.median(ab[stone["mask"]], axis=0)
        return strength >= 8 and np.median(grey[stone["mask"]]) > 190 and tint @ metal_ab > 0.5 * np.linalg.norm(tint) * strength

    large = join_fragments([s for s in found if s["found_by"] == "colour" and not glare(s)], scale, subject.shape)
    covered = np.logical_or.reduce([s["mask"] for s in large] or [np.zeros(subject.shape, bool)])
    for stone in found:  # one colourless stone with a clear outline; the rest of the sparkling areas are split below
        if stone["found_by"] == "facets" and stone["confidence"] >= 0.6 and not (stone["mask"] & covered).any():
            large.append(stone)
            covered |= stone["mask"]

    if strength >= 8:  # coloured metal: colourless, high contrast areas are stones (and their white claws)
        sparkle = (ab @ (metal_ab / strength) < 0.35 * strength) & (vivid < 14) & (contrast > 13) & ndimage.binary_dilation(subject, iterations=6)
    else:
        sparkle = np.logical_or.reduce([s["mask"] for s in found if s["found_by"] == "facets"] or [np.zeros(subject.shape, bool)])
    sparkle &= ~ndimage.binary_dilation(covered, iterations=size(0.006))
    sparkle = cv2.morphologyEx(cv2.morphologyEx(sparkle.astype(np.uint8), cv2.MORPH_CLOSE, disc(0.012)), cv2.MORPH_OPEN, disc(0.03)) > 0
    labels, count = ndimage.label(sparkle)
    beside = ndimage.binary_dilation(covered, iterations=size(0.012))
    small = []
    for number in range(1, count + 1):
        blob = labels == number
        rim = blob & ~ndimage.binary_erosion(blob)
        if large and beside[rim].mean() > 0.35:  # a colourless facet of the coloured stone it lies against
            near = min(large, key=lambda s: np.linalg.norm(s["contour"].mean(axis=0) - np.argwhere(rim).mean(axis=0)[::-1]))
            near.update(join_fragments([{"mask": near["mask"] | blob}], scale, subject.shape)[0])
        elif np.median(contrast[blob]) > 22 and np.median(vivid[blob]) < 8:  # reflections are mostly one tone, engraving keeps a tint of the metal
            small += split_touching(blob, 0.018 * scale)
    large_enough = 0.35 * np.median([s.sum() for s in small]) if small else 0
    small = [s for s in small if s.sum() > large_enough]

    parts: list[dict[str, Any]] = []
    metal = (ab @ (metal_ab / strength) > 0.42 * strength) if strength >= 8 else np.linalg.norm(ab - metal_ab, axis=-1) < 12
    metal &= subject
    for stone in large:
        metal &= ~ndimage.binary_erosion(stone["mask"], iterations=size(0.03))
    for i, stone in enumerate(sorted(large, key=lambda s: -s["mask"].sum()), 1):
        name = f"stone {i}"
        parts.append({"name": name, "type": "stone", "mask": stone["mask"], "confidence": stone["confidence"], "shape": stone["shape"]})
        for part in seen.find_setting(stone, metal, subject):
            mask = np.zeros(subject.shape, np.uint8)
            cv2.fillPoly(mask, [np.round(part["contour"]).astype(np.int32)], 1)
            if part["type"] == "bezel":
                mask = (ndimage.binary_dilation(mask, iterations=size(0.02)) & ~stone["mask"]).astype(np.uint8)
            number = 1 + sum(p["type"] == part["type"] for p in parts)
            parts.append({"name": f"{part['type']} {number}", "type": part["type"], "holds": name, "mask": mask > 0, "confidence": 0.5})
    small.sort(key=lambda s: (-math.floor(np.argwhere(s)[:, 0].mean() / (0.04 * scale)), np.argwhere(s)[:, 1].mean()))
    parts += [{"name": f"small stone {i}", "type": "small stone", "mask": s, "confidence": 0.5} for i, s in enumerate(small, 1)]
    for element in result["elements"]:
        mask = np.zeros(subject.shape, np.uint8)
        if element["type"] == "finger hole":
            cv2.fillPoly(mask, [np.round(seen.ellipse_points(element["ellipse"])).astype(np.int32)], 1)
            parts.append({"name": "finger hole", "type": "finger hole", "mask": mask > 0, "confidence": element["confidence"]})
        elif element["type"] == "engraving":
            x0, y0, x1, y1 = element["box"]
            mask[y0:y1 + 1, x0:x1 + 1] = 1
            parts.append({"name": "engraving", "type": "engraving", "mask": mask > 0, "confidence": element["confidence"]})
    gems = np.logical_or.reduce([p["mask"] for p in parts if p["type"] in ("stone", "small stone")] or [np.zeros(subject.shape, bool)])
    subject = subject | gems
    parts.append({"name": "metal", "type": "metal", "mask": subject & ~gems, "confidence": 0.5, "colour_rgb": result["metal_rgb"]})
    return {"parts": parts, "subject": subject, "hole": any(p["type"] == "finger hole" for p in parts), "gold": strength >= 8}


# -- anything else --------------------------------------------------------------------------------------

def object_parts(image: np.ndarray, colours: int = 6) -> dict[str, Any]:
    """The object, and the larger areas of one colour inside it."""
    from make_mask import _kmeans, auto_mask

    try:
        import cv2
        from photo_features import analyze
        subject = analyze(image)["subject"]
        lab = cv2.cvtColor(cv2.bilateralFilter(image, 9, 40, 9), cv2.COLOR_BGR2LAB).astype(float)
    except (ImportError, SystemExit):
        subject, lab = auto_mask(image[..., ::-1]), None
    parts: list[dict[str, Any]] = []
    if lab is not None and subject.any():
        from scipy import ndimage

        values = lab * (0.6, 1.3, 1.3)  # shading changes lightness more than colour
        rng = np.random.default_rng(1)
        inside = values[subject]
        centres = _kmeans(inside[rng.choice(len(inside), min(5000, len(inside)), replace=False)].copy(), colours, rng)[0]
        groups: list[int] = []
        for i, centre in enumerate(centres):  # shades of one colour stay together
            groups.append(next((groups[j] for j in range(i) if np.linalg.norm(centre - centres[j]) < 28), i))
        kind = np.array(groups)[np.argmin(((values[..., None, :] - centres) ** 2).sum(-1), axis=-1)]
        for group in sorted(set(groups)):
            mask = ndimage.binary_opening(subject & (kind == group), iterations=2)
            labels, count = ndimage.label(mask)
            for number in range(1, count + 1):
                area = labels == number
                if area.sum() > 0.01 * subject.sum():
                    parts.append({"type": "area", "mask": area, "confidence": 0.4, "colour_rgb": np.median(image[area], axis=0)[::-1].astype(int).tolist()})
        parts.sort(key=lambda p: -p["mask"].sum())
        parts = parts[:24]
        for i, part in enumerate(parts, 1):
            part["name"] = f"area {i}"
    return {"parts": [{"name": "object", "type": "object", "mask": subject, "confidence": 0.5}, *parts], "subject": subject}


# -- both -----------------------------------------------------------------------------------------------

def looks_like_jewelry(found: dict[str, Any]) -> bool:
    """A finger hole with a stone, or a run of small sparkling stones. Only a guess: --kind settles it."""
    stones = [p for p in found["parts"] if p["type"] == "stone" and p["confidence"] >= 0.5]
    small = sum(p["type"] == "small stone" for p in found["parts"])
    return (small >= 5 and (found["gold"] or found["hole"])) or (found["hole"] and bool(stones or small))


def detect(image: np.ndarray, kind: str = "auto") -> dict[str, Any]:
    """{"kind", "parts" (masks at photo size), "subject", "notes"} for a BGR image."""
    notes, height, width = [], *image.shape[:2]
    if not has_cv2():
        notes.append('OpenCV is missing, so only the outline was cut out: pip install opencv-python-headless, or add the parts yourself')
        return {"kind": "object" if kind == "auto" else kind, **object_parts(image), "notes": notes}
    import cv2

    long = max(height, width)
    zoom = WORK[0] / long if long < WORK[0] else min(1.0, WORK[1] / long)
    work = image if zoom == 1 else cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC if zoom > 1 else cv2.INTER_AREA)
    found = None
    if kind != "object":
        found = jewelry_parts(work)
        if kind == "auto":
            kind = "jewelry" if looks_like_jewelry(found) else "object"
            notes.append(f"kind guessed: {kind}; set it with --kind if that is wrong")
    if kind == "object":
        found = object_parts(work)
    if zoom != 1:
        back = lambda mask: cv2.resize(mask.astype(np.uint8) * 255, (width, height), interpolation=cv2.INTER_AREA) > 127  # noqa: E731
        for part in found["parts"]:
            part["mask"] = back(part["mask"])
        found["subject"] = back(found["subject"])
        found["parts"] = [p for p in found["parts"] if p["mask"].any()]
    if long < 800:
        notes.append(f"the photo is small ({width} x {height} px): a larger one shows small stones and claws better")
    if sum(p["type"] == "small stone" for p in found["parts"]) > 2:
        notes.append("the number of small stones is an estimate where they touch: count them in parts.png")
    for part in found["parts"]:
        part["found_by"] = "rule"
    return {"kind": kind, "parts": found["parts"], "subject": found["subject"], "notes": notes}


def correct(found: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """Apply the reader's corrections: remove, rename, add."""
    from PIL import Image, ImageDraw

    unknown = sorted(set(changes) - {"remove", "rename", "add", "note", "kind"})
    if unknown:
        raise ValueError(f"unknown correction {', '.join(unknown)}; use remove, rename, add, note")
    parts = [dict(p) for p in found["parts"]]
    names = {p["name"] for p in parts}
    remove, rename, add = changes.get("remove", []), changes.get("rename", {}), changes.get("add", [])
    missing = [n for n in [*remove, *rename] if n not in names]
    if missing:
        raise ValueError(f"no detected part named {', '.join(map(repr, missing))}")
    parts = [p for p in parts if p["name"] not in remove]
    for part in parts:
        if part["name"] in rename:
            part["name"], part["found_by"] = str(rename[part["name"]]), "rule, named by reader"
    height, width = found["subject"].shape
    for item in add:
        if not isinstance(item, dict) or not str(item.get("name", "")).strip() or not str(item.get("type", "")).strip():
            raise ValueError("each added part needs a name and a type")
        canvas = Image.new("L", (width, height), 0)
        if "polygon" in item:
            if len(item["polygon"]) < 3:
                raise ValueError(f"{item['name']!r}: a polygon needs at least three points")
            points = [tuple(map(float, p)) for p in item["polygon"]]
        elif "ellipse" in item and len(item["ellipse"]) in (4, 5):
            cx, cy, rx, ry, *turn = map(float, item["ellipse"])
            a, t = math.radians(turn[0] if turn else 0), np.linspace(0, 2 * math.pi, 60, endpoint=False)
            points = list(zip(cx + rx * np.cos(t) * math.cos(a) - ry * np.sin(t) * math.sin(a), cy + rx * np.cos(t) * math.sin(a) + ry * np.sin(t) * math.cos(a)))
        else:
            raise ValueError(f"{item['name']!r} needs a polygon, or an ellipse [cx, cy, rx, ry, degrees]")
        ImageDraw.Draw(canvas).polygon(points, fill=1)
        mask = np.asarray(canvas) > 0
        if not mask.any():
            raise ValueError(f"{item['name']!r} lies outside the photo")
        parts.append({"name": str(item["name"]), "type": str(item["type"]), "mask": mask, "confidence": 1.0, "found_by": "reader",
                      **({"holds": item["holds"]} if "holds" in item else {})})
    names = [p["name"] for p in parts]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"two parts are named {', '.join(map(repr, twice))}")
    if not parts:
        raise ValueError("no part is left")
    subject = found["subject"]
    for part in parts:
        if part["found_by"] == "reader" and part["type"] in ("object", "stone", "small stone", "claw", "bezel"):
            subject = subject | part["mask"]
    return {**found, "parts": parts, "subject": subject, "notes": found["notes"] + ([str(changes["note"])] if changes.get("note") else [])}


def outline_of(mask: np.ndarray) -> list[list[int]]:
    try:
        import cv2
    except ImportError:
        return []
    contour = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    return cv2.approxPolyDP(contour, 0.8, True)[:, 0].tolist()


def counts(parts: list[dict[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for part in parts:
        result[part["type"]] = result.get(part["type"], 0) + 1
    return result


def write(image: np.ndarray, found: dict[str, Any], out: Path, name: str, corrected: bool = False) -> dict[str, Any]:
    """Save parts.json, parts.png, labels.png and outline_mask.png; returns the report."""
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    rows = []
    order = {"object": 0, "metal": 0, "finger hole": 1, "bezel": 2, "area": 2, "stone": 3, "small stone": 4}
    labels = np.zeros(found["subject"].shape, np.uint16)
    for index, part in sorted(enumerate(found["parts"], 1), key=lambda item: order.get(item[1]["type"], 5)):
        labels[part["mask"]] = index
    for index, part in enumerate(found["parts"], 1):
        ys, xs = np.nonzero(part["mask"])
        rows.append({"id": index, **{k: v for k, v in part.items() if k != "mask"}, "center": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
                     "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "area_px": int(part["mask"].sum()), "outline": outline_of(part["mask"])})
    report = {"image": name, "size_px": [image.shape[1], image.shape[0]], "kind": found["kind"], "counts": counts(found["parts"]),
              "corrected": corrected, "notes": found["notes"], "parts": rows}
    Image.fromarray(labels).save(out / "labels.png")
    Image.fromarray(found["subject"].astype(np.uint8) * 255).save(out / "outline_mask.png")
    draw(image, found["parts"]).save(out / "parts.png")
    (out / "parts.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def draw(image: np.ndarray, parts: list[dict[str, Any]]):
    """Each part tinted and outlined; small ones carry their number only."""
    from PIL import Image, ImageDraw, ImageFont

    zoom = max(1, round(1600 / max(image.shape[:2])))
    canvas = np.repeat(np.repeat(image[..., ::-1], zoom, axis=0), zoom, axis=1).astype(float)
    for part in parts:
        colour = np.array(COLOURS.get(part["type"], (90, 90, 90)), float)
        mask = np.repeat(np.repeat(part["mask"], zoom, axis=0), zoom, axis=1)
        inner = mask.copy()
        for axis in (0, 1):
            for step in (-2, 2):
                inner &= np.roll(mask, step, axis=axis)
        if part["type"] not in ("object", "metal", "finger hole"):
            canvas[mask] = 0.65 * canvas[mask] + 0.35 * colour
        canvas[mask & ~inner] = colour
    picture = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    pen, font = ImageDraw.Draw(picture), ImageFont.load_default(size=max(14, round(max(picture.size) / 75)))
    for part in parts:
        if part["type"] in ("object", "metal"):
            continue
        ys, xs = np.nonzero(part["mask"])
        text = part["name"].replace("small stone ", "") if part["type"] == "small stone" else part["name"]
        pen.text((xs.mean() * zoom, ys.mean() * zoom), text, fill="black", font=font, anchor="mm", stroke_width=3, stroke_fill="white")
    return picture


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--kind", choices=("auto", "jewelry", "object"), default="auto", help="what the photo shows (default: guess)")
    parser.add_argument("--correct", type=Path, help="JSON with remove / rename / add, after looking at parts.png")
    args = parser.parse_args()
    try:
        image = read_image(args.image)
        found = detect(image, args.kind)
        if args.correct:
            found = correct(found, json.loads(args.correct.read_text(encoding="utf-8")))
        report = write(image, found, args.out, args.image.name, bool(args.correct))
    except (ValueError, OSError) as error:
        print(f"img2cad detect: {error}", file=sys.stderr)
        return 2
    print(json.dumps({key: report[key] for key in ("kind", "counts", "notes")} | {"look_at": str(args.out / "parts.png")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
