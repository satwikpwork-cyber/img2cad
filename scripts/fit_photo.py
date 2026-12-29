#!/usr/bin/env python3
"""Fit a model's parameters to a photo, element by element, and say how far each one still is.

    img2cad fit model.py --targets targets.json --photo ring.png                        # measure only
    img2cad fit model.py --targets targets.json --photo ring.png --params "CLAW_*,SIDE_D,BAND_W" --out fitted.py

An outline can match while every claw is in the wrong place. Here each stone, claw, bar and edge is its own target.

The model needs IMAGE_FRAME (see `img2cad camera`) and a `landmarks()` function that works out, from the same
parameters as build_model(), where its elements are. It must not build CAD, so that thousands of tries take seconds:

    def landmarks():
        return {"centre stone": [(0, -GIRDLE, 0)], "band, outer edge": [(x, y, z), ...]}

The targets are what you see in the photo, in its pixels, under the same names:

    {"centre stone": {"points": [[65.6, 218.1]]},
     "band, outer edge": {"points": [[243, 155], [239, 240]], "kind": "curve", "weight": 0.5}}

A "point" target is compared with the landmark at the same place in the list (null: hidden in the photo); for a "curve" target each seen point
is compared with the nearest place on the landmark's line (use it for edges, where only the line is known).
Parameters are the UPPERCASE numbers and lists of model.py (`img2cad params` shows them) and stay inside the
[min, max] written beside them. --params takes names, NAME (a whole list), NAME[2], or patterns with *.
Parameters the photo says little about are kept close to where they started (--hold).

Then render the fitted model beside the photo and look: a landmark says where a claw is, not what it looks like.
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
from model_params import apply_params, find_params  # noqa: E402


def read_targets(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    targets = {}
    for name, entry in data.items():
        points = np.array([[np.nan, np.nan] if point is None else point for point in entry["points"]], dtype=float)
        kind = entry.get("kind", "point")
        if points.ndim != 2 or points.shape[1] != 2 or np.isnan(points).all():
            raise ValueError(f"target {name!r}: points must be a list of [x, y] pixels")
        if kind not in ("point", "curve"):
            raise ValueError(f"target {name!r}: kind must be 'point' or 'curve'")
        if kind == "curve":
            points = points[~np.isnan(points[:, 0])]
        targets[name] = {"points": points, "kind": kind, "weight": float(entry.get("weight", 1.0))}
    if not targets:
        raise ValueError("there are no targets")
    return targets


def landmarks_px(source: str, path: Path) -> dict[str, np.ndarray]:
    """The model's landmarks in photo pixels, for this source text."""
    module: dict[str, Any] = {"__name__": "model", "__file__": str(path)}
    exec(compile(source, str(path), "exec"), module)  # noqa: S102 - the user's own model.py, as in `img2cad build`
    frame, landmarks = module.get("IMAGE_FRAME"), module.get("landmarks")
    if frame is None or landmarks is None:
        raise ValueError(f"{path} needs IMAGE_FRAME and landmarks(); see `img2cad fit --help`")
    return {name: np.array([frame.project(*map(float, point)) for point in points]) for name, points in landmarks().items()}


def gaps(target: dict[str, Any], seen: np.ndarray, name: str = "") -> np.ndarray:
    """(dx, dy) from each target point to the model, in pixels."""
    points = target["points"]
    if target["kind"] == "point":
        if len(points) != len(seen):
            raise ValueError(f"target {name!r} has {len(points)} points but the landmark has {len(seen)}")
        return (seen - points)[~np.isnan(points[:, 0])]
    if len(seen) < 2:
        raise ValueError(f"target {name!r} is a curve, but its landmark has fewer than two points")
    start, along = seen[:-1], np.diff(seen, axis=0)
    share = np.clip(((points[:, None] - start) * along).sum(-1) / np.maximum((along ** 2).sum(-1), 1e-12), 0, 1)
    offsets = start + share[..., None] * along - points[:, None]
    nearest = np.linalg.norm(offsets, axis=-1).argmin(axis=1)
    return offsets[np.arange(len(points)), nearest]


def measure(targets: dict[str, dict[str, Any]], seen: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Mean and worst distance per element, largest first."""
    missing = sorted(set(targets) - set(seen))
    if missing:
        raise ValueError(f"the model has no landmark named {', '.join(map(repr, missing))}; it has {', '.join(sorted(seen))}")
    rows = []
    for name, target in targets.items():
        far = np.linalg.norm(gaps(target, seen[name], name), axis=1)
        rows.append({"element": name, "mean_px": round(float(far.mean()), 2), "worst_px": round(float(far.max()), 2), "points": len(far)})
    return sorted(rows, key=lambda row: -row["mean_px"])


def choose(params: list[dict[str, Any]], patterns: list[str]) -> list[dict[str, Any]]:
    chosen = []
    for pattern in patterns:
        found = [p for p in params if p["kind"] == "number" and not p["integer"]
                 and (p["name"] == pattern or re.sub(r"\[\d+\]$", "", p["name"]) == pattern or fnmatch.fnmatchcase(p["name"], pattern.replace("[", "[[]")))]
        if not found:
            raise ValueError(f"no decimal parameter matches {pattern!r} (whole numbers are not fitted)")
        chosen += [p for p in found if p not in chosen]
    return chosen


def fit(source: str, path: Path, targets: dict[str, dict[str, Any]], patterns: list[str], hold: float = 0.5, tries: int = 25) -> tuple[str, dict[str, Any]]:
    """The source with its chosen parameters fitted, and a report."""
    from scipy.optimize import least_squares

    chosen = choose(find_params(source), patterns)
    names = [p["name"] for p in chosen]
    low, high = (np.array([float(p[key]) for p in chosen]) for key in ("min", "max"))
    start = np.array([float(p["value"]) for p in chosen])
    outside = [n for n, a, v, b in zip(names, low, start, high) if not a <= v <= b]
    if outside:
        raise ValueError(f"start value outside its [min, max]: {', '.join(outside)}")
    span = high - low

    def text(x: np.ndarray) -> str:
        return apply_params(source, {name: float(value) for name, value in zip(names, low + x * span)})

    def residuals(x: np.ndarray) -> np.ndarray:
        seen = landmarks_px(text(x), path)
        parts = [(target["weight"] * gaps(target, seen[name], name)).ravel() for name, target in targets.items()]
        return np.concatenate([*parts, hold * (x - first)])

    first = (start - low) / span
    before = measure(targets, landmarks_px(source, path))
    solved = least_squares(residuals, np.clip(first, 1e-6, 1 - 1e-6), bounds=(0, 1), loss="soft_l1", diff_step=1e-4, max_nfev=tries)
    fitted = text(solved.x)
    after = measure(targets, landmarks_px(fitted, path))
    # How far each parameter could move before the elements move by about a pixel: says which numbers the photo pins down.
    push = np.linalg.norm(solved.jac[:-len(names)], axis=0) / span
    return fitted, {"parameters": [{"name": n, "from": round(float(a), 4), "to": round(float(low[i] + solved.x[i] * span[i]), 4),
                                    "one_px_is": round(float(1 / push[i]), 4) if push[i] > 1e-9 else None,
                                    **({"at_limit": True} if min(solved.x[i], 1 - solved.x[i]) < 1e-3 else {})}
                                   for i, (n, a) in enumerate(zip(names, start))], "before": before, "elements": after}


def overall(rows: list[dict[str, Any]]) -> float:
    return round(sum(row["mean_px"] * row["points"] for row in rows) / sum(row["points"] for row in rows), 2)


def draw(photo: Path, targets: dict[str, dict[str, Any]], seen: dict[str, np.ndarray], out: Path) -> None:
    """What was seen (orange) and where the model puts it (blue), on the enlarged photo."""
    from PIL import Image, ImageDraw

    picture = Image.open(photo).convert("RGB")
    zoom = max(1, round(1600 / max(picture.size)))
    picture = Image.blend(picture, Image.new("RGB", picture.size, "white"), 0.35).resize((picture.width * zoom, picture.height * zoom), Image.LANCZOS)
    pen = ImageDraw.Draw(picture)
    place = lambda p: ((p[0] + 0.5) * zoom, (p[1] + 0.5) * zoom)  # noqa: E731
    for name, target in targets.items():
        if target["kind"] == "curve":
            pen.line([place(p) for p in seen[name]], fill=(0, 70, 220), width=2)
        for i, p in enumerate(target["points"]):
            if np.isnan(p[0]):
                continue
            x, y = place(p)
            pen.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(255, 110, 0), width=2)
            if target["kind"] == "point":
                a, b = place(seen[name][i])
                pen.line((x, y, a, b), fill=(255, 110, 0), width=1)
                pen.line((a - 5, b, a + 5, b), fill=(0, 70, 220), width=2)
                pen.line((a, b - 5, a, b + 5), fill=(0, 70, 220), width=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    picture.save(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="model.py with IMAGE_FRAME and landmarks() (runs it; read it first)")
    parser.add_argument("--targets", type=Path, required=True, help="JSON: what is seen in the photo, per element")
    parser.add_argument("--params", help="comma-separated parameters to fit; leave out to measure only")
    parser.add_argument("--out", type=Path, help="write the fitted model here")
    parser.add_argument("--photo", type=Path, help="draw targets and model on this photo")
    parser.add_argument("--overlay", type=Path, help="where to draw it (default: <model or out>_elements.png)")
    parser.add_argument("--hold", type=float, default=0.5, help="pull toward the start values: this many px for a parameter that crosses its whole range")
    args = parser.parse_args()
    if bool(args.params) != bool(args.out):
        parser.error("--params and --out go together")
    try:
        targets = read_targets(json.loads(args.targets.read_text(encoding="utf-8")))
        source = args.model.read_text(encoding="utf-8")
        if args.params:
            source, report = fit(source, args.model, targets, [p.strip() for p in args.params.split(",") if p.strip()], args.hold)
            args.out.write_text(source, encoding="utf-8")
            report = {"file": str(args.out), "mean_px_before": overall(report["before"]), "mean_px": overall(report["elements"]), **report}
        else:
            rows = measure(targets, landmarks_px(source, args.model))
            report = {"mean_px": overall(rows), "elements": rows}
        if args.photo:
            overlay = args.overlay or (args.out or args.model).with_name((args.out or args.model).stem + "_elements.png")
            draw(args.photo, targets, landmarks_px(source, args.model), overlay)
            report["overlay"] = str(overlay)
    except (ValueError, OSError, KeyError) as error:
        print(f"img2cad fit: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
