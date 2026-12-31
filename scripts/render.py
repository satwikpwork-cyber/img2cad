#!/usr/bin/env python3
"""Realistic render of a model: polished metal, refracting stones, studio light (Blender Cycles).

    img2cad render model.py --out ring.png --reference photo.png     # the photo's own camera (IMAGE_FRAME)
    img2cad render model.step --out ring.png --view 0.4,-1,0.6       # any camera
    img2cad render model.step --out ring.png --material "body=platinum" --finish satin

Needs Blender: `pip install "img2cad[render]"` (the bpy module), or a `blender` program on PATH / --blender.
It runs in its own process on the CPU; nothing is uploaded.

Materials come from each part's label: "18k yellow gold band", "sapphire, square" (`img2cad jewelry list`
shows the names, the parts in jewelry.py are labelled already). `--material PART=NAME` overrides them.
Parts with no known material are drawn as smooth plastic in their CAD colour.

The shine is in the picture, not in the CAD: shapes are rendered exactly as modelled, so use the
comparison with the photo to judge the geometry, not the finish.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from cli_args import join_negative_option_values, parse_view  # noqa: E402
from jewelry_materials import find_material  # noqa: E402

FINISH = {"mirror": 0.03, "polished": 0.09, "soft": 0.17, "satin": 0.28, "matte": 0.45}

# Softboxes and dark cards round the object: (azimuth from, to, elevation from, to, brightness), degrees,
# azimuth 0 toward the camera and growing to its right. Dark cards give polished metal and facets contrast.
# `soft` is the width of their blurred edges; `below` is the light coming up from the table.
STUDIOS = {
    "white": {"background": (255, 255, 255), "floor": False, "base": 0.55, "below": 0.70, "soft": 9, "boxes": [
        (15, 70, 15, 65, 3.0), (150, 215, 20, 70, 2.8), (255, 300, 5, 50, 2.6), (0, 360, 74, 90, 2.4),
        (78, 128, -14, 42, 0.04), (220, 252, -14, 45, 0.04), (308, 350, -10, 32, 0.08)]},
    "grey": {"background": (196, 196, 198), "floor": True, "base": 0.40, "below": 0.40, "soft": 24, "boxes": [
        (300, 60, 14, 74, 1.1), (62, 122, -5, 62, 1.0), (238, 298, -5, 62, 1.0), (135, 225, 24, 90, 1.9), (0, 360, 70, 90, 1.8),
        (112, 156, -20, 16, 0.10), (204, 248, -20, 16, 0.10)]},
}


# -- model ------------------------------------------------------------------------------------------

def load(path: Path) -> tuple[list, Any]:
    """The model's parts, and its IMAGE_FRAME when it is a model.py that has one."""
    if path.suffix.lower() == ".py":
        module = runpy.run_path(str(path))
        if "build_model" not in module:
            raise ValueError(f"{path} does not define build_model()")
        shape, frame = module["build_model"](), module.get("IMAGE_FRAME")
    elif path.suffix.lower() in (".step", ".stp"):
        from build123d import import_step

        shape, frame = import_step(str(path)), None
    else:
        raise ValueError("render takes a model.py or a STEP file")
    return leaves(shape), frame


def leaves(shape) -> list:
    children = list(getattr(shape, "children", ()) or ())
    return [part for child in children for part in leaves(child)] if children else [shape]


def triangles(part, tolerance: float, angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, exact surface normals and triangles; faces do not share vertices, so real edges stay crisp."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepLib import BRepLib_ToolTriangulatedShape
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    BRepMesh_IncrementalMesh(part.wrapped, tolerance, False, angle, True)
    vertices, normals, faces = [], [], []
    for face in part.faces():
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face.wrapped, location)
        if mesh is None:
            print(f"warning: a face of {part.label or 'a part'} ({face.area:.4f} mm2) has no mesh; it is missing in the render", file=sys.stderr)
            continue
        BRepLib_ToolTriangulatedShape.ComputeNormals_s(face.wrapped, mesh)
        move = location.Transformation()
        reverse = face.wrapped.Orientation() == TopAbs_REVERSED
        start, sign = len(vertices), -1 if reverse else 1
        for i in range(1, mesh.NbNodes() + 1):
            point, normal = mesh.Node(i).Transformed(move), mesh.Normal(i).Transformed(move)
            vertices.append((point.X(), point.Y(), point.Z()))
            normals.append((sign * normal.X(), sign * normal.Y(), sign * normal.Z()))
        for i in range(1, mesh.NbTriangles() + 1):
            a, b, c = mesh.Triangle(i).Get()
            faces.append((start + a - 1, start + (c if reverse else b) - 1, start + (b if reverse else c) - 1))
    return np.array(vertices, dtype=np.float32), np.array(normals, dtype=np.float32), np.array(faces, dtype=np.int32)


def material(label: str, color, overrides: dict[str, str], roughness: float) -> dict[str, Any]:
    chosen = overrides.get(label)
    found = find_material(chosen or label)
    if chosen and not found:
        raise ValueError(f"unknown material {chosen!r}; see `img2cad jewelry list`")
    if not found:
        rgb = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in (tuple(color)[:3] if color else (0.6, 0.6, 0.6))]
        return {"kind": "plain", "name": "CAD colour", "color": rgb, "roughness": 0.35}
    kind, name, values = found
    if kind == "metal":
        return {"kind": "metal", "name": name, "color": values["color"], "roughness": roughness}
    # Abbe number from the gemmological B-G figure: nF - nC is about 0.57 of n(B) - n(G).
    return {"kind": "gem", "name": name, "ior": values["ior"], "abbe": (values["ior"] - 1) / (0.57 * values["dispersion"]), "body": values["body"]}


# -- camera and light -------------------------------------------------------------------------------

def fitted_camera(points: np.ndarray, view, roll: float, width: int, height: int) -> dict[str, Any]:
    """A mild telephoto camera that frames all points."""
    from img2cad_lib import camera_basis

    right, up, toward = (np.array(axis) for axis in camera_basis(view, roll))
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    distance = 9 * np.linalg.norm(points - centre, axis=1).max()
    local = points - centre
    scale = distance / (distance - local @ toward)
    a, b = (local @ right) * scale, (local @ up) * scale
    mm_per_px = max(np.ptp(a) / width, np.ptp(b) / height) / 0.86
    middle = (a.max() + a.min()) / 2, (b.max() + b.min()) / 2
    return {"right": right, "up": up, "toward": toward, "target": centre, "distance": distance, "mm_per_px": mm_per_px,
            "origin_px": (width / 2 - middle[0] / mm_per_px, height / 2 + middle[1] / mm_per_px)}


def photo_camera(frame) -> dict[str, Any]:
    right, up, toward = (np.array(axis) for axis in frame.basis())
    return {"right": right, "up": up, "toward": toward, "target": np.zeros(3), "distance": frame.distance, "mm_per_px": frame.mm_per_px,
            "origin_px": tuple(frame.origin_px)}


def scene_up(camera: dict[str, Any], given=None) -> np.ndarray:
    """Which way is up in the room: the model axis closest to the camera's up, among those that keep the camera above the floor."""
    if given:
        return np.array(given, dtype=float) / np.linalg.norm(given)
    axes = np.vstack([np.eye(3), -np.eye(3)])
    return axes[np.argmax(axes @ camera["up"] - 2 * (axes @ camera["toward"] < -0.1))]


def environment(studio: dict[str, Any], camera: dict[str, Any], up: np.ndarray, rows: int = 256) -> np.ndarray:
    """The studio as a 360-degree image (rows from straight down to straight up, Blender's equirectangular layout)."""
    columns = 2 * rows
    latitude = ((np.arange(rows) + 0.5) / rows - 0.5) * math.pi
    turn = ((np.arange(columns) + 0.5) / columns - 0.5) * 2 * math.pi
    lat, lon = np.meshgrid(latitude, turn, indexing="ij")
    direction = np.stack([np.cos(lat) * np.cos(lon), -np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    front = camera["toward"] - up * (camera["toward"] @ up)
    if np.linalg.norm(front) < 1e-3:  # looking straight down
        front = -camera["up"] + up * (camera["up"] @ up)
    front /= np.linalg.norm(front)
    side = np.cross(up, front)
    elevation = np.degrees(np.arcsin(np.clip(direction @ up, -1, 1)))
    azimuth = np.degrees(np.arctan2(direction @ side, direction @ front)) % 360
    light = np.where(elevation > 0, studio["base"] + 0.4 * elevation / 90, studio["base"] + (studio["below"] - studio["base"]) * np.clip(-elevation / 30, 0, 1))
    soft = studio["soft"]
    for start, end, low, high, value in studio["boxes"]:
        span = (end - start) % 360 or 360
        into = (azimuth - start) % 360
        across = np.where(into <= span, np.minimum(into, span - into), 0) if span < 360 else 90.0
        blend = np.clip(across / soft, 0, 1) * np.clip(np.minimum(elevation - low, (high - elevation) if high < 90 else 90) / soft, 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        light = light * (1 - blend) + value * blend
    return light.astype(np.float32)


def border_colour(photo) -> tuple[int, int, int]:
    pixels = np.asarray(photo.convert("RGB"))
    edge = max(2, min(pixels.shape[:2]) // 40)
    ring = np.concatenate([pixels[:edge].reshape(-1, 3), pixels[:, :edge].reshape(-1, 3), pixels[:, -edge:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(ring, axis=0))


# -- Blender ----------------------------------------------------------------------------------------

def blender_command(given: str | None) -> list[str]:
    program = given or (None if importlib.util.find_spec("bpy") else shutil.which("blender"))
    if program:
        return [program, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(SCRIPTS / "render_scene.py"), "--"]
    if importlib.util.find_spec("bpy"):
        return [sys.executable, str(SCRIPTS / "render_scene.py"), "--"]
    raise RuntimeError('render needs Blender: `pip install "img2cad[render]"` (the bpy wheel must match this Python version), '
                       "or install Blender and pass --blender /path/to/blender")


def render(parts: list, out: Path, *, frame=None, view=(0.45, -1.0, 0.6), roll: float = 0.0, up=None, size=(1400, 1050), scale: float = 1.0,
           studio: str = "white", background=None, floor: bool | None = None, overrides: dict[str, str] | None = None, finish: str = "polished",
           samples: int = 256, exposure: float = 0.0, blender: str | None = None, timeout: float = 1800) -> dict[str, Any]:
    from PIL import Image

    command = blender_command(blender)
    overrides = overrides or {}
    labels = [part.label or f"part {i + 1}" for i, part in enumerate(parts)]
    missing = [name for name in overrides if name not in labels]
    if missing:
        raise ValueError(f"no part labelled {', '.join(missing)}; the parts are {', '.join(labels)}")
    room = STUDIOS[studio]
    floor = room["floor"] if floor is None else floor
    colour = tuple(background or room["background"])
    boxes = [part.bounding_box() for part in parts]
    diagonal = math.dist([min(getattr(b.min, k) for b in boxes) for k in "XYZ"], [max(getattr(b.max, k) for b in boxes) for k in "XYZ"])
    arrays, listing = {}, []
    for i, part in enumerate(parts):
        vertices, normals, faces = triangles(part, 1e-4 * diagonal, 0.045)
        entry = material(labels[i], part.color, overrides, FINISH[finish])
        if entry["kind"] == "gem":  # a hair of air between stone and metal, as in a real setting
            centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
            vertices = centre + (vertices - centre) * 0.9985
            entry["depth"] = float(np.ptp(vertices, axis=0).min())
        arrays.update({f"v{i}": vertices, f"n{i}": normals, f"f{i}": faces})
        listing.append({"label": labels[i], **entry})
    points = np.vstack([arrays[f"v{i}"] for i in range(len(parts))])
    camera = photo_camera(frame) if frame is not None else fitted_camera(points, view, roll, *size)
    above = scene_up(camera, up)
    arrays["world"] = environment(room, camera, above)
    settings = {"parts": listing, "camera": {key: np.asarray(value).tolist() if value is not None else None for key, value in camera.items()},
                "size": list(size), "scale": scale, "samples": samples, "exposure": exposure, "radius": diagonal / 2,
                "floor": {"up": above.tolist(), "height": float((points @ above).min())} if floor else None}
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        np.savez(folder / "scene.npz", **arrays)
        (folder / "scene.json").write_text(json.dumps(settings), encoding="utf-8")
        done = subprocess.run([*command, str(folder)], capture_output=True, text=True, timeout=timeout)
        raw = folder / "render.png"
        if done.returncode or not raw.is_file():
            raise RuntimeError(f"Blender failed (exit {done.returncode}):\n{(done.stderr or done.stdout)[-3000:]}")
        picture = Image.open(raw).convert("RGBA")
    canvas = Image.new("RGBA", picture.size, (*colour, 255))
    canvas.alpha_composite(picture)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out)
    return {"file": str(out), "size_px": list(canvas.size), "camera": "photo (IMAGE_FRAME)" if frame is not None else "fitted to the model",
            "studio": studio, "samples": samples, "materials": {entry["label"]: entry["name"] for entry in listing}}


def compare(photo, rendered: Path, out: Path, frame_points=None) -> None:
    """Photo and render side by side at the same scale, cropped to the object."""
    from PIL import Image, ImageDraw, ImageFont

    picture = Image.open(rendered).convert("RGB")
    photo = photo.convert("RGB").resize(picture.size, Image.LANCZOS)
    box = (0, 0, *picture.size)
    if frame_points is not None:
        low, high = frame_points.min(axis=0), frame_points.max(axis=0)
        pad = 0.06 * (high - low).max()
        box = (max(0, int(low[0] - pad)), max(0, int(low[1] - pad)), min(picture.width, int(high[0] + pad)), min(picture.height, int(high[1] + pad)))
    sheet = Image.new("RGB", (2 * (box[2] - box[0]) + 20, box[3] - box[1] + 44), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (image, title) in enumerate(((photo, "Photo"), (picture, "CAD model, rendered"))):
        x = i * (box[2] - box[0] + 20)
        draw.text((x + 8, 8), title, fill="black", font=ImageFont.load_default(24))
        sheet.paste(image.crop(box), (x, 44))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def hex_colour(text: str) -> tuple[int, ...]:
    digits = text.lstrip("#")
    try:
        if len(digits) != 6:
            raise ValueError
        return tuple(int(digits[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        raise argparse.ArgumentTypeError("expected a colour like #c8c8ca") from None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="model.py (runs it; read it first) or a STEP file")
    parser.add_argument("--out", type=Path, required=True, help="PNG to write")
    parser.add_argument("--reference", type=Path, help="the photo: sets image size and background, and writes <out>_compare.png beside the render")
    parser.add_argument("--frame", type=Path, help="a .py file with IMAGE_FRAME (model.py, or frame.py from `img2cad camera`) for a STEP model")
    parser.add_argument("--view", type=parse_view, help="camera direction from the model, x,y,z with Z up; ignores IMAGE_FRAME")
    parser.add_argument("--roll", type=float, default=0.0, help="degrees, with --view")
    parser.add_argument("--up", type=parse_view, help="which way is up in the room (default: the model axis closest to the camera's up)")
    parser.add_argument("--size", default="1400x1050", help="WIDTHxHEIGHT in pixels without --reference")
    parser.add_argument("--scale", type=float, default=1.0, help="resolution factor, e.g. 0.4 for a quick look")
    parser.add_argument("--studio", choices=list(STUDIOS), help="white: product shot; grey: grey table with a shadow (default: whichever suits the photo)")
    parser.add_argument("--background", type=hex_colour, help="#rrggbb (default: the photo's border colour, or the studio's)")
    parser.add_argument("--floor", action=argparse.BooleanOptionalAction, help="shadow under the object")
    parser.add_argument("--material", action="append", default=[], metavar="PART=NAME", help="override one part's material; repeatable")
    parser.add_argument("--finish", choices=list(FINISH), default="polished", help="metal finish")
    parser.add_argument("--samples", type=int, default=256, help="quality: 64 for a look, 512 for a final")
    parser.add_argument("--exposure", type=float, default=0.0, help="brightness in stops")
    parser.add_argument("--blender", help="Blender program to use")
    args = parser.parse_args(join_negative_option_values(sys.argv[1:], ("--view", "--up")))
    try:
        from PIL import Image

        overrides = dict(item.split("=", 1) if "=" in item else parser.error(f"--material needs PART=NAME, got {item!r}") for item in args.material)
        blender_command(args.blender)  # fail before the slow part
        parts, frame = load(args.model)
        if args.frame:
            frame = runpy.run_path(str(args.frame)).get("IMAGE_FRAME")
            if frame is None:
                parser.error(f"{args.frame} has no IMAGE_FRAME")
        photo = Image.open(args.reference) if args.reference else None
        size = photo.size if photo else tuple(int(v) for v in args.size.lower().split("x"))
        background = args.background or (border_colour(photo) if photo else None)
        studio = args.studio or ("white" if background is None or min(background) >= 245 else "grey")
        if args.view or frame is None:
            camera = {"view": args.view or (0.45, -1.0, 0.6), "roll": args.roll}
        else:
            camera = {"frame": frame}
            if photo is None:
                parser.error("the model has IMAGE_FRAME: pass --reference photo.png to use its camera, or --view x,y,z")
        report = render(parts, args.out, **camera, up=args.up, size=size, scale=args.scale, studio=studio, background=background,
                        floor=args.floor, overrides=overrides, finish=args.finish, samples=args.samples, exposure=args.exposure, blender=args.blender)
        if photo is not None and "frame" in camera:
            points = np.vstack([triangles(part, 0.02, 0.3)[0] for part in parts])
            corners = np.array([frame.project(*point) for point in points[:: max(1, len(points) // 4000)]]) * args.scale
            report["comparison"] = str(args.out.with_name(args.out.stem + "_compare.png"))
            compare(photo, args.out, Path(report["comparison"]), corners)
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"img2cad render: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
