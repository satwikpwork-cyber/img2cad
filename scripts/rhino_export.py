#!/usr/bin/env python3
"""Rhino file (.3dm) from a STEP file or model.py: trimmed NURBS solids, not a mesh.

    img2cad rhino ring.step --out ring.3dm
    img2cad rhino model.py --out ring.3dm

Every face keeps its own NURBS surface and every edge its curve, so the parts open in Rhino or MatrixGold as
closed polysurfaces that can be edited, filleted and cut. Parts keep their names and colours, with one layer per
material. Each solid is checked with Rhino's own openNURBS library before it is written, and the finished file is
read back. When a part cannot be written as a valid closed solid the command says which one and stops, unless
--allow-open is given. It never falls back to a mesh.

It needs rhino3dm 9 or newer: pip install "img2cad[rhino]". Nothing is uploaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

TOLERANCE = 1e-3  # mm: the document tolerance, and how far a written surface or edge may be from the CAD


def need_rhino():
    try:
        import rhino3dm
    except ImportError:
        raise SystemExit('error: writing .3dm needs rhino3dm: pip install "img2cad[rhino]"')
    if not hasattr(rhino3dm.Brep, "AddTrimCurve"):
        raise SystemExit("error: this rhino3dm cannot write trimmed solids; install version 9 or newer")
    return rhino3dm


# -- NURBS pieces -----------------------------------------------------------------------------------

def _knots(values, multiplicities) -> list[float]:
    """Rhino's knot list: the usual one without its first and last value."""
    flat = [values(i) for i in range(1, len(multiplicities) + 1) for _ in range(multiplicities[i - 1])]
    return flat[1:-1]


def nurbs_surface(rhino, face):
    """The face's whole surface; its parameters are kept, so the trim curves fit without change."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomConvert import GeomConvert

    source = GeomConvert.SurfaceToBSplineSurface_s(BRep_Tool.Surface_s(face))
    source.SetUNotPeriodic()
    source.SetVNotPeriodic()
    nu, nv = source.NbUPoles(), source.NbVPoles()
    rational = source.IsURational() or source.IsVRational()
    out = rhino.NurbsSurface.Create(3, rational, source.UDegree() + 1, source.VDegree() + 1, nu, nv)
    for knots, values in ((out.KnotsU, _knots(source.UKnot, [source.UMultiplicity(i) for i in range(1, source.NbUKnots() + 1)])),
                          (out.KnotsV, _knots(source.VKnot, [source.VMultiplicity(i) for i in range(1, source.NbVKnots() + 1)]))):
        for i, value in enumerate(values):
            knots[i] = value
    for i in range(nu):
        for j in range(nv):
            p, w = source.Pole(i + 1, j + 1), source.Weight(i + 1, j + 1) if rational else 1.0
            out.Points.SetPoint(i, j, rhino.Point4d(p.X() * w, p.Y() * w, p.Z() * w, w))
    return out, source


def nurbs_curve(rhino, source, flat: bool, reverse: bool = False):
    """A Rhino curve from a kernel B-spline; `flat` curves live in a surface's (u, v) plane."""
    if source.IsPeriodic():
        source.SetNotPeriodic()
    if reverse:
        source.Reverse()
    count, rational = source.NbPoles(), source.IsRational()
    out = rhino.NurbsCurve(2 if flat else 3, rational, source.Degree() + 1, count)
    for i, value in enumerate(_knots(source.Knot, [source.Multiplicity(i) for i in range(1, source.NbKnots() + 1)])):
        out.Knots[i] = value
    for i in range(count):
        p, w = source.Pole(i + 1), source.Weight(i + 1) if rational else 1.0
        out.Points[i] = rhino.ControlPoint(p.X() * w, p.Y() * w, 0.0 if flat else p.Z() * w, w)  # stored as given: weighted
    for t in np.linspace(source.FirstParameter(), source.LastParameter(), 7):
        p, q = source.Value(t), out.PointAt(t)
        if max(abs(p.X() - q.X), abs(p.Y() - q.Y), 0.0 if flat else abs(p.Z() - q.Z)) > 1e-6:
            raise ValueError("a curve changed on its way to Rhino; please report this rhino3dm version")
    return out


# -- one solid --------------------------------------------------------------------------------------

class _Numbered:
    """The distinct sub-shapes of one kind, numbered: neighbouring faces share theirs."""

    def __init__(self, shape, kind):
        from OCP.TopExp import TopExp_Explorer

        self.shapes, self.buckets = [], {}
        explorer = TopExp_Explorer(shape, kind)
        while explorer.More():
            item = explorer.Current()
            bucket = self.buckets.setdefault(hash(item), [])
            if not any(self.shapes[i].IsSame(item) for i in bucket):
                bucket.append(len(self.shapes))
                self.shapes.append(item)
            explorer.Next()

    def index(self, item) -> int:
        return next(i for i in self.buckets[hash(item)] if self.shapes[i].IsSame(item))


def brep(rhino, shape):
    """One Rhino polysurface with the shape's own vertices, edges, loops and faces."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
    from OCP.BRepTools import BRepTools
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.Geom2d import Geom2d_TrimmedCurve
    from OCP.Geom2dConvert import Geom2dConvert
    from OCP.GeomConvert import GeomConvert
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_VERTEX, TopAbs_WIRE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from build123d import downcast

    solid = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
    out = rhino.Brep()
    points, lines = _Numbered(solid, TopAbs_VERTEX), _Numbered(solid, TopAbs_EDGE)
    vertices, edges = [], {}
    for shape in points.shapes:
        vertex = downcast(shape)
        p = BRep_Tool.Pnt_s(vertex)
        vertices.append(out.Vertices.Add(rhino.Point3d(p.X(), p.Y(), p.Z()), BRep_Tool.Tolerance_s(vertex)))
    for i, shape in enumerate(lines.shapes):
        edge = downcast(shape.Oriented(TopAbs_FORWARD))
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve, first, last = _curve(BRep_Tool, edge)
        index = out.AddEdgeCurve(nurbs_curve(rhino, GeomConvert.CurveToBSplineCurve_s(Geom_TrimmedCurve(curve, first, last)), flat=False))
        ends = [vertices[points.index(v)] for v in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge))]
        edges[i] = out.Edges.Add(ends[0], ends[1], index, BRep_Tool.Tolerance_s(edge))

    explorer, worst = TopExp_Explorer(solid, TopAbs_FACE), 0.0
    while explorer.More():
        original = downcast(explorer.Current())
        explorer.Next()
        face = downcast(original.Oriented(TopAbs_FORWARD))
        surface, source = nurbs_surface(rhino, face)
        worst = max(worst, _surface_gap(surface, source))
        written = out.Faces.Add(out.AddSurface(surface))
        outer = BRepTools.OuterWire_s(face)
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        found = []
        while wires.More():
            found.append(downcast(wires.Current()))
            wires.Next()
        for wire in sorted(found, key=lambda w: not w.IsSame(outer)):
            ordered = _in_order(wire, face)
            if not ordered:
                continue
            loop = out.Loops.Add(rhino.BrepLoopType.Outer if wire.IsSame(outer) else rhino.BrepLoopType.Inner, written)
            for i, (edge, flat, first, last, _, _) in enumerate(ordered):
                backward = edge.Orientation() == TopAbs_REVERSED
                pole = BRep_Tool.Degenerated_s(edge)  # such as the top of a claw's ball
                if pole and len(ordered) > 1:  # drawn from neighbour to neighbour: its own line can start a little off
                    flat, first, last = _line(ordered[i - 1][5], ordered[(i + 1) % len(ordered)][4])
                trim = Geom2dConvert.CurveToBSplineCurve_s(Geom2d_TrimmedCurve(flat, first, last))
                index = out.AddTrimCurve(nurbs_curve(rhino, trim, flat=True, reverse=backward and not pole))
                if pole:
                    vertex = vertices[points.index(TopExp.FirstVertex_s(edge))]
                    out.Trims.AddSingularTrim(vertex, loop, _side(rhino, trim, source), index)
                else:
                    out.Trims.Add(edges[lines.index(edge)], backward, loop, index)
        if original.Orientation() == TopAbs_REVERSED:
            written.OrientationIsReversed = True
    out.Trims.MatchEnds()  # neighbouring trim curves may miss each other by the kernel's tolerance; Rhino wants them to meet
    # The kernel's own vertex and edge tolerances were given above; the rest is worked out here.
    out.SetTolerancesBoxesAndFlags(False, False, False, True, True, True, False, True)
    return out, worst


def _in_order(wire, face) -> list[tuple]:
    """The wire's edges head to tail as (edge, curve in the surface's plane, first, last, start, end).

    They are matched in the surface's own (u, v) plane: the kernel's wire explorer gives up early on some cut spheres.
    """
    from build123d import downcast
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer

    left, explorer = [], TopExp_Explorer(wire, TopAbs_EDGE)
    while explorer.More():
        edge = downcast(explorer.Current())
        explorer.Next()
        flat, first, last = _flat_curve(BRep_Tool, edge, face)
        if BRep_Tool.Degenerated_s(edge) and flat.Value(first).Distance(flat.Value(last)) < 1e-3:
            continue  # not a pole: a point left behind where a cut only touched the face. It bounds nothing
        if BRep_Tool.IsClosed_s(edge, face) and not BRep_Tool.Degenerated_s(edge):
            flat, first, last = _straight_seam(BRep_Tool.Surface_s(face), flat, first, last)
        ends = [np.array((p.X(), p.Y())) for p in (flat.Value(first), flat.Value(last))]
        left.append((edge, flat, first, last, *(ends[::-1] if edge.Orientation() == TopAbs_REVERSED else ends)))
    ordered = [left.pop(0)] if left else []
    while left:
        following = min(range(len(left)), key=lambda i: np.linalg.norm(left[i][4] - ordered[-1][5]))
        ordered.append(left.pop(following))
    return ordered


def _curve(tool, edge):
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    adaptor = BRepAdaptor_Curve(edge)
    return tool.Curve_s(edge, 0.0, 1.0), adaptor.FirstParameter(), adaptor.LastParameter()


def _flat_curve(tool, edge, face):
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d

    adaptor = BRepAdaptor_Curve2d(edge, face)
    return tool.CurveOnSurface_s(edge, face, 0.0, 1.0), adaptor.FirstParameter(), adaptor.LastParameter()


def _line(start, end):
    """A straight curve in a surface's plane, with its first and last parameter."""
    from OCP.Geom2d import Geom2d_Line
    from OCP.gp import gp_Dir2d, gp_Pnt2d

    return Geom2d_Line(gp_Pnt2d(*start), gp_Dir2d(*(end - start))), 0.0, float(np.linalg.norm(end - start))


def _straight_seam(surface, flat, first, last):
    """The seam of a closed surface laid exactly on the surface's own side, where Rhino wants it.

    The kernel can let it drift sideways next to a pole, where that moves nothing in space. If it would move
    something, the curve is returned as it was.
    """
    ends = np.array([(p.X(), p.Y()) for p in (flat.Value(first), flat.Value(last))])
    bounds = np.array(surface.Bounds()).reshape(2, 2)
    across, side = min(((a, value) for a in (0, 1) for value in bounds[a]), key=lambda s: abs(ends[:, s[0]] - s[1]).max())
    moved = ends.copy()
    moved[:, across] = side
    for t in np.linspace(first, last, 9):
        p = flat.Value(t)
        q = [p.X(), p.Y()]
        q[across] = side
        if surface.Value(p.X(), p.Y()).Distance(surface.Value(*q)) > TOLERANCE:
            return flat, first, last
    return _line(*moved)


def _side(rhino, trim, surface):
    """Which side of the surface's (u, v) rectangle a pole lies on."""
    p = trim.Value((trim.FirstParameter() + trim.LastParameter()) / 2)
    u0, u1, v0, v1 = surface.Bounds()
    sides = {rhino.IsoStatus.West: abs(p.X() - u0) / (u1 - u0), rhino.IsoStatus.East: abs(p.X() - u1) / (u1 - u0),
             rhino.IsoStatus.South: abs(p.Y() - v0) / (v1 - v0), rhino.IsoStatus.North: abs(p.Y() - v1) / (v1 - v0)}
    return min(sides, key=sides.get)


def _surface_gap(written, source, steps: int = 5) -> float:
    u0, u1, v0, v1 = source.Bounds()
    gap = 0.0
    for u in np.linspace(u0, u1, steps):
        for v in np.linspace(v0, v1, steps):
            p, q = source.Value(u, v), written.PointAt(u, v)
            gap = max(gap, abs(p.X() - q.X), abs(p.Y() - q.Y), abs(p.Z() - q.Z))
    return gap


# -- file -------------------------------------------------------------------------------------------

def write_3dm(parts: list, out: Path, allow_open: bool = False) -> dict[str, Any]:
    """`parts` are build123d shapes with .label and .color. Returns what was written and checked."""
    rhino = need_rhino()
    file = rhino.File3dm()
    file.Settings.ModelUnitSystem = rhino.UnitSystem.Millimeters
    file.Settings.ModelAbsoluteTolerance = TOLERANCE
    layers: dict[str, int] = {}
    listing, problems = [], []
    for number, part in enumerate(parts, 1):
        name = part.label or f"part {number}"
        colour = tuple(round(255 * c) for c in tuple(part.color or (0.7, 0.7, 0.7))[:3]) + (255,)
        layer_name = _material(name)
        if layer_name not in layers:
            layer = rhino.Layer()
            layer.Name, layer.Color = layer_name, colour
            file.Layers.Add(layer)
            layers[layer_name] = len(file.Layers) - 1
        for solid in part.solids() or [part]:
            shape, gap = brep(rhino, solid.wrapped)
            valid, log = shape.IsValidWithLog()
            entry = {"part": name, "layer": layer_name, "faces": len(shape.Faces), "valid": bool(valid), "closed_solid": bool(shape.IsSolid),
                     "largest_surface_error_mm": round(gap, 7)}
            if not (valid and shape.IsSolid and gap < TOLERANCE):
                problems.append(f"{name}: " + (log.strip().splitlines()[0] if not valid and log.strip() else f"closed={shape.IsSolid}, error {gap:.2g} mm"))
            attributes = rhino.ObjectAttributes()
            attributes.Name, attributes.LayerIndex = name, layers[layer_name]
            attributes.ColorSource, attributes.ObjectColor = rhino.ObjectColorSource.ColorFromObject, colour
            file.Objects.AddBrep(shape, attributes)
            listing.append(entry)
    if problems and not allow_open:
        raise ValueError("not written, these parts are not valid closed solids: " + "; ".join(problems[:6]))
    out.parent.mkdir(parents=True, exist_ok=True)
    if not file.Write(str(out), 8):
        raise OSError(f"could not write {out}")
    again = [item.Geometry for item in rhino.File3dm.Read(str(out)).Objects]
    solid = sum(isinstance(shape, rhino.Brep) and shape.IsValid and shape.IsSolid for shape in again)
    if solid != len(listing) and not allow_open:
        raise OSError(f"only {solid} of {len(listing)} solids came back intact from {out}")
    return {"file": str(out), "geometry": "trimmed NURBS solids", "solids": len(listing), "read_back_as_closed_solids": solid,
            "faces": sum(entry["faces"] for entry in listing), "layers": list(layers), "problems": problems, "parts": listing}


def _material(label: str) -> str:
    from jewelry_materials import find_material

    found = find_material(label)
    return found[1] if found else "parts"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="STEP file, or model.py (runs it; read it first)")
    parser.add_argument("--out", type=Path, required=True, help=".3dm file to write (Rhino 8 format)")
    parser.add_argument("--allow-open", action="store_true", help="write the file even when a part is not a valid closed solid")
    args = parser.parse_args()
    need_rhino()
    from render import load

    try:
        report = write_3dm(load(args.model)[0], args.out, args.allow_open)
    except (ValueError, OSError) as error:
        print(f"img2cad rhino: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
