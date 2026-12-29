"""Blender side of `img2cad render`: build the scene from scene.json + scene.npz and write render.png.

Runs inside Blender (or a Python with the bpy module), never in the CAD process: `render_scene.py -- <folder>`.
Millimetres are used directly as Blender units.
"""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np

SENSOR = 36.0


def set_input(node, name, value):
    """Set a node input when this Blender version has it."""
    if name in node.inputs:
        node.inputs[name].default_value = value
        return True
    return False


def make_material(entry):
    mat = bpy.data.materials.new(entry["label"])
    if not mat.node_tree:
        mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    tree.links.new(shader.outputs[0], output.inputs["Surface"])
    if entry["kind"] == "gem":
        set_input(shader, "Base Color", (1, 1, 1, 1))
        set_input(shader, "Roughness", 0.0)
        set_input(shader, "IOR", entry["ior"])
        set_input(shader, "Transmission Weight", 1.0)
        if set_input(shader, "Transmission Dispersion Scale", 1.0):  # Blender versions without it render no fire
            set_input(shader, "Transmission Dispersion Abbe Number", entry["abbe"])
        if min(entry["body"]) < 0.999:
            # Colour by depth: light that goes down and back up through the stone keeps `body` of its red, green and blue.
            body = np.clip(np.array(entry["body"]), 0.004, 0.996)
            absorb = -np.log(body) / (2 * entry["depth"])
            density = float(absorb.max())
            volume = tree.nodes.new("ShaderNodeVolumeAbsorption")
            volume.inputs["Color"].default_value = (*(1 - absorb / density).tolist(), 1)  # Cycles absorbs density * (1 - colour)
            volume.inputs["Density"].default_value = density
            tree.links.new(volume.outputs[0], output.inputs["Volume"])
    else:
        set_input(shader, "Base Color", (*entry["color"], 1))
        set_input(shader, "Metallic", 1.0 if entry["kind"] == "metal" else 0.0)
        set_input(shader, "Roughness", entry["roughness"])
    return mat


def make_object(scene, entry, vertices, normals, faces):
    mesh = bpy.data.meshes.new(entry["label"])
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    flat = entry["kind"] == "gem"
    mesh.polygons.foreach_set("use_smooth", [not flat] * len(mesh.polygons))
    if not flat:
        mesh.normals_split_custom_set_from_vertices(normals.tolist())
    mesh.update()
    mesh.materials.append(make_material(entry))
    scene.collection.objects.link(bpy.data.objects.new(entry["label"], mesh))


def make_world(scene, light):
    rows, columns = light.shape
    image = bpy.data.images.new("studio", columns, rows, float_buffer=True, is_data=True)
    pixels = np.ones((rows, columns, 4), dtype=np.float32)
    pixels[..., :3] = light[..., None]
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    world = bpy.data.worlds.new("studio")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    texture = tree.nodes.new("ShaderNodeTexEnvironment")
    texture.image = image
    background = tree.nodes.new("ShaderNodeBackground")
    output = tree.nodes.new("ShaderNodeOutputWorld")
    tree.links.new(texture.outputs[0], background.inputs["Color"])
    tree.links.new(background.outputs[0], output.inputs["Surface"])


def make_camera(scene, camera, size, radius):
    width, height = size
    data = bpy.data.cameras.new("camera")
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = SENSOR
    distance = camera["distance"]
    if distance is None:
        data.type = "ORTHO"
        data.ortho_scale = width * camera["mm_per_px"]
        distance = 20 * radius
    else:
        data.lens = distance / camera["mm_per_px"] * SENSOR / width
    data.shift_x = (width / 2 - camera["origin_px"][0]) / width
    data.shift_y = (camera["origin_px"][1] - height / 2) / width
    data.clip_start, data.clip_end = 0.01 * distance, 100 * distance
    right, up, toward = (Vector(camera[key]) for key in ("right", "up", "toward"))
    pose = Matrix((right, up, toward)).transposed().to_4x4()
    pose.translation = Vector(camera["target"]) + toward * distance
    holder = bpy.data.objects.new("camera", data)
    holder.matrix_world = pose
    scene.collection.objects.link(holder)
    scene.camera = holder


def make_floor(scene, floor, radius):
    up = Vector(floor["up"])
    size = 60 * radius
    mesh = bpy.data.meshes.new("floor")
    mesh.from_pydata([(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)], [], [(0, 1, 2, 3)])
    holder = bpy.data.objects.new("floor", mesh)
    holder.matrix_world = Matrix.Translation(up * (floor["height"] - 1e-3 * radius)) @ up.to_track_quat("Z", "Y").to_matrix().to_4x4()
    holder.is_shadow_catcher = True
    mesh.materials.append(make_material({"label": "floor", "kind": "plain", "color": (0.6, 0.6, 0.6), "roughness": 0.6}))
    scene.collection.objects.link(holder)


def main():
    folder = Path(sys.argv[sys.argv.index("--") + 1])
    settings = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
    arrays = np.load(folder / "scene.npz")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    for i, entry in enumerate(settings["parts"]):
        make_object(scene, entry, arrays[f"v{i}"], arrays[f"n{i}"], arrays[f"f{i}"])
    make_world(scene, arrays["world"])
    make_camera(scene, settings["camera"], settings["size"], settings["radius"])
    if settings["floor"]:
        make_floor(scene, settings["floor"], settings["radius"])

    scene.render.engine = "CYCLES"
    cycles = scene.cycles
    cycles.device = "CPU"
    cycles.samples = settings["samples"]
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.01
    cycles.max_bounces = cycles.transmission_bounces = 24
    cycles.glossy_bounces = 12
    cycles.sample_clamp_indirect = 8.0
    try:
        cycles.use_denoising = True
        cycles.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        cycles.use_denoising = False  # a Blender built without the denoiser
    for transform in ("Khronos PBR Neutral", "Standard"):
        try:
            scene.view_settings.view_transform = transform
            break
        except TypeError:
            continue
    scene.view_settings.exposure = settings["exposure"]
    scene.render.film_transparent = True
    scene.render.resolution_x = round(settings["size"][0] * settings["scale"])
    scene.render.resolution_y = round(settings["size"][1] * settings["scale"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = str(folder / "render.png")
    bpy.ops.render.render(write_still=True)


main()
