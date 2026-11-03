"""Render staged captures in one Blender session (started by recon.inputs.synthetic.scene render; not a
project-Python module).

  blender -b --factory-startup --python render_blender.py -- queue.json

queue.json lists models in order, with the output root, the Poly Haven folder, views and samples, the
shared GPU lock and how far rendering may run ahead of the pool (lead, against <judge_data>/<name>/
meta.json). One session renders them all, so Blender starts and loads its GPU kernels once. Per model,
holding the lock: the model is imported - a Google Scanned Objects obj (Z up and Y forward, so in the
file's own coordinates) or an OmniObject3D USD scan, each given its colour texture with the job's finish,
or a glTF/glb (Amazon Berkeley Objects, its own materials); lights and cameras inside a model file are
removed - with transforms applied; recon.inputs.synthetic.staging plans the job from its bounds; Cycles
renders each view to <output>/<name>/_render/<frame>.png (8-bit, AgX, exposure from a small preview of
the first view) on the floor plane z = floor_z; and the model's triangles in world coordinates go to
_render/geometry.ply, from which scene.py ray-casts the truth, so labels are exact whatever the format's
axes. _render/job.json then marks the object rendered (_render/failed.txt if it could not be).
"""
import fcntl
import json
import math
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from recon.inputs.synthetic.staging import model_files, model_name, plan  # noqa: E402


def material_for_object(job):
    material = bpy.data.materials.new('object')
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = nodes['Principled BSDF']
    texture = nodes.new('ShaderNodeTexImage')
    texture.image = bpy.data.images.load(job['texture'])
    links.new(texture.outputs['Color'], shader.inputs['Base Color'])
    shader.inputs['Roughness'].default_value = job['roughness']
    shader.inputs['Specular IOR Level'].default_value = job['specular']
    return material


def material_for_floor(job):
    material = bpy.data.materials.new('floor')
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = nodes['Principled BSDF']
    coords = nodes.new('ShaderNodeTexCoord')
    mapping = nodes.new('ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = (job['floor_tiles'],) * 3
    mapping.inputs['Rotation'].default_value = (0, 0, job['floor_rotation'])
    links.new(coords.outputs['UV'], mapping.inputs['Vector'])
    diffuse = nodes.new('ShaderNodeTexImage')
    diffuse.image = bpy.data.images.load(job['floor_diffuse'])
    links.new(mapping.outputs['Vector'], diffuse.inputs['Vector'])
    links.new(diffuse.outputs['Color'], shader.inputs['Base Color'])
    if job.get('floor_rough'):
        rough = nodes.new('ShaderNodeTexImage')
        rough.image = bpy.data.images.load(job['floor_rough'])
        rough.image.colorspace_settings.name = 'Non-Color'
        links.new(mapping.outputs['Vector'], rough.inputs['Vector'])
        links.new(rough.outputs['Color'], shader.inputs['Roughness'])
    return material


def world(job):
    scene_world = bpy.data.worlds.new('environment')
    bpy.context.scene.world = scene_world
    scene_world.use_nodes = True
    nodes, links = scene_world.node_tree.nodes, scene_world.node_tree.links
    environment = nodes.new('ShaderNodeTexEnvironment')
    environment.image = bpy.data.images.load(job['hdri'])
    mapping, coords = nodes.new('ShaderNodeMapping'), nodes.new('ShaderNodeTexCoord')
    mapping.inputs['Rotation'].default_value = (0, 0, job['hdri_rotation'])
    links.new(coords.outputs['Generated'], mapping.inputs['Vector'])
    links.new(mapping.outputs['Vector'], environment.inputs['Vector'])
    background = nodes['Background']
    background.inputs['Strength'].default_value = job['hdri_strength']
    links.new(environment.outputs['Color'], background.inputs['Color'])


def place_camera(camera, c2w, K, width):
    """OpenCV camera-to-world to Blender (camera looks down -Z, Y up), with K as lens and shift."""
    flip = np.diag([1., -1., -1.])
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(c2w)[:3, :3] @ flip
    pose[:3, 3] = np.asarray(c2w)[:3, 3]
    camera.matrix_world = Matrix(pose.tolist())
    data = camera.data
    data.sensor_fit = 'HORIZONTAL'
    data.sensor_width = 36.
    data.lens = K[0][0] * 36. / width
    # OpenCV puts pixel centres on integers, Blender on half-integers.
    data.shift_x = -(K[0][2] + .5 - width / 2) / width
    data.shift_y = (K[1][2] + .5 - bpy.context.scene.render.resolution_y / 2) / width


def import_model(job):
    """The model's mesh objects, transforms applied, so their vertices are in world coordinates."""
    if job['mesh'].lower().endswith(('.glb', '.gltf')):
        bpy.ops.import_scene.gltf(filepath=job['mesh'])
    elif job['mesh'].lower().endswith(('.usd', '.usda', '.usdc', '.usdz')):
        bpy.ops.wm.usd_import(filepath=job['mesh'])
    else:
        bpy.ops.wm.obj_import(filepath=job['mesh'], up_axis='Z', forward_axis='Y')
    for o in [o for o in bpy.context.scene.objects if o.type in ('LIGHT', 'CAMERA')]:
        bpy.data.objects.remove(o, do_unlink=True)
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    bpy.ops.object.select_all(action='DESELECT')
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.make_single_user(object=True, obdata=True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return meshes


def bounds(meshes):
    corners = []
    for o in meshes:
        points = np.empty(3 * len(o.data.vertices))
        o.data.vertices.foreach_get('co', points)
        points = points.reshape(-1, 3)
        corners += [points.min(0), points.max(0)]
    corners = np.array(corners)
    return corners.min(0), corners.max(0)


def setup_cycles(scene):
    scene.render.engine = 'CYCLES'
    preferences = bpy.context.preferences.addons['cycles'].preferences
    preferences.compute_device_type = 'OPTIX'
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == 'OPTIX'
    scene.cycles.device = 'GPU'
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPTIX'
    scene.view_settings.view_transform = 'AgX'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_depth = '8'
    scene.render.resolution_percentage = 100


def render_one(model, out, queue):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    meshes = import_model({'mesh': model_files(model)[0]})
    low, high = bounds(meshes)
    job = plan(model, low, high, Path(queue['polyhaven']), queue['frames'], queue['samples'])
    if job['texture']:
        for o in meshes:
            o.data.materials.clear()
            o.data.materials.append(material_for_object(job))
    renders = out / '_render'
    bpy.ops.wm.ply_export(filepath=str(renders / 'geometry.ply'), export_selected_objects=True, apply_modifiers=True,
                          export_normals=False, export_uv=False, export_colors='NONE',
                          export_triangulated_mesh=True, forward_axis='Y', up_axis='Z')
    bpy.ops.mesh.primitive_plane_add(size=job['floor_size'], location=(job['center'][0], job['center'][1], job['floor_z']))
    bpy.context.active_object.data.materials.append(material_for_floor(job))
    world(job)
    bpy.ops.object.camera_add()
    camera = bpy.context.active_object
    scene.camera = camera
    setup_cycles(scene)
    width, height = job['size']
    K = job['K']
    # Exposure: a small, quick preview of the first view, brought to a mean display value of job['brightness'].
    scene.render.resolution_x, scene.render.resolution_y = width // 8, height // 8
    scene.cycles.samples = 16
    small = [[K[0][0] / 8, 0, (K[0][2] + .5) / 8 - .5], [0, K[1][1] / 8, (K[1][2] + .5) / 8 - .5], [0, 0, 1]]
    place_camera(camera, job['cameras'][0], small, width // 8)
    scene.view_settings.exposure = 0.
    preview = str(renders / '_preview.png')
    scene.render.filepath = preview
    bpy.ops.render.render(write_still=True)
    pixels = np.array(bpy.data.images.load(preview).pixels[:]).reshape(-1, 4)[:, :3].mean()
    scene.view_settings.exposure = float(np.clip(math.log2(job['brightness'] / max(pixels, 1e-3)) * 2.2, -6, 6))
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.cycles.samples = job['samples']
    for frame, c2w in zip(job['frames'], job['cameras']):
        place_camera(camera, c2w, K, width)
        scene.render.filepath = str(renders / f'{frame:06d}.png')
        bpy.ops.render.render(write_still=True)
    (renders / 'job.json').write_text(json.dumps(job) + '\n')


def backlog(queue, names):
    """Objects rendered or finished whose judge data is not written yet."""
    output, data = Path(queue['output']), Path(queue['judge_data']) if queue.get('judge_data') else None
    if data is None:
        return 0
    return sum(1 for n in names if ((output / n / '_render/job.json').is_file() or (output / n / 'render.json').is_file())
               and not (data / n / 'meta.json').is_file())


def main():
    queue = json.load(open(sys.argv[sys.argv.index('--') + 1]))
    models = [Path(m) for m in queue['models']]
    names = [model_name(m) for m in models]
    for model, name in zip(models, names):
        out = Path(queue['output']) / name
        if (out / 'render.json').is_file() or (out / '_render/job.json').is_file() or (out / '_render/failed.txt').is_file():
            continue
        while backlog(queue, names) >= queue.get('lead', 10 ** 9):
            time.sleep(30)
        (out / '_render').mkdir(parents=True, exist_ok=True)
        with open(queue.get('lock') or '/dev/null', 'a') as held:
            if queue.get('lock'):
                fcntl.flock(held, fcntl.LOCK_EX)
            try:
                render_one(model, out, queue)
            except Exception:
                (out / '_render/failed.txt').write_text(traceback.format_exc())


main()
