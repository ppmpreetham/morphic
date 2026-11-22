# Scene descriptor for the web runtime (src/engine/scene.ts).
#
# Geometry Nodes can read data from outside the node tree: Object Info, Collection Info,
# Self Object, Active Camera, Camera Info, Bone Info, Scene Time, Is Viewport. The browser
# cannot see the .blend file, so the exporter ships a small JSON description of the scene
# as an extra pseudo node tree named "__scene__" (no nodes, a `scene` payload). The runtime
# reads it from ExecutionOptions.nodeTrees (see src/engine/scene.ts).
#
# Only mesh objects carry geometry (evaluated, with modifiers applied). Other object types
# carry transforms only.

import array
import base64

import bpy

SCENE_TREE_NAME = "__scene__"

# Pixel data is shipped for images up to this many pixels (1024 x 1024); larger images carry
# only their size, and texture lookups in the browser return zero (no pixels).
MAX_IMAGE_PIXELS = 1024 * 1024


def _image_payload(image):
    """Image Info / Image Texture inputs: size, alpha planes, color space and pixels.

    Byte images ship their raw RGBA bytes (straight alpha, in the image's color space); float
    images ship their float buffer. The runtime converts bytes to the linear float buffer
    Blender samples (IMB_float_from_byte).
    """
    width, height = (int(v) for v in image.size)
    is_float = bool(image.is_float)
    depth = int(image.depth)
    payload = {
        "width": width,
        "height": height,
        "planes": depth // 4 if is_float else depth,
        "is_float": is_float,
        "alpha_mode": image.alpha_mode,
        "colorspace": image.colorspace_settings.name,
        "is_data": bool(image.colorspace_settings.is_data),
        "source": image.source,
        "frame_count": int(image.frame_duration) if image.source == "MOVIE" else 1,
        "fps": 0.0,
    }
    count = width * height
    if 0 < count <= MAX_IMAGE_PIXELS and depth > 0:
        pixels = array.array("f", [0.0]) * (count * 4)
        image.pixels.foreach_get(pixels)
        if is_float:
            payload["pixels_f32"] = base64.b64encode(pixels.tobytes()).decode("ascii")
        else:
            try:
                import numpy  # bundled with Blender; much faster for large images
                values = numpy.frombuffer(pixels, dtype=numpy.float32)
                data = numpy.clip(numpy.floor(values * 255.0 + 0.5), 0, 255).astype(numpy.uint8).tobytes()
            except ImportError:
                data = bytes(max(0, min(255, int(v * 255.0 + 0.5))) for v in pixels)
            payload["pixels_u8"] = base64.b64encode(data).decode("ascii")
    return payload


def _matrix(m):
    # Column-major 4x4 (three.js Matrix4.elements order).
    return [float(m[row][col]) for col in range(4) for row in range(4)]


def _mesh_payload(obj, depsgraph):
    if obj.type != "MESH":
        return None
    evaluated = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    mesh = evaluated.data if depsgraph is None else evaluated.to_mesh()
    try:
        payload = {
            "positions": [float(c) for v in mesh.vertices for c in v.co],
            "faceSizes": [len(p.vertices) for p in mesh.polygons],
            "cornerVerts": [int(i) for p in mesh.polygons for i in p.vertices],
            "edges": [int(i) for e in mesh.edges for i in e.vertices],
        }
    finally:
        if depsgraph is not None:
            evaluated.to_mesh_clear()
    return payload


def _camera_payload(obj):
    cam = obj.data
    return {
        "type": cam.type,
        "lens": float(cam.lens),
        "sensor_width": float(cam.sensor_width),
        "sensor_height": float(cam.sensor_height),
        "sensor_fit": cam.sensor_fit,
        "shift_x": float(cam.shift_x),
        "shift_y": float(cam.shift_y),
        "clip_start": float(cam.clip_start),
        "clip_end": float(cam.clip_end),
        "ortho_scale": float(cam.ortho_scale),
        "focus_distance": float(cam.dof.focus_distance),
        "use_dof": bool(cam.dof.use_dof),
    }


def _armature_payload(obj):
    bones = {}
    for bone in obj.data.bones:
        pose_bone = obj.pose.bones.get(bone.name)
        bones[bone.name] = {
            "rest": _matrix(bone.matrix_local),
            "pose": _matrix(pose_bone.matrix) if pose_bone else _matrix(bone.matrix_local),
            "basis": _matrix(pose_bone.matrix_basis) if pose_bone else [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0],
            "length": float(bone.length),
            "parent": bone.parent.name if bone.parent else None,
        }
    return bones


def serialize_scene(scene=None, self_object=None, depsgraph=None):
    scene = scene or bpy.context.scene
    objects = {}
    for obj in scene.objects:
        entry = {
            "name": obj.name,
            "type": obj.type,
            "matrix": _matrix(obj.matrix_world),
        }
        if obj is not self_object:
            mesh = _mesh_payload(obj, depsgraph)
            if mesh is not None:
                entry["mesh"] = mesh
        if obj.type == "CAMERA":
            entry["camera"] = _camera_payload(obj)
        if obj.type == "ARMATURE":
            entry["bones"] = _armature_payload(obj)
        objects[obj.name] = entry

    collections = {}
    for coll in bpy.data.collections:
        collections[coll.name] = {
            "name": coll.name,
            "objects": [o.name for o in coll.objects],
            "children": [c.name for c in coll.children],
            "instance_offset": [float(c) for c in coll.instance_offset],
        }

    images = {}
    for image in bpy.data.images:
        if image.type in {"RENDER_RESULT", "COMPOSITING"}:
            continue
        try:
            images[image.name] = _image_payload(image)
        except Exception:  # unreadable file, missing movie, ...
            continue

    render = scene.render
    return {
        "frame": int(scene.frame_current),
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "fps": float(render.fps) / float(render.fps_base),
        "camera": scene.camera.name if scene.camera else None,
        "self_object": self_object.name if self_object else None,
        "is_viewport": True,
        "resolution_x": int(render.resolution_x),
        "resolution_y": int(render.resolution_y),
        "pixel_aspect_x": float(render.pixel_aspect_x),
        "pixel_aspect_y": float(render.pixel_aspect_y),
        "objects": objects,
        "collections": collections,
        "images": images,
    }


def scene_tree(scene=None, self_object=None, depsgraph=None):
    return {"name": SCENE_TREE_NAME, "bl_idname": "Scene", "nodes": [],
            "scene": serialize_scene(scene, self_object, depsgraph)}
