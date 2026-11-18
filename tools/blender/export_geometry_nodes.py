# Export an object's Geometry Nodes setup to the JSON document Morphic loads.
#
# Most people should use the Blender add-on instead (see README: "Blender add-on").
# This script is the command-line equivalent:
#
#   blender --background scene.blend --python tools/blender/export_geometry_nodes.py -- \
#       --output //my_tree.json [--object Cube]
#
# Without --object the active object is used, or else the first object with a Geometry
# Nodes modifier. The document holds the modifier's tree, every nested group, and scene
# data including the mesh the modifier receives (see gn_payload.py).

import argparse
import json
import os
import sys
from pathlib import Path

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gn_payload import build_payload, find_nodes_modifier  # noqa: E402


def pick_object(name):
    if name:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise SystemExit(f'No object named "{name}"')
        return obj
    active = bpy.context.view_layer.objects.active
    if find_nodes_modifier(active) is not None:
        return active
    for obj in bpy.context.scene.objects:
        if find_nodes_modifier(obj) is not None:
            return obj
    raise SystemExit("No object with a Geometry Nodes modifier in this file")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="//geometry-nodes.json", help="Destination JSON path ('//' = next to the .blend).")
    parser.add_argument("--object", default=None, help="Object whose Geometry Nodes modifier to export.")
    parser.add_argument("--no-scene", action="store_true", help="Leave out scene data and the input mesh.")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args, _unknown = parser.parse_known_args(argv)

    obj = pick_object(args.object)
    document = build_payload(obj, include_scene=not args.no_scene)
    output_path = Path(bpy.path.abspath(args.output))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    print(f'Exported "{obj.name}" ({document[0]["name"]}) to {output_path}')


if __name__ == "__main__":
    main()
