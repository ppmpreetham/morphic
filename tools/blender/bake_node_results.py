# Bake expected Geometry Nodes results from Blender for the web-runtime parity harness.
#
# Usage:
#   blender --background scene.blend --python tools/blender/bake_node_results.py -- \
#       --output tests/golden/my_case.json --object MyObject
#
# The script evaluates the object's Geometry Nodes modifier through the depsgraph,
# then writes a JSON file containing:
#   - the exported node trees of the object's modifiers (same format as
#     export_geometry_nodes.py)
#   - the expected domain counts, bounds, and position checksum of the evaluated mesh
#
# Cases should generate their geometry inside the node tree (primitives etc.) so the
# runtime can evaluate them from an empty Group Input.

import argparse
import json
import sys

import bpy


def export_node_tree(tree):
    def socket_data(socket):
        data = {
            "name": socket.name,
            "identifier": socket.identifier,
            "type": socket.type,
            "links": [
                {"node": link.from_node.name, "socket": link.from_socket.identifier}
                for link in socket.links
            ],
            "value": None,
            "is_multi_input": socket.is_multi_input,
        }
        try:
            if hasattr(socket, "default_value"):
                value = socket.default_value
                if hasattr(value, "__len__"):
                    data["value"] = [float(component) for component in value]
                elif isinstance(value, bool):
                    data["value"] = value
                else:
                    data["value"] = float(value)
        except Exception:
            pass
        return data

    return {
        "name": tree.name,
        "bl_idname": tree.bl_idname,
        "nodes": [
            {
                "name": node.name,
                "label": node.label,
                "default_label": node.bl_label,
                "type": node.bl_idname.replace("GeometryNode", "").upper(),
                "inputs": [socket_data(socket) for socket in node.inputs],
                "outputs": [socket_data(socket) for socket in node.outputs],
                **(
                    {
                        key: getattr(node, key)
                        for key in (
                            "operation",
                            "mode",
                            "domain",
                            "data_type",
                            "fill_type",
                        )
                        if hasattr(node, key)
                    }
                ),
                **(
                    {"node_tree": node.node_tree.name}
                    if getattr(node, "node_tree", None)
                    else {}
                ),
            }
            for node in tree.nodes
        ],
    }


def summarize_evaluated_object(evaluation):
    mesh = evaluation.to_mesh()
    if mesh is None or len(mesh.vertices) == 0:
        evaluation.to_mesh_clear()
        return {
            "kind": "empty",
            "domains": {"point": 0, "edge": 0, "face": 0, "corner": 0, "instance": 0},
            "splineCount": 0,
            "instanceCount": 0,
            "attributeNames": [],
            "bounds": {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]},
            "positionChecksum": 0.0,
        }

    minimum = [sys.float_info.max] * 3
    maximum = [-sys.float_info.max] * 3
    checksum = 0.0
    for vertex in mesh.vertices:
        coordinate = vertex.co
        for axis in range(3):
            minimum[axis] = min(minimum[axis], coordinate[axis])
            maximum[axis] = max(maximum[axis], coordinate[axis])
        checksum += coordinate.x + coordinate.y + coordinate.z

    summary = {
        "kind": "mesh",
        "domains": {
            "point": len(mesh.vertices),
            "edge": len(mesh.edges),
            "face": len(mesh.polygons),
            "corner": len(mesh.loops),
            "instance": 0,
        },
        "splineCount": 0,
        "instanceCount": 0,
        "attributeNames": sorted(
            attribute.name
            for attribute in mesh.attributes
            if not attribute.name.startswith(".")
            and attribute.name not in {"position", "normal"}
        ),
        "bounds": {
            "min": [round(value, 3) for value in minimum],
            "max": [round(value, 3) for value in maximum],
        },
        "positionChecksum": round(checksum, 3),
    }
    evaluation.to_mesh_clear()
    return summary


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--object", required=True)
    argument_parser.add_argument("--output", required=True)
    arguments = argument_parser.parse_args(sys.argv[sys.argv.index("--") + 1:])

    objct = bpy.data.objects[arguments.object]
    dependencies = bpy.context.evaluated_depsgraph_get()
    evaluation = objct.evaluated_get(dependencies)

    trees = [
        export_node_tree(modifier.node_group)
        for modifier in objct.modifiers
        if modifier.type == "NODES" and modifier.node_group
    ]

    document = {
        "name": arguments.object,
        "trees": trees,
        "expected": summarize_evaluated_object(evaluation),
    }

    with open(arguments.output, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2)
    print(f"Wrote {arguments.output}")


main()
