import argparse
import json
from pathlib import Path

import bpy


def serialize_link(link, direction):
    if direction == "input":
        return {
            "node": link.from_node.name,
            "socket": link.from_socket.identifier,
        }

    return {
        "node": link.to_node.name,
        "socket": link.to_socket.identifier,
    }


def serialize_socket(socket, direction):
    payload = {
        "name": socket.name,
        "identifier": socket.identifier,
        "type": socket.type,
        "links": [serialize_link(link, direction) for link in socket.links],
        "display_shape": getattr(socket, "display_shape", "CIRCLE"),
        "is_multi_input": getattr(socket, "is_multi_input", False),
    }

    default_value = getattr(socket, "default_value", None)
    if socket.type in {"VALUE", "INT", "BOOLEAN"} and default_value is not None:
        payload["value"] = default_value
    elif socket.type in {"VECTOR", "ROTATION"} and default_value is not None:
        payload["value"] = list(default_value)
    elif socket.type == "RGBA" and default_value is not None:
        payload["value"] = list(default_value)
    elif socket.type in {"STRING", "MENU"} and default_value is not None:
        payload["value"] = default_value

    return payload


def serialize_node(node):
    payload = {
        "name": node.name,
        "label": node.label,
        "default_label": node.bl_label,
        "type": node.type,
        "inputs": [serialize_socket(socket, "input") for socket in node.inputs],
        "outputs": [serialize_socket(socket, "output") for socket in node.outputs],
        "color": list(node.color),
        "location": list(node.location),
        "dimensions": list(node.dimensions),
    }

    if getattr(node, "node_tree", None) is not None:
        payload["node_tree"] = node.node_tree.name

    for attr_name in (
        "operation",
        "use_clamp",
        "mode",
        "domain",
        "data_type",
        "target_element",
        "interpolation_type",
        "fill_type",
        "input_type",
        "distribute_method",
        "count_mode",
        "clamp",
        "keep_last_segment",
        "fill_caps",
        "custom1",
        "custom2",
    ):
        if hasattr(node, attr_name):
            payload[attr_name] = getattr(node, attr_name)

    return payload


def serialize_group(group):
    return {
        "name": group.name,
        "bl_idname": group.bl_idname,
        "nodes": [serialize_node(node) for node in group.nodes],
    }


def export_geometry_node_groups(output_path):
    groups = [
        serialize_group(group)
        for group in bpy.data.node_groups
        if group.bl_idname == "GeometryNodeTree"
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(groups, indent=2), encoding="utf-8")
    print(f"Exported {len(groups)} geometry node groups to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="//geometry-node-groups.json",
        help="Destination JSON path. Blender relative paths are supported.",
    )

    args, _unknown = parser.parse_known_args()
    output_path = Path(bpy.path.abspath(args.output))
    export_geometry_node_groups(output_path)


if __name__ == "__main__":
    main()
