# Shared Geometry Nodes serializer used by the exporter and the parity baker.
#
# Produces the JSON shape consumed by the web runtime (src/engine/types.ts):
#   { name, bl_idname, nodes: [{ name, label, default_label, type, bl_idname,
#     inputs: [socket], outputs: [socket], <node properties...> }] }
#
# Node properties are exported generically: every enum/bool/int/float/string RNA
# property that is not part of the base Node class is written under its RNA
# identifier, so new Blender versions do not need exporter changes.

import bpy

_BASE_NODE_PROPS = None


def _base_props():
    global _BASE_NODE_PROPS
    if _BASE_NODE_PROPS is None:
        _BASE_NODE_PROPS = {prop.identifier for prop in bpy.types.Node.bl_rna.properties}
        _BASE_NODE_PROPS.update({"rna_type", "active_index", "active_item", "color_tag"})
    return _BASE_NODE_PROPS


def _plain(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "__len__"):
        try:
            return [_plain(component) for component in value]
        except TypeError:
            pass
    if hasattr(value, "name"):
        return value.name
    return str(value)


def _socket_value(socket):
    if not hasattr(socket, "default_value"):
        return None
    try:
        value = socket.default_value
    except Exception:
        return None
    if socket.type in {"OBJECT", "COLLECTION", "MATERIAL", "IMAGE", "TEXTURE", "FONT"}:
        return value.name if value is not None else None
    if socket.type == "MATRIX":
        return None
    if socket.type == "ROTATION":
        return [float(component) for component in value]
    return _plain(value)


def serialize_socket(socket, direction):
    links = []
    for link in socket.links:
        if getattr(link, "is_muted", False) or not getattr(link, "is_valid", True):
            continue
        if direction == "input":
            links.append({"node": link.from_node.name, "socket": link.from_socket.identifier})
        else:
            links.append({"node": link.to_node.name, "socket": link.to_socket.identifier})

    payload = {
        "name": socket.name,
        "identifier": socket.identifier,
        "type": socket.type,
        "links": links,
        "value": _socket_value(socket),
        "enabled": bool(getattr(socket, "enabled", True)),
        "is_multi_input": bool(getattr(socket, "is_multi_input", False)),
        "display_shape": getattr(socket, "display_shape", "CIRCLE"),
    }
    return payload


def _serialize_color_ramp(ramp):
    return {
        "interpolation": ramp.interpolation,
        "hue_interpolation": ramp.hue_interpolation,
        "color_mode": ramp.color_mode,
        "elements": [
            {"position": float(element.position), "color": [float(c) for c in element.color]}
            for element in ramp.elements
        ],
    }


def _serialize_curve_mapping(mapping):
    try:
        mapping.update()
    except Exception:
        pass
    return {
        "clip_min_x": mapping.clip_min_x,
        "clip_min_y": mapping.clip_min_y,
        "clip_max_x": mapping.clip_max_x,
        "clip_max_y": mapping.clip_max_y,
        "use_clip": mapping.use_clip,
        "extend": mapping.extend,
        "curves": [
            {
                "points": [
                    {
                        "location": [float(point.location[0]), float(point.location[1])],
                        "handle_type": point.handle_type,
                    }
                    for point in curve.points
                ]
            }
            for curve in mapping.curves
        ],
    }


def _serialize_items(collection):
    items = []
    for item in collection:
        entry = {}
        for prop in item.bl_rna.properties:
            if prop.identifier == "rna_type":
                continue
            try:
                entry[prop.identifier] = _plain(getattr(item, prop.identifier))
            except Exception:
                pass
        items.append(entry)
    return items


def serialize_node(node):
    payload = {
        "name": node.name,
        "label": node.label,
        "default_label": node.bl_label,
        "type": node.type,
        "bl_idname": node.bl_idname,
        "inputs": [serialize_socket(socket, "input") for socket in node.inputs],
        "outputs": [serialize_socket(socket, "output") for socket in node.outputs],
        "location": [float(node.location[0]), float(node.location[1])],
        "mute": bool(node.mute),
    }

    if node.parent is not None:
        payload["parent"] = node.parent.name

    if getattr(node, "node_tree", None) is not None:
        payload["node_tree"] = node.node_tree.name

    base = _base_props()
    for prop in node.bl_rna.properties:
        identifier = prop.identifier
        if identifier in base or identifier in payload:
            continue
        try:
            value = getattr(node, identifier)
        except Exception:
            continue
        if prop.type in {"ENUM", "BOOLEAN", "INT", "FLOAT", "STRING"}:
            if prop.type == "ENUM" and getattr(prop, "is_enum_flag", False):
                value = sorted(value)
            payload[identifier] = _plain(value)
        elif prop.type == "COLLECTION" and identifier.endswith("_items"):
            payload[identifier] = _serialize_items(value)
        elif prop.type == "POINTER" and value is not None:
            if identifier == "color_ramp":
                payload["color_ramp"] = _serialize_color_ramp(value)
            elif identifier == "mapping" and hasattr(value, "curves"):
                payload["mapping"] = _serialize_curve_mapping(value)
            elif identifier in {"paired_output"}:
                payload[identifier] = value.name
            elif hasattr(value, "name") and isinstance(getattr(value, "name", None), str):
                payload[identifier] = value.name

    # Zone input nodes reference their paired output explicitly.
    paired = getattr(node, "paired_output", None)
    if paired is not None:
        payload["paired_output"] = paired.name

    return payload


def serialize_interface(group):
    sockets = []
    for item in group.interface.items_tree:
        if item.item_type != "SOCKET":
            continue
        entry = {
            "name": item.name,
            "identifier": item.identifier,
            "in_out": item.in_out,
            "socket_type": item.socket_type,
        }
        if hasattr(item, "default_value"):
            try:
                entry["default_value"] = _plain(item.default_value)
            except Exception:
                pass
        # Implicit field inputs (e.g. Position) used when the group input is unlinked.
        # UI metadata Morphic uses to build parameter controls.
        for key in ("default_input", "hide_value", "min_value", "max_value", "subtype", "description"):
            if hasattr(item, key):
                entry[key] = _plain(getattr(item, key))
        sockets.append(entry)
    return sockets


def serialize_group(group):
    return {
        "name": group.name,
        "bl_idname": group.bl_idname,
        "interface": serialize_interface(group),
        "nodes": [serialize_node(node) for node in group.nodes],
    }


def collect_groups(root_group):
    """Root group first, followed by every nested group it references."""
    ordered = []
    seen = set()

    def visit(group):
        if group is None or group.name in seen:
            return
        seen.add(group.name)
        ordered.append(group)
        for node in group.nodes:
            nested = getattr(node, "node_tree", None)
            if nested is not None and nested.bl_idname == "GeometryNodeTree":
                visit(nested)

    visit(root_group)
    return [serialize_group(group) for group in ordered]
