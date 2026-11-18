# Builds the JSON document Morphic loads for one object's Geometry Nodes modifier.
#
# Shared by the Blender add-on (blender_addon/) and tools/blender/export_geometry_nodes.py.
# The document is a list of node trees: the modifier's tree first, then every nested group,
# then a "__scene__" entry with scene data (see gn_scene.py). The scene entry also carries
# the geometry the modifier receives as its Group Input ("input_mesh").

import bpy

try:  # inside the add-on package
    from .gn_scene import scene_tree
    from .gn_serialize import collect_groups
except ImportError:  # loaded as a plain script module from tools/blender
    from gn_scene import scene_tree
    from gn_serialize import collect_groups


def find_nodes_modifier(obj):
    """The object's first enabled Geometry Nodes modifier with a node group."""
    if obj is None:
        return None
    for modifier in obj.modifiers:
        if modifier.type == "NODES" and modifier.node_group is not None and modifier.show_viewport:
            return modifier
    for modifier in obj.modifiers:
        if modifier.type == "NODES" and modifier.node_group is not None:
            return modifier
    return None


def _plain_value(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "name") and isinstance(getattr(value, "name"), str):
        return value.name  # Object, Collection, Material, Image, ...
    if hasattr(value, "to_list"):
        return value.to_list()
    try:
        return [float(component) for component in value]
    except TypeError:
        return str(value)


def modifier_input_values(modifier):
    """Values set on the modifier panel, keyed by interface socket identifier."""
    values = {}
    for item in modifier.node_group.interface.items_tree:
        if item.item_type != "SOCKET" or item.in_out != "INPUT":
            continue
        identifier = item.identifier
        if identifier not in modifier.keys():
            continue
        # "Use attribute" inputs read a named attribute, which the runtime can't follow yet.
        if modifier.get(f"{identifier}_use_attribute"):
            continue
        values[identifier] = _plain_value(modifier[identifier])
    return values


def _mesh_payload(mesh):
    return {
        "positions": [float(c) for v in mesh.vertices for c in v.co],
        "faceSizes": [len(p.vertices) for p in mesh.polygons],
        "cornerVerts": [int(i) for p in mesh.polygons for i in p.vertices],
        "edges": [int(i) for e in mesh.edges for i in e.vertices],
    }


def input_mesh_payload(obj, modifier):
    """The mesh the modifier receives: the object's mesh after the modifiers above it."""
    if obj.type != "MESH":
        return None
    modifiers = list(obj.modifiers)
    index = modifiers.index(modifier)
    if all(not m.show_viewport for m in modifiers[:index]):
        return _mesh_payload(obj.data)

    # Evaluate the stack with this modifier and everything after it switched off.
    saved = [(m, m.show_viewport) for m in modifiers[index:]]
    try:
        for m, _ in saved:
            m.show_viewport = False
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            return _mesh_payload(mesh)
        finally:
            evaluated.to_mesh_clear()
    finally:
        for m, visible in saved:
            m.show_viewport = visible


def build_payload(obj, modifier=None, include_scene=True):
    """The Morphic document (a list of trees) for `obj`'s Geometry Nodes modifier."""
    modifier = modifier or find_nodes_modifier(obj)
    if modifier is None:
        raise ValueError(f'"{obj.name}" has no Geometry Nodes modifier')

    groups = collect_groups(modifier.node_group)

    # The modifier's panel values replace the group's defaults, as in Blender.
    overrides = modifier_input_values(modifier)
    for entry in groups[0].get("interface", []):
        if entry.get("in_out") == "INPUT" and entry.get("identifier") in overrides:
            entry["default_value"] = overrides[entry["identifier"]]

    if include_scene:
        scene_entry = scene_tree(self_object=obj)
        mesh = input_mesh_payload(obj, modifier)
        if mesh is not None:
            scene_entry["scene"]["input_mesh"] = mesh
        groups.append(scene_entry)
    return groups
