# Zones, scene inputs and utility-node parity cases (auto-loaded by generate_parity_goldens.py).
# `case`, `Builder`, `find_socket`, `new_case_tree`, `math` are injected globals.
#
# Every zs_ golden also carries a "__scene__" pseudo tree (tools/blender/gn_scene.py) describing
# the Blender scene (frame, fps, objects, collections, camera) so the runtime can answer scene
# input nodes the same way Blender did. It is appended by wrapping the generator's collect_groups.

import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gn_scene import scene_tree  # noqa: E402

_generator = case.__globals__  # noqa: F821  (the generator module's globals)
_original_collect = _generator["collect_groups"]


def _collect_with_scene(root_group):
    groups = _original_collect(root_group)
    if root_group.name.startswith("zs_"):
        self_object = bpy.data.objects.get(root_group.name)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        groups.append(scene_tree(bpy.context.scene, self_object, depsgraph))
        if bpy.context.scene.frame_current != 1:
            bpy.context.scene.frame_set(1)  # restore the frame a case may have changed
    return groups


_generator["collect_groups"] = _collect_with_scene


# --- helpers ------------------------------------------------------------------

def line(b, count=5, offset=(1, 0, 0)):
    return b.node("GeometryNodeMeshLine", inputs={"Count": count, "Offset": offset})


def offset_z(b, geometry_node, geometry_socket, value_node, value_socket):
    comb = b.node("ShaderNodeCombineXYZ")
    b.link(value_node, value_socket, comb, "Z")
    return b.node("GeometryNodeSetPosition", inputs={"Geometry": (geometry_node, geometry_socket), "Offset": (comb, "Vector")})


def offset_vec(b, geometry_node, geometry_socket, value_node, value_socket):
    return b.node("GeometryNodeSetPosition", inputs={"Geometry": (geometry_node, geometry_socket), "Offset": (value_node, value_socket)})


def zone(b, input_idname, output_idname):
    zin = b.nodes.new(input_idname)
    zout = b.nodes.new(output_idname)
    zin.pair_with_output(zout)
    return zin, zout


def math_node(b, op, a, c=None):
    node = b.node("ShaderNodeMath", operation=op)
    for slot, value in ((0, a), (1, c)):
        if value is None:
            continue
        if isinstance(value, tuple):
            b.link(value[0], value[1], node, slot)
        else:
            node.inputs[slot].default_value = value
    return node


def self_object(b):
    return bpy.data.objects[b.tree.name]


def make_mesh_object(name, verts, faces, location=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), collection=None):
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    obj.scale = scale
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


QUAD = ([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [(0, 1, 2, 3)])
TRI = ([(0, 0, 0), (1, 0, 0), (0, 2, 0.5)], [(0, 1, 2)])


# --- repeat zones -------------------------------------------------------------

@case("zs_repeat_multi_items")
def _(b):
    rin, rout = zone(b, "GeometryNodeRepeatInput", "GeometryNodeRepeatOutput")
    rout.repeat_items.new("FLOAT", "Step")
    rout.repeat_items.new("VECTOR", "Dir")
    find_socket(rin.inputs, "Iterations").default_value = 3
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.4, 0.4, 0.4)})
    b.link(cube, "Mesh", rin, "Geometry")
    find_socket(rin.inputs, "Step").default_value = 0.5
    find_socket(rin.inputs, "Dir").default_value = (1, 0, 0.25)
    scale = b.node("ShaderNodeVectorMath", operation="SCALE")
    b.link(rin, "Dir", scale, 0)
    b.link(rin, "Step", scale, "Scale")
    move = b.node("GeometryNodeTransform")
    b.link(rin, "Geometry", move, "Geometry")
    b.link(scale, "Vector", move, "Translation")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(move, "Geometry", join, "Geometry")
    b.link(rin, "Geometry", join, "Geometry")
    step = math_node(b, "MULTIPLY", (rin, "Step"), 2.0)
    b.link(join, "Geometry", rout, "Geometry")
    b.link(step, "Value", rout, "Step")
    b.link(rin, "Dir", rout, "Dir")
    b.out(rout, "Geometry")


@case("zs_repeat_field_item")
def _(b):
    # A field (index * 0.1) accumulated as a repeat item, then evaluated on a line.
    rin, rout = zone(b, "GeometryNodeRepeatInput", "GeometryNodeRepeatOutput")
    rout.repeat_items.remove(rout.repeat_items[0])
    rout.repeat_items.new("FLOAT", "F")
    find_socket(rin.inputs, "Iterations").default_value = 4
    idx = b.node("GeometryNodeInputIndex")
    scaled = math_node(b, "MULTIPLY", (idx, "Index"), 0.1)
    b.link(scaled, "Value", rin, "F")
    add = math_node(b, "ADD", (rin, "F"), (idx, "Index"))
    b.link(add, "Value", rout, "F")
    ln = line(b, 6)
    b.out(offset_z(b, ln, "Mesh", rout, "F"))


@case("zs_repeat_iteration_output")
def _(b):
    rin, rout = zone(b, "GeometryNodeRepeatInput", "GeometryNodeRepeatOutput")
    find_socket(rin.inputs, "Iterations").default_value = 5
    pts = b.node("GeometryNodePoints", inputs={"Count": 1})
    b.link(pts, "Points", rin, "Geometry")
    point = b.node("GeometryNodePoints", inputs={"Count": 1})
    comb = b.node("ShaderNodeCombineXYZ")
    sq = math_node(b, "MULTIPLY", (rin, "Iteration"), (rin, "Iteration"))
    b.link(rin, "Iteration", comb, "X")
    b.link(sq, "Value", comb, "Y")
    setp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (point, "Points"), "Position": (comb, "Vector")})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(setp, "Geometry", join, "Geometry")
    b.link(rin, "Geometry", join, "Geometry")
    b.link(join, "Geometry", rout, "Geometry")
    b.out(rout, "Geometry")


@case("zs_repeat_zero")
def _(b):
    rin, rout = zone(b, "GeometryNodeRepeatInput", "GeometryNodeRepeatOutput")
    find_socket(rin.inputs, "Iterations").default_value = 0
    cube = b.node("GeometryNodeMeshCube")
    b.link(cube, "Mesh", rin, "Geometry")
    sub = b.node("GeometryNodeSubdivideMesh", inputs={"Level": 1})
    b.link(rin, "Geometry", sub, "Mesh")
    b.link(sub, "Mesh", rout, "Geometry")
    b.out(rout, "Geometry")


@case("zs_repeat_negative")
def _(b):
    rin, rout = zone(b, "GeometryNodeRepeatInput", "GeometryNodeRepeatOutput")
    find_socket(rin.inputs, "Iterations").default_value = -3
    cube = b.node("GeometryNodeMeshCube")
    b.link(cube, "Mesh", rin, "Geometry")
    move = b.node("GeometryNodeTransform", inputs={"Translation": (2, 0, 0)})
    b.link(rin, "Geometry", move, "Geometry")
    b.link(move, "Geometry", rout, "Geometry")
    b.out(rout, "Geometry")


@case("zs_repeat_nested")
def _(b):
    oin, oout = zone(b, "GeometryNodeRepeatInput", "GeometryNodeRepeatOutput")
    iin, iout = zone(b, "GeometryNodeRepeatInput", "GeometryNodeRepeatOutput")
    find_socket(oin.inputs, "Iterations").default_value = 3
    b.link(oin, "Iteration", iin, "Iterations")
    pts = b.node("GeometryNodePoints", inputs={"Count": 1})
    b.link(pts, "Points", oin, "Geometry")
    b.link(oin, "Geometry", iin, "Geometry")
    point = b.node("GeometryNodePoints", inputs={"Count": 1})
    comb = b.node("ShaderNodeCombineXYZ")
    b.link(oin, "Iteration", comb, "X")
    b.link(iin, "Iteration", comb, "Y")
    setp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (point, "Points"), "Position": (comb, "Vector")})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(setp, "Geometry", join, "Geometry")
    b.link(iin, "Geometry", join, "Geometry")
    b.link(join, "Geometry", iout, "Geometry")
    b.link(iout, "Geometry", oout, "Geometry")
    b.out(oout, "Geometry")


@case("zs_repeat_group_in_repeat")
def _(b):
    inner = new_case_tree("zs_inner_move")
    ib = Builder(inner)
    inner.interface.new_socket("Amount", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    comb = ib.node("ShaderNodeCombineXYZ")
    ib.link(ib.input, "Amount", comb, "X")
    move = ib.node("GeometryNodeTransform")
    ib.link(ib.input, "Geometry", move, "Geometry")
    ib.link(comb, "Vector", move, "Translation")
    join = ib.node("GeometryNodeJoinGeometry")
    ib.link(move, "Geometry", join, "Geometry")
    ib.link(ib.input, "Geometry", join, "Geometry")
    ib.out(join)

    rin, rout = zone(b, "GeometryNodeRepeatInput", "GeometryNodeRepeatOutput")
    find_socket(rin.inputs, "Iterations").default_value = 3
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.3, 0.3, 0.3)})
    b.link(cube, "Mesh", rin, "Geometry")
    group = b.node("GeometryNodeGroup")
    group.node_tree = inner
    b.link(rin, "Geometry", group, "Geometry")
    amount = math_node(b, "ADD", (rin, "Iteration"), 1.0)
    b.link(amount, "Value", group, "Amount")
    b.link(group, "Geometry", rout, "Geometry")
    b.out(rout, "Geometry")


# --- simulation zones -----------------------------------------------------------

@case("zs_sim_basic")
def _(b):
    sin, sout = zone(b, "GeometryNodeSimulationInput", "GeometryNodeSimulationOutput")
    sout.state_items.new("FLOAT", "Value")
    cube = b.node("GeometryNodeMeshCube")
    b.link(cube, "Mesh", sin, "Geometry")
    find_socket(sin.inputs, "Value").default_value = 2.0
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Y": 0.5})
    b.link(sin, "Value", comb, "X")
    dt = math_node(b, "MULTIPLY", (sin, "Delta Time"), 100.0)
    b.link(dt, "Value", comb, "Z")
    move = b.node("GeometryNodeTransform")
    b.link(sin, "Geometry", move, "Geometry")
    b.link(comb, "Vector", move, "Translation")
    add = math_node(b, "ADD", (sin, "Value"), 1.0)
    b.link(move, "Geometry", sout, "Geometry")
    b.link(add, "Value", sout, "Value")
    final = b.node("ShaderNodeCombineXYZ")
    b.link(sout, "Value", final, "Z")
    b.out(offset_vec(b, sout, "Geometry", final, "Vector"))


@case("zs_sim_skip")
def _(b):
    sin, sout = zone(b, "GeometryNodeSimulationInput", "GeometryNodeSimulationOutput")
    find_socket(sout.inputs, "Skip").default_value = True
    cube = b.node("GeometryNodeMeshCube")
    b.link(cube, "Mesh", sin, "Geometry")
    move = b.node("GeometryNodeTransform", inputs={"Translation": (3, 0, 0)})
    b.link(sin, "Geometry", move, "Geometry")
    b.link(move, "Geometry", sout, "Geometry")
    b.out(sout, "Geometry")


@case("zs_sim_field_item")
def _(b):
    # A field state item is captured on the preceding geometry item.
    sin, sout = zone(b, "GeometryNodeSimulationInput", "GeometryNodeSimulationOutput")
    sout.state_items.new("FLOAT", "F")
    ln = line(b, 5)
    b.link(ln, "Mesh", sin, "Geometry")
    idx = b.node("GeometryNodeInputIndex")
    b.link(idx, "Index", sin, "F")
    mul = math_node(b, "MULTIPLY", (sin, "F"), 0.5)
    b.link(sin, "Geometry", sout, "Geometry")
    b.link(mul, "Value", sout, "F")
    b.out(offset_z(b, sout, "Geometry", sout, "F"))


# --- for each geometry element ------------------------------------------------------

def foreach(b):
    return zone(b, "GeometryNodeForeachGeometryElementInput", "GeometryNodeForeachGeometryElementOutput")


@case("zs_foreach_points_generation")
def _(b):
    fin, fout = foreach(b)
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 3, "Size Y": 2, "Vertices X": 3, "Vertices Y": 2})
    b.link(grid, "Mesh", fin, "Geometry")
    pos = b.node("GeometryNodeInputPosition")
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    # Input item: Position evaluated on the zone input geometry, one value per element.
    fout.input_items.new("VECTOR", "Pos")
    b.link(pos, "Position", fin, "Pos")
    # Inside the zone: lift each cube by Index * 0.5.
    idx_z = math_node(b, "MULTIPLY", (fin, "Index"), 0.5)
    comb = b.node("ShaderNodeCombineXYZ")
    b.link(idx_z, "Value", comb, "Z")
    add = b.node("ShaderNodeVectorMath", operation="ADD")
    b.link(fin, "Pos", add, 0)
    b.link(comb, "Vector", add, 1)
    move = b.node("GeometryNodeTransform")
    b.link(cube, "Mesh", move, "Geometry")
    b.link(add, "Vector", move, "Translation")
    b.link(move, "Geometry", fout, "Generation_0")
    b.out(fout, "Generation_0")


@case("zs_foreach_points_main", check_attributes=["main"])
def _(b):
    fin, fout = foreach(b)
    ln = line(b, 4)
    b.link(ln, "Mesh", fin, "Geometry")
    fout.main_items.new("FLOAT", "Main")
    sq = math_node(b, "MULTIPLY", (fin, "Index"), (fin, "Index"))
    b.link(sq, "Value", fout, "Main")
    store = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT", inputs={"Name": "main"})
    b.link(fout, "Geometry", store, "Geometry")
    b.link(fout, "Main", store, "Value")
    b.out(offset_z(b, store, "Geometry", fout, "Main"))


@case("zs_foreach_faces_element")
def _(b):
    fin, fout = foreach(b)
    fout.domain = "FACE"
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 3, "Vertices Y": 3})
    b.link(grid, "Mesh", fin, "Geometry")
    ext = b.node("GeometryNodeExtrudeMesh", mode="FACES")
    b.link(fin, "Element", ext, "Mesh")
    hh = math_node(b, "MULTIPLY", (fin, "Index"), 0.25)
    b.link(hh, "Value", ext, "Offset Scale")
    b.link(ext, "Mesh", fout, "Generation_0")
    b.out(fout, "Generation_0")


@case("zs_foreach_faces_main", check_attributes=["fm"])
def _(b):
    fin, fout = foreach(b)
    fout.domain = "FACE"
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 4, "Vertices Y": 3})
    b.link(grid, "Mesh", fin, "Geometry")
    fout.main_items.new("FLOAT", "Area")
    area = b.node("GeometryNodeInputMeshFaceArea")
    stat = b.node("GeometryNodeAttributeStatistic", data_type="FLOAT", domain="FACE")
    b.link(fin, "Element", stat, "Geometry")
    b.link(area, "Area", stat, "Attribute")
    plus = math_node(b, "ADD", (stat, "Sum"), (fin, "Index"))
    b.link(plus, "Value", fout, "Area")
    store = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="FACE", inputs={"Name": "fm"})
    b.link(fout, "Geometry", store, "Geometry")
    b.link(fout, "Area", store, "Value")
    b.out(store)


@case("zs_foreach_edges_element")
def _(b):
    fin, fout = foreach(b)
    fout.domain = "EDGE"
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 1, "Size Y": 1, "Vertices X": 2, "Vertices Y": 3})
    b.link(grid, "Mesh", fin, "Geometry")
    m2c = b.node("GeometryNodeMeshToCurve")
    b.link(fin, "Element", m2c, "Mesh")
    rs = b.node("GeometryNodeResampleCurve", inputs={"Count": 3})
    b.link(m2c, "Curve", rs, "Curve")
    b.link(rs, "Curve", fout, "Generation_0")
    b.out(fout, "Generation_0")


@case("zs_foreach_selection")
def _(b):
    fin, fout = foreach(b)
    ln = line(b, 6)
    b.link(ln, "Mesh", fin, "Geometry")
    idx = b.node("GeometryNodeInputIndex")
    odd = math_node(b, "MODULO", (idx, "Index"), 2)
    b.link(odd, "Value", fin, "Selection")
    fout.main_items.new("FLOAT", "M")
    b.link(fin, "Index", fout, "M")
    pts = b.node("GeometryNodePoints", inputs={"Count": 1})
    comb = b.node("ShaderNodeCombineXYZ")
    b.link(fin, "Index", comb, "Y")
    setp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (pts, "Points"), "Position": (comb, "Vector")})
    b.link(setp, "Geometry", fout, "Generation_0")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(fout, "Generation_0", join, "Geometry")
    probe = math_node(b, "ADD", (fout, "M"), 10)
    b.link(offset_z(b, fout, "Geometry", probe, "Value"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_foreach_instances")
def _(b):
    fin, fout = foreach(b)
    fout.domain = "INSTANCE"
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 2, "Vertices Y": 2})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (grid, "Mesh"), "Instance": (cube, "Mesh")})
    b.link(iop, "Instances", fin, "Geometry")
    real = b.node("GeometryNodeRealizeInstances")
    b.link(fin, "Element", real, "Geometry")
    sc = b.node("GeometryNodeTransform")
    comb = b.node("ShaderNodeCombineXYZ", inputs={"X": 1, "Y": 1})
    b.link(fin, "Index", comb, "Z")
    b.link(real, "Geometry", sc, "Geometry")
    b.link(comb, "Vector", sc, "Scale")
    b.link(sc, "Geometry", fout, "Generation_0")
    b.out(fout, "Generation_0")


@case("zs_foreach_curves")
def _(b):
    fin, fout = foreach(b)
    fout.domain = "CURVE"
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5, "Radius": 1})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"Start": (0, 0, 0), "End": (0, 0, 2)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c2, "Curve", join, "Geometry")
    b.link(c1, "Curve", join, "Geometry")
    b.link(join, "Geometry", fin, "Geometry")
    c2m = b.node("GeometryNodeCurveToPoints", mode="EVALUATED")
    b.link(fin, "Element", c2m, "Curve")
    b.link(c2m, "Points", fout, "Generation_0")
    b.out(fout, "Generation_0")


# --- closures -------------------------------------------------------------------

def closure(b):
    return zone(b, "NodeClosureInput", "NodeClosureOutput")


@case("zs_closure_float")
def _(b):
    cin, cout = closure(b)
    cout.input_items.new("FLOAT", "X")
    cout.output_items.new("FLOAT", "Y")
    sq = math_node(b, "MULTIPLY", (cin, "X"), (cin, "X"))
    b.link(sq, "Value", cout, "Y")
    ev = b.node("NodeEvaluateClosure")
    ev.input_items.new("FLOAT", "X")
    ev.output_items.new("FLOAT", "Y")
    b.link(cout, "Closure", ev, "Closure")
    idx = b.node("GeometryNodeInputIndex")
    b.link(idx, "Index", ev, "X")
    ln = line(b, 5)
    b.out(offset_z(b, ln, "Mesh", ev, "Y"))


@case("zs_closure_geometry_capture")
def _(b):
    # The closure body uses a value from outside the zone.
    cin, cout = closure(b)
    cout.input_items.new("GEOMETRY", "Geo")
    cout.output_items.new("GEOMETRY", "Geo")
    outer = b.node("ShaderNodeValue")
    outer.outputs[0].default_value = 1.5
    comb = b.node("ShaderNodeCombineXYZ")
    b.link(outer, "Value", comb, "Y")
    move = b.node("GeometryNodeTransform")
    b.link(cin, "Geo", move, "Geometry")
    b.link(comb, "Vector", move, "Translation")
    b.link(move, "Geometry", cout, "Geo")
    ev = b.node("NodeEvaluateClosure")
    ev.input_items.new("GEOMETRY", "Geo")
    ev.output_items.new("GEOMETRY", "Geo")
    b.link(cout, "Closure", ev, "Closure")
    cube = b.node("GeometryNodeMeshCube")
    b.link(cube, "Mesh", ev, "Geo")
    b.out(ev, "Geo")


@case("zs_closure_through_group")
def _(b):
    inner = new_case_tree("zs_apply_closure")
    ib = Builder(inner)
    inner.interface.new_socket("Fn", in_out="INPUT", socket_type="NodeSocketClosure")
    ev = ib.node("NodeEvaluateClosure")
    ev.input_items.new("GEOMETRY", "Geometry")
    ev.output_items.new("GEOMETRY", "Geometry")
    ib.link(ib.input, "Fn", ev, "Closure")
    ib.link(ib.input, "Geometry", ev, "Geometry")
    ib.out(ev, "Geometry")

    cin, cout = closure(b)
    cout.input_items.new("GEOMETRY", "Geometry")
    cout.output_items.new("GEOMETRY", "Geometry")
    sub = b.node("GeometryNodeSubdivideMesh", inputs={"Level": 1})
    b.link(cin, "Geometry", sub, "Mesh")
    b.link(sub, "Mesh", cout, "Geometry")
    group = b.node("GeometryNodeGroup")
    group.node_tree = inner
    b.link(cout, "Closure", group, "Fn")
    grid = b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 3, "Vertices Y": 3})
    b.link(grid, "Mesh", group, "Geometry")
    b.out(group, "Geometry")


@case("zs_closure_unlinked")
def _(b):
    # Evaluate Closure without a closure outputs default values.
    ev = b.node("NodeEvaluateClosure")
    ev.input_items.new("GEOMETRY", "Geometry")
    ev.output_items.new("GEOMETRY", "Geometry")
    cube = b.node("GeometryNodeMeshCube")
    b.link(cube, "Mesh", ev, "Geometry")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(ev, "Geometry", join, "Geometry")
    ln = line(b, 3)
    b.link(ln, "Mesh", join, "Geometry")
    b.out(join)


# --- bundles --------------------------------------------------------------------

@case("zs_bundle_combine_separate")
def _(b):
    comb = b.node("NodeCombineBundle")
    comb.bundle_items.new("GEOMETRY", "Geo")
    comb.bundle_items.new("FLOAT", "Height")
    cube = b.node("GeometryNodeMeshCube")
    b.link(cube, "Mesh", comb, "Geo")
    find_socket(comb.inputs, "Height").default_value = 1.25
    sep = b.node("NodeSeparateBundle")
    sep.bundle_items.new("FLOAT", "Height")
    sep.bundle_items.new("GEOMETRY", "Geo")
    b.link(comb, "Bundle", sep, "Bundle")
    b.out(offset_z(b, sep, "Geo", sep, "Height"))


@case("zs_bundle_store_get")
def _(b):
    comb = b.node("NodeCombineBundle")
    comb.bundle_items.new("FLOAT", "A")
    find_socket(comb.inputs, "A").default_value = 2.0
    store = b.node("NodeStoreBundleItem", socket_type="FLOAT", inputs={"Path": "B"})
    find_socket(store.inputs, "Item").default_value = 0.75
    b.link(comb, "Bundle", store, "Bundle")
    get_a = b.node("NodeGetBundleItem", socket_type="FLOAT", inputs={"Path": "A"})
    get_b = b.node("NodeGetBundleItem", socket_type="FLOAT", inputs={"Path": "B"})
    get_c = b.node("NodeGetBundleItem", socket_type="FLOAT", inputs={"Path": "C"})
    for g in (get_a, get_b, get_c):
        b.link(store, "Bundle", g, "Bundle")
    vec = b.node("ShaderNodeCombineXYZ")
    b.link(get_a, "Item", vec, "X")
    b.link(get_b, "Item", vec, "Y")
    sw = b.node("GeometryNodeSwitch", input_type="FLOAT", inputs={"False": 5.0, "True": 7.0})
    b.link(get_c, "Exists", sw, "Switch")
    b.link(sw, "Output", vec, "Z")
    ln = line(b, 3)
    b.out(offset_vec(b, ln, "Mesh", vec, "Vector"))


@case("zs_bundle_join")
def _(b):
    b1 = b.node("NodeCombineBundle")
    b1.bundle_items.new("FLOAT", "A")
    find_socket(b1.inputs, "A").default_value = 1.0
    b2 = b.node("NodeCombineBundle")
    b2.bundle_items.new("FLOAT", "B")
    find_socket(b2.inputs, "B").default_value = 3.0
    join = b.node("NodeJoinBundle")
    b.link(b1, "Bundle", join, "Bundle")
    b.link(b2, "Bundle", join, "Bundle")
    sep = b.node("NodeSeparateBundle")
    sep.bundle_items.new("FLOAT", "A")
    sep.bundle_items.new("FLOAT", "B")
    b.link(join, "Bundle", sep, "Bundle")
    vec = b.node("ShaderNodeCombineXYZ")
    b.link(sep, "A", vec, "X")
    b.link(sep, "B", vec, "Z")
    ln = line(b, 2)
    b.out(offset_vec(b, ln, "Mesh", vec, "Vector"))


@case("zs_bundle_field_item")
def _(b):
    comb = b.node("NodeCombineBundle")
    comb.bundle_items.new("FLOAT", "F")
    idx = b.node("GeometryNodeInputIndex")
    sq = math_node(b, "MULTIPLY", (idx, "Index"), (idx, "Index"))
    b.link(sq, "Value", comb, "F")
    sep = b.node("NodeSeparateBundle")
    sep.bundle_items.new("FLOAT", "F")
    b.link(comb, "Bundle", sep, "Bundle")
    ln = line(b, 4)
    b.out(offset_z(b, ln, "Mesh", sep, "F"))


@case("zs_geometry_bundle")
def _(b):
    # Geometry bundles are experimental in Blender 5.1; enable them for this case.
    bpy.context.preferences.experimental.use_geometry_bundle = True
    comb = b.node("NodeCombineBundle")
    comb.bundle_items.new("FLOAT", "H")
    find_socket(comb.inputs, "H").default_value = 2.0
    cube = b.node("GeometryNodeMeshCube")
    setb = b.node("GeometryNodeSetGeometryBundle")
    b.link(cube, "Mesh", setb, "Geometry")
    b.link(comb, "Bundle", setb, "Bundle")
    getb = b.node("GeometryNodeGetGeometryBundle")
    b.link(setb, "Geometry", getb, "Geometry")
    sep = b.node("NodeSeparateBundle")
    sep.bundle_items.new("FLOAT", "H")
    b.link(getb, "Bundle", sep, "Bundle")
    b.out(offset_z(b, getb, "Geometry", sep, "H"))


# --- utility nodes --------------------------------------------------------------

@case("zs_bake_passthrough")
def _(b):
    bake = b.node("GeometryNodeBake")
    bake.bake_items.new("GEOMETRY", "Geometry")
    bake.bake_items.new("FLOAT", "V")
    cube = b.node("GeometryNodeMeshCube")
    b.link(cube, "Mesh", bake, "Geometry")
    find_socket(bake.inputs, "V").default_value = 0.5
    b.out(offset_z(b, bake, "Geometry", bake, "V"))


@case("zs_viewer_passthrough")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    viewer = b.node("GeometryNodeViewer")
    b.link(cube, "Mesh", viewer, 0)
    b.out(cube, "Mesh")


@case("zs_warning")
def _(b):
    warn = b.node("GeometryNodeWarning", inputs={"Show": True, "Message": "hi"})
    sw = b.node("GeometryNodeSwitch", input_type="FLOAT", inputs={"False": 0.0, "True": 2.0})
    b.link(warn, "Show", sw, "Switch")
    ln = line(b, 3)
    b.out(offset_z(b, ln, "Mesh", sw, "Output"))


@case("zs_enable_output_on")
def _(b):
    en = b.node("NodeEnableOutput", data_type="FLOAT", inputs={"Enable": True})
    find_socket(en.inputs, "Value").default_value = 1.5
    ln = line(b, 3)
    b.out(offset_z(b, ln, "Mesh", en, "Value"))


@case("zs_enable_output_off_geometry")
def _(b):
    en = b.node("NodeEnableOutput", data_type="GEOMETRY", inputs={"Enable": False})
    cube = b.node("GeometryNodeMeshCube")
    b.link(cube, "Mesh", en, "Value")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(en, "Value", join, "Geometry")
    ln = line(b, 3)
    b.link(ln, "Mesh", join, "Geometry")
    b.out(join)


def _menu_case(data_type, values, pick, setter):
    def build(b):
        ms = b.node("GeometryNodeMenuSwitch", data_type=data_type)
        ms.enum_items.new("C")
        find_socket(ms.inputs, "Menu").default_value = pick
        for ident, value in zip(("Item_0", "Item_1", "Item_2"), values):
            find_socket(ms.inputs, ident).default_value = value
        setter(b, ms)
    return build


def _menu_float(b, ms):
    ln = line(b, 3)
    b.out(offset_z(b, ln, "Mesh", ms, "Output"))


def _menu_vec(b, ms):
    ln = line(b, 3)
    b.out(offset_vec(b, ln, "Mesh", ms, "Output"))


def _menu_bool(b, ms):
    ln = line(b, 4)
    b.out(b.node("GeometryNodeDeleteGeometry", inputs={"Geometry": (ln, "Mesh"), "Selection": (ms, "Output")}))


case("zs_menu_float")(_menu_case("FLOAT", (1.0, 2.0, 3.0), "B", _menu_float))
case("zs_menu_int")(_menu_case("INT", (4, 5, 6), "C", _menu_float))
case("zs_menu_vector")(_menu_case("VECTOR", ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "C", _menu_vec))
case("zs_menu_bool")(_menu_case("BOOLEAN", (False, True, False), "B", _menu_bool))
case("zs_menu_rotation")(_menu_case("ROTATION", ((0, 0, 0), (0, 0, 1.0), (1, 0, 0)), "B", _menu_vec))


@case("zs_menu_geometry")
def _(b):
    ms = b.node("GeometryNodeMenuSwitch", data_type="GEOMETRY")
    ms.enum_items.new("C")
    find_socket(ms.inputs, "Menu").default_value = "B"
    b.link(b.node("GeometryNodeMeshCube"), "Mesh", ms, "Item_0")
    b.link(line(b, 4), "Mesh", ms, "Item_1")
    b.link(b.node("GeometryNodeMeshIcoSphere"), "Mesh", ms, "Item_2")
    b.out(ms, "Output")


@case("zs_menu_field")
def _(b):
    ms = b.node("GeometryNodeMenuSwitch", data_type="FLOAT")
    find_socket(ms.inputs, "Menu").default_value = "A"
    idx = b.node("GeometryNodeInputIndex")
    b.link(idx, "Index", ms, "Item_0")
    ln = line(b, 4)
    b.out(offset_z(b, ln, "Mesh", ms, "Output"))


@case("zs_menu_from_group_input")
def _(b):
    inner = new_case_tree("zs_menu_inner")
    ib = Builder(inner)
    inner.interface.new_socket("Mode", in_out="INPUT", socket_type="NodeSocketMenu")
    ms = ib.node("GeometryNodeMenuSwitch", data_type="GEOMETRY")
    ms.enum_items.new("C")
    ib.link(ib.input, "Mode", ms, "Menu")
    ib.link(ib.node("GeometryNodeMeshCube"), "Mesh", ms, "Item_0")
    ib.link(line(ib, 4), "Mesh", ms, "Item_1")
    ib.link(ib.node("GeometryNodeMeshIcoSphere"), "Mesh", ms, "Item_2")
    ib.out(ms, "Output")
    group = b.node("GeometryNodeGroup")
    group.node_tree = inner
    find_socket(group.inputs, "Mode").default_value = "C"
    b.out(group, "Geometry")


@case("zs_menu_selection_outputs")
def _(b):
    ms = b.node("GeometryNodeMenuSwitch", data_type="FLOAT")
    find_socket(ms.inputs, "Menu").default_value = "B"
    vec = b.node("ShaderNodeCombineXYZ")
    b.link(ms, "Item_0", vec, "X")
    b.link(ms, "Item_1", vec, "Y")
    ln = line(b, 2)
    b.out(offset_vec(b, ln, "Mesh", vec, "Vector"))


# --- node groups -------------------------------------------------------------------

def _offset_group(name):
    tree = new_case_tree(name)
    tb = Builder(tree)
    sock = tree.interface.new_socket("Height", in_out="INPUT", socket_type="NodeSocketFloat")
    sock.default_value = 0.75
    comb = tb.node("ShaderNodeCombineXYZ")
    tb.link(tb.input, "Height", comb, "Z")
    setp = tb.node("GeometryNodeSetPosition")
    tb.link(tb.input, "Geometry", setp, "Geometry")
    tb.link(comb, "Vector", setp, "Offset")
    tb.out(setp)
    return tree


@case("zs_group_nested_twice")
def _(b):
    leaf = _offset_group("zs_leaf")
    mid = new_case_tree("zs_mid")
    mb = Builder(mid)
    mid.interface.new_socket("Amount", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    g1 = mb.node("GeometryNodeGroup")
    g1.node_tree = leaf
    mb.link(mb.input, "Geometry", g1, "Geometry")
    mb.link(mb.input, "Amount", g1, "Height")
    g2 = mb.node("GeometryNodeGroup")
    g2.node_tree = leaf
    mb.link(g1, "Geometry", g2, "Geometry")
    mb.out(g2, "Geometry")
    group = b.node("GeometryNodeGroup")
    group.node_tree = mid
    b.link(b.node("GeometryNodeMeshCube"), "Mesh", group, "Geometry")
    find_socket(group.inputs, "Amount").default_value = 2.0
    b.out(group, "Geometry")


@case("zs_group_implicit_position")
def _(b):
    tree = new_case_tree("zs_implicit")
    tb = Builder(tree)
    sock = tree.interface.new_socket("Vec", in_out="INPUT", socket_type="NodeSocketVector")
    sock.default_input = "POSITION"
    sock.hide_value = True
    idx_sock = tree.interface.new_socket("Idx", in_out="INPUT", socket_type="NodeSocketInt")
    idx_sock.default_input = "INDEX"
    idx_sock.hide_value = True
    scale = tb.node("ShaderNodeVectorMath", operation="SCALE")
    tb.link(tb.input, "Vec", scale, 0)
    mul = math_node(tb, "MULTIPLY", None, 0.1)
    tb.link(tb.input, "Idx", mul, 0)
    tb.link(mul, "Value", scale, "Scale")
    setp = tb.node("GeometryNodeSetPosition")
    tb.link(tb.input, "Geometry", setp, "Geometry")
    tb.link(scale, "Vector", setp, "Offset")
    tb.out(setp)
    group = b.node("GeometryNodeGroup")
    group.node_tree = tree
    b.link(b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 3, "Vertices Y": 3}), "Mesh", group, "Geometry")
    b.out(group, "Geometry")


@case("zs_group_defaults_vs_linked")
def _(b):
    leaf = _offset_group("zs_leaf_defaults")
    g_default = b.node("GeometryNodeGroup")
    g_default.node_tree = leaf
    b.link(line(b, 2), "Mesh", g_default, "Geometry")
    g_value = b.node("GeometryNodeGroup")
    g_value.node_tree = leaf
    b.link(line(b, 2, (0, 1, 0)), "Mesh", g_value, "Geometry")
    find_socket(g_value.inputs, "Height").default_value = -2.0
    g_linked = b.node("GeometryNodeGroup")
    g_linked.node_tree = leaf
    b.link(line(b, 3, (0, 0.5, 0)), "Mesh", g_linked, "Geometry")
    idx = b.node("GeometryNodeInputIndex")
    b.link(idx, "Index", g_linked, "Height")
    join = b.node("GeometryNodeJoinGeometry")
    for g in (g_default, g_value, g_linked):
        b.link(g, "Geometry", join, "Geometry")
    b.out(join)


@case("zs_group_multi_outputs")
def _(b):
    tree = new_case_tree("zs_multi_out")
    tb = Builder(tree)
    tree.interface.new_socket("Moved", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Count", in_out="OUTPUT", socket_type="NodeSocketInt")
    tree.interface.new_socket("Field", in_out="OUTPUT", socket_type="NodeSocketFloat")
    move = tb.node("GeometryNodeTransform", inputs={"Translation": (0, 0, 3)})
    tb.link(tb.input, "Geometry", move, "Geometry")
    tb.link(move, "Geometry", tb.output, "Moved")
    dsize = tb.node("GeometryNodeAttributeDomainSize", component="MESH")
    tb.link(tb.input, "Geometry", dsize, "Geometry")
    tb.link(dsize, "Point Count", tb.output, "Count")
    idx = tb.node("GeometryNodeInputIndex")
    neg = math_node(tb, "MULTIPLY", (idx, "Index"), -1.0)
    tb.link(neg, "Value", tb.output, "Field")
    tb.link(tb.input, "Geometry", tb.output, "Geometry")
    group = b.node("GeometryNodeGroup")
    group.node_tree = tree
    b.link(line(b, 4), "Mesh", group, "Geometry")
    comb = b.node("ShaderNodeCombineXYZ")
    b.link(group, "Count", comb, "X")
    b.link(group, "Field", comb, "Y")
    setp = offset_vec(b, group, "Geometry", comb, "Vector")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(setp, "Geometry", join, "Geometry")
    b.link(group, "Moved", join, "Geometry")
    b.out(join)


@case("zs_group_unlinked_output")
def _(b):
    tree = new_case_tree("zs_unlinked_out")
    tb = Builder(tree)
    out = tree.interface.new_socket("Val", in_out="OUTPUT", socket_type="NodeSocketFloat")
    out.default_value = 4.0
    tb.link(tb.input, "Geometry", tb.output, "Geometry")
    group = b.node("GeometryNodeGroup")
    group.node_tree = tree
    b.link(line(b, 2), "Mesh", group, "Geometry")
    b.out(offset_z(b, group, "Geometry", group, "Val"))


@case("zs_reroute_and_frame")
def _(b):
    frame = b.nodes.new("NodeFrame")
    cube = b.node("GeometryNodeMeshCube")
    cube.parent = frame
    r1 = b.nodes.new("NodeReroute")
    r2 = b.nodes.new("NodeReroute")
    b.links.new(cube.outputs["Mesh"], r1.inputs[0])
    b.links.new(r1.outputs[0], r2.inputs[0])
    val = b.node("ShaderNodeValue")
    val.outputs[0].default_value = 0.7
    r3 = b.nodes.new("NodeReroute")
    b.links.new(val.outputs[0], r3.inputs[0])
    comb = b.node("ShaderNodeCombineXYZ")
    b.links.new(r3.outputs[0], comb.inputs["Z"])
    setp = b.node("GeometryNodeSetPosition")
    b.links.new(r2.outputs[0], setp.inputs["Geometry"])
    b.link(comb, "Vector", setp, "Offset")
    b.out(setp)


@case("zs_mute_set_position")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    setp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (cube, "Mesh"), "Offset": (0, 0, 5)})
    setp.mute = True
    b.out(setp)


@case("zs_mute_join")
def _(b):
    join = b.node("GeometryNodeJoinGeometry")
    b.link(line(b, 3), "Mesh", join, "Geometry")
    b.link(b.node("GeometryNodeMeshCube"), "Mesh", join, "Geometry")
    b.link(b.node("GeometryNodeMeshIcoSphere"), "Mesh", join, "Geometry")
    join.mute = True
    b.out(join)


@case("zs_mute_math_field")
def _(b):
    idx = b.node("GeometryNodeInputIndex")
    m = math_node(b, "MULTIPLY", (idx, "Index"), 10.0)
    m.mute = True
    ln = line(b, 4)
    b.out(offset_z(b, ln, "Mesh", m, "Value"))


@case("zs_mute_type_priority")
def _(b):
    # Muted Combine XYZ: vector output is fed from the first linked float input.
    val = b.node("ShaderNodeValue")
    val.outputs[0].default_value = 0.6
    comb = b.node("ShaderNodeCombineXYZ", inputs={"X": 9.0})
    b.link(val, "Value", comb, "Y")
    comb.mute = True
    ln = line(b, 3)
    b.out(offset_vec(b, ln, "Mesh", comb, "Vector"))


@case("zs_mute_no_matching_input")
def _(b):
    # Muted Mesh Line has no inputs of geometry type: output is empty.
    ln = line(b, 3)
    ln.mute = True
    join = b.node("GeometryNodeJoinGeometry")
    b.link(ln, "Mesh", join, "Geometry")
    b.link(b.node("GeometryNodeMeshCube"), "Mesh", join, "Geometry")
    b.out(join)


@case("zs_mute_group_node")
def _(b):
    leaf = _offset_group("zs_leaf_muted")
    group = b.node("GeometryNodeGroup")
    group.node_tree = leaf
    b.link(b.node("GeometryNodeMeshCube"), "Mesh", group, "Geometry")
    group.mute = True
    b.out(group, "Geometry")


# --- scene inputs ---------------------------------------------------------------------

@case("zs_object_info_original")
def _(b):
    obj = make_mesh_object("zs_target", *TRI, location=(1, 2, 3), rotation=(0.3, 0.2, 0.9), scale=(1, 2, 0.5))
    info = b.node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    find_socket(info.inputs, "Object").default_value = obj
    join = b.node("GeometryNodeJoinGeometry")
    b.link(info, "Geometry", join, "Geometry")
    probe = line(b, 2)
    rot = b.node("FunctionNodeRotationToEuler")
    b.link(info, "Rotation", rot, "Rotation")
    add = b.node("ShaderNodeVectorMath", operation="ADD")
    b.link(info, "Location", add, 0)
    b.link(rot, "Euler", add, 1)
    add2 = b.node("ShaderNodeVectorMath", operation="ADD")
    b.link(add, "Vector", add2, 0)
    b.link(info, "Scale", add2, 1)
    b.link(offset_vec(b, probe, "Mesh", add2, "Vector"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_object_info_relative")
def _(b):
    self_object(b).location = (0.5, 0, -1)
    self_object(b).rotation_euler = (0, 0, 0.5)
    obj = make_mesh_object("zs_target_rel", *QUAD, location=(2, 0, 1), rotation=(0, 0.4, 0), scale=(2, 1, 1))
    info = b.node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    find_socket(info.inputs, "Object").default_value = obj
    join = b.node("GeometryNodeJoinGeometry")
    b.link(info, "Geometry", join, "Geometry")
    probe = line(b, 2)
    b.link(offset_vec(b, probe, "Mesh", info, "Location"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_object_info_instance")
def _(b):
    obj = make_mesh_object("zs_target_inst", *QUAD, location=(3, 0, 0), scale=(0.5, 0.5, 0.5))
    info = b.node("GeometryNodeObjectInfo", transform_space="RELATIVE", inputs={"As Instance": True})
    find_socket(info.inputs, "Object").default_value = obj
    real = b.node("GeometryNodeRealizeInstances")
    b.link(info, "Geometry", real, "Geometry")
    b.out(real)


@case("zs_object_info_instance_unrealized")
def _(b):
    obj = make_mesh_object("zs_target_inst2", *QUAD, location=(3, 0, 0))
    info = b.node("GeometryNodeObjectInfo", transform_space="ORIGINAL", inputs={"As Instance": True})
    find_socket(info.inputs, "Object").default_value = obj
    b.out(info, "Geometry")


@case("zs_object_info_none")
def _(b):
    info = b.node("GeometryNodeObjectInfo")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(info, "Geometry", join, "Geometry")
    b.link(offset_vec(b, line(b, 2), "Mesh", info, "Scale"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_self_object")
def _(b):
    self_object(b).location = (1, -2, 0.5)
    selfo = b.node("GeometryNodeSelfObject")
    info = b.node("GeometryNodeObjectInfo")
    b.link(selfo, "Self Object", info, "Object")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(info, "Geometry", join, "Geometry")  # self geometry is not accessible: empty
    b.link(offset_vec(b, line(b, 2), "Mesh", info, "Location"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_collection_info")
def _(b):
    coll = bpy.data.collections.new("zs_coll")
    bpy.context.scene.collection.children.link(coll)
    coll.instance_offset = (0.5, 0, 0)
    make_mesh_object("zs_b_obj", *QUAD, location=(2, 0, 0), collection=coll)
    make_mesh_object("zs_a_obj", *TRI, location=(-1, 1, 0), rotation=(0, 0, 0.7), collection=coll)
    ci = b.node("GeometryNodeCollectionInfo", transform_space="ORIGINAL")
    find_socket(ci.inputs, "Collection").default_value = coll
    real = b.node("GeometryNodeRealizeInstances")
    b.link(ci, "Instances", real, "Geometry")
    b.out(real)


@case("zs_collection_info_separate")
def _(b):
    coll = bpy.data.collections.new("zs_coll_sep")
    bpy.context.scene.collection.children.link(coll)
    make_mesh_object("zs_b_sep", *QUAD, location=(2, 0, 0), collection=coll)
    make_mesh_object("zs_a_sep", *TRI, location=(-1, 1, 0), collection=coll)
    ci = b.node("GeometryNodeCollectionInfo", transform_space="ORIGINAL", inputs={"Separate Children": True})
    find_socket(ci.inputs, "Collection").default_value = coll
    b.out(ci, "Instances")


@case("zs_collection_info_separate_realized")
def _(b):
    self_object(b).location = (0, 0, 1)
    coll = bpy.data.collections.new("zs_coll_sepr")
    bpy.context.scene.collection.children.link(coll)
    make_mesh_object("zs_b_sepr", *QUAD, location=(2, 0, 0), collection=coll)
    make_mesh_object("zs_a_sepr", *TRI, location=(-1, 1, 0), collection=coll)
    ci = b.node("GeometryNodeCollectionInfo", transform_space="RELATIVE", inputs={"Separate Children": True})
    find_socket(ci.inputs, "Collection").default_value = coll
    # Offset each instance by its index so the realized order is visible.
    idx = b.node("GeometryNodeInputIndex")
    comb = b.node("ShaderNodeCombineXYZ")
    b.link(idx, "Index", comb, "Y")
    tr = b.node("GeometryNodeTranslateInstances")
    b.link(ci, "Instances", tr, "Instances")
    b.link(comb, "Vector", tr, "Translation")
    real = b.node("GeometryNodeRealizeInstances")
    b.link(tr, "Instances", real, "Geometry")
    b.out(real)


@case("zs_collection_info_reset_children")
def _(b):
    coll = bpy.data.collections.new("zs_coll_reset")
    bpy.context.scene.collection.children.link(coll)
    make_mesh_object("zs_b_reset", *QUAD, location=(2, 0, 0), collection=coll)
    make_mesh_object("zs_a_reset", *TRI, location=(-1, 1, 0), collection=coll)
    ci = b.node("GeometryNodeCollectionInfo", inputs={"Separate Children": True, "Reset Children": True})
    find_socket(ci.inputs, "Collection").default_value = coll
    real = b.node("GeometryNodeRealizeInstances")
    b.link(ci, "Instances", real, "Geometry")
    b.out(real)


def _make_camera(name="zs_cam", location=(4, -3, 2), ortho=False):
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = 35
    cam_data.shift_x = 0.1
    cam_data.clip_start = 0.5
    cam_data.clip_end = 80
    cam_data.dof.focus_distance = 7
    if ortho:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = 5
    cam = bpy.data.objects.new(name, cam_data)
    cam.location = location
    cam.rotation_euler = (1.1, 0, 0.8)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


@case("zs_active_camera")
def _(b):
    _make_camera()
    act = b.node("GeometryNodeInputActiveCamera")
    info = b.node("GeometryNodeObjectInfo")
    b.link(act, "Active Camera", info, "Object")
    b.out(offset_vec(b, line(b, 2), "Mesh", info, "Location"))


@case("zs_camera_info")
def _(b):
    _make_camera()
    act = b.node("GeometryNodeInputActiveCamera")
    ci = b.node("GeometryNodeCameraInfo")
    b.link(act, "Active Camera", ci, "Camera")
    v1 = b.node("ShaderNodeCombineXYZ")
    b.link(ci, "Focal Length", v1, "X")
    b.link(ci, "Clip Start", v1, "Y")
    b.link(ci, "Focus Distance", v1, "Z")
    v2 = b.node("ShaderNodeCombineXYZ")
    b.link(ci, "Clip End", v2, "X")
    b.link(ci, "Orthographic Scale", v2, "Y")
    b.link(ci, "Is Orthographic", v2, "Z")
    add = b.node("ShaderNodeVectorMath", operation="ADD")
    b.link(v1, "Vector", add, 0)
    b.link(ci, "Sensor", add, 1)
    add2 = b.node("ShaderNodeVectorMath", operation="ADD")
    b.link(add, "Vector", add2, 0)
    b.link(ci, "Shift", add2, 1)
    p1 = offset_vec(b, line(b, 2), "Mesh", add2, "Vector")
    p2 = offset_vec(b, line(b, 2, (0, 1, 0)), "Mesh", v2, "Vector")
    # Projection matrix applied to a point.
    tp = b.node("FunctionNodeTransformPoint", inputs={"Vector": (0.3, 0.2, -5)})
    b.link(ci, "Projection Matrix", tp, "Transform")
    p3 = offset_vec(b, line(b, 2, (0, 0, 1)), "Mesh", tp, "Vector")
    join = b.node("GeometryNodeJoinGeometry")
    for p in (p1, p2, p3):
        b.link(p, "Geometry", join, "Geometry")
    b.out(join)


@case("zs_camera_info_ortho")
def _(b):
    _make_camera("zs_cam_o", ortho=True)
    act = b.node("GeometryNodeInputActiveCamera")
    ci = b.node("GeometryNodeCameraInfo")
    b.link(act, "Active Camera", ci, "Camera")
    v2 = b.node("ShaderNodeCombineXYZ")
    b.link(ci, "Orthographic Scale", v2, "Y")
    b.link(ci, "Is Orthographic", v2, "Z")
    tp = b.node("FunctionNodeTransformPoint", inputs={"Vector": (0.3, 0.2, -5)})
    b.link(ci, "Projection Matrix", tp, "Transform")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(offset_vec(b, line(b, 2, (0, 1, 0)), "Mesh", v2, "Vector"), "Geometry", join, "Geometry")
    b.link(offset_vec(b, line(b, 2, (0, 0, 1)), "Mesh", tp, "Vector"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_no_active_camera")
def _(b):
    act = b.node("GeometryNodeInputActiveCamera")
    info = b.node("GeometryNodeObjectInfo")
    b.link(act, "Active Camera", info, "Object")
    b.out(offset_vec(b, line(b, 2), "Mesh", info, "Scale"))


@case("zs_scene_time")
def _(b):
    st = b.node("GeometryNodeInputSceneTime")
    v = b.node("ShaderNodeCombineXYZ")
    b.link(st, "Seconds", v, "X")
    b.link(st, "Frame", v, "Y")
    b.out(offset_vec(b, line(b, 2), "Mesh", v, "Vector"))


@case("zs_scene_time_frame_7")
def _(b):
    bpy.context.scene.frame_set(7)
    st = b.node("GeometryNodeInputSceneTime")
    v = b.node("ShaderNodeCombineXYZ")
    b.link(st, "Seconds", v, "X")
    b.link(st, "Frame", v, "Y")
    b.out(offset_vec(b, line(b, 2), "Mesh", v, "Vector"))


@case("zs_is_viewport")
def _(b):
    iv = b.node("GeometryNodeIsViewport")
    sw = b.node("GeometryNodeSwitch", input_type="FLOAT", inputs={"False": 1.0, "True": 3.0})
    b.link(iv, "Is Viewport", sw, "Switch")
    b.out(offset_z(b, line(b, 2), "Mesh", sw, "Output"))


@case("zs_bone_info")
def _(b):
    arm_data = bpy.data.armatures.new("zs_arm")
    arm = bpy.data.objects.new("zs_arm", arm_data)
    arm.location = (1, 0, 0)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    bone = arm_data.edit_bones.new("Bone")
    bone.head = (0, 0, 0)
    bone.tail = (0, 0, 2)
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.pose.bones["Bone"].rotation_mode = "XYZ"
    arm.pose.bones["Bone"].rotation_euler = (0.5, 0, 0)
    arm.pose.bones["Bone"].location = (0, 0.3, 0)
    bi = b.node("GeometryNodeBoneInfo", inputs={"Bone Name": "Bone"})
    find_socket(bi.inputs, "Armature").default_value = arm
    join = b.node("GeometryNodeJoinGeometry")
    for i, socket in enumerate(("Pose", "Local Pose", "Transform Pose", "Rest Pose")):
        tp = b.node("FunctionNodeTransformPoint", inputs={"Vector": (0.2, 0.5, 1.0)})
        b.link(bi, socket, tp, "Transform")
        b.link(offset_vec(b, line(b, 2, (0, 0, i + 1)), "Mesh", tp, "Vector"), "Geometry", join, "Geometry")
    b.link(offset_z(b, line(b, 2, (1, 1, 0)), "Mesh", bi, "Rest Length"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_named_layer_selection_mesh")
def _(b):
    sel = b.node("GeometryNodeInputNamedLayerSelection", inputs={"Name": "Layer"})
    ln = line(b, 4)
    b.out(b.node("GeometryNodeDeleteGeometry", inputs={"Geometry": (ln, "Mesh"), "Selection": (sel, "Selection")}))


# --- images, imports, text, grease pencil, tools, gizmos ----------------------------

@case("zs_image_texture_none")
def _(b):
    tex = b.node("GeometryNodeImageTexture")
    pos = b.node("GeometryNodeInputPosition")
    b.link(pos, "Position", tex, "Vector")
    add = b.node("ShaderNodeVectorMath", operation="ADD")
    b.link(tex, "Color", add, 0)
    comb = b.node("ShaderNodeCombineXYZ")
    b.link(tex, "Alpha", comb, "Z")
    b.link(comb, "Vector", add, 1)
    b.out(offset_vec(b, line(b, 3), "Mesh", add, "Vector"))


@case("zs_image_info_none")
def _(b):
    info = b.node("GeometryNodeImageInfo")
    v = b.node("ShaderNodeCombineXYZ")
    b.link(info, "Width", v, "X")
    b.link(info, "Frame Count", v, "Y")
    b.link(info, "FPS", v, "Z")
    b.out(offset_vec(b, line(b, 2), "Mesh", v, "Vector"))


@case("zs_import_empty_paths")
def _(b):
    join = b.node("GeometryNodeJoinGeometry")
    for idname in ("GeometryNodeImportOBJ", "GeometryNodeImportPLY", "GeometryNodeImportSTL",
                   "GeometryNodeImportCSV", "GeometryNodeImportVDB"):
        node = b.node(idname)
        b.link(node, 0, join, "Geometry")
    b.link(line(b, 2), "Mesh", join, "Geometry")
    b.out(join)


@case("zs_string_to_curves_empty")
def _(b):
    s2c = b.node("GeometryNodeStringToCurves", inputs={"String": ""})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(s2c, "Curve Instances", join, "Geometry")
    b.link(line(b, 2), "Mesh", join, "Geometry")
    b.out(join)


@case("zs_grease_pencil_roundtrip")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    line_c = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(line_c, "Curve", join, "Geometry")
    b.link(circle, "Curve", join, "Geometry")
    to_gp = b.node("GeometryNodeCurvesToGreasePencil", inputs={"Instances as Layers": False})
    b.link(join, "Geometry", to_gp, "Curves")
    color = b.node("GeometryNodeSetGreasePencilColor")
    b.link(to_gp, "Grease Pencil", color, "Grease Pencil")
    soft = b.node("GeometryNodeSetGreasePencilSoftness")
    b.link(color, "Grease Pencil", soft, "Grease Pencil")
    depth = b.node("GeometryNodeSetGreasePencilDepth")
    b.link(soft, "Grease Pencil", depth, "Grease Pencil")
    merge = b.node("GeometryNodeMergeLayers")
    b.link(depth, "Grease Pencil", merge, "Grease Pencil")
    back = b.node("GeometryNodeGreasePencilToCurves")
    b.link(merge, "Grease Pencil", back, "Grease Pencil")
    b.out(back)


@case("zs_grease_pencil_layers_as_instances")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    cube = b.node("GeometryNodeMeshCube")
    g2i = b.node("GeometryNodeGeometryToInstance")
    b.link(circle, "Curve", g2i, "Geometry")
    b.link(b.node("GeometryNodeCurvePrimitiveLine"), "Curve", g2i, "Geometry")
    to_gp = b.node("GeometryNodeCurvesToGreasePencil", inputs={"Instances as Layers": True})
    b.link(g2i, "Instances", to_gp, "Curves")
    back = b.node("GeometryNodeGreasePencilToCurves", inputs={"Layers as Instances": True})
    b.link(to_gp, "Grease Pencil", back, "Grease Pencil")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(back, "Curves", join, "Geometry")
    b.link(to_gp, "Grease Pencil", join, "Geometry")
    b.link(cube, "Mesh", join, "Geometry")
    b.out(join)


@case("zs_grease_pencil_only")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    to_gp = b.node("GeometryNodeCurvesToGreasePencil", inputs={"Instances as Layers": False})
    b.link(circle, "Curve", to_gp, "Curves")
    b.out(to_gp)


@case("zs_tool_nodes_modifier_context")
def _(b):
    # Tool-only nodes in a modifier output their default values.
    cursor = b.node("GeometryNodeTool3DCursor")
    face_set = b.node("GeometryNodeToolFaceSet")
    active = b.node("GeometryNodeToolActiveElement")
    sel = b.node("GeometryNodeToolSelection")
    mouse = b.node("GeometryNodeToolMousePosition")
    vt = b.node("GeometryNodeViewportTransform")
    v = b.node("ShaderNodeCombineXYZ")
    b.link(face_set, "Face Set", v, "X")
    b.link(active, "Index", v, "Y")
    b.link(sel, "Float", v, "Z")
    add = b.node("ShaderNodeVectorMath", operation="ADD")
    b.link(cursor, "Location", add, 0)
    b.link(v, "Vector", add, 1)
    v2 = b.node("ShaderNodeCombineXYZ")
    b.link(mouse, "Mouse X", v2, "X")
    b.link(mouse, "Region Width", v2, "Y")
    b.link(vt, "Is Orthographic", v2, "Z")
    add2 = b.node("ShaderNodeVectorMath", operation="ADD")
    b.link(add, "Vector", add2, 0)
    b.link(v2, "Vector", add2, 1)
    p = offset_vec(b, line(b, 3), "Mesh", add2, "Vector")
    del_sel = b.node("GeometryNodeDeleteGeometry")
    b.link(p, "Geometry", del_sel, "Geometry")
    b.link(sel, "Selection", del_sel, "Selection")
    b.out(del_sel)


@case("zs_tool_set_selection_modifier")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    s = b.node("GeometryNodeToolSetSelection")
    b.link(cube, "Mesh", s, "Geometry")
    fs = b.node("GeometryNodeToolSetFaceSet")
    b.link(line(b, 3), "Mesh", fs, "Mesh")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(s, "Geometry", join, "Geometry")
    b.link(fs, "Mesh", join, "Geometry")
    b.link(b.node("GeometryNodeMeshIcoSphere"), "Mesh", join, "Geometry")
    b.out(join)


@case("zs_gizmos")
def _(b):
    val = b.node("ShaderNodeValue")
    val.outputs[0].default_value = 0.4
    dial = b.node("GeometryNodeGizmoDial")
    b.link(val, "Value", dial, "Value")
    lin = b.node("GeometryNodeGizmoLinear")
    b.link(val, "Value", lin, "Value")
    tr = b.node("GeometryNodeGizmoTransform")
    join = b.node("GeometryNodeJoinGeometry")
    for g in (dial, lin, tr):
        b.link(g, "Transform", join, "Geometry")
    b.link(offset_z(b, line(b, 2), "Mesh", val, "Value"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_grease_pencil_simple_roundtrip")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    to_gp = b.node("GeometryNodeCurvesToGreasePencil", inputs={"Instances as Layers": False})
    b.link(circle, "Curve", to_gp, "Curves")
    back = b.node("GeometryNodeGreasePencilToCurves")
    b.link(to_gp, "Grease Pencil", back, "Grease Pencil")
    b.out(back)


@case("zs_grease_pencil_merge_roundtrip")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    to_gp = b.node("GeometryNodeCurvesToGreasePencil", inputs={"Instances as Layers": False})
    b.link(circle, "Curve", to_gp, "Curves")
    merge = b.node("GeometryNodeMergeLayers")
    b.link(to_gp, "Grease Pencil", merge, "Grease Pencil")
    back = b.node("GeometryNodeGreasePencilToCurves")
    b.link(merge, "Grease Pencil", back, "Grease Pencil")
    b.out(back)


# --- Object / Collection / Image input nodes ------------------------------------------

@case("zs_input_object")
def _(b):
    obj = make_mesh_object("zs_input_obj_target", *TRI, location=(1, -1, 2), rotation=(0.2, 0, 0.6), scale=(1, 1.5, 1))
    inp = b.node("GeometryNodeInputObject")
    inp.object = obj
    info = b.node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    b.link(inp, "Object", info, "Object")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(info, "Geometry", join, "Geometry")
    b.link(offset_vec(b, line(b, 2), "Mesh", info, "Location"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_input_object_none")
def _(b):
    inp = b.node("GeometryNodeInputObject")
    info = b.node("GeometryNodeObjectInfo")
    b.link(inp, "Object", info, "Object")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(info, "Geometry", join, "Geometry")
    b.link(offset_vec(b, line(b, 2), "Mesh", info, "Scale"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_input_collection")
def _(b):
    coll = bpy.data.collections.new("zs_input_coll")
    bpy.context.scene.collection.children.link(coll)
    make_mesh_object("zs_input_coll_a", *QUAD, location=(2, 0, 0), collection=coll)
    make_mesh_object("zs_input_coll_b", *TRI, location=(-1, 1, 0.5), collection=coll)
    inp = b.node("GeometryNodeInputCollection")
    inp.collection = coll
    ci = b.node("GeometryNodeCollectionInfo", transform_space="ORIGINAL", inputs={"Separate Children": True})
    b.link(inp, "Collection", ci, "Collection")
    b.out(b.node("GeometryNodeRealizeInstances", inputs={"Geometry": (ci, "Instances")}))


@case("zs_input_image")
def _(b):
    img = bpy.data.images.new("zs_input_img", width=6, height=3)
    inp = b.node("GeometryNodeInputImage")
    inp.image = img
    info = b.node("GeometryNodeImageInfo")
    b.link(inp, "Image", info, "Image")
    v = b.node("ShaderNodeCombineXYZ")
    b.link(info, "Width", v, "X")
    b.link(info, "Height", v, "Y")
    b.link(info, "Has Alpha", v, "Z")
    b.out(offset_vec(b, line(b, 2), "Mesh", v, "Vector"))


def _pattern_image(name, width, height, is_float, alpha=True):
    img = bpy.data.images.new(name, width=width, height=height, alpha=alpha, float_buffer=is_float)
    px = []
    for y in range(height):
        for x in range(width):
            r = (x * 37 + y * 11) % 17 / 16.0
            g = (x * 5 + y * 23) % 13 / 12.0
            bl = ((x ^ y) * 7) % 11 / 10.0
            a = 0.25 + 0.75 * ((x + 2 * y) % 5) / 4.0 if alpha else 1.0
            px += [r * (3.0 if is_float else 1.0), g, bl, a]
    img.pixels = px
    img.update()
    return img


def _texture_case(is_float, interpolation, extension):
    def build(b):
        img = _pattern_image("zs_tex_%s" % ("f" if is_float else "b"), 7, 5, is_float)
        grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2.6, "Size Y": 2.2, "Vertices X": 13, "Vertices Y": 11})
        pos = b.node("GeometryNodeInputPosition")
        tex = b.node("GeometryNodeImageTexture", interpolation=interpolation, extension=extension)
        find_socket(tex.inputs, "Image").default_value = img
        b.link(pos, "Position", tex, "Vector")
        add = b.node("ShaderNodeVectorMath", operation="ADD")
        b.link(tex, "Color", add, 0)
        comb = b.node("ShaderNodeCombineXYZ")
        b.link(tex, "Alpha", comb, "Z")
        b.link(comb, "Vector", add, 1)
        b.out(offset_vec(b, grid, "Mesh", add, "Vector"))
    return build


for _f in (False, True):
    for _interp in ("Linear", "Closest", "Cubic"):
        for _ext in ("REPEAT", "EXTEND", "CLIP", "MIRROR"):
            case("zs_image_texture_%s_%s_%s" % ("float" if _f else "byte", _interp.lower(), _ext.lower()))(_texture_case(_f, _interp, _ext))


@case("zs_image_texture_alpha_modes")
def _(b):
    join = b.node("GeometryNodeJoinGeometry")
    for k, mode in enumerate(("STRAIGHT", "PREMUL", "CHANNEL_PACKED", "NONE")):
        img = _pattern_image("zs_tex_alpha_%d" % k, 4, 3, False)
        img.alpha_mode = mode
        grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 1, "Size Y": 1, "Vertices X": 5, "Vertices Y": 4})
        tr = b.node("GeometryNodeTransform", inputs={"Geometry": (grid, "Mesh"), "Translation": (k * 3, 0, 0)})
        pos = b.node("GeometryNodeInputPosition")
        tex = b.node("GeometryNodeImageTexture", interpolation="Closest")
        find_socket(tex.inputs, "Image").default_value = img
        b.link(pos, "Position", tex, "Vector")
        add = b.node("ShaderNodeVectorMath", operation="ADD")
        b.link(tex, "Color", add, 0)
        comb = b.node("ShaderNodeCombineXYZ")
        b.link(tex, "Alpha", comb, "Z")
        b.link(comb, "Vector", add, 1)
        b.link(offset_vec(b, tr, "Geometry", add, "Vector"), "Geometry", join, "Geometry")
    b.out(join)


@case("zs_image_info_sizes")
def _(b):
    join = b.node("GeometryNodeJoinGeometry")
    for k, (w, h, alpha, is_float) in enumerate(((6, 3, False, False), (5, 2, True, False), (3, 4, True, True), (2, 2, False, True))):
        img = bpy.data.images.new("zs_info_%d" % k, width=w, height=h, alpha=alpha, float_buffer=is_float)
        info = b.node("GeometryNodeImageInfo")
        find_socket(info.inputs, "Image").default_value = img
        v = b.node("ShaderNodeCombineXYZ")
        b.link(info, "Width", v, "X")
        b.link(info, "Height", v, "Y")
        b.link(info, "Has Alpha", v, "Z")
        v2 = b.node("ShaderNodeCombineXYZ")
        b.link(info, "Frame Count", v2, "X")
        b.link(info, "FPS", v2, "Y")
        add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={1: (k * 10.0, 0, 0)})
        b.link(v, "Vector", add, 0)
        p1 = offset_vec(b, line(b, 1), "Mesh", add, "Vector")
        b.link(p1, "Geometry", join, "Geometry")
        add2 = b.node("ShaderNodeVectorMath", operation="ADD", inputs={1: (k * 10.0, 0, 5)})
        b.link(v2, "Vector", add2, 0)
        b.link(offset_vec(b, line(b, 1), "Mesh", add2, "Vector"), "Geometry", join, "Geometry")
    b.out(join)
