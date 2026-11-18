# Geometry-operation parity cases (meshes, point clouds, instances). Prefix "mo_".
# Auto-loaded by generate_parity_goldens.py; `case`, `Builder`, `find_socket`,
# `new_case_tree`, `math` are injected globals.
#
# `probe` offsets every point by position * index * 0.1, which makes position
# checksums sensitive to element order. Instance cases usually end in Realize
# Instances so transforms show up in positions.

import bpy


def probe(b, node, socket):
    pos = b.node("GeometryNodeInputPosition")
    idx = b.node("GeometryNodeInputIndex")
    mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 0.1})
    scale = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: (pos, "Position"), "Scale": (mul, "Value")})
    return b.node("GeometryNodeSetPosition", inputs={"Geometry": (node, socket), "Offset": (scale, "Vector")})


def out_probe(b, node, socket):
    b.out(probe(b, node, socket))


def realize(b, node, socket, **inputs):
    ins = {"Geometry": (node, socket)}
    ins.update(inputs)
    return b.node("GeometryNodeRealizeInstances", inputs=ins)


def index_mod(b, n, eq=0):
    idx = b.node("GeometryNodeInputIndex")
    mod = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: n})
    return b.node("FunctionNodeCompare", data_type="INT", operation="EQUAL", inputs={"A_INT": (mod, "Value"), "B_INT": eq})


def grid(b, sx=2, sy=2, vx=3, vy=3):
    return b.node("GeometryNodeMeshGrid", inputs={"Size X": sx, "Size Y": sy, "Vertices X": vx, "Vertices Y": vy})


def points_line(b, count=5, step=(1, 0, 0), radius=0.1):
    idx = b.node("GeometryNodeInputIndex")
    sc = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: step, "Scale": (idx, "Index")})
    return b.node("GeometryNodePoints", inputs={"Count": count, "Position": (sc, "Vector"), "Radius": radius})


def mixed(b):
    """Mesh + point cloud + curve + instances joined into one geometry set."""
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1, 1, 1)})
    pts = points_line(b, 4, (0, 1, 0.5))
    circ = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6, "Radius": 2})
    ico = b.node("GeometryNodeMeshIcoSphere", inputs={"Radius": 0.2, "Subdivisions": 1})
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 3, "Offset": (0, 0, 2)})
    inst = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (line, "Mesh"), "Instance": (ico, "Mesh")})
    join = b.node("GeometryNodeJoinGeometry")
    for node, sock in ((cube, "Mesh"), (pts, "Points"), (circ, "Curve"), (inst, "Instances")):
        b.link(node, sock, join, "Geometry")
    return join


def store(b, geometry, socket, name, value, data_type="FLOAT", domain="POINT"):
    return b.node("GeometryNodeStoreNamedAttribute", data_type=data_type, domain=domain,
                  inputs={"Geometry": (geometry, socket), "Name": name, "Value": value})


def material(name):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    return mat


# --- Set Position -------------------------------------------------------------

@case("mo_setpos_selection")
def _(b):
    g = grid(b, 2, 2, 4, 4)
    sel = index_mod(b, 3)
    sp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (g, "Mesh"), "Selection": (sel, "Result"), "Offset": (0, 0, 1)})
    out_probe(b, sp, "Geometry")


@case("mo_setpos_points")
def _(b):
    out_probe(b, points_line(b, 6, (0.5, 0.2, 0)), "Points")


@case("mo_setpos_bezier_handles")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 6, "Start": (-1, 0, 0), "Start Handle": (-0.5, 1, 0), "End Handle": (0.5, 1, 0), "End": (1, 0, 0)})
    idx = b.node("GeometryNodeInputIndex")
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (idx, "Index")})
    sp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (seg, "Curve"), "Offset": (comb, "Vector")})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (sp, "Geometry"), "Count": 9})
    b.out(res)


@case("mo_setpos_instances")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 4, "Offset": (1, 0, 0)})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (line, "Mesh"), "Instance": (cube, "Mesh")})
    idx = b.node("GeometryNodeInputIndex")
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (idx, "Index")})
    sp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (iop, "Instances"), "Offset": (comb, "Vector")})
    b.out(realize(b, sp, "Geometry"))


@case("mo_setpos_mixed")
def _(b):
    out_probe(b, mixed(b), "Geometry")


@case("mo_setpos_mixed_realized")
def _(b):
    b.out(realize(b, probe(b, mixed(b), "Geometry"), "Geometry"))


# --- Join ---------------------------------------------------------------------

@case("mo_join_mixed")
def _(b):
    b.out(mixed(b))


@case("mo_join_mixed_realized")
def _(b):
    b.out(realize(b, mixed(b), "Geometry"))


@case("mo_join_attr_promote", check_attributes=["a", "b"])
def _(b):
    g1 = grid(b, 1, 1, 2, 2)
    idx = b.node("GeometryNodeInputIndex")
    s1 = store(b, g1, "Mesh", "a", (idx, "Index"), "INT")
    g2 = b.node("GeometryNodeMeshLine", inputs={"Count": 3, "Offset": (0, 0, 1)})
    pos = b.node("GeometryNodeInputPosition")
    s2 = store(b, g2, "Mesh", "a", (pos, "Position"), "FLOAT_VECTOR")
    s3 = store(b, s2, "Geometry", "b", 2.5, "FLOAT", "EDGE")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(s1, "Geometry", join, "Geometry")
    b.link(s3, "Geometry", join, "Geometry")
    out_probe(b, join, "Geometry")


@case("mo_join_points_attrs", check_attributes=["w", "radius"])
def _(b):
    p1 = points_line(b, 3, (1, 0, 0), 0.3)
    idx = b.node("GeometryNodeInputIndex")
    s1 = store(b, p1, "Points", "w", (idx, "Index"))
    p2 = points_line(b, 4, (0, 1, 0), 0.2)
    join = b.node("GeometryNodeJoinGeometry")
    b.link(s1, "Geometry", join, "Geometry")
    b.link(p2, "Points", join, "Geometry")
    out_probe(b, join, "Geometry")


@case("mo_join_curves")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c1, "Curve", join, "Geometry")
    b.link(c2, "Curve", join, "Geometry")
    out_probe(b, join, "Geometry")


@case("mo_join_instances")
def _(b):
    l1 = b.node("GeometryNodeMeshLine", inputs={"Count": 3, "Offset": (1, 0, 0)})
    l2 = b.node("GeometryNodeMeshLine", inputs={"Count": 2, "Offset": (0, 1, 0)})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    cone = b.node("GeometryNodeMeshCone", inputs={"Vertices": 5})
    i1 = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (l1, "Mesh"), "Instance": (cube, "Mesh")})
    i2 = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (l2, "Mesh"), "Instance": (cone, "Mesh")})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(i1, "Instances", join, "Geometry")
    b.link(i2, "Instances", join, "Geometry")
    b.out(join)


@case("mo_join_instances_realized")
def _(b):
    l1 = b.node("GeometryNodeMeshLine", inputs={"Count": 3, "Offset": (1, 0, 0)})
    l2 = b.node("GeometryNodeMeshLine", inputs={"Count": 2, "Offset": (0, 1, 0)})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    cone = b.node("GeometryNodeMeshCone", inputs={"Vertices": 5})
    i1 = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (l1, "Mesh"), "Instance": (cube, "Mesh")})
    i2 = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (l2, "Mesh"), "Instance": (cone, "Mesh")})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(i1, "Instances", join, "Geometry")
    b.link(i2, "Instances", join, "Geometry")
    out_probe(b, realize(b, join, "Geometry"), "Geometry")


# --- Realize Instances --------------------------------------------------------

def nested_instances(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    inner_pts = b.node("GeometryNodeMeshLine", inputs={"Count": 3, "Offset": (0.5, 0, 0)})
    inner = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (inner_pts, "Mesh"), "Instance": (cube, "Mesh")})
    outer_pts = b.node("GeometryNodeMeshLine", inputs={"Count": 4, "Offset": (0, 2, 0)})
    outer = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (outer_pts, "Mesh"), "Instance": (inner, "Instances"), "Rotation": (0, 0, 0.3)})
    return outer


@case("mo_realize_nested")
def _(b):
    out_probe(b, realize(b, nested_instances(b), "Instances"), "Geometry")


@case("mo_realize_depth1")
def _(b):
    r = realize(b, nested_instances(b), "Instances", **{"Realize All": False, "Depth": 1})
    b.out(r)


@case("mo_realize_depth1_then_all")
def _(b):
    r = realize(b, nested_instances(b), "Instances", **{"Realize All": False, "Depth": 1})
    out_probe(b, realize(b, r, "Geometry"), "Geometry")


@case("mo_realize_selection")
def _(b):
    sel = index_mod(b, 2)
    r = realize(b, nested_instances(b), "Instances", **{"Selection": (sel, "Result")})
    b.out(r)


@case("mo_realize_selection_mesh")
def _(b):
    sel = index_mod(b, 2)
    r = realize(b, nested_instances(b), "Instances", **{"Selection": (sel, "Result")})
    sep = b.node("GeometryNodeSeparateComponents", inputs={"Geometry": (r, "Geometry")})
    out_probe(b, sep, "Mesh")


@case("mo_realize_attrs", check_attributes=["w", "id", "inst"])
def _(b):
    pts = points_line(b, 4, (1, 0, 0))
    idx = b.node("GeometryNodeInputIndex")
    w = store(b, pts, "Points", "w", (idx, "Index"))
    mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 7})
    sid = b.node("GeometryNodeSetID", inputs={"Geometry": (w, "Geometry"), "ID": (mul, "Value")})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (sid, "Geometry"), "Instance": (cube, "Mesh")})
    inst = store(b, iop, "Instances", "inst", 3.0, "FLOAT", "INSTANCE")
    b.out(realize(b, inst, "Geometry"))


@case("mo_realize_mixed_reference")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    circ = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 4, "Radius": 0.3})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(cube, "Mesh", join, "Geometry")
    b.link(circ, "Curve", join, "Geometry")
    pts = points_line(b, 3, (1, 0, 0))
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (pts, "Points"), "Instance": (join, "Geometry")})
    out_probe(b, realize(b, iop, "Instances"), "Geometry")


# --- Instance on Points -------------------------------------------------------

@case("mo_iop_selection_rotation_scale")
def _(b):
    g = grid(b, 3, 3, 3, 3)
    cone = b.node("GeometryNodeMeshCone", inputs={"Vertices": 6, "Depth": 1, "Radius Bottom": 0.3})
    sel = index_mod(b, 2)
    idx = b.node("GeometryNodeInputIndex")
    rot = b.node("ShaderNodeCombineXYZ", inputs={"X": (idx, "Index"), "Z": 0.4})
    mul = b.node("ShaderNodeMath", operation="MULTIPLY_ADD", inputs={0: (idx, "Index"), 1: 0.1, 2: 0.5})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (g, "Mesh"), "Selection": (sel, "Result"), "Instance": (cone, "Mesh"), "Rotation": (rot, "Vector"), "Scale": (mul, "Value")})
    b.out(realize(b, iop, "Instances"))


@case("mo_iop_selection_count")
def _(b):
    g = grid(b, 3, 3, 3, 3)
    cone = b.node("GeometryNodeMeshCone", inputs={"Vertices": 6})
    sel = index_mod(b, 2)
    b.out(b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (g, "Mesh"), "Selection": (sel, "Result"), "Instance": (cone, "Mesh")}))


def three_refs(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    ico = b.node("GeometryNodeMeshIcoSphere", inputs={"Radius": 0.2, "Subdivisions": 1})
    cone = b.node("GeometryNodeMeshCone", inputs={"Vertices": 5, "Depth": 0.4, "Radius Bottom": 0.2})
    g2i = b.node("GeometryNodeGeometryToInstance")
    for node in (cone, ico, cube):
        b.link(node, "Mesh", g2i, "Geometry")
    return g2i


@case("mo_iop_pick_instance")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 7, "Offset": (1, 0, 0)})
    idx = b.node("GeometryNodeInputIndex")
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (line, "Mesh"), "Instance": (three_refs(b), "Instances"), "Pick Instance": True, "Instance Index": (idx, "Index")})
    b.out(realize(b, iop, "Instances"))


@case("mo_iop_pick_instance_count")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 7, "Offset": (1, 0, 0)})
    idx = b.node("GeometryNodeInputIndex")
    neg = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 1, 1: (idx, "Index")})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (line, "Mesh"), "Instance": (three_refs(b), "Instances"), "Pick Instance": True, "Instance Index": (neg, "Value")})
    b.out(iop)


@case("mo_iop_no_pick_instances")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 2, "Offset": (2, 0, 0)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (line, "Mesh"), "Instance": (three_refs(b), "Instances")})
    b.out(realize(b, iop, "Instances"))


@case("mo_iop_attr_propagation", check_attributes=["w", "edge_attr"])
def _(b):
    g = grid(b, 2, 2, 3, 3)
    idx = b.node("GeometryNodeInputIndex")
    w = store(b, g, "Mesh", "w", (idx, "Index"))
    e = store(b, w, "Geometry", "edge_attr", 1.0, "FLOAT", "EDGE")
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    b.out(b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (e, "Geometry"), "Instance": (cube, "Mesh")}))


@case("mo_iop_on_curve_and_points")
def _(b):
    circ = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5, "Radius": 2})
    pts = points_line(b, 3, (0, 0, 1))
    join = b.node("GeometryNodeJoinGeometry")
    b.link(circ, "Curve", join, "Geometry")
    b.link(pts, "Points", join, "Geometry")
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (join, "Geometry"), "Instance": (cube, "Mesh")})
    b.out(realize(b, iop, "Instances"))


@case("mo_iop_on_instances")
def _(b):
    # Instance on Points keeps instances of its input and adds new ones for real points.
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 2, "Offset": (0, 3, 0)})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    i1 = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (line, "Mesh"), "Instance": (grid(b, 1, 1, 2, 2), "Mesh")})
    ico = b.node("GeometryNodeMeshIcoSphere", inputs={"Radius": 0.1, "Subdivisions": 1})
    i2 = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (i1, "Instances"), "Instance": (ico, "Mesh")})
    b.out(realize(b, i2, "Instances"))
    del cube


# --- Translate / Rotate / Scale instances, Set Instance Transform --------------

def base_instances(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 4, "Offset": (1, 0, 0)})
    cone = b.node("GeometryNodeMeshCone", inputs={"Vertices": 4, "Depth": 1, "Radius Bottom": 0.3})
    idx = b.node("GeometryNodeInputIndex")
    rot = b.node("ShaderNodeCombineXYZ", inputs={"X": 0.3, "Y": (idx, "Index"), "Z": 0.2})
    return b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (line, "Mesh"), "Instance": (cone, "Mesh"), "Rotation": (rot, "Vector"), "Scale": (1, 2, 0.5)})


for _local in (True, False):
    def _mk_translate(local=_local):
        def build(b):
            sel = index_mod(b, 3, 1)
            t = b.node("GeometryNodeTranslateInstances", inputs={"Instances": (base_instances(b), "Instances"), "Selection": (sel, "Result"), "Translation": (0.5, 0.2, 1), "Local Space": local})
            b.out(realize(b, t, "Instances"))
        return build

    def _mk_rotate(local=_local):
        def build(b):
            r = b.node("GeometryNodeRotateInstances", inputs={"Instances": (base_instances(b), "Instances"), "Rotation": (0.4, 0.1, 0.7), "Pivot Point": (0.2, 0.5, 0.3), "Local Space": local})
            b.out(realize(b, r, "Instances"))
        return build

    def _mk_scale(local=_local):
        def build(b):
            s = b.node("GeometryNodeScaleInstances", inputs={"Instances": (base_instances(b), "Instances"), "Scale": (2, 0.5, 1.5), "Center": (0.1, 0.4, 0.2), "Local Space": local})
            b.out(realize(b, s, "Instances"))
        return build

    _suffix = "local" if _local else "global"
    case("mo_translate_instances_" + _suffix)(_mk_translate())
    case("mo_rotate_instances_" + _suffix)(_mk_rotate())
    case("mo_scale_instances_" + _suffix)(_mk_scale())


@case("mo_set_instance_transform")
def _(b):
    idx = b.node("GeometryNodeInputIndex")
    t = b.node("ShaderNodeCombineXYZ", inputs={"X": (idx, "Index"), "Z": 1})
    m = b.node("FunctionNodeCombineTransform", inputs={"Translation": (t, "Vector"), "Rotation": (0.5, 0, 0.3), "Scale": (1, 1, 2)})
    sel = index_mod(b, 2)
    s = b.node("GeometryNodeSetInstanceTransform", inputs={"Instances": (base_instances(b), "Instances"), "Selection": (sel, "Result"), "Transform": (m, "Transform")})
    b.out(realize(b, s, "Instances"))


@case("mo_instance_rotation_scale_inputs")
def _(b):
    inst = base_instances(b)
    rot = b.node("GeometryNodeInputInstanceRotation")
    scl = b.node("GeometryNodeInputInstanceScale")
    add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (rot, "Rotation"), 1: (scl, "Scale")})
    t = b.node("GeometryNodeTranslateInstances", inputs={"Instances": (inst, "Instances"), "Translation": (add, "Vector"), "Local Space": False})
    b.out(realize(b, t, "Instances"))


@case("mo_instance_transform_input")
def _(b):
    inst = base_instances(b)
    t = b.node("GeometryNodeTranslateInstances", inputs={"Instances": (inst, "Instances"), "Translation": (0, 1, 0.5), "Local Space": False})
    tr = b.node("GeometryNodeInstanceTransform")
    s = b.node("GeometryNodeSetInstanceTransform", inputs={"Instances": (t, "Instances"), "Selection": (index_mod(b, 2), "Result"), "Transform": (tr, "Transform")})
    b.out(realize(b, s, "Instances"))


@case("mo_instance_bounds_input")
def _(b):
    inst = base_instances(b)
    bounds = b.node("GeometryNodeInputInstanceBounds")
    t = b.node("GeometryNodeTranslateInstances", inputs={"Instances": (inst, "Instances"), "Translation": (bounds, "Max"), "Local Space": False})
    b.out(realize(b, t, "Instances"))


# --- Instances to Points / Geometry to Instance / Separate Components -----------

@case("mo_instances_to_points", check_attributes=["radius"])
def _(b):
    sel = index_mod(b, 4, 2)
    inv = b.node("FunctionNodeBooleanMath", operation="NOT", inputs={0: (sel, "Result")})
    idx = b.node("GeometryNodeInputIndex")
    rad = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 0.25})
    itp = b.node("GeometryNodeInstancesToPoints", inputs={"Instances": (base_instances(b), "Instances"), "Selection": (inv, "Boolean"), "Radius": (rad, "Value")})
    out_probe(b, itp, "Points")


@case("mo_instances_to_points_attrs", check_attributes=["w"])
def _(b):
    inst = base_instances(b)
    idx = b.node("GeometryNodeInputIndex")
    w = store(b, inst, "Instances", "w", (idx, "Index"), "FLOAT", "INSTANCE")
    pos = b.node("ShaderNodeCombineXYZ", inputs={"Y": (idx, "Index")})
    b.out(b.node("GeometryNodeInstancesToPoints", inputs={"Instances": (w, "Geometry"), "Position": (pos, "Vector")}))


@case("mo_geometry_to_instance")
def _(b):
    b.out(three_refs(b))


@case("mo_geometry_to_instance_mixed")
def _(b):
    g2i = b.node("GeometryNodeGeometryToInstance")
    b.link(mixed(b), "Geometry", g2i, "Geometry")
    b.link(b.node("GeometryNodeMeshCube"), "Mesh", g2i, "Geometry")
    b.out(realize(b, g2i, "Instances"))


for _out in ("Mesh", "Curve", "Point Cloud", "Instances"):
    def _mk_sep(sock=_out):
        def build(b):
            sep = b.node("GeometryNodeSeparateComponents", inputs={"Geometry": (mixed(b), "Geometry")})
            b.out(sep, sock)
        return build
    case("mo_separate_components_" + _out.lower().replace(" ", "_"))(_mk_sep())


# --- Split to Instances ---------------------------------------------------------

@case("mo_split_to_instances_points")
def _(b):
    g = grid(b, 2, 2, 4, 4)
    idx = b.node("GeometryNodeInputIndex")
    grp = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 3})
    s = b.node("GeometryNodeSplitToInstances", domain="POINT", inputs={"Geometry": (g, "Mesh"), "Group ID": (grp, "Value")})
    b.out(s, "Instances")


@case("mo_split_to_instances_faces")
def _(b):
    g = grid(b, 2, 2, 4, 4)
    idx = b.node("GeometryNodeInputIndex")
    grp = b.node("FunctionNodeIntegerMath", operation="DIVIDE_FLOOR", inputs={0: (idx, "Index"), 1: 4})
    sel = index_mod(b, 5)
    inv = b.node("FunctionNodeBooleanMath", operation="NOT", inputs={0: (sel, "Result")})
    s = b.node("GeometryNodeSplitToInstances", domain="FACE", inputs={"Geometry": (g, "Mesh"), "Selection": (inv, "Boolean"), "Group ID": (grp, "Value")})
    out_probe(b, realize(b, s, "Instances"), "Geometry")


@case("mo_split_to_instances_group_id", check_attributes=["gid"])
def _(b):
    g = grid(b, 2, 2, 4, 4)
    idx = b.node("GeometryNodeInputIndex")
    grp = b.node("FunctionNodeIntegerMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: -2})
    mod = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (grp, "Value"), 1: 5})
    s = b.node("GeometryNodeSplitToInstances", domain="POINT", inputs={"Geometry": (g, "Mesh"), "Group ID": (mod, "Value")})
    st = store(b, s, "Instances", "gid", (s, "Group ID"), "INT", "INSTANCE")
    b.out(st)


@case("mo_split_to_instances_curves")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
    c3 = b.node("GeometryNodeCurveStar", inputs={"Points": 4})
    join = b.node("GeometryNodeJoinGeometry")
    for c in (c1, c2, c3):
        b.link(c, "Curve", join, "Geometry")
    idx = b.node("GeometryNodeInputIndex")
    grp = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 2})
    s = b.node("GeometryNodeSplitToInstances", domain="CURVE", inputs={"Geometry": (join, "Geometry"), "Group ID": (grp, "Value")})
    out_probe(b, realize(b, s, "Instances"), "Geometry")


@case("mo_split_to_instances_instances")
def _(b):
    idx = b.node("GeometryNodeInputIndex")
    grp = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 2})
    s = b.node("GeometryNodeSplitToInstances", domain="INSTANCE", inputs={"Geometry": (base_instances(b), "Instances"), "Group ID": (grp, "Value")})
    b.out(s, "Instances")


@case("mo_split_to_instances_instances_realized")
def _(b):
    idx = b.node("GeometryNodeInputIndex")
    grp = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 2})
    s = b.node("GeometryNodeSplitToInstances", domain="INSTANCE", inputs={"Geometry": (base_instances(b), "Instances"), "Group ID": (grp, "Value")})
    out_probe(b, realize(b, s, "Instances"), "Geometry")


# --- Duplicate Elements ---------------------------------------------------------

def dup_amount(b):
    idx = b.node("GeometryNodeInputIndex")
    return b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 3})


def dup_offset(b, dup):
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (dup, "Duplicate Index")})
    return b.node("GeometryNodeSetPosition", inputs={"Geometry": (dup, "Geometry"), "Offset": (comb, "Vector")})


@case("mo_duplicate_points_mesh")
def _(b):
    g = grid(b, 2, 2, 3, 3)
    d = b.node("GeometryNodeDuplicateElements", domain="POINT", inputs={"Geometry": (g, "Mesh"), "Amount": (dup_amount(b), "Value")})
    out_probe(b, dup_offset(b, d), "Geometry")


@case("mo_duplicate_points_cloud", check_attributes=["radius"])
def _(b):
    p = points_line(b, 5, (1, 0, 0), 0.4)
    sel = index_mod(b, 2)
    d = b.node("GeometryNodeDuplicateElements", domain="POINT", inputs={"Geometry": (p, "Points"), "Selection": (sel, "Result"), "Amount": 2})
    out_probe(b, dup_offset(b, d), "Geometry")


@case("mo_duplicate_edges")
def _(b):
    g = grid(b, 2, 2, 3, 3)
    d = b.node("GeometryNodeDuplicateElements", domain="EDGE", inputs={"Geometry": (g, "Mesh"), "Amount": (dup_amount(b), "Value")})
    out_probe(b, dup_offset(b, d), "Geometry")


@case("mo_duplicate_faces")
def _(b):
    g = b.node("GeometryNodeMeshCylinder", inputs={"Vertices": 5, "Side Segments": 1, "Fill Segments": 1}, fill_type="NGON")
    d = b.node("GeometryNodeDuplicateElements", domain="FACE", inputs={"Geometry": (g, "Mesh"), "Amount": (dup_amount(b), "Value")})
    out_probe(b, dup_offset(b, d), "Geometry")


@case("mo_duplicate_curves")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c1, "Curve", join, "Geometry")
    b.link(c2, "Curve", join, "Geometry")
    idx = b.node("GeometryNodeInputIndex")
    amt = b.node("ShaderNodeMath", operation="ADD", inputs={0: (idx, "Index"), 1: 1})
    d = b.node("GeometryNodeDuplicateElements", domain="SPLINE", inputs={"Geometry": (join, "Geometry"), "Amount": (amt, "Value")})
    out_probe(b, dup_offset(b, d), "Geometry")


@case("mo_duplicate_curve_points")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 4})
    d = b.node("GeometryNodeDuplicateElements", domain="POINT", inputs={"Geometry": (c1, "Curve"), "Amount": 2})
    out_probe(b, dup_offset(b, d), "Geometry")


@case("mo_duplicate_instances")
def _(b):
    d = b.node("GeometryNodeDuplicateElements", domain="INSTANCE", inputs={"Geometry": (base_instances(b), "Instances"), "Amount": (dup_amount(b), "Value")})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (d, "Duplicate Index")})
    t = b.node("GeometryNodeTranslateInstances", inputs={"Instances": (d, "Geometry"), "Translation": (comb, "Vector"), "Local Space": False})
    out_probe(b, realize(b, t, "Instances"), "Geometry")


@case("mo_duplicate_instances_count")
def _(b):
    d = b.node("GeometryNodeDuplicateElements", domain="INSTANCE", inputs={"Geometry": (base_instances(b), "Instances"), "Amount": (dup_amount(b), "Value")})
    b.out(d)


# --- Sort Elements ----------------------------------------------------------------

def sort_weight(b):
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    return b.node("ShaderNodeMath", operation="MULTIPLY_ADD", inputs={0: (sep, "X"), 1: -1, 2: (sep, "Y")})


@case("mo_sort_points")
def _(b):
    g = grid(b, 2, 2, 4, 3)
    s = b.node("GeometryNodeSortElements", domain="POINT", inputs={"Geometry": (g, "Mesh"), "Sort Weight": (sort_weight(b), "Value")})
    out_probe(b, s, "Geometry")


@case("mo_sort_points_group")
def _(b):
    g = grid(b, 2, 2, 4, 3)
    idx = b.node("GeometryNodeInputIndex")
    grp = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 3})
    neg = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: -1})
    sel = index_mod(b, 5)
    inv = b.node("FunctionNodeBooleanMath", operation="NOT", inputs={0: (sel, "Result")})
    s = b.node("GeometryNodeSortElements", domain="POINT", inputs={"Geometry": (g, "Mesh"), "Selection": (inv, "Boolean"), "Group ID": (grp, "Value"), "Sort Weight": (neg, "Value")})
    out_probe(b, s, "Geometry")


@case("mo_sort_faces")
def _(b):
    g = grid(b, 2, 2, 4, 3)
    s = b.node("GeometryNodeSortElements", domain="FACE", inputs={"Geometry": (g, "Mesh"), "Sort Weight": (sort_weight(b), "Value")})
    m2p = b.node("GeometryNodeMeshToPoints", mode="FACES", inputs={"Mesh": (s, "Geometry")})
    out_probe(b, m2p, "Points")


@case("mo_sort_edges")
def _(b):
    g = grid(b, 2, 2, 4, 3)
    s = b.node("GeometryNodeSortElements", domain="EDGE", inputs={"Geometry": (g, "Mesh"), "Sort Weight": (sort_weight(b), "Value")})
    m2p = b.node("GeometryNodeMeshToPoints", mode="EDGES", inputs={"Mesh": (s, "Geometry")})
    out_probe(b, m2p, "Points")


@case("mo_sort_faces_corners")
def _(b):
    g = grid(b, 2, 2, 4, 3)
    s = b.node("GeometryNodeSortElements", domain="FACE", inputs={"Geometry": (g, "Mesh"), "Sort Weight": (sort_weight(b), "Value")})
    m2p = b.node("GeometryNodeMeshToPoints", mode="CORNERS", inputs={"Mesh": (s, "Geometry")})
    out_probe(b, m2p, "Points")


@case("mo_sort_points_cloud")
def _(b):
    p = points_line(b, 6, (1, 0.3, 0))
    idx = b.node("GeometryNodeInputIndex")
    neg = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: -1})
    s = b.node("GeometryNodeSortElements", domain="POINT", inputs={"Geometry": (p, "Points"), "Sort Weight": (neg, "Value")})
    out_probe(b, s, "Geometry")


@case("mo_sort_curves")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
    c3 = b.node("GeometryNodeCurveStar", inputs={"Points": 4})
    join = b.node("GeometryNodeJoinGeometry")
    for c in (c1, c2, c3):
        b.link(c, "Curve", join, "Geometry")
    idx = b.node("GeometryNodeInputIndex")
    neg = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: -1})
    s = b.node("GeometryNodeSortElements", domain="CURVE", inputs={"Geometry": (join, "Geometry"), "Sort Weight": (neg, "Value")})
    out_probe(b, s, "Geometry")


@case("mo_sort_instances")
def _(b):
    idx = b.node("GeometryNodeInputIndex")
    neg = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: -1})
    s = b.node("GeometryNodeSortElements", domain="INSTANCE", inputs={"Geometry": (base_instances(b), "Instances"), "Sort Weight": (neg, "Value")})
    itp = b.node("GeometryNodeInstancesToPoints", inputs={"Instances": (s, "Geometry")})
    out_probe(b, itp, "Points")


# --- Delete / Separate Geometry ------------------------------------------------

@case("mo_delete_points_cloud")
def _(b):
    out_probe(b, b.node("GeometryNodeDeleteGeometry", domain="POINT", inputs={"Geometry": (points_line(b, 7), "Points"), "Selection": (index_mod(b, 3), "Result")}), "Geometry")


@case("mo_delete_curve_points")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c1, "Curve", join, "Geometry")
    b.link(c2, "Curve", join, "Geometry")
    d = b.node("GeometryNodeDeleteGeometry", domain="POINT", inputs={"Geometry": (join, "Geometry"), "Selection": (index_mod(b, 3, 1), "Result")})
    out_probe(b, d, "Geometry")


@case("mo_delete_curves")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
    c3 = b.node("GeometryNodeCurveStar", inputs={"Points": 4})
    join = b.node("GeometryNodeJoinGeometry")
    for c in (c1, c2, c3):
        b.link(c, "Curve", join, "Geometry")
    d = b.node("GeometryNodeDeleteGeometry", domain="CURVE", inputs={"Geometry": (join, "Geometry"), "Selection": (index_mod(b, 2, 1), "Result")})
    out_probe(b, d, "Geometry")


@case("mo_delete_instances")
def _(b):
    d = b.node("GeometryNodeDeleteGeometry", domain="INSTANCE", inputs={"Geometry": (base_instances(b), "Instances"), "Selection": (index_mod(b, 2), "Result")})
    out_probe(b, realize(b, d, "Geometry"), "Geometry")


for _mode in ("ALL", "EDGE_FACE", "ONLY_FACE"):
    for _domain in ("POINT", "EDGE", "FACE"):
        def _mk_del(mode=_mode, domain=_domain):
            def build(b):
                g = b.node("GeometryNodeMeshCube", inputs={"Vertices X": 3, "Vertices Y": 3, "Vertices Z": 2})
                d = b.node("GeometryNodeDeleteGeometry", domain=domain, mode=mode, inputs={"Geometry": (g, "Mesh"), "Selection": (index_mod(b, 3), "Result")})
                out_probe(b, d, "Geometry")
            return build
        case(f"mo_delete_mesh_{_domain.lower()}_{_mode.lower()}")(_mk_del())


@case("mo_delete_mixed")
def _(b):
    d = b.node("GeometryNodeDeleteGeometry", domain="POINT", inputs={"Geometry": (mixed(b), "Geometry"), "Selection": (index_mod(b, 2), "Result")})
    out_probe(b, d, "Geometry")


@case("mo_separate_points_inverted")
def _(b):
    s = b.node("GeometryNodeSeparateGeometry", domain="POINT", inputs={"Geometry": (points_line(b, 7), "Points"), "Selection": (index_mod(b, 3), "Result")})
    out_probe(b, s, "Inverted")


@case("mo_separate_curves_inverted")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c1, "Curve", join, "Geometry")
    b.link(c2, "Curve", join, "Geometry")
    s = b.node("GeometryNodeSeparateGeometry", domain="CURVE", inputs={"Geometry": (join, "Geometry"), "Selection": (index_mod(b, 2), "Result")})
    out_probe(b, s, "Inverted")


@case("mo_separate_edges")
def _(b):
    g = b.node("GeometryNodeMeshCube", inputs={"Vertices X": 3, "Vertices Y": 3, "Vertices Z": 2})
    s = b.node("GeometryNodeSeparateGeometry", domain="EDGE", inputs={"Geometry": (g, "Mesh"), "Selection": (index_mod(b, 3), "Result")})
    out_probe(b, s, "Inverted")


@case("mo_separate_instances")
def _(b):
    s = b.node("GeometryNodeSeparateGeometry", domain="INSTANCE", inputs={"Geometry": (base_instances(b), "Instances"), "Selection": (index_mod(b, 2), "Result")})
    out_probe(b, realize(b, s, "Selection"), "Geometry")


# --- Merge by Distance ---------------------------------------------------------

@case("mo_merge_connected")
def _(b):
    g = grid(b, 1, 1, 6, 6)
    sel = index_mod(b, 2)
    m = b.node("GeometryNodeMergeByDistance", inputs={"Geometry": (g, "Mesh"), "Selection": (sel, "Result"), "Mode": "Connected", "Distance": 0.25})
    out_probe(b, m, "Geometry")


@case("mo_merge_all_selection")
def _(b):
    g = grid(b, 1, 1, 6, 6)
    sel = index_mod(b, 2)
    m = b.node("GeometryNodeMergeByDistance", inputs={"Geometry": (g, "Mesh"), "Selection": (sel, "Result"), "Mode": "All", "Distance": 0.25})
    out_probe(b, m, "Geometry")


@case("mo_merge_points")
def _(b):
    p = points_line(b, 12, (0.13, 0.05, 0))
    m = b.node("GeometryNodeMergeByDistance", inputs={"Geometry": (p, "Points"), "Distance": 0.3})
    out_probe(b, m, "Geometry")


@case("mo_merge_join_duplicates")
def _(b):
    g1 = grid(b, 1, 1, 3, 3)
    g2 = b.node("GeometryNodeTransform", inputs={"Geometry": (grid(b, 1, 1, 3, 3), "Mesh"), "Translation": (1, 0, 0)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(g1, "Mesh", join, "Geometry")
    b.link(g2, "Geometry", join, "Geometry")
    m = b.node("GeometryNodeMergeByDistance", inputs={"Geometry": (join, "Geometry"), "Distance": 0.01})
    out_probe(b, m, "Geometry")


# --- Mesh to Points / Points / Points to Vertices / Points to Curves -------------

for _mode in ("VERTICES", "EDGES", "FACES", "CORNERS"):
    def _mk_m2p(mode=_mode):
        def build(b):
            cyl = b.node("GeometryNodeMeshCylinder", inputs={"Vertices": 5, "Side Segments": 2, "Fill Segments": 1}, fill_type="NGON")
            idx = b.node("GeometryNodeInputIndex")
            rad = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 0.01})
            sel = index_mod(b, 4, 1)
            inv = b.node("FunctionNodeBooleanMath", operation="NOT", inputs={0: (sel, "Result")})
            m = b.node("GeometryNodeMeshToPoints", mode=mode, inputs={"Mesh": (cyl, "Mesh"), "Selection": (inv, "Boolean"), "Radius": (rad, "Value")})
            out_probe(b, m, "Points")
        return build
    case("mo_mesh_to_points_" + _mode.lower())(_mk_m2p())
    case("mo_mesh_to_points_" + _mode.lower() + "_radius", check_attributes=["radius"])(_mk_m2p())


@case("mo_mesh_to_points_position", check_attributes=["w"])
def _(b):
    g = grid(b, 2, 2, 3, 3)
    idx = b.node("GeometryNodeInputIndex")
    w = store(b, g, "Mesh", "w", (idx, "Index"), "FLOAT", "FACE")
    pos = b.node("ShaderNodeCombineXYZ", inputs={"Z": (idx, "Index")})
    m = b.node("GeometryNodeMeshToPoints", mode="FACES", inputs={"Mesh": (w, "Geometry"), "Position": (pos, "Vector")})
    b.out(m, "Points")


@case("mo_points_radius", check_attributes=["radius"])
def _(b):
    idx = b.node("GeometryNodeInputIndex")
    rad = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 0.5})
    pos = b.node("ShaderNodeCombineXYZ", inputs={"X": (idx, "Index"), "Y": (rad, "Value")})
    b.out(b.node("GeometryNodePoints", inputs={"Count": 6, "Position": (pos, "Vector"), "Radius": (rad, "Value")}), "Points")


@case("mo_points_to_vertices", check_attributes=["w"])
def _(b):
    p = points_line(b, 7, (0.5, 0.5, 0))
    idx = b.node("GeometryNodeInputIndex")
    w = store(b, p, "Points", "w", (idx, "Index"))
    sel = index_mod(b, 3)
    inv = b.node("FunctionNodeBooleanMath", operation="NOT", inputs={0: (sel, "Result")})
    m = b.node("GeometryNodePointsToVertices", inputs={"Points": (w, "Geometry"), "Selection": (inv, "Boolean")})
    out_probe(b, m, "Mesh")


@case("mo_points_to_curves")
def _(b):
    p = points_line(b, 9, (0.5, 0.2, 0.1))
    idx = b.node("GeometryNodeInputIndex")
    grp = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 3})
    neg = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: -1})
    c = b.node("GeometryNodePointsToCurves", inputs={"Points": (p, "Points"), "Curve Group ID": (grp, "Value"), "Weight": (neg, "Value")})
    out_probe(b, c, "Curves")


@case("mo_points_to_curves_single")
def _(b):
    p = points_line(b, 5, (0.5, 0.2, 0.1))
    c = b.node("GeometryNodePointsToCurves", inputs={"Points": (p, "Points")})
    out_probe(b, c, "Curves")


@case("mo_points_to_curves_mesh_input")
def _(b):
    g = grid(b, 2, 2, 3, 3)
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    c = b.node("GeometryNodePointsToCurves", inputs={"Points": (g, "Mesh"), "Weight": (sep, "Y")})
    b.out(c, "Curves")


# --- Set Point Radius / Set ID ----------------------------------------------------

@case("mo_set_point_radius", check_attributes=["radius"])
def _(b):
    p = points_line(b, 6)
    idx = b.node("GeometryNodeInputIndex")
    rad = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 0.3})
    sel = index_mod(b, 2)
    b.out(b.node("GeometryNodeSetPointRadius", inputs={"Points": (p, "Points"), "Selection": (sel, "Result"), "Radius": (rad, "Value")}))


@case("mo_set_id_mesh", check_attributes=["id"])
def _(b):
    g = grid(b, 2, 2, 3, 3)
    idx = b.node("GeometryNodeInputIndex")
    mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 3})
    sel = index_mod(b, 2)
    b.out(b.node("GeometryNodeSetID", inputs={"Geometry": (g, "Mesh"), "Selection": (sel, "Result"), "ID": (mul, "Value")}))


@case("mo_set_id_instances", check_attributes=["id"])
def _(b):
    idx = b.node("GeometryNodeInputIndex")
    mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 5})
    b.out(b.node("GeometryNodeSetID", inputs={"Geometry": (base_instances(b), "Instances"), "ID": (mul, "Value")}))


@case("mo_set_id_points", check_attributes=["id"])
def _(b):
    idx = b.node("GeometryNodeInputIndex")
    mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 2})
    b.out(b.node("GeometryNodeSetID", inputs={"Geometry": (points_line(b, 5), "Points"), "ID": (mul, "Value")}))


# --- Materials ------------------------------------------------------------------

def material_probe(b, geometry, socket, mat_name):
    mi = b.node("GeometryNodeInputMaterialIndex")
    s1 = store(b, geometry, socket, "mi", (mi, "Material Index"), "INT", "FACE")
    ms = b.node("GeometryNodeMaterialSelection", inputs={"Material": material(mat_name)})
    return store(b, s1, "Geometry", "sel", (ms, "Selection"), "BOOLEAN", "FACE")


@case("mo_set_material_selection", check_attributes=["mi", "sel"])
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    s1 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (cube, "Mesh"), "Material": material("MoMatA")})
    s2 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (s1, "Geometry"), "Selection": (index_mod(b, 2), "Result"), "Material": material("MoMatB")})
    b.out(material_probe(b, s2, "Geometry", "MoMatB"))


@case("mo_set_material_three", check_attributes=["mi", "sel"])
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    s1 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (cube, "Mesh"), "Selection": (index_mod(b, 3, 1), "Result"), "Material": material("MoMatA")})
    s2 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (s1, "Geometry"), "Selection": (index_mod(b, 3, 2), "Result"), "Material": material("MoMatB")})
    b.out(material_probe(b, s2, "Geometry", "MoMatA"))


@case("mo_set_material_index", check_attributes=["mi", "sel"])
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    s1 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (cube, "Mesh"), "Material": material("MoMatA")})
    idx = b.node("GeometryNodeInputIndex")
    mod = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 3})
    s2 = b.node("GeometryNodeSetMaterialIndex", inputs={"Geometry": (s1, "Geometry"), "Material Index": (mod, "Value")})
    b.out(material_probe(b, s2, "Geometry", "MoMatA"))


@case("mo_replace_material", check_attributes=["mi", "sel"])
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    s1 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (cube, "Mesh"), "Material": material("MoMatA")})
    s2 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (s1, "Geometry"), "Selection": (index_mod(b, 2), "Result"), "Material": material("MoMatB")})
    r = b.node("GeometryNodeReplaceMaterial", inputs={"Geometry": (s2, "Geometry"), "Old": material("MoMatA"), "New": material("MoMatC")})
    b.out(material_probe(b, r, "Geometry", "MoMatC"))


@case("mo_join_materials", check_attributes=["mi", "sel"])
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    s1 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (cube, "Mesh"), "Material": material("MoMatA")})
    g = grid(b, 1, 1, 3, 3)
    s2 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (g, "Mesh"), "Material": material("MoMatB")})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(s1, "Geometry", join, "Geometry")
    b.link(s2, "Geometry", join, "Geometry")
    b.out(material_probe(b, join, "Geometry", "MoMatB"))


@case("mo_material_selection_delete")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    s1 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (cube, "Mesh"), "Material": material("MoMatA")})
    s2 = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (s1, "Geometry"), "Selection": (index_mod(b, 2), "Result"), "Material": material("MoMatB")})
    ms = b.node("GeometryNodeMaterialSelection", inputs={"Material": material("MoMatB")})
    d = b.node("GeometryNodeDeleteGeometry", domain="FACE", inputs={"Geometry": (s2, "Geometry"), "Selection": (ms, "Selection")})
    out_probe(b, d, "Geometry")


# --- Shade smooth / mesh normals --------------------------------------------------

@case("mo_shade_smooth_face", check_attributes=["sharp_face"])
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    s = b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": (cube, "Mesh"), "Selection": (index_mod(b, 2), "Result"), "Shade Smooth": True})
    b.out(s)


@case("mo_shade_smooth_face_flat", check_attributes=["sharp_face"])
def _(b):
    sph = b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 8, "Rings": 4})
    s = b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": (sph, "Mesh"), "Selection": (index_mod(b, 3), "Result"), "Shade Smooth": False})
    b.out(s)


@case("mo_shade_smooth_edge", check_attributes=["sharp_edge"])
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    s = b.node("GeometryNodeSetShadeSmooth", domain="EDGE", inputs={"Geometry": (cube, "Mesh"), "Selection": (index_mod(b, 3), "Result"), "Shade Smooth": False})
    b.out(s)


@case("mo_shade_smooth_normals")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Vertices X": 3, "Vertices Y": 3, "Vertices Z": 3})
    s = b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": (cube, "Mesh"), "Selection": (index_mod(b, 2), "Result"), "Shade Smooth": True})
    nrm = b.node("GeometryNodeInputNormal")
    m2p = b.node("GeometryNodeMeshToPoints", mode="CORNERS", inputs={"Mesh": (s, "Mesh"), "Position": (nrm, "Normal")})
    b.out(m2p, "Points")


@case("mo_set_mesh_normal_sharpness", check_attributes=["sharp_face", "sharp_edge"])
def _(b):
    sph = b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 8, "Rings": 4})
    sm = b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": (sph, "Mesh"), "Shade Smooth": True})
    n = b.node("GeometryNodeSetMeshNormal", mode="SHARPNESS", inputs={"Mesh": (sm, "Mesh"), "Remove Custom": True, "Edge Sharpness": (index_mod(b, 4), "Result"), "Face Sharpness": (index_mod(b, 5), "Result")})
    b.out(n)


# --- Triangulate ------------------------------------------------------------------

for _q in ("Beauty", "Fixed", "Fixed Alternate", "Shortest Diagonal", "Longest Diagonal"):
    def _mk_tri(q=_q):
        def build(b):
            g = grid(b, 2, 2, 3, 3)
            pos = b.node("GeometryNodeInputPosition")
            sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
            mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (sep, "X"), 1: (sep, "Y")})
            sq = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (sep, "X"), 1: (sep, "X")})
            comb = b.node("ShaderNodeCombineXYZ", inputs={"X": (mul, "Value"), "Z": (sq, "Value")})
            warp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (g, "Mesh"), "Offset": (comb, "Vector")})
            t = b.node("GeometryNodeTriangulate", inputs={"Mesh": (warp, "Geometry"), "Quad Method": q})
            m2p = b.node("GeometryNodeMeshToPoints", mode="FACES", inputs={"Mesh": (t, "Mesh")})
            out_probe(b, m2p, "Points")
        return build
    case("mo_triangulate_quad_" + _q.lower().replace(" ", "_"))(_mk_tri())


for _n in ("Beauty", "Clip"):
    def _mk_ngon(n=_n):
        def build(b):
            c = b.node("GeometryNodeMeshCircle", inputs={"Vertices": 9, "Radius": 1}, fill_type="NGON")
            pos = b.node("GeometryNodeInputPosition")
            sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
            sq = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (sep, "X"), 1: 0.5})
            comb = b.node("ShaderNodeCombineXYZ", inputs={"Y": (sq, "Value")})
            warp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (c, "Mesh"), "Offset": (comb, "Vector")})
            t = b.node("GeometryNodeTriangulate", inputs={"Mesh": (warp, "Geometry"), "N-gon Method": n})
            m2p = b.node("GeometryNodeMeshToPoints", mode="FACES", inputs={"Mesh": (t, "Mesh")})
            out_probe(b, m2p, "Points")
        return build
    case("mo_triangulate_ngon_" + _n.lower())(_mk_ngon())


@case("mo_triangulate_selection")
def _(b):
    cyl = b.node("GeometryNodeMeshCylinder", inputs={"Vertices": 6, "Side Segments": 2, "Fill Segments": 1}, fill_type="NGON")
    t = b.node("GeometryNodeTriangulate", inputs={"Mesh": (cyl, "Mesh"), "Selection": (index_mod(b, 2), "Result")})
    out_probe(b, t, "Mesh")


# --- Mesh Boolean -------------------------------------------------------------------

def boolean_case(op, solver, second="cube"):
    def build(b):
        a = b.node("GeometryNodeMeshCube", inputs={"Size": (2, 2, 2)})
        if second == "cube":
            bb = b.node("GeometryNodeTransform", inputs={"Geometry": (b.node("GeometryNodeMeshCube", inputs={"Size": (1, 1, 1)}), "Mesh"), "Translation": (1, 0.3, 0.4)})
        else:
            bb = b.node("GeometryNodeTransform", inputs={"Geometry": (b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 8, "Rings": 4, "Radius": 0.8}), "Mesh"), "Translation": (1, 0.3, 0.4)})
        node = b.node("GeometryNodeMeshBoolean", operation=op, solver=solver)
        if op == "DIFFERENCE":
            b.link(a, "Mesh", node, "Mesh 1")
            b.link(bb, "Geometry", node, "Mesh 2")
        else:
            b.link(a, "Mesh", node, "Mesh 2")
            b.link(bb, "Geometry", node, "Mesh 2")
        b.out(node, "Mesh")
    return build


for _op in ("UNION", "INTERSECT", "DIFFERENCE"):
    for _solver in ("EXACT", "FLOAT"):
        case(f"mo_boolean_{_op.lower()}_{_solver.lower()}")(boolean_case(_op, _solver))


# --- Convex Hull ------------------------------------------------------------------

@case("mo_convex_hull_points")
def _(b):
    p = points_line(b, 8, (0.3, 0.1, 0))
    idx = b.node("GeometryNodeInputIndex")
    sin = b.node("ShaderNodeMath", operation="SINE", inputs={0: (idx, "Index")})
    cos = b.node("ShaderNodeMath", operation="COSINE", inputs={0: (idx, "Index")})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Y": (sin, "Value"), "Z": (cos, "Value")})
    sp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (p, "Points"), "Offset": (comb, "Vector")})
    b.out(b.node("GeometryNodeConvexHull", inputs={"Geometry": (sp, "Geometry")}), "Convex Hull")


@case("mo_convex_hull_curve")
def _(b):
    s = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 6, "Rotations": 1.5, "Height": 2})
    b.out(b.node("GeometryNodeConvexHull", inputs={"Geometry": (s, "Curve")}), "Convex Hull")


@case("mo_convex_hull_instances")
def _(b):
    b.out(b.node("GeometryNodeConvexHull", inputs={"Geometry": (base_instances(b), "Instances")}), "Convex Hull")


@case("mo_convex_hull_planar")
def _(b):
    b.out(b.node("GeometryNodeConvexHull", inputs={"Geometry": (grid(b, 2, 1, 4, 3), "Mesh")}), "Convex Hull")


# --- Dual mesh ----------------------------------------------------------------------

for _keep in (False, True):
    def _mk_dual(keep=_keep):
        def build(b):
            g = grid(b, 2, 2, 4, 3)
            d = b.node("GeometryNodeDualMesh", inputs={"Mesh": (g, "Mesh"), "Keep Boundaries": keep})
            out_probe(b, d, "Dual Mesh")
        return build
    case("mo_dual_open_keep_" + ("on" if _keep else "off"))(_mk_dual())


@case("mo_dual_closed")
def _(b):
    c = b.node("GeometryNodeMeshCube", inputs={"Vertices X": 3, "Vertices Y": 2, "Vertices Z": 2})
    d = b.node("GeometryNodeDualMesh", inputs={"Mesh": (c, "Mesh")})
    out_probe(b, d, "Dual Mesh")


# --- Extrude --------------------------------------------------------------------

@case("mo_extrude_region")
def _(b):
    g = grid(b, 3, 3, 4, 4)
    sel = index_mod(b, 4, 0)
    idx = b.node("GeometryNodeInputIndex")
    lt = b.node("FunctionNodeCompare", data_type="INT", operation="LESS_THAN", inputs={"A_INT": (idx, "Index"), "B_INT": 5})
    e = b.node("GeometryNodeExtrudeMesh", mode="FACES", inputs={"Mesh": (g, "Mesh"), "Selection": (lt, "Result"), "Offset Scale": 0.7, "Individual": False})
    out_probe(b, e, "Mesh")
    del sel


@case("mo_extrude_region_all")
def _(b):
    c = b.node("GeometryNodeMeshCube", inputs={"Vertices X": 2, "Vertices Y": 2, "Vertices Z": 2})
    e = b.node("GeometryNodeExtrudeMesh", mode="FACES", inputs={"Mesh": (c, "Mesh"), "Selection": (index_mod(b, 2), "Result"), "Offset Scale": 0.5, "Individual": False})
    out_probe(b, e, "Mesh")


@case("mo_extrude_region_offset_field")
def _(b):
    g = grid(b, 3, 3, 4, 4)
    idx = b.node("GeometryNodeInputIndex")
    off = b.node("ShaderNodeCombineXYZ", inputs={"X": 0.1, "Z": (idx, "Index")})
    lt = b.node("FunctionNodeCompare", data_type="INT", operation="GREATER_THAN", inputs={"A_INT": (idx, "Index"), "B_INT": 3})
    e = b.node("GeometryNodeExtrudeMesh", mode="FACES", inputs={"Mesh": (g, "Mesh"), "Selection": (lt, "Result"), "Offset": (off, "Vector"), "Offset Scale": 0.2, "Individual": False})
    out_probe(b, e, "Mesh")


@case("mo_extrude_individual_selection")
def _(b):
    g = grid(b, 3, 3, 4, 4)
    e = b.node("GeometryNodeExtrudeMesh", mode="FACES", inputs={"Mesh": (g, "Mesh"), "Selection": (index_mod(b, 3), "Result"), "Offset Scale": 0.4, "Individual": True})
    out_probe(b, e, "Mesh")


@case("mo_extrude_edges_selection")
def _(b):
    g = grid(b, 2, 2, 3, 3)
    e = b.node("GeometryNodeExtrudeMesh", mode="EDGES", inputs={"Mesh": (g, "Mesh"), "Selection": (index_mod(b, 3), "Result"), "Offset": (0, 0, 1), "Offset Scale": 0.5})
    out_probe(b, e, "Mesh")


@case("mo_extrude_vertices_selection")
def _(b):
    g = grid(b, 2, 2, 3, 3)
    e = b.node("GeometryNodeExtrudeMesh", mode="VERTICES", inputs={"Mesh": (g, "Mesh"), "Selection": (index_mod(b, 2), "Result"), "Offset": (0.1, 0, 1)})
    out_probe(b, e, "Mesh")


@case("mo_extrude_top_side", check_attributes=["top", "side"])
def _(b):
    g = grid(b, 3, 3, 4, 4)
    e = b.node("GeometryNodeExtrudeMesh", mode="FACES", inputs={"Mesh": (g, "Mesh"), "Selection": (index_mod(b, 2), "Result"), "Offset Scale": 0.3, "Individual": False})
    s1 = store(b, e, "Mesh", "top", (e, "Top"), "BOOLEAN", "FACE")
    s2 = store(b, s1, "Geometry", "side", (e, "Side"), "BOOLEAN", "FACE")
    b.out(s2)


# --- Subdivision -------------------------------------------------------------------

@case("mo_subsurf_edge_crease")
def _(b):
    c = b.node("GeometryNodeMeshCube")
    s = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (c, "Mesh"), "Level": 2, "Edge Crease": (index_mod(b, 3), "Result")})
    out_probe(b, s, "Mesh")


@case("mo_subsurf_edge_crease_value")
def _(b):
    c = b.node("GeometryNodeMeshCube")
    s = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (c, "Mesh"), "Level": 1, "Edge Crease": 0.5})
    out_probe(b, s, "Mesh")


@case("mo_subsurf_vertex_crease")
def _(b):
    c = b.node("GeometryNodeMeshCube")
    s = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (c, "Mesh"), "Level": 2, "Vertex Crease": (index_mod(b, 2), "Result")})
    out_probe(b, s, "Mesh")


for _bs in ("All", "Keep Corners"):
    def _mk_bs(bs=_bs):
        def build(b):
            g = grid(b, 2, 2, 3, 3)
            s = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (g, "Mesh"), "Level": 2, "Boundary Smooth": bs})
            out_probe(b, s, "Mesh")
        return build
    case("mo_subsurf_boundary_" + _bs.lower().replace(" ", "_"))(_mk_bs())


@case("mo_subsurf_no_limit")
def _(b):
    c = b.node("GeometryNodeMeshCube")
    s = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (c, "Mesh"), "Level": 2, "Limit Surface": False})
    out_probe(b, s, "Mesh")


@case("mo_subsurf_no_limit_grid")
def _(b):
    g = grid(b, 2, 2, 3, 3)
    s = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (g, "Mesh"), "Level": 1, "Limit Surface": False, "Boundary Smooth": "All"})
    out_probe(b, s, "Mesh")


@case("mo_subsurf_tri_ngon")
def _(b):
    c = b.node("GeometryNodeMeshCone", inputs={"Vertices": 5, "Side Segments": 1, "Fill Segments": 1}, fill_type="NGON")
    s = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (c, "Mesh"), "Level": 1})
    out_probe(b, s, "Mesh")


for _uv in ("None", "Keep Corners", "Keep Boundaries", "All"):
    def _mk_uv(uv=_uv):
        def build(b):
            g = grid(b, 2, 2, 3, 3)
            s = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (g, "Mesh"), "Level": 1, "UV Smooth": uv})
            b.out(s)
        return build
    case("mo_subsurf_uv_" + _uv.lower().replace(" ", "_"), check_attributes=["uv_map"])(_mk_uv())


@case("mo_subdivide_levels_tri")
def _(b):
    c = b.node("GeometryNodeMeshCone", inputs={"Vertices": 5, "Side Segments": 1, "Fill Segments": 1}, fill_type="NGON")
    s = b.node("GeometryNodeSubdivideMesh", inputs={"Mesh": (c, "Mesh"), "Level": 2})
    out_probe(b, s, "Mesh")


@case("mo_subdivide_level0")
def _(b):
    c = b.node("GeometryNodeMeshCube")
    out_probe(b, b.node("GeometryNodeSubdivideMesh", inputs={"Mesh": (c, "Mesh"), "Level": 0}), "Mesh")


@case("mo_subdivide_uv", check_attributes=["uv_map"])
def _(b):
    c = b.node("GeometryNodeMeshCube")
    b.out(b.node("GeometryNodeSubdivideMesh", inputs={"Mesh": (c, "Mesh"), "Level": 2}))


# --- Scale elements / flip / split ------------------------------------------------

@case("mo_scale_edges")
def _(b):
    g = grid(b, 2, 2, 4, 4)
    s = b.node("GeometryNodeScaleElements", domain="EDGE", inputs={"Geometry": (g, "Mesh"), "Selection": (index_mod(b, 3), "Result"), "Scale": 0.5})
    out_probe(b, s, "Geometry")


@case("mo_scale_faces_single_axis")
def _(b):
    g = grid(b, 2, 2, 4, 4)
    s = b.node("GeometryNodeScaleElements", domain="FACE", inputs={"Geometry": (g, "Mesh"), "Scale": 0.3, "Scale Mode": "Single Axis", "Axis": (1, 1, 0)})
    out_probe(b, s, "Geometry")


@case("mo_scale_edges_single_axis_center")
def _(b):
    g = grid(b, 2, 2, 4, 4)
    s = b.node("GeometryNodeScaleElements", domain="EDGE", inputs={"Geometry": (g, "Mesh"), "Scale": 1.5, "Center": (0.1, 0.2, 0.3), "Scale Mode": "Single Axis", "Axis": (0, 1, 1)})
    out_probe(b, s, "Geometry")


@case("mo_scale_faces_connected")
def _(b):
    g = grid(b, 2, 2, 4, 4)
    idx = b.node("GeometryNodeInputIndex")
    lt = b.node("FunctionNodeCompare", data_type="INT", operation="LESS_THAN", inputs={"A_INT": (idx, "Index"), "B_INT": 4})
    s = b.node("GeometryNodeScaleElements", domain="FACE", inputs={"Geometry": (g, "Mesh"), "Selection": (lt, "Result"), "Scale": 0.4})
    out_probe(b, s, "Geometry")


@case("mo_flip_faces_partial")
def _(b):
    c = b.node("GeometryNodeMeshCube")
    f = b.node("GeometryNodeFlipFaces", inputs={"Mesh": (c, "Mesh"), "Selection": (index_mod(b, 2), "Result")})
    nrm = b.node("GeometryNodeInputNormal")
    m2p = b.node("GeometryNodeMeshToPoints", mode="FACES", inputs={"Mesh": (f, "Mesh"), "Position": (nrm, "Normal")})
    out_probe(b, m2p, "Points")


@case("mo_flip_faces_corners")
def _(b):
    c = b.node("GeometryNodeMeshCube")
    f = b.node("GeometryNodeFlipFaces", inputs={"Mesh": (c, "Mesh"), "Selection": (index_mod(b, 2), "Result")})
    m2p = b.node("GeometryNodeMeshToPoints", mode="CORNERS", inputs={"Mesh": (f, "Mesh")})
    out_probe(b, m2p, "Points")


@case("mo_split_edges_partial")
def _(b):
    c = b.node("GeometryNodeMeshCube", inputs={"Vertices X": 3, "Vertices Y": 3, "Vertices Z": 3})
    s = b.node("GeometryNodeSplitEdges", inputs={"Mesh": (c, "Mesh"), "Selection": (index_mod(b, 3), "Result")})
    out_probe(b, s, "Mesh")


@case("mo_split_edges_grid_partial")
def _(b):
    g = grid(b, 2, 2, 4, 4)
    s = b.node("GeometryNodeSplitEdges", inputs={"Mesh": (g, "Mesh"), "Selection": (index_mod(b, 4, 1), "Result")})
    out_probe(b, s, "Mesh")


# --- Bounding box ---------------------------------------------------------------

@case("mo_bounding_box_curve")
def _(b):
    s = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 6, "Rotations": 1.3, "Height": 2})
    b.out(b.node("GeometryNodeBoundBox", inputs={"Geometry": (s, "Curve")}), "Bounding Box")


@case("mo_bounding_box_bezier")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 6, "Start Handle": (-0.5, 2, 0), "End Handle": (0.5, -2, 1)})
    b.out(b.node("GeometryNodeBoundBox", inputs={"Geometry": (seg, "Curve")}), "Bounding Box")


@case("mo_bounding_box_points_radius")
def _(b):
    p = points_line(b, 4, (1, 0.5, 0), 0.4)
    b.out(b.node("GeometryNodeBoundBox", inputs={"Geometry": (p, "Points"), "Use Radius": True}), "Bounding Box")


@case("mo_bounding_box_points_no_radius")
def _(b):
    p = points_line(b, 4, (1, 0.5, 0), 0.4)
    b.out(b.node("GeometryNodeBoundBox", inputs={"Geometry": (p, "Points"), "Use Radius": False}), "Bounding Box")


@case("mo_bounding_box_instances")
def _(b):
    b.out(b.node("GeometryNodeBoundBox", inputs={"Geometry": (base_instances(b), "Instances")}), "Bounding Box")


@case("mo_bounding_box_mixed_minmax")
def _(b):
    bb = b.node("GeometryNodeBoundBox", inputs={"Geometry": (mixed(b), "Geometry")})
    line = b.node("GeometryNodeMeshLine", mode="END_POINTS", inputs={"Count": 2, "Start Location": (bb, "Min"), "Offset": (bb, "Max")})
    b.out(line)


# --- UV ---------------------------------------------------------------------------

@case("mo_uv_unwrap_grid", check_attributes=["uv"])
def _(b):
    g = grid(b, 2, 1, 4, 3)
    uv = b.node("GeometryNodeUVUnwrap")
    b.out(store(b, g, "Mesh", "uv", (uv, "UV"), "FLOAT2", "CORNER"))


@case("mo_uv_unwrap_cube_seams", check_attributes=["uv"])
def _(b):
    c = b.node("GeometryNodeMeshCube")
    uv = b.node("GeometryNodeUVUnwrap", inputs={"Seam": True, "Method": "Conformal"})
    b.out(store(b, c, "Mesh", "uv", (uv, "UV"), "FLOAT2", "CORNER"))


@case("mo_uv_pack_islands", check_attributes=["uv"])
def _(b):
    c = b.node("GeometryNodeMeshCube")
    attr = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR", inputs={"Name": "uv_map"})
    pack = b.node("GeometryNodeUVPackIslands", inputs={"UV": (attr, "Attribute"), "Rotate": False})
    b.out(store(b, c, "Mesh", "uv", (pack, "UV"), "FLOAT2", "CORNER"))


@case("mo_uv_tangent", check_attributes=["tan"])
def _(b):
    g = grid(b, 2, 2, 3, 3)
    attr = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR", inputs={"Name": "uv_map"})
    tan = b.node("GeometryNodeUVTangent", inputs={"UV": (attr, "Attribute")})
    b.out(store(b, g, "Mesh", "tan", (tan, "Tangent"), "FLOAT_VECTOR", "CORNER"))


# --- Operations inside instances (geometry::foreach_real_geometry) ------------

@case("mo_subsurf_in_instances")
def _(b):
    s = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (base_instances(b), "Instances"), "Level": 1})
    out_probe(b, realize(b, s, "Mesh"), "Geometry")


@case("mo_subsurf_in_instances_count")
def _(b):
    b.out(b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (base_instances(b), "Instances"), "Level": 1}))


@case("mo_delete_in_instances")
def _(b):
    d = b.node("GeometryNodeDeleteGeometry", domain="FACE", inputs={"Geometry": (nested_instances(b), "Instances"), "Selection": (index_mod(b, 2), "Result")})
    out_probe(b, realize(b, d, "Geometry"), "Geometry")


@case("mo_triangulate_mixed")
def _(b):
    t = b.node("GeometryNodeTriangulate", inputs={"Mesh": (mixed(b), "Geometry")})
    out_probe(b, realize(b, t, "Mesh"), "Geometry")


@case("mo_extrude_in_instances")
def _(b):
    e = b.node("GeometryNodeExtrudeMesh", mode="FACES", inputs={"Mesh": (base_instances(b), "Instances"), "Offset Scale": 0.2, "Individual": False})
    out_probe(b, realize(b, e, "Mesh"), "Geometry")


@case("mo_merge_in_instances")
def _(b):
    g = grid(b, 1, 1, 4, 4)
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 2, "Offset": (2, 0, 0)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (line, "Mesh"), "Instance": (g, "Mesh")})
    m = b.node("GeometryNodeMergeByDistance", inputs={"Geometry": (iop, "Instances"), "Distance": 0.4})
    out_probe(b, realize(b, m, "Geometry"), "Geometry")
