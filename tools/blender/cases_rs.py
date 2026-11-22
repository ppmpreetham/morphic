# Cases for the last nodes without Blender goldens (prefix "rs_", auto-loaded).
# `case`, `Builder`, `find_socket`, `new_case_tree`, `math` are injected globals.
#
# Field outputs are made visible as Set Position offsets scaled by (index + 1), so both
# the values and their order show up in the position checksum.


def index_scale(b, scale=0.1):
    idx = b.node("GeometryNodeInputIndex")
    add = b.node("ShaderNodeMath", operation="ADD", inputs={0: (idx, "Index"), 1: 1.0})
    return b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (add, "Value"), 1: scale})


def offset_by(b, geometry, vector):
    """Moves `geometry` by `vector` * (index + 1) * 0.1."""
    s = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: vector, "Scale": (index_scale(b), "Value")})
    return b.node("GeometryNodeSetPosition", inputs={"Geometry": geometry, "Offset": (s, "Vector")})


def combine(b, x=0.0, y=0.0, z=0.0):
    return b.node("ShaderNodeCombineXYZ", inputs={"X": x, "Y": y, "Z": z})


def bezier_mixed(b):
    """A Bezier circle with a mix of handle types on both sides."""
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 8, "Radius": 1.5})
    st = b.node("GeometryNodeCurveSplineType", spline_type="BEZIER", inputs={"Curve": (circle, "Curve")})
    idx = b.node("GeometryNodeInputIndex")
    mod3 = b.node("ShaderNodeMath", operation="FLOORED_MODULO", inputs={0: (idx, "Index"), 1: 3.0})
    is0 = b.node("FunctionNodeCompare", data_type="FLOAT", operation="EQUAL", inputs={"A": (mod3, "Value"), "B": 0.0})
    is1 = b.node("FunctionNodeCompare", data_type="FLOAT", operation="EQUAL", inputs={"A": (mod3, "Value"), "B": 1.0})
    mod2 = b.node("ShaderNodeMath", operation="FLOORED_MODULO", inputs={0: (idx, "Index"), 1: 2.0})
    h1 = b.node("GeometryNodeCurveSetHandles", handle_type="VECTOR", mode={"LEFT"}, inputs={"Curve": (st, "Curve"), "Selection": (is0, "Result")})
    h2 = b.node("GeometryNodeCurveSetHandles", handle_type="FREE", mode={"RIGHT"}, inputs={"Curve": (h1, "Curve"), "Selection": (is1, "Result")})
    h3 = b.node("GeometryNodeCurveSetHandles", handle_type="ALIGN", mode={"LEFT", "RIGHT"}, inputs={"Curve": (h2, "Curve"), "Selection": (mod2, "Value")})
    return h3, "Curve"


# --- Handle Type Selection ----------------------------------------------------------

for _ht in ("FREE", "AUTO", "VECTOR", "ALIGN"):
    def _make(ht=_ht):
        def build(b):
            geo = bezier_mixed(b)
            sels = [b.node("GeometryNodeCurveHandleTypeSelection", handle_type=ht, mode=m) for m in ({"LEFT"}, {"RIGHT"}, {"LEFT", "RIGHT"})]
            vec = combine(b, (sels[0], "Selection"), (sels[1], "Selection"), (sels[2], "Selection"))
            # Join with a poly line: the selection is false on non-Bezier curves.
            line = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
            join = b.node("GeometryNodeJoinGeometry")
            b.link(geo[0], geo[1], join, "Geometry")
            b.link(line, "Curve", join, "Geometry")
            b.out(offset_by(b, (join, "Geometry"), (vec, "Vector")))
        return build
    case("rs_handle_type_selection_" + _ht.lower())(_make())


# --- Curve Handle Positions -----------------------------------------------------------

for _rel in (False, True):
    def _make(rel=_rel):
        def build(b):
            geo = bezier_mixed(b)
            hp = b.node("GeometryNodeInputCurveHandlePositions", inputs={"Relative": rel})
            add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (hp, "Left")})
            sc = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: (hp, "Right"), "Scale": 0.5})
            b.link(sc, "Vector", add, 1)
            b.out(offset_by(b, geo, (add, "Vector")))
        return build
    case("rs_handle_positions_" + ("relative" if _rel else "absolute"))(_make())


@case("rs_handle_positions_poly")
def _(b):
    line = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (2, 1, 0)})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (line, "Curve"), "Count": 4})
    hp = b.node("GeometryNodeInputCurveHandlePositions", inputs={"Relative": False})
    add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (hp, "Left"), 1: (hp, "Right")})
    b.out(offset_by(b, (res, "Curve"), (add, "Vector")))


# --- Curve Tilt, Spline Cyclic, Spline Resolution ----------------------------------------

def two_splines(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5})
    line = b.node("GeometryNodeCurvePrimitiveLine", inputs={"Start": (0, 0, 1), "End": (2, 0, 1)})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (line, "Curve"), "Count": 4})
    sr = b.node("GeometryNodeSetSplineResolution", inputs={"Geometry": (res, "Curve"), "Resolution": 7})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(circle, "Curve", join, "Geometry")
    b.link(sr, "Geometry", join, "Geometry")
    return join


@case("rs_curve_tilt")
def _(b):
    geo = two_splines(b)
    idx = b.node("GeometryNodeInputIndex")
    tv = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 0.37})
    tilt = b.node("GeometryNodeSetCurveTilt", inputs={"Curve": (geo, "Geometry"), "Tilt": (tv, "Value")})
    t = b.node("GeometryNodeInputCurveTilt")
    vec = combine(b, (t, "Tilt"))
    b.out(offset_by(b, (tilt, "Curve"), (vec, "Vector")))


@case("rs_spline_cyclic_resolution")
def _(b):
    geo = two_splines(b)
    cyc = b.node("GeometryNodeInputSplineCyclic")
    res = b.node("GeometryNodeInputSplineResolution")
    vec = combine(b, (cyc, "Cyclic"), (res, "Resolution"))
    b.out(offset_by(b, (geo, "Geometry"), (vec, "Vector")))


@case("rs_spline_cyclic_resolution_mesh")
def _(b):
    # On a mesh, the curve inputs read nothing (zero).
    grid = b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 3, "Vertices Y": 2})
    cyc = b.node("GeometryNodeInputSplineCyclic")
    res = b.node("GeometryNodeInputSplineResolution")
    t = b.node("GeometryNodeInputCurveTilt")
    vec = combine(b, (cyc, "Cyclic"), (res, "Resolution"), (t, "Tilt"))
    b.out(offset_by(b, (grid, "Mesh"), (vec, "Vector")))


# --- Offset Point in Curve ---------------------------------------------------------------

for _name, _offset in (("forward", 2), ("backward", -3)):
    def _make(offset=_offset):
        def build(b):
            geo = two_splines(b)
            op = b.node("GeometryNodeOffsetPointInCurve", inputs={"Offset": offset})
            vec = combine(b, (op, "Is Valid Offset"), (op, "Point Index"))
            b.out(offset_by(b, (geo, "Geometry"), (vec, "Vector")))
        return build
    case("rs_offset_point_in_curve_" + _name)(_make())


@case("rs_offset_point_in_curve_index_input")
def _(b):
    geo = two_splines(b)
    idx = b.node("GeometryNodeInputIndex")
    pi = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 8.0, 1: (idx, "Index")})
    op = b.node("GeometryNodeOffsetPointInCurve", inputs={"Point Index": (pi, "Value"), "Offset": 1})
    vec = combine(b, (op, "Is Valid Offset"), (op, "Point Index"))
    b.out(offset_by(b, (geo, "Geometry"), (vec, "Vector")))


# --- Interpolate Curves -------------------------------------------------------------------

def guide_curves(b, count_x=3, count_y=2):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 4, "Size Y": 3, "Vertices X": count_x, "Vertices Y": count_y})
    pts = b.node("GeometryNodeMeshToPoints", inputs={"Mesh": (grid, "Mesh")})
    line = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 1)})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (line, "Curve"), "Count": 5})
    inst = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (pts, "Points"), "Instance": (res, "Curve")})
    real = b.node("GeometryNodeRealizeInstances", inputs={"Geometry": (inst, "Instances")})
    # Bend each guide differently: x += z^2 * (curve index * 0.3 + 0.2), y += z * curve index * 0.1.
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    sq = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (sep, "Z"), 1: (sep, "Z")})
    ci = b.node("GeometryNodeCurveOfPoint")
    k = b.node("ShaderNodeMath", operation="MULTIPLY_ADD", inputs={0: (ci, "Curve Index"), 1: 0.3, 2: 0.2})
    dx = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (sq, "Value"), 1: (k, "Value")})
    k2 = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (ci, "Curve Index"), 1: 0.1})
    dy = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (sep, "Z"), 1: (k2, "Value")})
    off = combine(b, (dx, "Value"), (dy, "Value"))
    return b.node("GeometryNodeSetPosition", inputs={"Geometry": (real, "Geometry"), "Offset": (off, "Vector")})


def scatter_points(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 3.3, "Size Y": 2.1, "Vertices X": 4, "Vertices Y": 3})
    tr = b.node("GeometryNodeTransform", inputs={"Geometry": (grid, "Mesh"), "Translation": (0.13, 0.07, 0), "Rotation": (0, 0, 0.2)})
    return b.node("GeometryNodeMeshToPoints", inputs={"Mesh": (tr, "Geometry")})


for _neighbors in (1, 3, 4):
    def _make(neighbors=_neighbors):
        def build(b):
            guides = guide_curves(b)
            pts = scatter_points(b)
            ic = b.node("GeometryNodeInterpolateCurves", inputs={"Guide Curves": (guides, "Geometry"), "Points": (pts, "Points"), "Max Neighbors": neighbors})
            vec = combine(b, (ic, "Closest Index"), (ic, "Closest Weight"))
            s = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: (vec, "Vector"), "Scale": 0.01})
            b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (ic, "Curves"), "Offset": (s, "Vector")}))
        return build
    case("rs_interpolate_curves_n%d" % _neighbors)(_make())


@case("rs_interpolate_curves_groups")
def _(b):
    guides = guide_curves(b)
    pts = scatter_points(b)
    ci = b.node("GeometryNodeInputIndex")  # curve index on the guide curve domain
    gg = b.node("ShaderNodeMath", operation="FLOORED_MODULO", inputs={0: (ci, "Index"), 1: 2.0})
    pg = b.node("ShaderNodeMath", operation="FLOORED_MODULO", inputs={0: (b.node("GeometryNodeInputIndex"), "Index"), 1: 2.0})
    ic = b.node("GeometryNodeInterpolateCurves", inputs={
        "Guide Curves": (guides, "Geometry"), "Points": (pts, "Points"), "Max Neighbors": 2,
        "Guide Group ID": (gg, "Value"), "Point Group ID": (pg, "Value"), "Point Up": (0.2, 0.1, 1.0),
    })
    vec = combine(b, (ic, "Closest Index"), (ic, "Closest Weight"))
    s = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: (vec, "Vector"), "Scale": 0.01})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (ic, "Curves"), "Offset": (s, "Vector")}))


@case("rs_interpolate_curves_resample")
def _(b):
    # Guides with differing point counts.
    guides = guide_curves(b)
    idx = b.node("GeometryNodeInputIndex")
    cnt = b.node("ShaderNodeMath", operation="ADD", inputs={0: (idx, "Index"), 1: 3.0})
    rs = b.node("GeometryNodeResampleCurve", inputs={"Curve": (guides, "Geometry"), "Count": (cnt, "Value")})
    pts = scatter_points(b)
    ic = b.node("GeometryNodeInterpolateCurves", inputs={"Guide Curves": (rs, "Curve"), "Points": (pts, "Points"), "Max Neighbors": 3})
    b.out(ic, "Curves")


# --- Set Geometry Name, Deform Curves on Surface, Import Text --------------------------------

@case("rs_set_geometry_name")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1, 2, 3)})
    b.out(b.node("GeometryNodeSetGeometryName", inputs={"Geometry": (cube, "Mesh"), "Name": "Box"}))


@case("rs_deform_curves_on_surface_passthrough")
def _(b):
    # Outside a Curves object with a surface, the node leaves the curves unchanged.
    line = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (1, 2, 0)})
    b.out(b.node("GeometryNodeDeformCurvesOnSurface", inputs={"Curves": (line, "Curve")}))


@case("rs_import_text_missing")
def _(b):
    text = b.node("GeometryNodeImportText", inputs={"Path": "//does_not_exist.txt"})
    length = b.node("FunctionNodeStringLength")
    b.link(text, "String", length, "String")
    vec = combine(b, (length, "Length"), 1.0)
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 3})
    b.out(offset_by(b, (line, "Mesh"), (vec, "Vector")))


# --- White Noise ------------------------------------------------------------------------------

for _dims in ("1D", "2D", "3D", "4D"):
    def _make(dims=_dims):
        def build(b):
            grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 3, "Size Y": 2, "Vertices X": 7, "Vertices Y": 5})
            pos = b.node("GeometryNodeInputPosition")
            sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
            w = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (sep, "X"), 1: 1.7})
            wn = b.node("ShaderNodeTexWhiteNoise", noise_dimensions=dims, inputs={"Vector": (pos, "Position"), "W": (w, "Value")})
            add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (wn, "Color")})
            v = combine(b, 0.0, 0.0, (wn, "Value"))
            b.link(v, "Vector", add, 1)
            b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (grid, "Mesh"), "Offset": (add, "Vector")}))
        return build
    case("rs_white_noise_" + _dims.lower())(_make())


# --- Vector Rotate ----------------------------------------------------------------------------

for _rt in ("AXIS_ANGLE", "X_AXIS", "Y_AXIS", "Z_AXIS", "EULER_XYZ"):
    for _inv in (False, True):
        def _make(rt=_rt, inv=_inv):
            def build(b):
                grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 3, "Size Y": 2, "Vertices X": 4, "Vertices Y": 3})
                pos = b.node("GeometryNodeInputPosition")
                idx = b.node("GeometryNodeInputIndex")
                ang = b.node("ShaderNodeMath", operation="MULTIPLY_ADD", inputs={0: (idx, "Index"), 1: 0.3, 2: 0.1})
                rot = combine(b, (ang, "Value"), 0.4, -0.7)
                vr = b.node("ShaderNodeVectorRotate", rotation_type=rt, invert=inv, inputs={
                    "Vector": (pos, "Position"), "Center": (0.3, -0.2, 0.5), "Axis": (1.0, 2.0, 0.5),
                    "Angle": (ang, "Value"), "Rotation": (rot, "Vector"),
                })
                b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (grid, "Mesh"), "Position": (vr, "Vector")}))
            return build
        case("rs_vector_rotate_%s%s" % (_rt.lower(), "_invert" if _inv else ""))(_make())


@case("rs_vector_rotate_zero_axis")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 3, "Vertices Y": 3})
    pos = b.node("GeometryNodeInputPosition")
    vr = b.node("ShaderNodeVectorRotate", rotation_type="AXIS_ANGLE", inputs={"Vector": (pos, "Position"), "Axis": (0, 0, 0), "Angle": 1.0})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (grid, "Mesh"), "Position": (vr, "Vector")}))


# --- Cube Grid Topology -----------------------------------------------------------------------

@case("rs_cube_grid_topology_points")
def _(b):
    topo = b.node("GeometryNodeCubeGridTopology", inputs={
        "Bounds Min": (-1, -0.5, 0), "Bounds Max": (2, 1, 1), "Resolution X": 5, "Resolution Y": 3, "Resolution Z": 2,
    })
    pts = b.node("GeometryNodeGridToPoints", data_type="BOOLEAN", inputs={"Grid": (topo, "Topology")})
    b.out(pts, "Points")


@case("rs_cube_grid_topology_min")
def _(b):
    topo = b.node("GeometryNodeCubeGridTopology", inputs={
        "Bounds Min": (0, 0, 0), "Bounds Max": (1, 2, 1), "Resolution X": 3, "Resolution Y": 4, "Resolution Z": 2,
        "Min X": 2, "Min Y": -1, "Min Z": 5,
    })
    pts = b.node("GeometryNodeGridToPoints", data_type="BOOLEAN", inputs={"Grid": (topo, "Topology")})
    vec = combine(b, (pts, "X"), (pts, "Y"), (pts, "Z"))
    s = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: (vec, "Vector"), "Scale": 0.01})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (pts, "Points"), "Offset": (s, "Vector")}))


@case("rs_cube_grid_topology_field_to_grid")
def _(b):
    topo = b.node("GeometryNodeCubeGridTopology", inputs={
        "Bounds Min": (-1, -1, -1), "Bounds Max": (1, 1, 1), "Resolution X": 12, "Resolution Y": 12, "Resolution Z": 12,
    })
    f2g = b.node("GeometryNodeFieldToGrid", data_type="BOOLEAN")
    f2g.grid_items.new("FLOAT", "Value")
    b.link(topo, "Topology", f2g, "Topology")
    pos = b.node("GeometryNodeInputPosition")
    length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
    d = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 0.8, 1: (length, "Value")})
    b.links.new(d.outputs[0], [s for s in f2g.inputs if s.type == "VALUE"][0])
    out_socket = [s for s in f2g.outputs if s.type == "VALUE"][0]
    g2m = b.nodes.new("GeometryNodeGridToMesh")
    b.links.new(out_socket, find_socket(g2m.inputs, "Grid"))
    find_socket(g2m.inputs, "Threshold").default_value = 0.0
    b.out(g2m)


@case("rs_cube_grid_topology_invalid")
def _(b):
    topo = b.node("GeometryNodeCubeGridTopology", inputs={"Bounds Min": (1, 0, 0), "Bounds Max": (0, 1, 1), "Resolution X": 3})
    pts = b.node("GeometryNodeGridToPoints", data_type="BOOLEAN", inputs={"Grid": (topo, "Topology")})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(pts, "Points", join, "Geometry")
    b.link(b.node("GeometryNodeMeshLine", inputs={"Count": 2}), "Mesh", join, "Geometry")
    b.out(join)


# --- Grid Advect ------------------------------------------------------------------------------

def advect_case(scheme, limiter, time_step=0.25):
    def build(b):
        cube = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 12, "Resolution Y": 12, "Resolution Z": 12, "Min": (-1, -1, -1), "Max": (1, 1, 1)})
        density = b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density"})
        # Sphere density field on the cube's topology.
        f2g = b.node("GeometryNodeFieldToGrid", data_type="FLOAT")
        f2g.grid_items.new("FLOAT", "Value")
        f2g.grid_items.new("VECTOR", "Velocity")
        b.link(density, "Grid", f2g, "Topology")
        pos = b.node("GeometryNodeInputPosition")
        length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
        d = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 0.7, 1: (length, "Value")})
        swirl = b.node("ShaderNodeVectorMath", operation="CROSS_PRODUCT", inputs={0: (pos, "Position"), 1: (0, 0, 1)})
        vel = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (swirl, "Vector"), 1: (0.6, 0.2, 0.3)})
        ins = [s for s in f2g.inputs if s.type in ("VALUE", "VECTOR") and s.name != "Topology"]
        outs = [s for s in f2g.outputs if s.type in ("VALUE", "VECTOR")]
        b.links.new(d.outputs[0], ins[0])
        b.links.new(vel.outputs[0], ins[1])
        adv = b.nodes.new("GeometryNodeGridAdvect")
        adv.data_type = "FLOAT"
        b.links.new(outs[0], find_socket(adv.inputs, "Grid"))
        b.links.new(outs[1], find_socket(adv.inputs, "Velocity"))
        find_socket(adv.inputs, "Time Step").default_value = time_step
        find_socket(adv.inputs, "Integration Scheme").default_value = scheme
        find_socket(adv.inputs, "Limiter").default_value = limiter
        st = b.node("GeometryNodeStoreNamedGrid", data_type="FLOAT", inputs={"Name": "adv"})
        b.links.new(adv.outputs[0], find_socket(st.inputs, "Grid"))
        b.out(st, "Volume")
    return build


for _scheme, _limiter in (
    ("Semi-Lagrangian", "None"), ("Midpoint", "None"), ("Runge-Kutta 3", "Clamp"),
    ("Runge-Kutta 4", "None"), ("MacCormack", "Clamp"), ("BFECC", "Revert"), ("BFECC", "None"),
):
    case("rs_grid_advect_%s_%s" % (_scheme.lower().replace(" ", "").replace("-", ""), _limiter.lower()))(advect_case(_scheme, _limiter))
