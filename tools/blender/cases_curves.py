# Curve-family parity cases (auto-loaded by generate_parity_goldens.py).
# `case`, `Builder`, `find_socket`, `new_case_tree`, `math` are injected globals.
#
# Many cases end with `probe`, a Set Position whose offset is position * index * 0.1,
# which makes the position checksum sensitive to point order (not only the point set).


def probe(b, node, socket):
    pos = b.node("GeometryNodeInputPosition")
    idx = b.node("GeometryNodeInputIndex")
    mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 0.1})
    scale = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: (pos, "Position"), "Scale": (mul, "Value")})
    return b.node("GeometryNodeSetPosition", inputs={"Geometry": (node, socket), "Offset": (scale, "Vector")})


def out_probe(b, node, socket):
    b.out(probe(b, node, socket))


# --- primitives -------------------------------------------------------------

@case("curve_circle_order")
def _(b):
    out_probe(b, b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 7, "Radius": 1.5}), "Curve")


@case("curve_circle_points_mode")
def _(b):
    c = b.node("GeometryNodeCurvePrimitiveCircle", mode="POINTS", inputs={"Resolution": 6, "Point 1": (-1, 0, 0.5), "Point 2": (0.3, 1.2, 0), "Point 3": (1, -0.2, 0)})
    out_probe(b, c, "Curve")


@case("curve_line_direction")
def _(b):
    out_probe(b, b.node("GeometryNodeCurvePrimitiveLine", mode="DIRECTION", inputs={"Start": (1, 0, 0), "Direction": (1, 2, 2), "Length": 3}), "Curve")


@case("curve_quad_rectangle_order")
def _(b):
    out_probe(b, b.node("GeometryNodeCurvePrimitiveQuadrilateral", inputs={"Width": 3, "Height": 1}), "Curve")


for _mode, _inputs in (
    ("PARALLELOGRAM", {"Width": 2, "Height": 1.5, "Offset": 0.7}),
    ("TRAPEZOID", {"Bottom Width": 4, "Top Width": 1.5, "Offset": 0.4, "Height": 2}),
    ("KITE", {"Width": 2, "Bottom Height": 3, "Top Height": 1.2}),
    ("POINTS", {"Point 1": (0, 0, 0), "Point 2": (2, 0, 1), "Point 3": (2, 3, 0), "Point 4": (-1, 2, 0)}),
):
    def _make(mode=_mode, inputs=_inputs):
        def build(b):
            out_probe(b, b.node("GeometryNodeCurvePrimitiveQuadrilateral", mode=mode, inputs=inputs), "Curve")
        return build
    case("curve_quad_" + _mode.lower())(_make())


@case("curve_star_order")
def _(b):
    out_probe(b, b.node("GeometryNodeCurveStar", inputs={"Points": 5, "Inner Radius": 0.7, "Outer Radius": 2, "Twist": 0.2}), "Curve")


@case("curve_spiral_reverse")
def _(b):
    out_probe(b, b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 10, "Rotations": 1.5, "Start Radius": 0.5, "End Radius": 2, "Height": 3, "Reverse": True}), "Curve")


@case("curve_arc_radius")
def _(b):
    out_probe(b, b.node("GeometryNodeCurveArc", mode="RADIUS", inputs={"Resolution": 9, "Radius": 2, "Start Angle": 0.3, "Sweep Angle": 4.0, "Connect Center": True}), "Curve")


@case("curve_arc_radius_invert")
def _(b):
    out_probe(b, b.node("GeometryNodeCurveArc", mode="RADIUS", inputs={"Resolution": 7, "Radius": 1, "Sweep Angle": 1.5, "Invert Arc": True}), "Curve")


@case("curve_arc_points")
def _(b):
    out_probe(b, b.node("GeometryNodeCurveArc", mode="POINTS", inputs={"Resolution": 10, "Start": (-1, 0, 0), "Middle": (0, 1.5, 0.3), "End": (1.5, 0, 0), "Offset Angle": 0.2}), "Curve")


@case("curve_quadratic_bezier")
def _(b):
    out_probe(b, b.node("GeometryNodeCurveQuadraticBezier", inputs={"Resolution": 9, "Start": (-1, 0, 0), "Middle": (0, 2, 1), "End": (2, 0, 0)}), "Curve")


@case("curve_bezier_segment_evaluated")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 7, "Start": (-1, 0, 0), "Start Handle": (-0.5, 1, 0), "End Handle": (0.5, -1, 0.5), "End": (1, 0, 0)})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (seg, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_bezier_segment_offset_count")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", mode="OFFSET", inputs={"Resolution": 12, "Start": (0, 0, 0), "Start Handle": (0, 1, 0), "End Handle": (1, 1, 0), "End": (2, 0, 0)})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (seg, "Curve"), "Count": 9})
    out_probe(b, res, "Curve")


# --- resample ---------------------------------------------------------------

@case("curve_resample_length")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 8, "Radius": 1})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (circle, "Curve"), "Mode": "Length", "Length": 0.37})
    out_probe(b, res, "Curve")


@case("curve_resample_open_count")
def _(b):
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 6, "Rotations": 1, "Height": 1})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (spiral, "Curve"), "Count": 13})
    out_probe(b, res, "Curve")


@case("curve_catmull_rom_evaluated")
def _(b):
    star = b.node("GeometryNodeCurveStar", inputs={"Points": 4})
    st = b.node("GeometryNodeCurveSplineType", spline_type="CATMULL_ROM", inputs={"Curve": (star, "Curve")})
    sr = b.node("GeometryNodeSetSplineResolution", inputs={"Geometry": (st, "Curve"), "Resolution": 5})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (sr, "Geometry"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_poly_to_bezier_evaluated")
def _(b):
    quad = b.node("GeometryNodeCurvePrimitiveQuadrilateral", inputs={"Width": 2, "Height": 1})
    st = b.node("GeometryNodeCurveSplineType", spline_type="BEZIER", inputs={"Curve": (quad, "Curve")})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (st, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_catmull_to_bezier_count")
def _(b):
    line = b.node("GeometryNodeCurveQuadraticBezier", inputs={"Resolution": 4})
    cr = b.node("GeometryNodeCurveSplineType", spline_type="CATMULL_ROM", inputs={"Curve": (line, "Curve")})
    bz = b.node("GeometryNodeCurveSplineType", spline_type="BEZIER", inputs={"Curve": (cr, "Curve")})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (bz, "Curve"), "Count": 11})
    out_probe(b, res, "Curve")


# --- curve to mesh ----------------------------------------------------------

@case("curve_to_mesh_open_profile")
def _(b):
    rail = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 8, "Rotations": 1, "Height": 2})
    profile = b.node("GeometryNodeCurvePrimitiveLine", inputs={"Start": (-0.2, 0, 0), "End": (0.3, 0.1, 0)})
    c2m = b.node("GeometryNodeCurveToMesh", inputs={"Curve": (rail, "Curve"), "Profile Curve": (profile, "Curve")})
    out_probe(b, c2m, "Mesh")


@case("curve_to_mesh_caps_scale")
def _(b):
    rail = b.node("GeometryNodeCurveQuadraticBezier", inputs={"Resolution": 6, "Middle": (0, 2, 1)})
    profile = b.node("GeometryNodeCurvePrimitiveQuadrilateral", inputs={"Width": 0.4, "Height": 0.2})
    idx = b.node("GeometryNodeInputIndex")
    scale = b.node("ShaderNodeMath", operation="MULTIPLY_ADD", inputs={0: (idx, "Index"), 1: 0.2, 2: 0.5})
    c2m = b.node("GeometryNodeCurveToMesh", inputs={"Curve": (rail, "Curve"), "Profile Curve": (profile, "Curve"), "Scale": (scale, "Value"), "Fill Caps": True})
    out_probe(b, c2m, "Mesh")


@case("curve_to_mesh_tilt")
def _(b):
    rail = b.node("GeometryNodeCurvePrimitiveLine", inputs={"Start": (0, 0, 0), "End": (3, 1, 0)})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (rail, "Curve"), "Count": 4})
    idx = b.node("GeometryNodeInputIndex")
    tilt = b.node("GeometryNodeSetCurveTilt", inputs={"Curve": (res, "Curve"), "Tilt": (idx, "Index")})
    profile = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5, "Radius": 0.3})
    c2m = b.node("GeometryNodeCurveToMesh", inputs={"Curve": (tilt, "Curve"), "Profile Curve": (profile, "Curve")})
    out_probe(b, c2m, "Mesh")


@case("curve_to_mesh_zup_bezier")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 5, "Start Handle": (-0.5, 1, 1), "End Handle": (0.5, -1, 0)})
    nrm = b.node("GeometryNodeSetCurveNormal", inputs={"Curve": (seg, "Curve"), "Mode": "Z Up"})
    profile = b.node("GeometryNodeCurveStar", inputs={"Points": 3, "Inner Radius": 0.1, "Outer Radius": 0.3})
    c2m = b.node("GeometryNodeCurveToMesh", inputs={"Curve": (nrm, "Curve"), "Profile Curve": (profile, "Curve"), "Fill Caps": True})
    out_probe(b, c2m, "Mesh")


@case("curve_to_mesh_wire_open")
def _(b):
    out_probe(b, b.node("GeometryNodeCurveToMesh", inputs={"Curve": (b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 5}), "Curve")}), "Mesh")


# --- curve to points --------------------------------------------------------

@case("curve_to_points_length")
def _(b):
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 9, "Rotations": 1.2})
    c2p = b.node("GeometryNodeCurveToPoints", mode="LENGTH", inputs={"Curve": (spiral, "Curve"), "Length": 0.6})
    out_probe(b, c2p, "Points")


@case("curve_to_points_evaluated")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 6})
    c2p = b.node("GeometryNodeCurveToPoints", mode="EVALUATED", inputs={"Curve": (seg, "Curve")})
    out_probe(b, c2p, "Points")


@case("curve_to_points_rotation")
def _(b):
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 7, "Rotations": 1, "Height": 2})
    c2p = b.node("GeometryNodeCurveToPoints", inputs={"Curve": (spiral, "Curve"), "Count": 6})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.4, 0.2, 0.1)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (c2p, "Points"), "Instance": (cube, "Mesh"), "Rotation": (c2p, "Rotation")})
    b.out(b.node("GeometryNodeRealizeInstances", inputs={"Geometry": (iop, "Instances")}))


@case("curve_to_points_tangent")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5})
    c2p = b.node("GeometryNodeCurveToPoints", inputs={"Curve": (circle, "Curve"), "Count": 8})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (c2p, "Points"), "Offset": (c2p, "Tangent")}))


# --- fill -------------------------------------------------------------------

@case("fill_curve_ngons")
def _(b):
    star = b.node("GeometryNodeCurveStar", inputs={"Points": 6})
    b.out(b.node("GeometryNodeFillCurve", inputs={"Curve": (star, "Curve"), "Mode": "N-gons"}))


@case("fill_curve_star_triangles")
def _(b):
    star = b.node("GeometryNodeCurveStar", inputs={"Points": 7, "Inner Radius": 0.6})
    b.out(b.node("GeometryNodeFillCurve", inputs={"Curve": (star, "Curve")}))


@case("fill_curve_hole")
def _(b):
    outer = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 12, "Radius": 2})
    inner = b.node("GeometryNodeCurvePrimitiveQuadrilateral", inputs={"Width": 1, "Height": 1})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(outer, "Curve", join, "Geometry")
    b.link(inner, "Curve", join, "Geometry")
    b.out(b.node("GeometryNodeFillCurve", inputs={"Curve": (join, "Geometry")}))


# --- mesh to curve ----------------------------------------------------------

@case("mesh_to_curve_faces")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 3, "Vertices Y": 4})
    out_probe(b, b.node("GeometryNodeMeshToCurve", mode="FACES", inputs={"Mesh": (grid, "Mesh")}), "Curve")


@case("mesh_to_curve_line_order")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 6, "Offset": (0.5, 0.2, 0)})
    out_probe(b, b.node("GeometryNodeMeshToCurve", inputs={"Mesh": (line, "Mesh")}), "Curve")


@case("mesh_to_curve_grid_order")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 4, "Vertices Y": 3})
    out_probe(b, b.node("GeometryNodeMeshToCurve", inputs={"Mesh": (grid, "Mesh")}), "Curve")


# --- trim / fillet / subdivide / reverse -----------------------------------

@case("curve_trim_factor")
def _(b):
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 8, "Rotations": 1})
    trim = b.node("GeometryNodeTrimCurve", inputs={"Curve": (spiral, "Curve"), "Start": 0.13, "End": 0.71})
    out_probe(b, trim, "Curve")


@case("curve_trim_length_cyclic")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 8, "Radius": 1})
    trim = b.node("GeometryNodeTrimCurve", mode="LENGTH", inputs={"Curve": (circle, "Curve"), "Start_001": 0.5, "End_001": 4.0})
    out_probe(b, trim, "Curve")


@case("curve_trim_cyclic_wrap")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6, "Radius": 1})
    trim = b.node("GeometryNodeTrimCurve", inputs={"Curve": (circle, "Curve"), "Start": 0.8, "End": 0.3})
    out_probe(b, trim, "Curve")


@case("curve_trim_bezier")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 8})
    trim = b.node("GeometryNodeTrimCurve", inputs={"Curve": (seg, "Curve"), "Start": 0.2, "End": 0.9})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (trim, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_fillet_poly")
def _(b):
    quad = b.node("GeometryNodeCurvePrimitiveQuadrilateral", inputs={"Width": 2, "Height": 1})
    fil = b.node("GeometryNodeFilletCurve", inputs={"Curve": (quad, "Curve"), "Mode": "Poly", "Radius": 0.3, "Count": 3})
    out_probe(b, fil, "Curve")


@case("curve_fillet_bezier_limit")
def _(b):
    star = b.node("GeometryNodeCurveStar", inputs={"Points": 5})
    fil = b.node("GeometryNodeFilletCurve", inputs={"Curve": (star, "Curve"), "Radius": 2.0, "Limit Radius": True})
    out_probe(b, fil, "Curve")


@case("curve_fillet_bezier_input")
def _(b):
    quad = b.node("GeometryNodeCurvePrimitiveQuadrilateral", inputs={"Width": 2, "Height": 2})
    st = b.node("GeometryNodeCurveSplineType", spline_type="BEZIER", inputs={"Curve": (quad, "Curve")})
    fil = b.node("GeometryNodeFilletCurve", inputs={"Curve": (st, "Curve"), "Radius": 0.4})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (fil, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_subdivide_poly")
def _(b):
    star = b.node("GeometryNodeCurveStar", inputs={"Points": 3})
    idx = b.node("GeometryNodeInputIndex")
    sub = b.node("GeometryNodeSubdivideCurve", inputs={"Curve": (star, "Curve"), "Cuts": (idx, "Index")})
    out_probe(b, sub, "Curve")


@case("curve_subdivide_bezier")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 4})
    sub = b.node("GeometryNodeSubdivideCurve", inputs={"Curve": (seg, "Curve"), "Cuts": 2})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (sub, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_reverse")
def _(b):
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 5})
    out_probe(b, b.node("GeometryNodeReverseCurve", inputs={"Curve": (spiral, "Curve")}), "Curve")


@case("curve_set_cyclic_resolution")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 4})
    cyc = b.node("GeometryNodeSetSplineCyclic", inputs={"Geometry": (seg, "Curve"), "Cyclic": True})
    sr = b.node("GeometryNodeSetSplineResolution", inputs={"Geometry": (cyc, "Geometry"), "Resolution": 6})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (sr, "Geometry"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_set_handles")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 6})
    sh = b.node("GeometryNodeSetCurveHandlePositions", mode="RIGHT", inputs={"Curve": (seg, "Curve"), "Offset": (0, 0, 1)})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (sh, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_handle_type_auto")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 4})
    st = b.node("GeometryNodeCurveSplineType", spline_type="BEZIER", inputs={"Curve": (circle, "Curve")})
    ht = b.node("GeometryNodeCurveSetHandles", handle_type="AUTO", inputs={"Curve": (st, "Curve")})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (ht, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


# --- fields -------------------------------------------------------------------

def _line_points(b, count=5):
    return b.node("GeometryNodeMeshLine", inputs={"Count": count, "Offset": (0, 0, 0)})


@case("curve_sample_factor")
def _(b):
    line = _line_points(b)
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 6, "Rotations": 1, "Height": 1})
    idx = b.node("GeometryNodeInputIndex")
    div = b.node("ShaderNodeMath", operation="DIVIDE", inputs={0: (idx, "Index"), 1: 4})
    samp = b.node("GeometryNodeSampleCurve", inputs={"Curves": (spiral, "Curve"), "Factor": (div, "Value")})
    add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (samp, "Position"), 1: (samp, "Normal")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Position": (add, "Vector")}))


@case("curve_sample_length_all")
def _(b):
    line = _line_points(b, 7)
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"Start": (2, 0, 0), "End": (2, 0, 3)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c1, "Curve", join, "Geometry")
    b.link(c2, "Curve", join, "Geometry")
    idx = b.node("GeometryNodeInputIndex")
    mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (idx, "Index"), 1: 1.3})
    samp = b.node("GeometryNodeSampleCurve", mode="LENGTH", use_all_curves=True, inputs={"Curves": (join, "Geometry"), "Length": (mul, "Value")})
    add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (samp, "Position"), 1: (samp, "Tangent")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Position": (add, "Vector")}))


@case("curve_length_field")
def _(b):
    line = _line_points(b, 2)
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 6})
    length = b.node("GeometryNodeCurveLength", inputs={"Curve": (spiral, "Curve")})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (length, "Length")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": (comb, "Vector")}))


@case("curve_spline_parameter")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 5})
    sub = b.node("GeometryNodeSubdivideCurve", inputs={"Curve": (seg, "Curve"), "Cuts": 2})
    param = b.node("GeometryNodeSplineParameter")
    comb = b.node("ShaderNodeCombineXYZ", inputs={"X": (param, "Index"), "Y": (param, "Length"), "Z": (param, "Factor")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (sub, "Curve"), "Offset": (comb, "Vector")}))


@case("curve_tangent_normal_fields")
def _(b):
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 6, "Rotations": 1, "Height": 2})
    tan = b.node("GeometryNodeInputTangent")
    nrm = b.node("GeometryNodeInputNormal")
    add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (tan, "Tangent"), 1: (nrm, "Normal")})
    sp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (spiral, "Curve"), "Offset": (add, "Vector")})
    b.out(probe(b, sp, "Geometry"))


@case("curve_spline_length_field")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5})
    sl = b.node("GeometryNodeSplineLength")
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (sl, "Length"), "X": (sl, "Point Count")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (circle, "Curve"), "Offset": (comb, "Vector")}))


@case("curve_endpoint_selection")
def _(b):
    line = b.node("GeometryNodeCurvePrimitiveLine")
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (line, "Curve"), "Count": 7})
    sel = b.node("GeometryNodeCurveEndpointSelection", inputs={"Start Size": 1, "End Size": 2})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (res, "Curve"), "Selection": (sel, "Selection"), "Offset": (1, 0, 0)}))


@case("curve_of_point_fields")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 4})
    c2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"Start": (3, 0, 0), "End": (3, 1, 0)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c1, "Curve", join, "Geometry")
    b.link(c2, "Curve", join, "Geometry")
    cop = b.node("GeometryNodeCurveOfPoint")
    poc = b.node("GeometryNodePointsOfCurve", inputs={"Curve Index": (cop, "Curve Index"), "Sort Index": 1})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"X": (cop, "Index in Curve"), "Y": (poc, "Point Index"), "Z": (poc, "Total")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (join, "Geometry"), "Offset": (comb, "Vector")}))


@case("curve_set_radius_to_points")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    idx = b.node("GeometryNodeInputIndex")
    rad = b.node("GeometryNodeSetCurveRadius", inputs={"Curve": (circle, "Curve"), "Radius": (idx, "Index")})
    c2p = b.node("GeometryNodeCurveToPoints", inputs={"Curve": (rad, "Curve"), "Count": 9})
    radius = b.node("GeometryNodeInputRadius")
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (radius, "Radius")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (c2p, "Points"), "Offset": (comb, "Vector")}))


# --- second batch: harder combinations ---------------------------------------

def _two_curves(b):
    c1 = b.node("GeometryNodeCurveStar", inputs={"Points": 4, "Inner Radius": 0.5, "Outer Radius": 1})
    c2 = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 5, "Rotations": 1, "Height": 1, "Start Radius": 2, "End Radius": 2.5})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c1, "Curve", join, "Geometry")
    b.link(c2, "Curve", join, "Geometry")
    return join


@case("curve_to_mesh_multi")
def _(b):
    rails = _two_curves(b)
    p1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 4, "Radius": 0.1})
    p2 = b.node("GeometryNodeCurvePrimitiveLine", inputs={"Start": (0, 0, 0), "End": (0.2, 0, 0)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(p1, "Curve", join, "Geometry")
    b.link(p2, "Curve", join, "Geometry")
    c2m = b.node("GeometryNodeCurveToMesh", inputs={"Curve": (rails, "Geometry"), "Profile Curve": (join, "Geometry"), "Fill Caps": True})
    out_probe(b, c2m, "Mesh")


@case("curve_to_mesh_two_point_cyclic")
def _(b):
    line = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (2, 0, 0)})
    cyc = b.node("GeometryNodeSetSplineCyclic", inputs={"Geometry": (line, "Curve"), "Cyclic": True})
    profile = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 3, "Radius": 0.2})
    out_probe(b, b.node("GeometryNodeCurveToMesh", inputs={"Curve": (cyc, "Geometry"), "Profile Curve": (profile, "Curve")}), "Mesh")


@case("curve_resample_selection")
def _(b):
    curves = _two_curves(b)
    idx = b.node("GeometryNodeInputIndex")
    sel = b.node("FunctionNodeCompare", data_type="INT", operation="EQUAL", inputs={"A_INT": (idx, "Index"), "B_INT": 1})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (curves, "Geometry"), "Selection": (sel, "Result"), "Count": 4})
    out_probe(b, res, "Curve")


@case("curve_nurbs_evaluated")
def _(b):
    star = b.node("GeometryNodeCurveStar", inputs={"Points": 5})
    st = b.node("GeometryNodeCurveSplineType", spline_type="NURBS", inputs={"Curve": (star, "Curve")})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (st, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_nurbs_open_count")
def _(b):
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 4, "Rotations": 1.5, "Height": 1})
    st = b.node("GeometryNodeCurveSplineType", spline_type="NURBS", inputs={"Curve": (spiral, "Curve")})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (st, "Curve"), "Count": 15})
    out_probe(b, res, "Curve")


@case("curve_trim_catmull")
def _(b):
    star = b.node("GeometryNodeCurveStar", inputs={"Points": 4})
    st = b.node("GeometryNodeCurveSplineType", spline_type="CATMULL_ROM", inputs={"Curve": (star, "Curve")})
    trim = b.node("GeometryNodeTrimCurve", inputs={"Curve": (st, "Curve"), "Start": 0.3, "End": 0.85})
    out_probe(b, trim, "Curve")


@case("curve_trim_bezier_cyclic")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 5})
    st = b.node("GeometryNodeCurveSplineType", spline_type="BEZIER", inputs={"Curve": (circle, "Curve")})
    ht = b.node("GeometryNodeCurveSetHandles", handle_type="AUTO", inputs={"Curve": (st, "Curve")})
    trim = b.node("GeometryNodeTrimCurve", inputs={"Curve": (ht, "Curve"), "Start": 0.7, "End": 0.25})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (trim, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_trim_nurbs")
def _(b):
    star = b.node("GeometryNodeCurveStar", inputs={"Points": 3})
    st = b.node("GeometryNodeCurveSplineType", spline_type="NURBS", inputs={"Curve": (star, "Curve")})
    trim = b.node("GeometryNodeTrimCurve", inputs={"Curve": (st, "Curve"), "Start": 0.1, "End": 0.6})
    out_probe(b, trim, "Curve")


@case("curve_subdivide_bezier_cyclic")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 3})
    st = b.node("GeometryNodeCurveSplineType", spline_type="BEZIER", inputs={"Curve": (circle, "Curve")})
    ht = b.node("GeometryNodeCurveSetHandles", handle_type="AUTO", inputs={"Curve": (st, "Curve")})
    sub = b.node("GeometryNodeSubdivideCurve", inputs={"Curve": (ht, "Curve"), "Cuts": 2})
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (sub, "Curve"), "Mode": "Evaluated"})
    out_probe(b, res, "Curve")


@case("curve_subdivide_catmull")
def _(b):
    quad = b.node("GeometryNodeCurvePrimitiveQuadrilateral")
    st = b.node("GeometryNodeCurveSplineType", spline_type="CATMULL_ROM", inputs={"Curve": (quad, "Curve")})
    sub = b.node("GeometryNodeSubdivideCurve", inputs={"Curve": (st, "Curve"), "Cuts": 1})
    out_probe(b, sub, "Curve")


@case("curve_sample_value")
def _(b):
    line = _line_points(b, 6)
    spiral = b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 4, "Rotations": 1})
    st = b.node("GeometryNodeCurveSplineType", spline_type="CATMULL_ROM", inputs={"Curve": (spiral, "Curve")})
    idx = b.node("GeometryNodeInputIndex")
    div = b.node("ShaderNodeMath", operation="DIVIDE", inputs={0: (idx, "Index"), 1: 5})
    pos = b.node("GeometryNodeInputPosition")
    samp = b.node("GeometryNodeSampleCurve", data_type="FLOAT_VECTOR", inputs={"Curves": (st, "Curve"), "Value": (pos, "Position"), "Factor": (div, "Value")})
    add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (samp, "Value"), 1: (samp, "Position")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Position": (add, "Vector")}))


@case("fill_curve_ngons_hole")
def _(b):
    outer = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 8, "Radius": 2})
    inner = b.node("GeometryNodeCurvePrimitiveQuadrilateral", inputs={"Width": 1, "Height": 1})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(outer, "Curve", join, "Geometry")
    b.link(inner, "Curve", join, "Geometry")
    b.out(b.node("GeometryNodeFillCurve", inputs={"Curve": (join, "Geometry"), "Mode": "N-gons"}))


@case("fill_curve_bezier")
def _(b):
    seg = b.node("GeometryNodeCurvePrimitiveBezierSegment", inputs={"Resolution": 6})
    b.out(b.node("GeometryNodeFillCurve", inputs={"Curve": (seg, "Curve")}))


@case("curve_to_mesh_catmull_profile")
def _(b):
    rail = b.node("GeometryNodeCurvePrimitiveLine", inputs={"End": (0, 0, 2)})
    quad = b.node("GeometryNodeCurvePrimitiveQuadrilateral", inputs={"Width": 0.5, "Height": 0.5})
    st = b.node("GeometryNodeCurveSplineType", spline_type="CATMULL_ROM", inputs={"Curve": (quad, "Curve")})
    sr = b.node("GeometryNodeSetSplineResolution", inputs={"Geometry": (st, "Curve"), "Resolution": 3})
    out_probe(b, b.node("GeometryNodeCurveToMesh", inputs={"Curve": (rail, "Curve"), "Profile Curve": (sr, "Geometry"), "Fill Caps": True}), "Mesh")
