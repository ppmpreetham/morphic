# Mesh Boolean attribute propagation / element order parity cases (auto-loaded by
# generate_parity_goldens.py). `case`, `Builder`, `find_socket`, `new_case_tree`, `math` are
# injected globals.
#
# bool_attr_*  : attributes carried through the boolean (order insensitive sums).
# bool_order_* : order-sensitive probes (value * (index + 1)) stored after the boolean, so
#                vertex / edge / face / corner order of the output is checked. Only for the
#                EXACT solver: FLOAT output order comes from BMesh internals (its edge order is
#                not even deterministic between Blender runs, it hashes BMEdge pointers) and
#                MANIFOLD order from the Manifold library, neither of which is ported.

OPS = ("UNION", "INTERSECT", "DIFFERENCE")
SOLVERS = ("EXACT", "FLOAT", "MANIFOLD")


def _m(b, op, a, c=None):
    inputs = {0: a}
    if c is not None:
        inputs[1] = c
    return (b.node("ShaderNodeMath", operation=op, inputs=inputs), "Value")


def _index(b):
    return (b.node("GeometryNodeInputIndex"), "Index")


def _combine(b, x=0.0, y=0.0, z=0.0):
    return (b.node("ShaderNodeCombineXYZ", inputs={"X": x, "Y": y, "Z": z}), "Vector")


def _gen(b, data_type, salt=0.0):
    i = _index(b)
    if data_type == "FLOAT":
        s = _m(b, "SINE", _m(b, "ADD", _m(b, "MULTIPLY", i, 1.3), salt))
        return _m(b, "ADD", _m(b, "MULTIPLY", s, 2.0), _m(b, "MULTIPLY", i, 0.1))
    if data_type == "INT":
        sq = _m(b, "ADD", _m(b, "MULTIPLY", i, i), salt)
        return (b.node("FunctionNodeIntegerMath", operation="FLOORED_MODULO", inputs={0: sq, 1: 7}), "Value")
    if data_type == "BOOLEAN":
        s = _m(b, "SINE", _m(b, "ADD", _m(b, "MULTIPLY", i, 1.7), salt))
        return (b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": s, "B": 0.2}), "Result")
    s = _m(b, "SINE", _m(b, "ADD", i, salt))
    c = _m(b, "COSINE", _m(b, "MULTIPLY", i, 0.7))
    return _combine(b, s, c, _m(b, "MULTIPLY", i, 0.1))


def _store(b, geo, value, name, domain="POINT", data_type="FLOAT"):
    node = b.node("GeometryNodeStoreNamedAttribute", data_type=data_type, domain=domain, inputs={"Geometry": geo, "Name": name, "Value": value})
    return (node, "Geometry")


def _named(b, name, data_type="FLOAT"):
    return (b.node("GeometryNodeInputNamedAttribute", data_type=data_type, inputs={"Name": name}), "Attribute")


def _weighted(b, value):
    return _m(b, "MULTIPLY", value, _m(b, "ADD", _index(b), 1.0))


def _vdot(b, value, k=(1.0, 1.7, 2.9)):
    return (b.node("ShaderNodeVectorMath", operation="DOT_PRODUCT", inputs={0: value, 1: k}), "Value")


def _translate(b, geo, t):
    return (b.node("GeometryNodeTransform", inputs={"Geometry": geo, "Translation": t}), "Geometry")


def _material(b, geo, value):
    return (b.node("GeometryNodeSetMaterialIndex", inputs={"Geometry": geo, "Material Index": value}), "Geometry")


def _smooth(b, geo, selection):
    return (b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": geo, "Shade Smooth": selection}), "Geometry")


def _with_uv(b, prim, uv):
    """Primitive mesh, optionally with an order-sensitive FLOAT2 corner attribute "uv"
    (a float2 corner layer makes BMesh interpolate loop data in the FLOAT solver)."""
    geo = (prim, "Mesh")
    if uv:
        geo = _store(b, geo, _gen(b, "FLOAT_VECTOR", 0.25), "uv", "CORNER", "FLOAT2")
    return geo


def operand_a(b, uv=False):
    """Cube carrying point/edge/face/corner attributes and material indices."""
    geo = _with_uv(b, b.node("GeometryNodeMeshCube", inputs={"Size": (2, 2, 2)}), uv)
    geo = _store(b, geo, _gen(b, "FLOAT"), "pf", "POINT")
    geo = _store(b, geo, _gen(b, "FLOAT_VECTOR"), "pv", "POINT", "FLOAT_VECTOR")
    geo = _store(b, geo, _gen(b, "FLOAT", 0.4), "ff", "FACE")
    geo = _store(b, geo, _gen(b, "INT"), "fi", "FACE", "INT")
    geo = _store(b, geo, _gen(b, "FLOAT", 0.8), "ef", "EDGE")
    geo = _store(b, geo, _gen(b, "FLOAT", 1.1), "cf", "CORNER")
    geo = _store(b, geo, _gen(b, "INT", 2.0), "ci", "CORNER", "INT")
    geo = _store(b, geo, _gen(b, "BOOLEAN"), "cb", "CORNER", "BOOLEAN")
    geo = _material(b, geo, (b.node("FunctionNodeIntegerMath", operation="FLOORED_MODULO", inputs={0: _index(b), 1: 3}), "Value"))
    geo = _smooth(b, geo, _gen(b, "BOOLEAN", 0.3))
    return geo


def operand_b(b, kind="cube", offset=None, salt=1.0, uv=False):
    # Offsets avoid vertices lying exactly on operand A's face planes (degenerate input).
    if offset is None:
        offset = (1.0, 0.3, 0.4) if kind == "cube" else (1.03, 0.27, 0.41)
    if kind == "cube":
        geo = _with_uv(b, b.node("GeometryNodeMeshCube", inputs={"Size": (1, 1, 1)}), uv)
    elif kind == "sphere":
        geo = _with_uv(b, b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 8, "Rings": 4, "Radius": 0.8}), uv)
    else:
        geo = _with_uv(b, b.node("GeometryNodeMeshCylinder", fill_type="NGON", inputs={"Vertices": 6, "Radius": 0.5, "Depth": 3}), uv)
    geo = _store(b, geo, _gen(b, "FLOAT", salt), "pf", "POINT")
    geo = _store(b, geo, _gen(b, "FLOAT", salt + 0.5), "ff", "FACE")
    geo = _store(b, geo, _gen(b, "FLOAT", salt + 0.9), "ef", "EDGE")
    geo = _store(b, geo, _gen(b, "FLOAT", salt + 1.3), "cf", "CORNER")
    geo = _store(b, geo, _gen(b, "FLOAT", salt + 2.0), "b_only", "POINT")
    geo = _material(b, geo, 4)
    return _translate(b, geo, offset)


def boolean(b, op, solver, firsts, seconds, self_intersection=False, hole_tolerant=False):
    node = b.node("GeometryNodeMeshBoolean", operation=op, solver=solver)
    if solver == "EXACT":
        find_socket(node.inputs, "Self Intersection").default_value = self_intersection
        find_socket(node.inputs, "Hole Tolerant").default_value = hole_tolerant
    if op == "DIFFERENCE":
        b.link(firsts[0][0], firsts[0][1], node, "Mesh 1")
    else:
        seconds = list(firsts) + list(seconds)
    for g in seconds:
        b.link(g[0], g[1], node, "Mesh 2")
    geo = (node, "Mesh")
    if solver in ("EXACT", "MANIFOLD"):
        geo = _store(b, geo, (node, "Intersecting Edges"), "isect", "EDGE", "BOOLEAN")
    return geo


ATTRS = ["pf", "pv", "ff", "fi", "ef", "cf", "ci", "cb", "b_only", "uv", "material_index", "sharp_face", "isect"]
CORNER_ATTRS = ["cf", "ci", "cb", "uv"]
PROBES = ["o_p", "o_f", "o_c", "o_e", "o_pf", "o_ff", "o_cf", "o_ef", "o_uv", "o_mat", "o_isect"]


def order_probes(b, geo):
    pos = (b.node("GeometryNodeInputPosition"), "Position")
    geo = _store(b, geo, _weighted(b, _vdot(b, pos)), "o_p", "POINT")
    geo = _store(b, geo, _weighted(b, _vdot(b, pos)), "o_f", "FACE")
    geo = _store(b, geo, _weighted(b, _vdot(b, pos)), "o_c", "CORNER")
    geo = _store(b, geo, _weighted(b, _vdot(b, pos)), "o_e", "EDGE")
    geo = _store(b, geo, _weighted(b, _named(b, "pf")), "o_pf", "POINT")
    geo = _store(b, geo, _weighted(b, _named(b, "ff")), "o_ff", "FACE")
    geo = _store(b, geo, _weighted(b, _named(b, "cf")), "o_cf", "CORNER")
    geo = _store(b, geo, _weighted(b, _named(b, "ef")), "o_ef", "EDGE")
    geo = _store(b, geo, _weighted(b, _vdot(b, _named(b, "uv", "FLOAT_VECTOR"), (1.0, 3.1, 0.0))), "o_uv", "CORNER")
    geo = _store(b, geo, _weighted(b, _named(b, "material_index", "INT")), "o_mat", "FACE")
    geo = _store(b, geo, _weighted(b, _named(b, "isect", "BOOLEAN")), "o_isect", "EDGE")
    return geo


def _pair_case(op, solver, kind, probes):
    def build(b):
        uv = kind == "sphere"  # with a float2 corner layer BMesh interpolates loop data
        geo = boolean(b, op, solver, [operand_a(b, uv)], [operand_b(b, kind, uv=uv)])
        if probes:
            geo = order_probes(b, geo)
        b.out(geo[0], geo[1])
    return build


for _op in OPS:
    for _solver in SOLVERS:
        for _kind in ("cube", "sphere"):
            _suffix = "%s_%s%s" % (_op.lower(), _solver.lower(), "" if _kind == "cube" else "_sphere")
            attrs = ATTRS
            if _solver == "MANIFOLD" and _kind == "cube":
                # Manifold re-triangulates the holed face differently (corner layout differs).
                attrs = [a for a in ATTRS if a not in CORNER_ATTRS]
            case("bool_attr_" + _suffix, check_attributes=attrs)(_pair_case(_op, _solver, _kind, False))
            if _solver == "EXACT":
                case("bool_order_" + _suffix, check_attributes=PROBES)(_pair_case(_op, _solver, _kind, True))


# --- Several meshes in the Mesh 2 multi-input -------------------------------------

def _multi_case(op, solver, probes):
    def build(b):
        a = operand_a(b, True)
        s = operand_b(b, "sphere", (1.03, 0.27, 0.41), 1.0, True)
        c = operand_b(b, "cylinder", (-0.6, -0.5, 0.2), 3.0, True)
        geo = boolean(b, op, solver, [a], [s, c])
        if probes:
            geo = order_probes(b, geo)
        b.out(geo[0], geo[1])
    return build


for _op in OPS:
    for _solver in SOLVERS:
        case("bool_attr_multi_%s_%s" % (_op.lower(), _solver.lower()), check_attributes=ATTRS)(_multi_case(_op, _solver, False))
        if _solver == "EXACT":
            case("bool_order_multi_%s_%s" % (_op.lower(), _solver.lower()), check_attributes=PROBES)(_multi_case(_op, _solver, True))


# --- Instances in Mesh 2 are separate operands ------------------------------------

def _variants(name, build_geo, order=True):
    """Registers bool_attr_<name> (carried attributes) and bool_order_<name> (order probes)."""
    def attr_build(b):
        b.out(*build_geo(b))

    def order_build(b):
        b.out(*order_probes(b, build_geo(b)))
    case("bool_attr_" + name, check_attributes=ATTRS)(attr_build)
    if order:
        case("bool_order_" + name, check_attributes=PROBES)(order_build)


def _instances_geo(op, solver):
    def build(b):
        pts = b.node("GeometryNodeMeshLine", inputs={"Count": 2, "Start Location": (0.8, 0.3, 0.4), "Offset": (-0.6, 0.15, 0.5)})
        inst = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (pts, "Mesh"), "Instance": operand_b(b, "cube", (0, 0, 0))})
        return boolean(b, op, solver, [operand_a(b)], [(inst, "Instances")])
    return build


for _op in OPS:
    for _solver in ("EXACT", "FLOAT"):
        # FLOAT DIFFERENCE: BM_face_split_edgenet_connect_islands bridges the hole in A's face
        # differently from the engine's float kernel (one dissolve vert too many) - not added.
        if _solver == "FLOAT" and _op == "DIFFERENCE":
            continue
        _variants("instances_%s_%s" % (_op.lower(), _solver.lower()), _instances_geo(_op, _solver), order=_solver == "EXACT")


# --- Self Intersection / Hole Tolerant (EXACT) -------------------------------------

def _self_joined(b):
    join = b.node("GeometryNodeJoinGeometry")
    b.link(operand_b(b, "cylinder", (0.2, 0.0, 0.0), 2.0)[0], "Geometry", join, "Geometry")
    b.link(operand_a(b)[0], "Geometry", join, "Geometry")
    return (join, "Geometry")


_variants("self_union", lambda b: boolean(b, "UNION", "EXACT", [_self_joined(b)], [], self_intersection=True))
_variants("self_difference", lambda b: boolean(
    b, "DIFFERENCE", "EXACT", [_self_joined(b)], [operand_b(b, "sphere", (-0.9, 0.17, -0.3), 4.0)], self_intersection=True))


def _open_a(b):
    """Operand A with its top face removed (not watertight)."""
    a = operand_a(b)
    pos = (b.node("GeometryNodeInputPosition"), "Position")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": pos})
    sel = (b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": (sep, "Z"), "B": 0.9}), "Result")
    dl = b.node("GeometryNodeDeleteGeometry", domain="FACE", mode="ONLY_FACE", inputs={"Geometry": a, "Selection": sel})
    return (dl, "Geometry")


for _op in OPS:
    _variants("hole_tolerant_%s" % _op.lower(),
              (lambda op: lambda b: boolean(b, op, "EXACT", [_open_a(b)], [operand_b(b, "sphere")], hole_tolerant=True))(_op))
