# UV parity cases: UV Unwrap (ABF++ / LSCM), Pack UV Islands, UV Tangent. Prefix "uvx_"
# ("uv_" collides with existing case names as a substring).
# Auto-loaded by generate_parity_goldens.py; `case`, `Builder`, `find_socket`,
# `new_case_tree`, `math` are injected globals.
#
# Every case stores the UV / tangent field on the CORNER domain twice, made order sensitive:
#   "uv" = value * (corner_index + 1)   and   "uw" = value * sin(corner_index * 1.3)


def m(b, op, a, c=None):
    inputs = {0: a}
    if c is not None:
        inputs[1] = c
    return (b.node("ShaderNodeMath", operation=op, inputs=inputs), "Value")


def vm(b, op, a, c=None, **kw):
    inputs = {0: a}
    if c is not None:
        inputs[1] = c
    inputs.update(kw)
    out = "Value" if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else "Vector"
    return (b.node("ShaderNodeVectorMath", operation=op, inputs=inputs), out)


def index(b):
    return (b.node("GeometryNodeInputIndex"), "Index")


def position(b):
    return (b.node("GeometryNodeInputPosition"), "Position")


def sep(b, v):
    node = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": v})
    return (node, "X"), (node, "Y"), (node, "Z")


def combine(b, x=0.0, y=0.0, z=0.0):
    return (b.node("ShaderNodeCombineXYZ", inputs={"X": x, "Y": y, "Z": z}), "Vector")


def cmp(b, a, op, c):
    return (b.node("FunctionNodeCompare", data_type="FLOAT", operation=op, inputs={"A": a, "B": c}), "Result")


def band(b, a, c):
    return (b.node("FunctionNodeBooleanMath", operation="AND", inputs={0: a, 1: c}), "Boolean")


def bor(b, a, c):
    return (b.node("FunctionNodeBooleanMath", operation="OR", inputs={0: a, 1: c}), "Boolean")


def bnot(b, a):
    return (b.node("FunctionNodeBooleanMath", operation="NOT", inputs={0: a}), "Boolean")


def store(b, geo, value, name):
    node = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="CORNER",
                  inputs={"Geometry": geo, "Name": name, "Value": value})
    return (node, "Geometry")


def out_probes(b, geo, value):
    """Store `value` (a corner field) twice, order sensitive."""
    k = m(b, "ADD", index(b), 1.0)
    s = m(b, "SINE", m(b, "MULTIPLY", index(b), 1.3))
    g = store(b, geo, vm(b, "SCALE", value, Scale=k), "uv")
    g = store(b, g, vm(b, "SCALE", value, Scale=s), "uw")
    b.out(g[0], g[1])


def displace(b, geo, amount=0.15):
    """Smoothly distort positions so islands are curved and nothing is axis aligned."""
    x, y, z = sep(b, position(b))
    i = index(b)
    off = combine(
        b,
        m(b, "MULTIPLY", m(b, "SINE", m(b, "MULTIPLY", y, 2.3)), amount * 0.6),
        m(b, "MULTIPLY", m(b, "COSINE", m(b, "MULTIPLY", z, 1.7)), amount * 0.4),
        m(b, "ADD", m(b, "MULTIPLY", m(b, "SINE", m(b, "MULTIPLY", x, 2.9)), amount),
          m(b, "MULTIPLY", m(b, "SINE", m(b, "MULTIPLY", i, 0.77)), amount * 0.2)),
    )
    return (b.node("GeometryNodeSetPosition", inputs={"Geometry": geo, "Offset": off}), "Geometry")


def edge_mid(b):
    """Edge-domain position (average of both vertices) as x, y, z fields."""
    return sep(b, position(b))


def meridian_seam(b):
    """Edges on the half plane y == 0, x > 0 (a sphere / cylinder meridian)."""
    x, y, _z = edge_mid(b)
    ay = m(b, "ABSOLUTE", y)
    return band(b, cmp(b, ay, "LESS_THAN", 1e-4), cmp(b, x, "GREATER_THAN", 0.0))


def mark_seam(b, geo, seam):
    """Store an edge seam selection computed on the undeformed geometry."""
    node = b.node("GeometryNodeStoreNamedAttribute", data_type="BOOLEAN", domain="EDGE",
                  inputs={"Geometry": geo, "Name": "seam", "Value": seam})
    return (node, "Geometry")


def seam_attr(b):
    return (b.node("GeometryNodeInputNamedAttribute", data_type="BOOLEAN", inputs={"Name": "seam"}), "Attribute")


def unwrap(b, method="Angle Based", **inputs):
    ins = {"Method": method}
    ins.update(inputs)
    return (b.node("GeometryNodeUVUnwrap", inputs=ins), "UV")


def uv_sphere(b, segs=16, rings=8, radius=1.0):
    return (b.node("GeometryNodeMeshUVSphere", inputs={"Segments": segs, "Rings": rings, "Radius": radius}), "Mesh")


def cylinder(b, verts=12, sides=3, fill="NGON"):
    return (b.node("GeometryNodeMeshCylinder", fill_type=fill,
                   inputs={"Vertices": verts, "Side Segments": sides, "Fill Segments": 1, "Radius": 1, "Depth": 2}), "Mesh")


def grid(b, vx=7, vy=6, sx=2.0, sy=1.6):
    return (b.node("GeometryNodeMeshGrid", inputs={"Size X": sx, "Size Y": sy, "Vertices X": vx, "Vertices Y": vy}), "Mesh")


METHODS = (("abf", "Angle Based"), ("lscm", "Conformal"))

# --- UV Unwrap ------------------------------------------------------------------------------

for _tag, _method in METHODS:
    def _sphere(b, method=_method):
        geo = uv_sphere(b)
        out_probes(b, geo, unwrap(b, method, Seam=meridian_seam(b)))

    def _sphere_distorted(b, method=_method):
        geo = displace(b, mark_seam(b, uv_sphere(b, 12, 7), meridian_seam(b)), 0.2)
        out_probes(b, geo, unwrap(b, method, Seam=seam_attr(b), Margin=0.02))

    def _cylinder(b, method=_method):
        geo = displace(b, mark_seam(b, cylinder(b), meridian_seam(b)), 0.1)
        out_probes(b, geo, unwrap(b, method, Seam=seam_attr(b)))

    def _tube(b, method=_method):
        # Open tube with a vertical seam -> one boundary loop.
        geo = cylinder(b, 10, 4, "NONE")
        out_probes(b, geo, unwrap(b, method, Seam=meridian_seam(b)))

    def _grid(b, method=_method):
        geo = displace(b, grid(b), 0.3)
        out_probes(b, geo, unwrap(b, method))

    def _cube(b, method=_method):
        geo = (b.node("GeometryNodeMeshCube", inputs={"Size": (1, 1, 1), "Vertices X": 3, "Vertices Y": 3, "Vertices Z": 3}), "Mesh")
        x, y, z = edge_mid(b)
        ax, ay, az = m(b, "ABSOLUTE", x), m(b, "ABSOLUTE", y), m(b, "ABSOLUTE", z)
        rim = band(b, cmp(b, az, "GREATER_THAN", 0.49), bor(b, cmp(b, ax, "GREATER_THAN", 0.49), cmp(b, ay, "GREATER_THAN", 0.49)))
        corner = band(b, cmp(b, x, "GREATER_THAN", 0.49), cmp(b, y, "GREATER_THAN", 0.49))
        if method == "Angle Based":
            # The exact cube makes square islands whose rotation is an exact tie that float32
            # noise in ABF decides; a slight distortion keeps the case deterministic.
            geo = displace(b, mark_seam(b, geo, bor(b, rim, corner)), 0.04)
            out_probes(b, geo, unwrap(b, method, Seam=seam_attr(b)))
        else:
            out_probes(b, geo, unwrap(b, method, Seam=bor(b, rim, corner)))

    def _grid_selection(b, method=_method):
        geo = displace(b, grid(b, 8, 7), 0.25)
        sel = cmp(b, (b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: index(b), 1: 5}), "Value"), "NOT_EQUAL", 0.0)
        out_probes(b, geo, unwrap(b, method, Selection=sel, Margin=0.05))

    case("uvx_unwrap_sphere_" + _tag, check_attributes=["uv", "uw"])(_sphere)
    case("uvx_unwrap_sphere_distorted_" + _tag, check_attributes=["uv", "uw"])(_sphere_distorted)
    case("uvx_unwrap_cylinder_" + _tag, check_attributes=["uv", "uw"])(_cylinder)
    case("uvx_unwrap_tube_" + _tag, check_attributes=["uv", "uw"])(_tube)
    case("uvx_unwrap_grid_" + _tag, check_attributes=["uv", "uw"])(_grid)
    case("uvx_unwrap_cube_" + _tag, check_attributes=["uv", "uw"])(_cube)
    case("uvx_unwrap_grid_selection_" + _tag, check_attributes=["uv", "uw"])(_grid_selection)


def holed_grid(b):
    """Distorted grid with two interior holes (three boundary loops)."""
    g = grid(b, 9, 8, 2.0, 1.8)
    x, y, _z = sep(b, (b.node("GeometryNodeInputPosition"), "Position"))
    h1 = band(b, cmp(b, m(b, "ABSOLUTE", m(b, "ADD", x, 0.45)), "LESS_THAN", 0.2), cmp(b, m(b, "ABSOLUTE", y), "LESS_THAN", 0.3))
    h2 = band(b, cmp(b, m(b, "ABSOLUTE", m(b, "SUBTRACT", x, 0.5)), "LESS_THAN", 0.3), cmp(b, m(b, "ABSOLUTE", m(b, "SUBTRACT", y, 0.2)), "LESS_THAN", 0.2))
    face_pos = b.node("GeometryNodeFieldOnDomain", domain="FACE", data_type="BOOLEAN", inputs={"Value": bor(b, h1, h2)})
    d = b.node("GeometryNodeDeleteGeometry", domain="FACE", mode="ONLY_FACE", inputs={"Geometry": g, "Selection": (face_pos, "Value")})
    return displace(b, (d, "Geometry"), 0.3)


for _tag, _method in METHODS:
    for _fill in (True, False):
        def _holes(b, method=_method, fill=_fill):
            geo = holed_grid(b)
            out_probes(b, geo, unwrap(b, method, **{"Fill Holes": fill}))

        case("uvx_unwrap_holes_%s_%s" % ("fill" if _fill else "nofill", _tag), check_attributes=["uv", "uw"])(_holes)


for _tag, _method in METHODS:
    for _margin in (0.0, 0.1):
        def _islands(b, method=_method, margin=_margin):
            # Sphere cut into several islands of different sizes.
            x, y, z = edge_mid(b)
            ring = cmp(b, m(b, "ABSOLUTE", m(b, "SUBTRACT", z, 0.5)), "LESS_THAN", 0.01)
            seam = bor(b, meridian_seam(b), ring)
            seam = bor(b, seam, band(b, cmp(b, m(b, "ABSOLUTE", x), "LESS_THAN", 1e-4), cmp(b, y, "GREATER_THAN", 0.0)))
            geo = displace(b, mark_seam(b, uv_sphere(b, 12, 6), seam), 0.1)
            out_probes(b, geo, unwrap(b, method, Seam=seam_attr(b), Margin=margin))

        case("uvx_unwrap_islands_m%s_%s" % (str(_margin).replace(".", ""), _tag), check_attributes=["uv", "uw"])(_islands)


# --- Pack UV Islands ------------------------------------------------------------------------

def strip_uvs(b):
    """Grid split into 4 vertical strips; each strip becomes its own UV island with a
    different scale, rotation and offset (islands come from UV discontinuities)."""
    fp = b.node("GeometryNodeFieldOnDomain", domain="FACE", data_type="FLOAT_VECTOR", inputs={"Value": position(b)})
    cx, _cy, _cz = sep(b, (fp, "Value"))
    grp = m(b, "FLOOR", m(b, "MULTIPLY", m(b, "ADD", cx, 1.0), 2.0))
    x, y, _z = sep(b, position(b))
    scale = m(b, "ADD", m(b, "MULTIPLY", grp, 0.45), 0.6)
    ang = m(b, "MULTIPLY", grp, 0.55)
    xs = m(b, "MULTIPLY", x, scale)
    ys = m(b, "MULTIPLY", m(b, "MULTIPLY", y, scale), m(b, "ADD", m(b, "MULTIPLY", grp, 0.3), 0.7))
    c, s = m(b, "COSINE", ang), m(b, "SINE", ang)
    u = m(b, "ADD", m(b, "SUBTRACT", m(b, "MULTIPLY", xs, c), m(b, "MULTIPLY", ys, s)), m(b, "MULTIPLY", grp, 3.0))
    v = m(b, "ADD", m(b, "ADD", m(b, "MULTIPLY", xs, s), m(b, "MULTIPLY", ys, c)), m(b, "MULTIPLY", grp, -1.1))
    return combine(b, u, v, 0.0)


def pack(b, uv, **inputs):
    ins = {"UV": uv}
    ins.update(inputs)
    return (b.node("GeometryNodeUVPackIslands", inputs=ins), "UV")


for _rot in (True, False):
    for _margin in (0.001, 0.08):
        for _shape in ("Bounding Box", "Convex Hull", "Exact Shape"):
            def _pack(b, rot=_rot, margin=_margin, shape=_shape):
                geo = displace(b, grid(b, 9, 5, 2.0, 1.2), 0.1)
                out_probes(b, geo, pack(b, strip_uvs(b), Rotate=rot, Margin=margin, Method=shape))

            case("uvx_pack_%s_m%s_%s" % ("rot" if _rot else "norot", str(_margin).replace(".", ""), _shape.split()[0].lower()),
                 check_attributes=["uv", "uw"])(_pack)


@case("uvx_pack_bounds", check_attributes=["uv", "uw"])
def _(b):
    geo = displace(b, grid(b, 9, 5, 2.0, 1.2), 0.1)
    out_probes(b, geo, pack(b, strip_uvs(b), Rotate=True, Margin=0.02, **{"Bottom Left": (0.5, -1.0), "Top Right": (3.0, 2.0)}))


@case("uvx_pack_selection", check_attributes=["uv", "uw"])
def _(b):
    geo = displace(b, grid(b, 9, 5, 2.0, 1.2), 0.1)
    sel = cmp(b, (b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: index(b), 1: 4}), "Value"), "NOT_EQUAL", 1.0)
    out_probes(b, geo, pack(b, strip_uvs(b), Rotate=False, Margin=0.01, Selection=sel))


@case("uvx_pack_unwrap_sphere", check_attributes=["uv", "uw"])
def _(b):
    x, y, z = edge_mid(b)
    ring = cmp(b, m(b, "ABSOLUTE", m(b, "SUBTRACT", z, 0.5)), "LESS_THAN", 0.01)
    geo = displace(b, mark_seam(b, uv_sphere(b, 12, 6), bor(b, meridian_seam(b), ring)), 0.1)
    raw = unwrap(b, "Conformal", Seam=seam_attr(b), Margin=0.0)
    sc = vm(b, "MULTIPLY", raw, (2.0, 0.7, 0.0))
    out_probes(b, geo, pack(b, sc, Rotate=True, Margin=0.03))


# --- UV Tangent -----------------------------------------------------------------------------

def uv_map(b):
    return (b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR", inputs={"Name": "uv_map"}), "Attribute")


def tangent(b, uv, method):
    return (b.node("GeometryNodeUVTangent", inputs={"UV": uv, "Method": method}), "Tangent")


def pos_uv(b):
    """Smooth UVs derived from the (undeformed) positions, stored on corners first."""
    x, y, z = sep(b, position(b))
    return combine(b, m(b, "ADD", m(b, "MULTIPLY", x, 0.5), m(b, "MULTIPLY", z, 0.2)),
                   m(b, "SUBTRACT", m(b, "MULTIPLY", y, 0.7), m(b, "MULTIPLY", x, z)), 0.0)


def with_uv(b, geo):
    node = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT2", domain="CORNER",
                  inputs={"Geometry": geo, "Name": "tuv", "Value": pos_uv(b)})
    return (node, "Geometry")


def tuv(b):
    return (b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR", inputs={"Name": "tuv"}), "Attribute")


for _method in ("Exact", "Fast"):
    def _t_sphere(b, method=_method):
        geo = displace(b, with_uv(b, uv_sphere(b, 12, 7)), 0.1)
        out_probes(b, geo, tangent(b, tuv(b), method))

    def _t_sphere_smooth(b, method=_method):
        # Displaced so Blender recomputes normals (the primitive caches analytic sphere normals).
        sph = displace(b, with_uv(b, uv_sphere(b, 10, 6)), 0.05)
        geo = (b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": sph, "Shade Smooth": True}), "Geometry")
        out_probes(b, geo, tangent(b, tuv(b), method))

    def _t_grid(b, method=_method):
        geo = displace(b, grid(b, 6, 5), 0.3)
        # UVs with a twist so tangents vary per corner.
        x, y, _z = sep(b, position(b))
        uv = combine(b, m(b, "ADD", x, m(b, "MULTIPLY", y, y)), m(b, "SUBTRACT", y, m(b, "MULTIPLY", x, 0.4)), 0.0)
        out_probes(b, geo, tangent(b, uv, method))

    def _t_cyl(b, method=_method):
        cyl = with_uv(b, cylinder(b, 8, 2))
        geo = (b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": displace(b, cyl, 0.1), "Shade Smooth": True}), "Geometry")
        out_probes(b, geo, tangent(b, tuv(b), method))

    def _t_unwrap(b, method=_method):
        geo = displace(b, mark_seam(b, uv_sphere(b, 10, 5), meridian_seam(b)), 0.15)
        out_probes(b, geo, tangent(b, unwrap(b, "Conformal", Seam=seam_attr(b)), method))

    _l = _method.lower()
    case("uvx_tangent_sphere_" + _l, check_attributes=["uv", "uw"])(_t_sphere)
    case("uvx_tangent_sphere_smooth_" + _l, check_attributes=["uv", "uw"])(_t_sphere_smooth)
    case("uvx_tangent_grid_" + _l, check_attributes=["uv", "uw"])(_t_grid)
    case("uvx_tangent_cylinder_" + _l, check_attributes=["uv", "uw"])(_t_cyl)
    case("uvx_tangent_unwrap_" + _l, check_attributes=["uv", "uw"])(_t_unwrap)
