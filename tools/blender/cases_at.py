# Attribute / sampling / mesh-topology-field parity cases (auto-loaded by generate_parity_goldens.py).
# `case`, `Builder`, `find_socket`, `new_case_tree`, `math` are injected globals.
#
# Most cases store field values with Store Named Attribute and compare the attribute's
# domain/count/sum/abs-sum (check_attributes). Values are made order sensitive by mixing
# in the element index.

DOMAINS = ("POINT", "EDGE", "FACE", "CORNER")
TYPES = ("FLOAT", "INT", "BOOLEAN", "FLOAT_VECTOR")


def m(b, op, a, c=None, d=None):
    inputs = {0: a}
    if c is not None:
        inputs[1] = c
    if d is not None:
        inputs[2] = d
    return (b.node("ShaderNodeMath", operation=op, inputs=inputs), "Value")


def imod(b, a, k):
    """Floored integer modulo through Integer Math (operands are integral here)."""
    return (b.node("FunctionNodeIntegerMath", operation="FLOORED_MODULO", inputs={0: a, 1: int(k)}), "Value")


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


def combine(b, x=0.0, y=0.0, z=0.0):
    return (b.node("ShaderNodeCombineXYZ", inputs={"X": x, "Y": y, "Z": z}), "Vector")


def gen(b, data_type, salt=0.0):
    """An order-sensitive field of the given type, evaluated in the consumer's context."""
    i = index(b)
    if data_type == "FLOAT":
        s = m(b, "SINE", m(b, "MULTIPLY_ADD", i, 1.3, salt))
        return m(b, "MULTIPLY_ADD", s, 2.0, m(b, "MULTIPLY", i, 0.1))
    if data_type == "INT":
        sq = m(b, "MULTIPLY_ADD", i, i, salt)
        return imod(b, sq, 7.0)
    if data_type == "BOOLEAN":
        s = m(b, "SINE", m(b, "MULTIPLY_ADD", i, 1.7, salt))
        return (b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": s, "B": 0.2}), "Result")
    s = m(b, "SINE", m(b, "ADD", i, salt))
    c = m(b, "COSINE", m(b, "MULTIPLY", i, 0.7))
    z = m(b, "MULTIPLY", i, 0.1)
    return combine(b, s, c, z)


def store(b, geo, value, name, domain="POINT", data_type="FLOAT", selection=None):
    inputs = {"Geometry": geo, "Name": name, "Value": value}
    if selection is not None:
        inputs["Selection"] = selection
    node = b.node("GeometryNodeStoreNamedAttribute", data_type=data_type, domain=domain, inputs=inputs)
    return (node, "Geometry")


def named(b, name, data_type="FLOAT"):
    node = b.node("GeometryNodeInputNamedAttribute", data_type=data_type, inputs={"Name": name})
    return (node, "Attribute")


def mixed_mesh(b):
    """Cylinder (quads + pentagon n-gons) joined with loose edges and a loose vertex, then distorted."""
    cyl = b.node("GeometryNodeMeshCylinder", fill_type="NGON", inputs={"Vertices": 5, "Side Segments": 2, "Fill Segments": 1, "Radius": 1, "Depth": 2})
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 3, "Start Location": (3, 0, 0), "Offset": (0.3, 0.2, 0.1)})
    dot = b.node("GeometryNodeMeshLine", inputs={"Count": 1, "Start Location": (-3, 1, 0.5)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(dot, "Mesh", join, "Geometry")
    b.link(line, "Mesh", join, "Geometry")
    b.link(cyl, "Mesh", join, "Geometry")
    i = index(b)
    off = combine(b, m(b, "MULTIPLY", i, 0.03), m(b, "MULTIPLY", m(b, "MULTIPLY", i, i), 0.004), m(b, "MULTIPLY", m(b, "SINE", i), 0.1))
    return (b.node("GeometryNodeSetPosition", inputs={"Geometry": (join, "Geometry"), "Offset": off}), "Geometry")


def cyl_mesh(b, smooth=None):
    """Closed, distorted cylinder without loose elements."""
    cyl = b.node("GeometryNodeMeshCylinder", fill_type="NGON", inputs={"Vertices": 6, "Side Segments": 2, "Fill Segments": 1, "Radius": 1, "Depth": 2})
    i = index(b)
    off = combine(b, m(b, "MULTIPLY", i, 0.02), m(b, "MULTIPLY", m(b, "SINE", i), 0.15), m(b, "MULTIPLY", m(b, "COSINE", m(b, "MULTIPLY", i, 2.1)), 0.2))
    geo = (b.node("GeometryNodeSetPosition", inputs={"Geometry": (cyl, "Mesh"), "Offset": off}), "Geometry")
    if smooth is not None:
        geo = (b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": geo, "Shade Smooth": smooth}), "Geometry")
    return geo


def weighted(b, value, data_type):
    """Multiply a value by (index + 1) in the consumer's context (order sensitive)."""
    k = m(b, "ADD", index(b), 1.0)
    if data_type == "FLOAT_VECTOR":
        return vm(b, "SCALE", value, Scale=k)
    if data_type == "BOOLEAN":
        return value
    return m(b, "MULTIPLY", value, k)


def out_with(b, geo):
    b.out(geo[0], geo[1])


def ckeys(*names):
    return list(names)


# --- domain interpolation (implicit adaption through Named Attribute) -------------

for _src in DOMAINS:
    for _dt in TYPES:
        def _make(src=_src, dt=_dt):
            def build(b):
                geo = store(b, mixed_mesh(b), gen(b, dt), "src", src, dt)
                for dst in DOMAINS:
                    geo = store(b, geo, named(b, "src", dt), "d_" + dst.lower(), dst, dt)
                out_with(b, geo)
            return build
        case("at_interp_%s_%s" % (_src.lower(), _dt.lower()), check_attributes=["d_point", "d_edge", "d_face", "d_corner"])(_make())


# --- Evaluate on Domain -----------------------------------------------------------

for _dt in TYPES:
    def _make(dt=_dt):
        def build(b):
            geo = mixed_mesh(b)
            for src in DOMAINS:
                for dst in DOMAINS:
                    fod = b.node("GeometryNodeFieldOnDomain", domain=src, data_type=dt, inputs={"Value": gen(b, dt, 0.5)})
                    geo = store(b, geo, (fod, "Value"), "%s_%s" % (src.lower(), dst.lower()), dst, dt)
            out_with(b, geo)
        return build
    case("at_on_domain_%s" % _dt.lower(), check_attributes=["%s_%s" % (s.lower(), d.lower()) for s in DOMAINS for d in DOMAINS])(_make())


# --- Capture Attribute --------------------------------------------------------------

def capture(b, geo, domain, items):
    """items: list of (data_type, (node, socket)). Returns (node, [output sockets])."""
    node = b.nodes.new("GeometryNodeCaptureAttribute")
    node.domain = domain
    for k, (dt, _value) in enumerate(items):
        node.capture_items.new({"FLOAT_VECTOR": "VECTOR"}.get(dt, dt), "Item%d" % k)
    b.link(geo[0], geo[1], node, "Geometry")
    ins = [s for s in node.inputs if s.type != "GEOMETRY" and s.identifier != "__extend__"]
    outs = [s for s in node.outputs if s.type != "GEOMETRY" and s.identifier != "__extend__"]
    for k, (_dt, value) in enumerate(items):
        b.links.new(find_socket(value[0].outputs, value[1]), ins[k])
    return node, [s.identifier for s in outs]


for _dom in DOMAINS:
    def _make(dom=_dom):
        def build(b):
            geo = mixed_mesh(b)
            node, outs = capture(b, geo, dom, [("FLOAT", gen(b, "FLOAT")), ("FLOAT_VECTOR", position(b)), ("INT", gen(b, "INT")), ("BOOLEAN", gen(b, "BOOLEAN"))])
            moved = (b.node("GeometryNodeSetPosition", inputs={"Geometry": (node, "Geometry"), "Offset": (0.5, -0.25, 1.0)}), "Geometry")
            g = moved
            for dst in DOMAINS:
                g = store(b, g, (node, outs[0]), "f_" + dst.lower(), dst, "FLOAT")
                g = store(b, g, (node, outs[1]), "v_" + dst.lower(), dst, "FLOAT_VECTOR")
                g = store(b, g, (node, outs[2]), "i_" + dst.lower(), dst, "INT")
                g = store(b, g, (node, outs[3]), "b_" + dst.lower(), dst, "BOOLEAN")
            out_with(b, g)
        return build
    case("at_capture_%s" % _dom.lower(), check_attributes=[p + d.lower() for p in ("f_", "v_", "i_", "b_") for d in DOMAINS])(_make())


@case("at_capture_points", check_attributes=["c"])
def _(b):
    pts = b.node("GeometryNodePoints", inputs={"Count": 6, "Position": vm(b, "SCALE", combine(b, index(b), m(b, "SINE", index(b)), 0.0), Scale=0.5)})
    node, outs = capture(b, (pts, "Points"), "POINT", [("FLOAT_VECTOR", position(b))])
    moved = (b.node("GeometryNodeSetPosition", inputs={"Geometry": (node, "Geometry"), "Offset": (0, 0, 2)}), "Geometry")
    out_with(b, store(b, moved, weighted(b, (node, outs[0]), "FLOAT_VECTOR"), "c", "POINT", "FLOAT_VECTOR"))


@case("at_capture_instances", check_attributes=["c"])
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 3, "Vertices Y": 2})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (grid, "Mesh"), "Instance": (cube, "Mesh")})
    node, outs = capture(b, (iop, "Instances"), "INSTANCE", [("FLOAT", gen(b, "FLOAT"))])
    out_with(b, store(b, (node, "Geometry"), m(b, "ADD", (node, outs[0]), 0.5), "c", "INSTANCE", "FLOAT"))


@case("at_capture_realized", check_attributes=["c"])
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 3, "Vertices Y": 2})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (grid, "Mesh"), "Instance": (cube, "Mesh")})
    node, outs = capture(b, (iop, "Instances"), "INSTANCE", [("FLOAT", gen(b, "FLOAT"))])
    real = b.node("GeometryNodeRealizeInstances", inputs={"Geometry": (node, "Geometry")})
    out_with(b, store(b, (real, "Geometry"), (node, outs[0]), "c", "POINT", "FLOAT"))


# --- Store Named Attribute ------------------------------------------------------------

for _dt in ("FLOAT", "INT", "BOOLEAN", "FLOAT_VECTOR", "FLOAT_COLOR", "BYTE_COLOR", "FLOAT2", "INT8", "QUATERNION"):
    def _make(dt=_dt):
        def build(b):
            geo = mixed_mesh(b)
            if dt in ("FLOAT_VECTOR", "FLOAT_COLOR", "BYTE_COLOR", "FLOAT2"):
                v = vm(b, "MULTIPLY", gen(b, "FLOAT_VECTOR"), gen(b, "FLOAT_VECTOR"))
                v = vm(b, "SCALE", v, Scale=0.8)
            elif dt == "QUATERNION":
                v = (b.node("FunctionNodeEulerToRotation", inputs={"Euler": gen(b, "FLOAT_VECTOR")}), "Rotation")
            elif dt == "INT8":
                v = m(b, "MULTIPLY", gen(b, "INT"), 30.0)
            elif dt == "BOOLEAN":
                v = gen(b, "BOOLEAN")
            elif dt == "INT":
                v = m(b, "MULTIPLY", index(b), 3.0)
            else:
                v = gen(b, "FLOAT")
            for dom in DOMAINS:
                geo = store(b, geo, v, "a_" + dom.lower(), dom, dt)
            out_with(b, geo)
        return build
    case("at_store_%s" % _dt.lower(), check_attributes=["a_" + d.lower() for d in DOMAINS])(_make())


@case("at_store_float_to_int", check_attributes=["a", "b", "c"])
def _(b):
    geo = mixed_mesh(b)
    v = m(b, "MULTIPLY", gen(b, "FLOAT"), 1.7)
    geo = store(b, geo, v, "a", "POINT", "INT")
    geo = store(b, geo, gen(b, "FLOAT_VECTOR"), "b", "FACE", "FLOAT")
    geo = store(b, geo, gen(b, "FLOAT"), "c", "EDGE", "BOOLEAN")
    out_with(b, geo)


@case("at_store_selection", check_attributes=["a", "b"])
def _(b):
    geo = mixed_mesh(b)
    geo = store(b, geo, gen(b, "FLOAT"), "a", "POINT", "FLOAT")
    geo = store(b, geo, 100.0, "a", "POINT", "FLOAT", selection=gen(b, "BOOLEAN"))
    geo = store(b, geo, gen(b, "FLOAT_VECTOR", 1.0), "b", "FACE", "FLOAT_VECTOR", selection=gen(b, "BOOLEAN", 0.3))
    out_with(b, geo)


@case("at_store_replace_domain", check_attributes=["a"])
def _(b):
    geo = mixed_mesh(b)
    geo = store(b, geo, gen(b, "FLOAT"), "a", "POINT", "FLOAT")
    geo = store(b, geo, m(b, "ADD", named(b, "a"), 1.0), "a", "FACE", "INT")
    out_with(b, geo)


@case("at_store_position")
def _(b):
    geo = mixed_mesh(b)
    v = vm(b, "ADD", position(b), gen(b, "FLOAT_VECTOR"))
    out_with(b, store(b, geo, v, "position", "POINT", "FLOAT_VECTOR"))


@case("at_store_points", check_attributes=["a", "radius"])
def _(b):
    pts = b.node("GeometryNodePoints", inputs={"Count": 7, "Position": vm(b, "SCALE", combine(b, index(b), m(b, "SINE", index(b)), 0.0), Scale=0.5), "Radius": 0.3})
    out_with(b, store(b, (pts, "Points"), gen(b, "FLOAT"), "a", "POINT", "FLOAT"))


@case("at_store_instances", check_attributes=["a"])
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 4, "Vertices Y": 2})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.2, 0.2, 0.2)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (grid, "Mesh"), "Instance": (cube, "Mesh")})
    out_with(b, store(b, (iop, "Instances"), gen(b, "FLOAT_VECTOR"), "a", "INSTANCE", "FLOAT_VECTOR"))


@case("at_store_curve_points", check_attributes=["a"])
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 7, "Radius": 1})
    out_with(b, store(b, (circle, "Curve"), gen(b, "FLOAT"), "a", "POINT", "FLOAT"))


# --- Named Attribute ---------------------------------------------------------------------

@case("at_named_convert", check_attributes=["f", "i", "bo", "v"])
def _(b):
    geo = mixed_mesh(b)
    geo = store(b, geo, gen(b, "FLOAT_VECTOR"), "vec", "FACE", "FLOAT_VECTOR")
    geo = store(b, geo, m(b, "MULTIPLY", gen(b, "FLOAT"), 1.6), "flt", "POINT", "FLOAT")
    geo = store(b, geo, named(b, "vec", "FLOAT"), "f", "FACE", "FLOAT")
    geo = store(b, geo, named(b, "flt", "INT"), "i", "POINT", "INT")
    geo = store(b, geo, named(b, "flt", "BOOLEAN"), "bo", "POINT", "BOOLEAN")
    geo = store(b, geo, named(b, "flt", "FLOAT_VECTOR"), "v", "POINT", "FLOAT_VECTOR")
    out_with(b, geo)


@case("at_named_exists")
def _(b):
    geo = mixed_mesh(b)
    geo = store(b, geo, 1.0, "here", "FACE", "FLOAT")
    e1 = (b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT", inputs={"Name": "here"}), "Exists")
    e2 = (b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT", inputs={"Name": "missing"}), "Exists")
    off = combine(b, e1, e2, m(b, "MULTIPLY", index(b), 0.1))
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": geo, "Offset": off}))


@case("at_named_missing", check_attributes=["a"])
def _(b):
    geo = mixed_mesh(b)
    out_with(b, store(b, geo, m(b, "ADD", named(b, "nothing"), 2.0), "a", "POINT", "FLOAT"))


# --- Remove Named Attribute --------------------------------------------------------------

def exists_probe(b, geo, names):
    terms = []
    for k, nm in enumerate(names):
        e = (b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT", inputs={"Name": nm}), "Exists")
        terms.append(m(b, "MULTIPLY", e, float(2 ** k)))
    total = terms[0]
    for t in terms[1:]:
        total = m(b, "ADD", total, t)
    return b.node("GeometryNodeSetPosition", inputs={"Geometry": geo, "Offset": combine(b, 0.0, 0.0, total)})


for _mode, _pattern in (("Exact", "foo_a"), ("Wildcard", "foo_*"), ("Wildcard", "*_b"), ("Wildcard", "f*a")):
    def _make(mode=_mode, pattern=_pattern):
        def build(b):
            geo = mixed_mesh(b)
            geo = store(b, geo, 1.0, "foo_a", "POINT", "FLOAT")
            geo = store(b, geo, 1.0, "foo_b", "FACE", "FLOAT")
            geo = store(b, geo, 1.0, "bar_b", "EDGE", "FLOAT")
            rem = b.node("GeometryNodeRemoveAttribute", inputs={"Geometry": geo, "Pattern Mode": mode, "Name": pattern})
            b.out(exists_probe(b, (rem, "Geometry"), ["foo_a", "foo_b", "bar_b"]))
        return build
    case("at_remove_%s_%s" % (_mode.lower(), _pattern.replace("*", "x")))(_make())


# --- Attribute Domain Size ----------------------------------------------------------------

def size_probe(b, sizes):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 2, "Offset": (1, 0, 0)})
    total = None
    for k, s in enumerate(sizes):
        t = m(b, "MULTIPLY", s, float(10 ** k))
        total = t if total is None else m(b, "ADD", total, t)
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": combine(b, 0.0, 0.0, total)}))


@case("at_domain_size_mesh")
def _(b):
    ds = b.node("GeometryNodeAttributeDomainSize", component="MESH", inputs={"Geometry": mixed_mesh(b)})
    size_probe(b, [(ds, "Point Count"), (ds, "Edge Count"), (ds, "Face Count"), (ds, "Face Corner Count")])


@case("at_domain_size_points")
def _(b):
    pts = b.node("GeometryNodePoints", inputs={"Count": 7})
    ds = b.node("GeometryNodeAttributeDomainSize", component="POINTCLOUD", inputs={"Geometry": (pts, "Points")})
    size_probe(b, [(ds, "Point Count")])


@case("at_domain_size_curve")
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 7})
    c2 = b.node("GeometryNodeCurvePrimitiveLine")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c2, "Curve", join, "Geometry")
    b.link(c1, "Curve", join, "Geometry")
    ds = b.node("GeometryNodeAttributeDomainSize", component="CURVE", inputs={"Geometry": (join, "Geometry")})
    size_probe(b, [(ds, "Point Count"), (ds, "Spline Count")])


@case("at_domain_size_instances")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 3, "Vertices Y": 4})
    cube = b.node("GeometryNodeMeshCube")
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (grid, "Mesh"), "Instance": (cube, "Mesh")})
    ds = b.node("GeometryNodeAttributeDomainSize", component="INSTANCES", inputs={"Geometry": (iop, "Instances")})
    size_probe(b, [(ds, "Instance Count")])


@case("at_domain_size_wrong_component")
def _(b):
    pts = b.node("GeometryNodePoints", inputs={"Count": 7})
    ds = b.node("GeometryNodeAttributeDomainSize", component="MESH", inputs={"Geometry": (pts, "Points")})
    size_probe(b, [(ds, "Point Count"), (ds, "Face Count")])


# --- Attribute Statistic ----------------------------------------------------------------------

STAT_OUTS = ("Mean", "Median", "Sum", "Min", "Max", "Range", "Standard Deviation", "Variance")


for _dom in DOMAINS:
    for _dt in ("FLOAT", "FLOAT_VECTOR"):
        def _make(dom=_dom, dt=_dt):
            def build(b):
                geo = mixed_mesh(b)
                sel = gen(b, "BOOLEAN", 0.9)
                st = b.node("GeometryNodeAttributeStatistic", data_type=dt, domain=dom, inputs={"Geometry": geo, "Selection": sel, "Attribute": gen(b, dt)})
                g = geo
                for k, name in enumerate(STAT_OUTS):
                    g = store(b, g, (st, name), "s%d" % k, "POINT", dt)
                out_with(b, g)
            return build
        case("at_stat_%s_%s" % (_dom.lower(), _dt.lower()), check_attributes=["s%d" % k for k in range(8)])(_make())


@case("at_stat_points_unselected", check_attributes=["s%d" % k for k in range(8)])
def _(b):
    geo = mixed_mesh(b)
    st = b.node("GeometryNodeAttributeStatistic", data_type="FLOAT", domain="POINT", inputs={"Geometry": geo, "Selection": False, "Attribute": gen(b, "FLOAT")})
    g = geo
    for k, name in enumerate(STAT_OUTS):
        g = store(b, g, m(b, "ADD", (st, name), 1.0), "s%d" % k, "POINT", "FLOAT")
    out_with(b, g)


# --- Blur Attribute ------------------------------------------------------------------------------

for _dom in DOMAINS:
    for _dt in ("FLOAT", "INT", "FLOAT_VECTOR"):
        def _make(dom=_dom, dt=_dt):
            def build(b):
                geo = mixed_mesh(b)
                v = gen(b, dt)
                if dt == "INT":
                    v = m(b, "MULTIPLY", v, 5.0)
                w = m(b, "ADD", m(b, "MULTIPLY", gen(b, "FLOAT", 0.4), 0.3), 0.8)
                bl = b.node("GeometryNodeBlurAttribute", data_type=dt, inputs={"Value": v, "Iterations": 3, "Weight": w})
                bl1 = b.node("GeometryNodeBlurAttribute", data_type=dt, inputs={"Value": v, "Iterations": 1})
                g = store(b, geo, (bl, "Value"), "a", dom, dt)
                g = store(b, g, (bl1, "Value"), "b", dom, dt)
                out_with(b, g)
            return build
        case("at_blur_%s_%s" % (_dom.lower(), _dt.lower()), check_attributes=["a", "b"])(_make())


@case("at_blur_points_cloud", check_attributes=["a"])
def _(b):
    pts = b.node("GeometryNodePoints", inputs={"Count": 5, "Position": combine(b, index(b))})
    bl = b.node("GeometryNodeBlurAttribute", data_type="FLOAT", inputs={"Value": gen(b, "FLOAT"), "Iterations": 2})
    out_with(b, store(b, (pts, "Points"), (bl, "Value"), "a", "POINT", "FLOAT"))


@case("at_blur_curve", check_attributes=["a"])
def _(b):
    c1 = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    c2 = b.node("GeometryNodeCurvePrimitiveLine")
    res = b.node("GeometryNodeResampleCurve", inputs={"Curve": (c2, "Curve"), "Count": 4})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(res, "Curve", join, "Geometry")
    b.link(c1, "Curve", join, "Geometry")
    bl = b.node("GeometryNodeBlurAttribute", data_type="FLOAT", inputs={"Value": gen(b, "FLOAT"), "Iterations": 2})
    out_with(b, store(b, (join, "Geometry"), (bl, "Value"), "a", "POINT", "FLOAT"))


# --- Accumulate Field ---------------------------------------------------------------------------

for _dom in DOMAINS:
    for _dt in ("FLOAT", "INT", "FLOAT_VECTOR"):
        def _make(dom=_dom, dt=_dt):
            def build(b):
                geo = mixed_mesh(b)
                grp = imod(b, m(b, "MULTIPLY", index(b), index(b)), 3.0)
                acc = b.node("GeometryNodeAccumulateField", data_type=dt, domain=dom, inputs={"Value": gen(b, dt), "Group ID": grp})
                g = geo
                for k, out in enumerate(("Leading", "Trailing", "Total")):
                    # Stored on the point domain: forces adaption from the accumulate domain.
                    g = store(b, g, (acc, out), "p%d" % k, "POINT", dt)
                    g = store(b, g, (acc, out), "n%d" % k, dom, dt)
                out_with(b, g)
            return build
        case("at_accum_%s_%s" % (_dom.lower(), _dt.lower()), check_attributes=["p0", "p1", "p2", "n0", "n1", "n2"])(_make())


# --- Evaluate at Index --------------------------------------------------------------------------

for _dom in DOMAINS:
    for _dt in TYPES:
        def _make(dom=_dom, dt=_dt):
            def build(b):
                geo = mixed_mesh(b)
                idx = m(b, "SUBTRACT", m(b, "MULTIPLY", index(b), 2.0), 3.0)
                fai = b.node("GeometryNodeFieldAtIndex", domain=dom, data_type=dt, inputs={"Value": gen(b, dt), "Index": idx})
                g = store(b, geo, (fai, "Value"), "a", "POINT", dt)
                g = store(b, g, (fai, "Value"), "b", dom, dt)
                out_with(b, g)
            return build
        case("at_field_at_index_%s_%s" % (_dom.lower(), _dt.lower()), check_attributes=["a", "b"])(_make())


# --- Field Average / Min & Max / Variance --------------------------------------------------------

GROUPED = (
    ("GeometryNodeFieldAverage", ("FLOAT", "FLOAT_VECTOR"), ("Mean", "Median")),
    ("GeometryNodeFieldMinAndMax", ("FLOAT", "INT", "FLOAT_VECTOR"), ("Min", "Max")),
    ("GeometryNodeFieldVariance", ("FLOAT", "FLOAT_VECTOR"), ("Standard Deviation", "Variance")),
)

for _idn, _types, _outs in GROUPED:
    for _dt in _types:
        for _dom in ("POINT", "FACE"):
            def _make(idn=_idn, dt=_dt, dom=_dom, outs=_outs):
                def build(b):
                    geo = mixed_mesh(b)
                    grp = imod(b, index(b), 3.0)
                    node = b.node(idn, data_type=dt, domain=dom, inputs={"Value": gen(b, dt), "Group ID": grp})
                    g = geo
                    for k, out in enumerate(outs):
                        g = store(b, g, (node, out), "n%d" % k, dom, dt)
                        g = store(b, g, (node, out), "c%d" % k, "CORNER", dt)
                    out_with(b, g)
                return build
            short = _idn.replace("GeometryNodeField", "").lower()
            case("at_%s_%s_%s" % (short, _dt.lower(), _dom.lower()), check_attributes=["n0", "n1", "c0", "c1"])(_make())


# --- Field to List / lists ---------------------------------------------------------------------------

@case("at_field_to_list")
def _(b):
    ftl = b.node("GeometryNodeFieldToList", inputs={"Count": 5})
    ftl.list_items.new("FLOAT", "A")
    v = m(b, "MULTIPLY_ADD", index(b), 2.0, 0.5)
    b.links.new(find_socket(v[0].outputs, v[1]), ftl.inputs["Field_0"])
    get = b.node("GeometryNodeListGetItem", socket_type="FLOAT", inputs={"Index": 3})
    b.links.new(ftl.outputs["List_0"], get.inputs["List"])
    ln = b.node("GeometryNodeListLength", data_type="FLOAT")
    b.links.new(ftl.outputs["List_0"], ln.inputs["List"])
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 2, "Offset": (1, 0, 0)})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": combine(b, (get, "Value"), (ln, "Length"), 0.0)}))


# --- Built-in inputs -----------------------------------------------------------------------------------

def normal_case(smooth, sharp_edges=False, true_normal=False):
    def build(b):
        geo = cyl_mesh(b, smooth)
        if sharp_edges:
            sel = gen(b, "BOOLEAN", 0.2)
            geo = (b.node("GeometryNodeSetShadeSmooth", domain="EDGE", inputs={"Geometry": geo, "Selection": sel, "Shade Smooth": False}), "Geometry")
        nrm = b.node("GeometryNodeInputNormal")
        out = "True Normal" if true_normal else "Normal"
        g = geo
        for dom in DOMAINS:
            g = store(b, g, weighted(b, (nrm, out), "FLOAT_VECTOR"), "n_" + dom.lower(), dom, "FLOAT_VECTOR")
        out_with(b, g)
    return build


case("at_normal_default", check_attributes=["n_" + d.lower() for d in DOMAINS])(normal_case(None))
case("at_normal_smooth", check_attributes=["n_" + d.lower() for d in DOMAINS])(normal_case(True))
case("at_normal_flat", check_attributes=["n_" + d.lower() for d in DOMAINS])(normal_case(False))
case("at_normal_sharp_edges", check_attributes=["n_" + d.lower() for d in DOMAINS])(normal_case(True, True))
case("at_normal_true", check_attributes=["n_" + d.lower() for d in DOMAINS])(normal_case(True, False, True))


@case("at_normal_mixed_smooth", check_attributes=["n_" + d.lower() for d in DOMAINS])
def _(b):
    geo = cyl_mesh(b)
    geo = (b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": geo, "Selection": gen(b, "BOOLEAN", 0.6), "Shade Smooth": True}), "Geometry")
    nrm = b.node("GeometryNodeInputNormal")
    g = geo
    for dom in DOMAINS:
        g = store(b, g, weighted(b, (nrm, "Normal"), "FLOAT_VECTOR"), "n_" + dom.lower(), dom, "FLOAT_VECTOR")
    out_with(b, g)


@case("at_normal_loose", check_attributes=["n_point", "n_edge"])
def _(b):
    geo = mixed_mesh(b)
    nrm = b.node("GeometryNodeInputNormal")
    g = store(b, geo, weighted(b, (nrm, "Normal"), "FLOAT_VECTOR"), "n_point", "POINT", "FLOAT_VECTOR")
    g = store(b, g, weighted(b, (nrm, "Normal"), "FLOAT_VECTOR"), "n_edge", "EDGE", "FLOAT_VECTOR")
    out_with(b, g)


@case("at_normal_points", check_attributes=["n"])
def _(b):
    pts = b.node("GeometryNodePoints", inputs={"Count": 4, "Position": combine(b, index(b))})
    nrm = b.node("GeometryNodeInputNormal")
    out_with(b, store(b, (pts, "Points"), (nrm, "Normal"), "n", "POINT", "FLOAT_VECTOR"))


@case("at_position_domains", check_attributes=["p_" + d.lower() for d in DOMAINS])
def _(b):
    g = mixed_mesh(b)
    for dom in DOMAINS:
        g = store(b, g, weighted(b, position(b), "FLOAT_VECTOR"), "p_" + dom.lower(), dom, "FLOAT_VECTOR")
    out_with(b, g)


@case("at_index_id", check_attributes=["id_p", "id_f", "id_after"])
def _(b):
    geo = mixed_mesh(b)
    idn = (b.node("GeometryNodeInputID"), "ID")
    g = store(b, geo, idn, "id_p", "POINT", "INT")
    g = store(b, g, idn, "id_f", "FACE", "INT")
    g = (b.node("GeometryNodeSetID", inputs={"Geometry": g, "ID": m(b, "MULTIPLY", index(b), 7.0)}), "Geometry")
    g = store(b, g, (b.node("GeometryNodeInputID"), "ID"), "id_after", "FACE", "INT")
    out_with(b, g)


@case("at_radius", check_attributes=["r", "rm"])
def _(b):
    pts = b.node("GeometryNodePoints", inputs={"Count": 4, "Position": combine(b, index(b)), "Radius": m(b, "MULTIPLY_ADD", index(b), 0.1, 0.05)})
    rad = (b.node("GeometryNodeInputRadius"), "Radius")
    g = store(b, (pts, "Points"), weighted(b, rad, "FLOAT"), "r", "POINT", "FLOAT")
    out_with(b, g)


@case("at_radius_mesh", check_attributes=["rm"])
def _(b):
    rad = (b.node("GeometryNodeInputRadius"), "Radius")
    out_with(b, store(b, mixed_mesh(b), m(b, "ADD", rad, 1.0), "rm", "POINT", "FLOAT"))


@case("at_smooth_inputs", check_attributes=["fs", "es", "fs_p", "es_p"])
def _(b):
    geo = cyl_mesh(b)
    geo = (b.node("GeometryNodeSetShadeSmooth", domain="FACE", inputs={"Geometry": geo, "Selection": gen(b, "BOOLEAN", 0.6), "Shade Smooth": True}), "Geometry")
    geo = (b.node("GeometryNodeSetShadeSmooth", domain="EDGE", inputs={"Geometry": geo, "Selection": gen(b, "BOOLEAN", 0.1), "Shade Smooth": False}), "Geometry")
    fs = (b.node("GeometryNodeInputShadeSmooth"), "Smooth")
    es = (b.node("GeometryNodeInputEdgeSmooth"), "Smooth")
    g = store(b, geo, fs, "fs", "FACE", "BOOLEAN")
    g = store(b, g, es, "es", "EDGE", "BOOLEAN")
    g = store(b, g, fs, "fs_p", "POINT", "FLOAT")
    g = store(b, g, es, "es_p", "POINT", "FLOAT")
    out_with(b, g)


@case("at_smooth_default", check_attributes=["fs", "es"])
def _(b):
    geo = mixed_mesh(b)
    g = store(b, geo, (b.node("GeometryNodeInputShadeSmooth"), "Smooth"), "fs", "FACE", "BOOLEAN")
    g = store(b, g, (b.node("GeometryNodeInputEdgeSmooth"), "Smooth"), "es", "EDGE", "BOOLEAN")
    out_with(b, g)


# --- Sample Index -------------------------------------------------------------------------------------

for _dom in DOMAINS:
    for _dt in TYPES:
        for _clamp in (False, True):
            def _make(dom=_dom, dt=_dt, clamp=_clamp):
                def build(b):
                    src = mixed_mesh(b)
                    idx = m(b, "SUBTRACT", m(b, "MULTIPLY", index(b), 3.0), 4.0)
                    si = b.node("GeometryNodeSampleIndex", data_type=dt, domain=dom, clamp=clamp, inputs={"Geometry": src, "Value": gen(b, dt), "Index": idx})
                    pts = b.node("GeometryNodePoints", inputs={"Count": 12, "Position": combine(b, index(b))})
                    out_with(b, store(b, (pts, "Points"), (si, "Value"), "a", "POINT", dt))
                return build
            case("at_sample_index_%s_%s%s" % (_dom.lower(), _dt.lower(), "_clamp" if _clamp else ""), check_attributes=["a"])(_make())


@case("at_sample_index_instances", check_attributes=["a"])
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 3, "Vertices Y": 2})
    cube = b.node("GeometryNodeMeshCube")
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (grid, "Mesh"), "Instance": (cube, "Mesh")})
    si = b.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="INSTANCE", inputs={"Geometry": (iop, "Instances"), "Value": position(b), "Index": m(b, "SUBTRACT", 5.0, index(b))})
    pts = b.node("GeometryNodePoints", inputs={"Count": 6})
    out_with(b, store(b, (pts, "Points"), (si, "Value"), "a", "POINT", "FLOAT_VECTOR"))


@case("at_sample_index_curve", check_attributes=["a"])
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6})
    si = b.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT", inputs={"Geometry": (circle, "Curve"), "Value": position(b), "Index": m(b, "SUBTRACT", 5.0, index(b))})
    pts = b.node("GeometryNodePoints", inputs={"Count": 6})
    out_with(b, store(b, (pts, "Points"), (si, "Value"), "a", "POINT", "FLOAT_VECTOR"))


# --- Sample Nearest ------------------------------------------------------------------------------------

def sample_points(b, count=9):
    i = index(b)
    p = combine(b, m(b, "MULTIPLY_ADD", m(b, "SINE", m(b, "MULTIPLY", i, 2.3)), 1.6, 0.1), m(b, "MULTIPLY", m(b, "COSINE", m(b, "MULTIPLY", i, 1.1)), 1.4), m(b, "SUBTRACT", m(b, "MULTIPLY", i, 0.35), 1.2))
    return b.node("GeometryNodePoints", inputs={"Count": count, "Position": p})


for _dom in DOMAINS:
    def _make(dom=_dom):
        def build(b):
            src = mixed_mesh(b)
            pts = sample_points(b)
            sn = b.node("GeometryNodeSampleNearest", domain=dom, inputs={"Geometry": src, "Sample Position": position(b)})
            out_with(b, store(b, (pts, "Points"), weighted(b, (sn, "Index"), "FLOAT"), "a", "POINT", "INT"))
        return build
    case("at_sample_nearest_%s" % _dom.lower(), check_attributes=["a"])(_make())


@case("at_sample_nearest_points", check_attributes=["a"])
def _(b):
    src = sample_points(b, 7)
    pts = b.node("GeometryNodeMeshGrid", inputs={"Size X": 3, "Size Y": 3, "Vertices X": 4, "Vertices Y": 4})
    sn = b.node("GeometryNodeSampleNearest", domain="POINT", inputs={"Geometry": (src, "Points"), "Sample Position": position(b)})
    out_with(b, store(b, (pts, "Mesh"), weighted(b, (sn, "Index"), "FLOAT"), "a", "POINT", "INT"))


# --- Sample Nearest Surface ------------------------------------------------------------------------------

for _dt in TYPES:
    for _grouped in (False, True):
        def _make(dt=_dt, grouped=_grouped):
            def build(b):
                src = cyl_mesh(b)
                src = store(b, src, gen(b, dt), "val", "POINT", dt)
                pts = sample_points(b)
                inputs = {"Mesh": src, "Value": named(b, "val", dt), "Sample Position": position(b)}
                if grouped:
                    face_grp = b.node("GeometryNodeFieldOnDomain", domain="FACE", data_type="INT", inputs={"Value": imod(b, index(b), 3.0)})
                    inputs["Group ID"] = (face_grp, "Value")
                    inputs["Sample Group ID"] = imod(b, index(b), 4.0)
                sns = b.node("GeometryNodeSampleNearestSurface", data_type=dt, inputs=inputs)
                g = store(b, (pts, "Points"), (sns, "Value"), "a", "POINT", dt)
                g = store(b, g, (sns, "Is Valid"), "v", "POINT", "BOOLEAN")
                out_with(b, g)
            return build
        case("at_sample_nearest_surface_%s%s" % (_dt.lower(), "_grouped" if _grouped else ""), check_attributes=["a", "v"])(_make())


# --- Sample UV Surface ----------------------------------------------------------------------------------

for _dt in ("FLOAT", "FLOAT_VECTOR"):
    def _make(dt=_dt):
        def build(b):
            grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 4, "Vertices Y": 3})
            src = store(b, (grid, "Mesh"), gen(b, dt), "val", "POINT", dt)
            uv = vm(b, "ADD", vm(b, "MULTIPLY", position(b), (0.5, 0.5, 0.0)), (0.5, 0.5, 0.0))
            pts = sample_points(b)
            suv = vm(b, "MULTIPLY", position(b), (0.3, 0.35, 0.0))
            suv = vm(b, "ADD", suv, (0.5, 0.5, 0.0))
            sn = b.node("GeometryNodeSampleUVSurface", data_type=dt, inputs={"Mesh": src, "Value": named(b, "val", dt), "UV Map": uv, "Sample UV": suv})
            g = store(b, (pts, "Points"), (sn, "Value"), "a", "POINT", dt)
            g = store(b, g, (sn, "Is Valid"), "v", "POINT", "BOOLEAN")
            out_with(b, g)
        return build
    case("at_sample_uv_surface_%s" % _dt.lower(), check_attributes=["a", "v"])(_make())


# --- Raycast ---------------------------------------------------------------------------------------------

for _interp in ("Interpolated", "Nearest"):
    for _dt in ("FLOAT", "FLOAT_VECTOR"):
        def _make(interp=_interp, dt=_dt):
            def build(b):
                tgt = cyl_mesh(b, True)
                tgt = store(b, tgt, gen(b, dt), "val", "POINT", dt)
                pts = sample_points(b, 11)
                dirv = combine(b, m(b, "SINE", index(b)), 1.0, m(b, "COSINE", index(b)))
                rc = b.node("GeometryNodeRaycast", data_type=dt, inputs={"Target Geometry": tgt, "Attribute": named(b, "val", dt), "Interpolation": interp, "Source Position": vm(b, "SCALE", position(b), Scale=0.2), "Ray Direction": dirv, "Ray Length": 5.0})
                g = store(b, (pts, "Points"), (rc, "Is Hit"), "hit", "POINT", "BOOLEAN")
                g = store(b, g, (rc, "Hit Position"), "hp", "POINT", "FLOAT_VECTOR")
                g = store(b, g, (rc, "Hit Normal"), "hn", "POINT", "FLOAT_VECTOR")
                g = store(b, g, (rc, "Hit Distance"), "hd", "POINT", "FLOAT")
                g = store(b, g, (rc, "Attribute"), "at", "POINT", dt)
                out_with(b, g)
            return build
        case("at_raycast_%s_%s" % (_interp.lower(), _dt.lower()), check_attributes=["hit", "hp", "hn", "hd", "at"])(_make())


@case("at_raycast_miss", check_attributes=["hit", "hp", "hd"])
def _(b):
    tgt = (b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2}), "Mesh")
    pts = sample_points(b, 6)
    rc = b.node("GeometryNodeRaycast", data_type="FLOAT", inputs={"Target Geometry": tgt, "Source Position": vm(b, "ADD", position(b), (0, 0, 3)), "Ray Direction": (0.1, 0.05, -1), "Ray Length": 3.5})
    g = store(b, (pts, "Points"), (rc, "Is Hit"), "hit", "POINT", "BOOLEAN")
    g = store(b, g, (rc, "Hit Position"), "hp", "POINT", "FLOAT_VECTOR")
    g = store(b, g, (rc, "Hit Distance"), "hd", "POINT", "FLOAT")
    out_with(b, g)


# --- Geometry Proximity ----------------------------------------------------------------------------------

for _elem in ("POINTS", "EDGES", "FACES"):
    for _grouped in (False, True):
        def _make(elem=_elem, grouped=_grouped):
            def build(b):
                tgt = mixed_mesh(b)
                pts = sample_points(b)
                inputs = {"Geometry": tgt, "Sample Position": position(b)}
                if grouped:
                    dom = {"POINTS": "POINT", "EDGES": "EDGE", "FACES": "FACE"}[elem]
                    grp = b.node("GeometryNodeFieldOnDomain", domain=dom, data_type="INT", inputs={"Value": imod(b, index(b), 3.0)})
                    inputs["Group ID"] = (grp, "Value")
                    inputs["Sample Group ID"] = imod(b, index(b), 4.0)
                px = b.node("GeometryNodeProximity", target_element=elem, inputs=inputs)
                g = store(b, (pts, "Points"), (px, "Position"), "p", "POINT", "FLOAT_VECTOR")
                g = store(b, g, (px, "Distance"), "d", "POINT", "FLOAT")
                g = store(b, g, (px, "Is Valid"), "v", "POINT", "BOOLEAN")
                out_with(b, g)
            return build
        case("at_proximity_%s%s" % (_elem.lower(), "_grouped" if _grouped else ""), check_attributes=["p", "d", "v"])(_make())


@case("at_proximity_pointcloud", check_attributes=["p", "d"])
def _(b):
    tgt = sample_points(b, 5)
    pts = b.node("GeometryNodeMeshGrid", inputs={"Size X": 3, "Size Y": 3, "Vertices X": 3, "Vertices Y": 3})
    px = b.node("GeometryNodeProximity", target_element="POINTS", inputs={"Geometry": (tgt, "Points"), "Sample Position": position(b)})
    g = store(b, (pts, "Mesh"), (px, "Position"), "p", "POINT", "FLOAT_VECTOR")
    g = store(b, g, (px, "Distance"), "d", "POINT", "FLOAT")
    out_with(b, g)


# --- Index of Nearest -------------------------------------------------------------------------------------

@case("at_index_of_nearest", check_attributes=["a", "h", "f"])
def _(b):
    geo = mixed_mesh(b)
    ion = b.node("GeometryNodeIndexOfNearest", inputs={"Position": position(b), "Group ID": imod(b, index(b), 3.0)})
    g = store(b, geo, weighted(b, (ion, "Index"), "FLOAT"), "a", "POINT", "INT")
    g = store(b, g, (ion, "Has Neighbor"), "h", "POINT", "BOOLEAN")
    ion2 = b.node("GeometryNodeIndexOfNearest", inputs={"Position": position(b)})
    g = store(b, g, weighted(b, (ion2, "Index"), "FLOAT"), "f", "FACE", "INT")
    out_with(b, g)


# --- Mesh topology ----------------------------------------------------------------------------------------

def topo_case(builder, names):
    def build(b):
        geo = mixed_mesh(b)
        g = geo
        for name, dom, dt, value in builder(b):
            g = store(b, g, value, name, dom, dt)
        out_with(b, g)
    return build


def _corners_of_face(b):
    n = b.node("GeometryNodeCornersOfFace", inputs={"Face Index": m(b, "SUBTRACT", 6.0, index(b)), "Weights": gen(b, "FLOAT"), "Sort Index": m(b, "SUBTRACT", index(b), 1.0)})
    return [("a", "FACE", "INT", weighted(b, (n, "Corner Index"), "FLOAT")), ("t", "FACE", "INT", weighted(b, (n, "Total"), "FLOAT")),
            ("ap", "POINT", "INT", weighted(b, (n, "Corner Index"), "FLOAT"))]


def _corners_of_vertex(b):
    n = b.node("GeometryNodeCornersOfVertex", inputs={"Vertex Index": m(b, "SUBTRACT", 13.0, index(b)), "Weights": gen(b, "FLOAT"), "Sort Index": imod(b, index(b), 4.0)})
    return [("a", "POINT", "INT", weighted(b, (n, "Corner Index"), "FLOAT")), ("t", "POINT", "INT", weighted(b, (n, "Total"), "FLOAT")),
            ("af", "FACE", "INT", weighted(b, (n, "Corner Index"), "FLOAT"))]


def _corners_of_vertex_default(b):
    n = b.node("GeometryNodeCornersOfVertex", inputs={"Sort Index": 1})
    return [("a", "POINT", "INT", weighted(b, (n, "Corner Index"), "FLOAT")), ("t", "POINT", "INT", (n, "Total"))]


def _corners_of_edge(b):
    n = b.node("GeometryNodeCornersOfEdge", inputs={"Weights": gen(b, "FLOAT"), "Sort Index": imod(b, index(b), 3.0)})
    return [("a", "EDGE", "INT", weighted(b, (n, "Corner Index"), "FLOAT")), ("t", "EDGE", "INT", weighted(b, (n, "Total"), "FLOAT"))]


def _edges_of_corner(b):
    n = b.node("GeometryNodeEdgesOfCorner")
    return [("a", "CORNER", "INT", weighted(b, (n, "Next Edge Index"), "FLOAT")), ("p", "CORNER", "INT", weighted(b, (n, "Previous Edge Index"), "FLOAT")),
            ("af", "FACE", "INT", (n, "Next Edge Index"))]


def _edges_of_vertex(b):
    n = b.node("GeometryNodeEdgesOfVertex", inputs={"Weights": gen(b, "FLOAT"), "Sort Index": imod(b, index(b), 3.0)})
    return [("a", "POINT", "INT", weighted(b, (n, "Edge Index"), "FLOAT")), ("t", "POINT", "INT", weighted(b, (n, "Total"), "FLOAT"))]


def _face_of_corner(b):
    n = b.node("GeometryNodeFaceOfCorner")
    n2 = b.node("GeometryNodeFaceOfCorner", inputs={"Corner Index": m(b, "SUBTRACT", 30.0, index(b))})
    return [("a", "CORNER", "INT", weighted(b, (n, "Face Index"), "FLOAT")), ("i", "CORNER", "INT", weighted(b, (n, "Index in Face"), "FLOAT")),
            ("ap", "POINT", "INT", (n2, "Face Index")), ("ip", "POINT", "INT", weighted(b, (n2, "Index in Face"), "FLOAT"))]


def _vertex_of_corner(b):
    n = b.node("GeometryNodeVertexOfCorner")
    n2 = b.node("GeometryNodeVertexOfCorner", inputs={"Corner Index": m(b, "MULTIPLY", index(b), 2.0)})
    return [("a", "CORNER", "INT", weighted(b, (n, "Vertex Index"), "FLOAT")), ("b", "POINT", "INT", weighted(b, (n2, "Vertex Index"), "FLOAT")),
            ("f", "FACE", "FLOAT", (n, "Vertex Index"))]


def _offset_corner(b):
    n = b.node("GeometryNodeOffsetCornerInFace", inputs={"Corner Index": index(b), "Offset": m(b, "SUBTRACT", imod(b, index(b), 5.0), 2.0)})
    return [("a", "CORNER", "INT", weighted(b, (n, "Corner Index"), "FLOAT")), ("p", "POINT", "INT", weighted(b, (n, "Corner Index"), "FLOAT"))]


def _edge_angle(b):
    n = b.node("GeometryNodeInputMeshEdgeAngle")
    return [("u", "EDGE", "FLOAT", weighted(b, (n, "Unsigned Angle"), "FLOAT")), ("s", "EDGE", "FLOAT", weighted(b, (n, "Signed Angle"), "FLOAT")),
            ("up", "POINT", "FLOAT", (n, "Unsigned Angle")), ("sf", "FACE", "FLOAT", (n, "Signed Angle"))]


def _edge_neighbors(b):
    n = b.node("GeometryNodeInputMeshEdgeNeighbors")
    return [("a", "EDGE", "INT", weighted(b, (n, "Face Count"), "FLOAT")), ("p", "POINT", "FLOAT", (n, "Face Count"))]


def _edge_vertices(b):
    n = b.node("GeometryNodeInputMeshEdgeVertices")
    return [("v1", "EDGE", "INT", weighted(b, (n, "Vertex Index 1"), "FLOAT")), ("v2", "EDGE", "INT", weighted(b, (n, "Vertex Index 2"), "FLOAT")),
            ("p1", "EDGE", "FLOAT_VECTOR", weighted(b, (n, "Position 1"), "FLOAT_VECTOR")), ("p2", "EDGE", "FLOAT_VECTOR", weighted(b, (n, "Position 2"), "FLOAT_VECTOR")),
            ("pf", "FACE", "FLOAT_VECTOR", (n, "Position 1")), ("vp", "POINT", "INT", (n, "Vertex Index 2"))]


def _face_area(b):
    n = b.node("GeometryNodeInputMeshFaceArea")
    return [("a", "FACE", "FLOAT", weighted(b, (n, "Area"), "FLOAT")), ("p", "POINT", "FLOAT", (n, "Area"))]


def _face_neighbors(b):
    n = b.node("GeometryNodeInputMeshFaceNeighbors")
    return [("v", "FACE", "INT", weighted(b, (n, "Vertex Count"), "FLOAT")), ("f", "FACE", "INT", weighted(b, (n, "Face Count"), "FLOAT")),
            ("vp", "POINT", "FLOAT", (n, "Vertex Count"))]


def _face_planar(b):
    # A per-face threshold is stored directly: inside other fields Blender 5.1 reads the
    # threshold array after its FieldEvaluator is gone (use-after-free), giving garbage.
    n = b.node("GeometryNodeInputMeshFaceIsPlanar", inputs={"Threshold": 0.05})
    n2 = b.node("GeometryNodeInputMeshFaceIsPlanar", inputs={"Threshold": m(b, "MULTIPLY", index(b), 0.02)})
    return [("a", "FACE", "BOOLEAN", (n, "Planar")), ("b", "FACE", "BOOLEAN", (n2, "Planar")), ("p", "POINT", "BOOLEAN", (n, "Planar"))]


def _mesh_island(b):
    n = b.node("GeometryNodeInputMeshIsland")
    return [("i", "POINT", "INT", weighted(b, (n, "Island Index"), "FLOAT")), ("c", "POINT", "INT", (n, "Island Count")),
            ("fi", "FACE", "INT", weighted(b, (n, "Island Index"), "FLOAT")), ("ei", "EDGE", "INT", weighted(b, (n, "Island Index"), "FLOAT"))]


def _vertex_neighbors(b):
    n = b.node("GeometryNodeInputMeshVertexNeighbors")
    return [("v", "POINT", "INT", weighted(b, (n, "Vertex Count"), "FLOAT")), ("f", "POINT", "INT", weighted(b, (n, "Face Count"), "FLOAT")),
            ("ff", "FACE", "FLOAT", (n, "Face Count"))]


def _shortest_paths(b):
    end = b.node("FunctionNodeCompare", data_type="FLOAT", operation="EQUAL", inputs={"A": index(b), "B": 2.0})
    cost = m(b, "ADD", m(b, "ABSOLUTE", gen(b, "FLOAT")), 0.2)
    n = b.node("GeometryNodeInputShortestEdgePaths", inputs={"End Vertex": (end, "Result"), "Edge Cost": cost})
    return [("nv", "POINT", "INT", weighted(b, (n, "Next Vertex Index"), "FLOAT")), ("tc", "POINT", "FLOAT", weighted(b, (n, "Total Cost"), "FLOAT")),
            ("tf", "FACE", "FLOAT", (n, "Total Cost"))]


def _edge_paths_to_selection(b):
    end = b.node("FunctionNodeCompare", data_type="FLOAT", operation="EQUAL", inputs={"A": index(b), "B": 2.0})
    n = b.node("GeometryNodeInputShortestEdgePaths", inputs={"End Vertex": (end, "Result")})
    start = b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": index(b), "B": 8.0})
    sel = b.node("GeometryNodeEdgePathsToSelection", inputs={"Start Vertices": (start, "Result"), "Next Vertex Index": (n, "Next Vertex Index")})
    return [("s", "EDGE", "INT", weighted(b, (sel, "Selection"), "FLOAT")), ("sp", "POINT", "BOOLEAN", (sel, "Selection"))]


def _edges_to_face_groups(b):
    sel = gen(b, "BOOLEAN", 0.4)
    n = b.node("GeometryNodeEdgesToFaceGroups", inputs={"Boundary Edges": sel})
    return [("g", "FACE", "INT", weighted(b, (n, "Face Group ID"), "FLOAT")), ("gp", "POINT", "FLOAT", (n, "Face Group ID"))]


def _face_group_boundaries(b):
    grp = b.node("GeometryNodeFieldOnDomain", domain="FACE", data_type="INT", inputs={"Value": imod(b, index(b), 3.0)})
    n = b.node("GeometryNodeMeshFaceSetBoundaries", inputs={"Face Group ID": (grp, "Value")})
    n2 = b.node("GeometryNodeMeshFaceSetBoundaries")
    return [("a", "EDGE", "INT", weighted(b, (n, "Boundary Edges"), "FLOAT")), ("b", "EDGE", "BOOLEAN", (n2, "Boundary Edges")),
            ("ap", "POINT", "BOOLEAN", (n, "Boundary Edges"))]


TOPO = {
    "corners_of_face": (_corners_of_face, ["a", "t", "ap"]),
    "corners_of_vertex": (_corners_of_vertex, ["a", "t", "af"]),
    "corners_of_vertex_default": (_corners_of_vertex_default, ["a", "t"]),
    "corners_of_edge": (_corners_of_edge, ["a", "t"]),
    "edges_of_corner": (_edges_of_corner, ["a", "p", "af"]),
    "edges_of_vertex": (_edges_of_vertex, ["a", "t"]),
    "face_of_corner": (_face_of_corner, ["a", "i", "ap", "ip"]),
    "vertex_of_corner": (_vertex_of_corner, ["a", "b", "f"]),
    "offset_corner": (_offset_corner, ["a", "p"]),
    "edge_angle": (_edge_angle, ["u", "s", "up", "sf"]),
    "edge_neighbors": (_edge_neighbors, ["a", "p"]),
    "edge_vertices": (_edge_vertices, ["v1", "v2", "p1", "p2", "pf", "vp"]),
    "face_area": (_face_area, ["a", "p"]),
    "face_neighbors": (_face_neighbors, ["v", "f", "vp"]),
    "face_planar": (_face_planar, ["a", "b", "p"]),
    "mesh_island": (_mesh_island, ["i", "c", "fi", "ei"]),
    "vertex_neighbors": (_vertex_neighbors, ["v", "f", "ff"]),
    "shortest_paths": (_shortest_paths, ["nv", "tc", "tf"]),
    "edge_paths_to_selection": (_edge_paths_to_selection, ["s", "sp"]),
    "edges_to_face_groups": (_edges_to_face_groups, ["g", "gp"]),
    "face_group_boundaries": (_face_group_boundaries, ["a", "b", "ap"]),
}

for _name, (_fn, _attrs) in TOPO.items():
    case("at_topo_" + _name, check_attributes=_attrs)(topo_case(_fn, _attrs))


@case("at_topo_edge_angle_cyl", check_attributes=["u", "s"])
def _(b):
    geo = cyl_mesh(b)
    n = b.node("GeometryNodeInputMeshEdgeAngle")
    g = store(b, geo, weighted(b, (n, "Unsigned Angle"), "FLOAT"), "u", "EDGE", "FLOAT")
    g = store(b, g, weighted(b, (n, "Signed Angle"), "FLOAT"), "s", "EDGE", "FLOAT")
    out_with(b, g)


@case("at_edge_paths_to_curves")
def _(b):
    geo = mixed_mesh(b)
    end = b.node("FunctionNodeCompare", data_type="FLOAT", operation="EQUAL", inputs={"A": index(b), "B": 2.0})
    n = b.node("GeometryNodeInputShortestEdgePaths", inputs={"End Vertex": (end, "Result")})
    start = b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": index(b), "B": 7.0})
    ep = b.node("GeometryNodeEdgePathsToCurves", inputs={"Mesh": geo, "Start Vertices": (start, "Result"), "Next Vertex Index": (n, "Next Vertex Index")})
    i = index(b)
    off = vm(b, "SCALE", position(b), Scale=m(b, "MULTIPLY", i, 0.1))
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (ep, "Curves"), "Offset": off}))
