# Field math, color and texture parity cases. Prefix "fm_".
# Auto-loaded by generate_parity_goldens.py; `case`, `Builder`, `find_socket`,
# `new_case_tree`, `math` are injected globals.
#
# Every case evaluates fields on the points of an ico sphere and stores each probed
# value in its own named attribute (a0, a1, ...), compared by sum / abs-sum.
# Color outputs are stored as FLOAT_VECTOR (implicit color->vector drops alpha).


class Probe:
    """Ico sphere + helper fields. `P` is position + a fixed offset (asymmetric coordinates)."""

    def __init__(self, b, radius=1.37, subdivisions=2):
        self.b = b
        ico = b.node("GeometryNodeMeshIcoSphere", inputs={"Radius": radius, "Subdivisions": subdivisions})
        self.geo = (ico, "Mesh")
        self.count = 0
        pos = b.node("GeometryNodeInputPosition")
        self.pos = (pos, "Position")
        off = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: self.pos, 1: (0.23, 0.41, -0.17)})
        self.P = (off, "Vector")
        sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": self.P})
        self.x, self.y, self.z = (sep, "X"), (sep, "Y"), (sep, "Z")

    def lin(self, src, mul, add):
        n = self.b.node("ShaderNodeMath", operation="MULTIPLY_ADD", inputs={0: src, 1: mul, 2: add})
        return (n, "Value")

    def vlin(self, src, mul, add):
        n = self.b.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD", inputs={0: src, 1: mul, 2: add})
        return (n, "Vector")

    def swizzle(self):
        """(y, z, x) of P."""
        n = self.b.node("ShaderNodeCombineXYZ", inputs={"X": self.y, "Y": self.z, "Z": self.x})
        return (n, "Vector")

    def frac(self, src):
        n = self.b.node("ShaderNodeVectorMath", operation="FRACTION", inputs={0: src})
        return (n, "Vector")

    def store(self, src, data_type="FLOAT"):
        name = f"a{self.count}"
        self.count += 1
        node = self.b.node("GeometryNodeStoreNamedAttribute", data_type=data_type, domain="POINT",
                           inputs={"Geometry": self.geo, "Name": name, "Value": src})
        self.geo = (node, "Geometry")
        return name

    def done(self):
        self.b.out(self.geo[0], self.geo[1])


def attrs(n):
    return [f"a{i}" for i in range(n)]


def register(name, n, fn):
    """fn(b, P) must store exactly n attributes."""
    def build(b):
        P = Probe(b)
        fn(b, P)
        assert P.count == n, (name, P.count, n)
        P.done()
    case(name, check_attributes=attrs(n))(build)


def chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def inputs_abc(P):
    return P.lin(P.x, 2.3, 0.1), P.lin(P.y, 1.7, -0.4), P.lin(P.z, 0.9, 0.3)


# --- Math -----------------------------------------------------------------------

MATH_OPS = [
    "ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD", "POWER", "LOGARITHM", "SQRT",
    "INVERSE_SQRT", "ABSOLUTE", "EXPONENT", "MINIMUM", "MAXIMUM", "LESS_THAN", "GREATER_THAN",
    "SIGN", "COMPARE", "SMOOTH_MIN", "SMOOTH_MAX", "ROUND", "FLOOR", "CEIL", "TRUNC", "FRACT",
    "MODULO", "FLOORED_MODULO", "WRAP", "SNAP", "PINGPONG", "SINE", "COSINE", "TANGENT",
    "ARCSINE", "ARCCOSINE", "ARCTANGENT", "ARCTAN2", "SINH", "COSH", "TANH", "RADIANS", "DEGREES",
]

for _i, _ops in enumerate(chunks(MATH_OPS, 8)):
    def _make(ops=_ops):
        def fn(b, P):
            a, bb, c = inputs_abc(P)
            for op in ops:
                n = b.node("ShaderNodeMath", operation=op, inputs={0: a, 1: bb, 2: c})
                P.store((n, "Value"))
        return fn
    register(f"fm_math_ops_{_i}", len(_ops), _make())


@case("fm_math_clamp_and_constants", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    a, bb, c = inputs_abc(P)
    # use_clamp clamps to [0, 1]
    for op in ("ADD", "MULTIPLY", "SINE", "POWER"):
        P.store((b.node("ShaderNodeMath", operation=op, use_clamp=True, inputs={0: a, 1: bb, 2: c}), "Value"))
    # single-value fast paths: divide by 0, power 2 / 3, compare epsilon
    P.store((b.node("ShaderNodeMath", operation="DIVIDE", inputs={0: a, 1: 0.0}), "Value"))
    P.store((b.node("ShaderNodeMath", operation="POWER", inputs={0: a, 1: 3.0}), "Value"))
    P.store((b.node("ShaderNodeMath", operation="COMPARE", inputs={0: a, 1: 0.5, 2: 0.7}), "Value"))
    P.store((b.node("ShaderNodeMath", operation="PINGPONG", inputs={0: a, 1: 0.0}), "Value"))
    P.done()


# --- Vector Math ---------------------------------------------------------------

VMATH_OPS = [
    ("ADD", "Vector"), ("SUBTRACT", "Vector"), ("MULTIPLY", "Vector"), ("DIVIDE", "Vector"),
    ("MULTIPLY_ADD", "Vector"), ("CROSS_PRODUCT", "Vector"), ("PROJECT", "Vector"),
    ("REFLECT", "Vector"), ("REFRACT", "Vector"), ("FACEFORWARD", "Vector"),
    ("DOT_PRODUCT", "Value"), ("DISTANCE", "Value"), ("LENGTH", "Value"), ("SCALE", "Vector"),
    ("NORMALIZE", "Vector"), ("ABSOLUTE", "Vector"), ("POWER", "Vector"), ("SIGN", "Vector"),
    ("MINIMUM", "Vector"), ("MAXIMUM", "Vector"), ("FLOOR", "Vector"), ("CEIL", "Vector"),
    ("FRACTION", "Vector"), ("MODULO", "Vector"), ("WRAP", "Vector"), ("SNAP", "Vector"),
    ("SINE", "Vector"), ("COSINE", "Vector"), ("TANGENT", "Vector"),
]

for _i, _ops in enumerate(chunks(VMATH_OPS, 8)):
    def _make(ops=_ops):
        def fn(b, P):
            va = P.vlin(P.P, (1.3, -0.8, 2.1), (0.1, -0.2, 0.3))
            vb = P.vlin(P.swizzle(), (0.8, 1.6, -1.1), (0.5, 0.05, -0.3))
            vc = P.vlin(P.P, (-0.7, 0.4, 0.9), (0.2, 0.6, -0.1))
            scale = P.lin(P.z, 1.4, 0.35)
            for op, out in ops:
                n = b.node("ShaderNodeVectorMath", operation=op,
                           inputs={0: va, 1: vb, 2: vc, "Scale": scale})
                P.store((n, out), "FLOAT_VECTOR" if out == "Vector" else "FLOAT")
        return fn
    register(f"fm_vmath_ops_{_i}", len(_ops), _make())


# --- Map Range / Clamp ------------------------------------------------------------

@case("fm_map_range_float", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    v = P.lin(P.x, 1.5, 0.2)
    for interp in ("LINEAR", "STEPPED", "SMOOTHSTEP", "SMOOTHERSTEP"):
        for clamp in (True, False):
            n = b.node("ShaderNodeMapRange", data_type="FLOAT", interpolation_type=interp, clamp=clamp,
                       inputs={"Value": v, "From Min": -1.0, "From Max": 2.5, "To Min": 3.0, "To Max": -1.0, "Steps": 4.0})
            P.store((n, "Result"))
    P.done()


@case("fm_map_range_vector", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    v = P.vlin(P.P, (1.5, -1.2, 2.0), (0.2, 0.1, 0.0))
    for interp in ("LINEAR", "STEPPED", "SMOOTHSTEP", "SMOOTHERSTEP"):
        for clamp in (True, False):
            n = b.node("ShaderNodeMapRange", data_type="FLOAT_VECTOR", interpolation_type=interp, clamp=clamp,
                       inputs={"Vector": v, "From_Min_FLOAT3": (-1.0, 0.0, -2.0), "From_Max_FLOAT3": (2.5, 1.0, 2.0),
                               "To_Min_FLOAT3": (3.0, 0.0, -1.0), "To_Max_FLOAT3": (-1.0, 2.0, 1.0),
                               "Steps_FLOAT3": (4.0, 2.0, 3.0)})
            P.store((n, "Vector"), "FLOAT_VECTOR")
    P.done()


@case("fm_map_range_default_value", check_attributes=attrs(1))
def _(b):
    # Unlinked value, linked range bounds.
    P = Probe(b)
    n = b.node("ShaderNodeMapRange", inputs={"Value": 0.3, "From Min": P.lin(P.x, 0.5, -0.2), "To Max": P.y})
    P.store((n, "Result"))
    P.done()


@case("fm_clamp", check_attributes=attrs(4))
def _(b):
    P = Probe(b)
    v = P.lin(P.x, 2.0, 0.1)
    for ctype in ("MINMAX", "RANGE"):
        P.store((b.node("ShaderNodeClamp", clamp_type=ctype, inputs={"Value": v, "Min": -0.5, "Max": 1.2}), "Result"))
        P.store((b.node("ShaderNodeClamp", clamp_type=ctype, inputs={"Value": v, "Min": 1.2, "Max": P.lin(P.y, 1.0, -0.5)}), "Result"))
    P.done()


# --- Mix ------------------------------------------------------------------------------

@case("fm_mix_float_vector", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    fac = P.lin(P.x, 0.6, 0.5)
    a, bb, _ = inputs_abc(P)
    va = P.vlin(P.P, (1.3, -0.8, 2.1), (0.1, -0.2, 0.3))
    vb = P.vlin(P.swizzle(), (0.8, 1.6, -1.1), (0.5, 0.05, -0.3))
    vfac = P.vlin(P.swizzle(), (0.7, -0.5, 0.9), (0.5, 0.5, 0.4))
    for clamp in (True, False):
        P.store((b.node("ShaderNodeMix", data_type="FLOAT", clamp_factor=clamp,
                        inputs={"Factor_Float": fac, "A_Float": a, "B_Float": bb}), "Result_Float"))
        P.store((b.node("ShaderNodeMix", data_type="VECTOR", clamp_factor=clamp,
                        inputs={"Factor_Float": fac, "A_Vector": va, "B_Vector": vb}), "Result_Vector"), "FLOAT_VECTOR")
        P.store((b.node("ShaderNodeMix", data_type="VECTOR", factor_mode="NON_UNIFORM", clamp_factor=clamp,
                        inputs={"Factor_Vector": vfac, "A_Vector": va, "B_Vector": vb}), "Result_Vector"), "FLOAT_VECTOR")
    # Unlinked defaults
    P.store((b.node("ShaderNodeMix", data_type="FLOAT", inputs={"Factor_Float": 0.25, "A_Float": a, "B_Float": 2.0}), "Result_Float"))
    P.store((b.node("ShaderNodeMix", data_type="VECTOR", inputs={"Factor_Float": fac, "A_Vector": (1, 2, 3), "B_Vector": vb}), "Result_Vector"), "FLOAT_VECTOR")
    P.done()


@case("fm_mix_rotation", check_attributes=attrs(3))
def _(b):
    P = Probe(b)
    fac = P.lin(P.x, 0.6, 0.5)
    ra = P.vlin(P.P, (0.9, -0.6, 1.2), (0.1, 0.2, 0.3))
    for clamp in (True, False):
        mix = b.node("ShaderNodeMix", data_type="ROTATION", clamp_factor=clamp,
                     inputs={"Factor_Float": fac, "A_Rotation": (ra[0], ra[1]), "B_Rotation": (0.4, -1.1, 2.0)})
        rot = b.node("FunctionNodeRotateVector", inputs={"Vector": (1.0, 0.5, -0.25), "Rotation": (mix, "Result_Rotation")})
        P.store((rot, "Vector"), "FLOAT_VECTOR")
    mix = b.node("ShaderNodeMix", data_type="ROTATION", inputs={"Factor_Float": 0.3, "A_Rotation": (0.2, 0.3, 0.4), "B_Rotation": ra})
    rot = b.node("FunctionNodeRotateVector", inputs={"Vector": (0.3, 1.0, 0.7), "Rotation": (mix, "Result_Rotation")})
    P.store((rot, "Vector"), "FLOAT_VECTOR")
    P.done()


BLEND_TYPES = [
    "MIX", "DARKEN", "MULTIPLY", "BURN", "LIGHTEN", "SCREEN", "DODGE", "ADD", "OVERLAY",
    "SOFT_LIGHT", "LINEAR_LIGHT", "DIFFERENCE", "EXCLUSION", "SUBTRACT", "DIVIDE", "HUE",
    "SATURATION", "VALUE", "COLOR",
]


def color_inputs(P):
    ca = P.frac(P.vlin(P.P, (1.3, -0.8, 2.1), (0.1, -0.2, 0.3)))
    cb = P.frac(P.vlin(P.swizzle(), (0.8, 1.6, -1.1), (0.5, 0.05, -0.3)))
    return ca, cb


for _i, _types in enumerate(chunks(BLEND_TYPES, 7)):
    def _make(types=_types):
        def fn(b, P):
            fac = P.lin(P.x, 0.6, 0.5)
            ca, cb = color_inputs(P)
            for blend in types:
                for clamp_f, clamp_r in ((True, False), (False, True)):
                    n = b.node("ShaderNodeMix", data_type="RGBA", blend_type=blend, clamp_factor=clamp_f,
                               clamp_result=clamp_r, inputs={"Factor_Float": fac, "A_Color": ca, "B_Color": cb})
                    P.store((n, "Result_Color"), "FLOAT_VECTOR")
        return fn
    register(f"fm_mix_color_{_i}", 2 * len(_types), _make())

for _i, _types in enumerate(chunks(BLEND_TYPES, 10)):
    def _make(types=_types):
        def fn(b, P):
            fac = P.lin(P.y, 0.7, 0.45)
            ca, cb = color_inputs(P)
            for blend in types:
                n = b.node("ShaderNodeMixRGB", blend_type=blend, use_clamp=(blend in ("ADD", "LINEAR_LIGHT", "DODGE")),
                           inputs={"Fac": fac, "Color1": ca, "Color2": cb})
                P.store((n, "Color"), "FLOAT_VECTOR")
        return fn
    register(f"fm_mix_rgb_{_i}", len(_types), _make())


# --- Compare / Boolean Math -----------------------------------------------------

COMPARE_OPS = ["LESS_THAN", "LESS_EQUAL", "GREATER_THAN", "GREATER_EQUAL", "EQUAL", "NOT_EQUAL"]


@case("fm_compare_float_int", check_attributes=attrs(12))
def _(b):
    P = Probe(b)
    a, bb, _ = inputs_abc(P)
    for op in COMPARE_OPS:
        P.store((b.node("FunctionNodeCompare", data_type="FLOAT", operation=op,
                        inputs={"A": a, "B": bb, "Epsilon": 0.6}), "Result"))
    ia = P.lin(P.x, 3.0, 0.0)
    ib = P.lin(P.y, 2.0, 0.0)
    for op in COMPARE_OPS:
        P.store((b.node("FunctionNodeCompare", data_type="INT", operation=op,
                        inputs={"A_INT": ia, "B_INT": ib}), "Result"))
    P.done()


for _mode in ("ELEMENT", "LENGTH", "AVERAGE", "DOT_PRODUCT", "DIRECTION"):
    def _make(mode=_mode):
        def fn(b, P):
            va = P.vlin(P.P, (1.3, -0.8, 2.1), (0.1, -0.2, 0.3))
            vb = P.vlin(P.swizzle(), (0.8, 1.6, -1.1), (0.5, 0.05, -0.3))
            for op in COMPARE_OPS:
                P.store((b.node("FunctionNodeCompare", data_type="VECTOR", mode=mode, operation=op,
                                inputs={"A_VEC3": va, "B_VEC3": vb, "C": 0.4, "Angle": 1.2, "Epsilon": 0.5}), "Result"))
        return fn
    register(f"fm_compare_vector_{_mode.lower()}", len(COMPARE_OPS), _make())


@case("fm_compare_color_string", check_attributes=attrs(6))
def _(b):
    P = Probe(b)
    ca, cb = color_inputs(P)
    for op in ("EQUAL", "NOT_EQUAL", "BRIGHTER", "DARKER"):
        P.store((b.node("FunctionNodeCompare", data_type="RGBA", operation=op,
                        inputs={"A_COL": ca, "B_COL": cb, "Epsilon": 0.4}), "Result"))
    P.store((b.node("FunctionNodeCompare", data_type="STRING", operation="EQUAL", inputs={"A_STR": "abc", "B_STR": "abc"}), "Result"))
    P.store((b.node("FunctionNodeCompare", data_type="STRING", operation="NOT_EQUAL", inputs={"A_STR": "abc", "B_STR": "abc"}), "Result"))
    P.done()


@case("fm_boolean_math", check_attributes=attrs(9))
def _(b):
    P = Probe(b)
    ga = b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": P.x, "B": 0.1})
    gb = b.node("FunctionNodeCompare", data_type="FLOAT", operation="LESS_THAN", inputs={"A": P.y, "B": 0.3})
    for op in ("AND", "OR", "NOT", "NAND", "NOR", "XNOR", "XOR", "IMPLY", "NIMPLY"):
        P.store((b.node("FunctionNodeBooleanMath", operation=op, inputs={0: (ga, "Result"), 1: (gb, "Result")}), "Boolean"))
    P.done()


# --- Curves / ramps ---------------------------------------------------------------

def set_curve(curve, points):
    """points: list of (x, y, handle_type)."""
    while len(curve.points) < len(points):
        curve.points.new(0.0, 0.0)
    for point, (x, y, handle) in zip(curve.points, points):
        point.location = (x, y)
        point.handle_type = handle


FLOAT_CURVES = [
    [(0.0, 0.1, "AUTO"), (0.3, 0.8, "AUTO"), (0.7, 0.4, "AUTO"), (1.0, 0.9, "AUTO")],
    [(0.0, 0.0, "AUTO_CLAMPED"), (0.4, 0.9, "AUTO_CLAMPED"), (0.6, 0.2, "AUTO_CLAMPED"), (1.0, 1.0, "AUTO_CLAMPED")],
    [(0.0, 0.5, "VECTOR"), (0.25, 0.1, "VECTOR"), (0.8, 0.95, "AUTO"), (1.0, 0.3, "VECTOR")],
    [(0.1, 0.2, "AUTO"), (0.9, 0.7, "AUTO")],
]

for _i, _pts in enumerate(FLOAT_CURVES):
    def _make(pts=_pts):
        def fn(b, P):
            v = P.lin(P.x, 0.45, 0.45)  # roughly [-0.3, 1.2]: exercises extrapolation
            fac = P.lin(P.y, 0.4, 0.6)
            for extend in ("EXTRAPOLATED", "HORIZONTAL"):
                for use_fac in (False, True):
                    n = b.node("ShaderNodeFloatCurve", inputs={"Value": v, "Factor": fac if use_fac else 1.0})
                    set_curve(n.mapping.curves[0], pts)
                    n.mapping.extend = extend
                    n.mapping.update()
                    P.store((n, "Value"))
        return fn
    register(f"fm_float_curve_{_i}", 4, _make())


@case("fm_float_curve_clip", check_attributes=attrs(2))
def _(b):
    P = Probe(b)
    v = P.lin(P.x, 0.45, 0.45)
    for clip in (True, False):
        n = b.node("ShaderNodeFloatCurve", inputs={"Value": v})
        m = n.mapping
        m.use_clip = clip
        m.clip_min_y = -0.5
        m.clip_max_y = 2.0
        set_curve(m.curves[0], [(0.0, 0.0, "AUTO"), (0.5, 1.8, "AUTO"), (1.0, -0.4, "AUTO")])
        m.update()
        P.store((n, "Value"))
    P.done()


@case("fm_rgb_curves", check_attributes=attrs(3))
def _(b):
    P = Probe(b)
    ca, _ = color_inputs(P)
    fac = P.lin(P.y, 0.4, 0.6)
    for variant in range(3):
        n = b.node("ShaderNodeRGBCurve", inputs={"Color": ca, "Fac": fac if variant == 2 else 1.0})
        m = n.mapping
        set_curve(m.curves[3], [(0.0, 0.1, "AUTO"), (0.5, 0.7, "AUTO"), (1.0, 0.9, "AUTO")])
        if variant >= 1:
            set_curve(m.curves[0], [(0.0, 0.0, "VECTOR"), (0.6, 0.3, "AUTO"), (1.0, 1.0, "AUTO")])
            set_curve(m.curves[2], [(0.0, 0.2, "AUTO_CLAMPED"), (0.3, 0.9, "AUTO_CLAMPED"), (1.0, 0.5, "AUTO")])
        m.update()
        P.store((n, "Color"), "FLOAT_VECTOR")
    P.done()


@case("fm_vector_curves", check_attributes=attrs(2))
def _(b):
    P = Probe(b)
    v = P.vlin(P.P, (0.8, 0.7, 0.9), (0.0, -0.1, 0.1))
    fac = P.lin(P.y, 0.4, 0.6)
    for variant in range(2):
        n = b.node("ShaderNodeVectorCurve", inputs={"Vector": v, "Fac": fac if variant else 1.0})
        m = n.mapping
        set_curve(m.curves[0], [(-1.0, -0.5, "AUTO"), (0.0, 0.4, "AUTO"), (1.0, 0.8, "AUTO")])
        set_curve(m.curves[1], [(-1.0, 1.0, "VECTOR"), (0.5, -0.2, "AUTO"), (1.0, 0.0, "AUTO")])
        set_curve(m.curves[2], [(-0.8, -1.0, "AUTO_CLAMPED"), (0.2, 0.3, "AUTO_CLAMPED"), (0.9, 1.0, "AUTO")])
        m.update()
        P.store((n, "Vector"), "FLOAT_VECTOR")
    P.done()


def set_ramp(ramp, elements):
    while len(ramp.elements) < len(elements):
        ramp.elements.new(0.5)
    for element, (pos, color) in zip(ramp.elements, elements):
        element.position = pos
        element.color = color


RAMP = [
    (0.15, (0.9, 0.1, 0.2, 1.0)),
    (0.4, (0.2, 0.8, 0.3, 0.5)),
    (0.7, (0.1, 0.2, 0.9, 0.8)),
    (0.9, (0.95, 0.9, 0.1, 0.2)),
]

for _interp in ("LINEAR", "EASE", "CARDINAL", "B_SPLINE", "CONSTANT"):
    def _make(interp=_interp):
        def fn(b, P):
            v = P.lin(P.x, 0.45, 0.45)
            n = b.node("ShaderNodeValToRGB", inputs={"Fac": v})
            n.color_ramp.interpolation = interp
            set_ramp(n.color_ramp, RAMP)
            P.store((n, "Color"), "FLOAT_VECTOR")
            P.store((n, "Alpha"))
        return fn
    register(f"fm_color_ramp_{_interp.lower()}", 2, _make())

for _mode in ("HSV", "HSL"):
    def _make(mode=_mode):
        def fn(b, P):
            v = P.lin(P.x, 0.45, 0.45)
            for hue in ("NEAR", "FAR", "CW", "CCW"):
                for interp in ("LINEAR", "EASE"):
                    n = b.node("ShaderNodeValToRGB", inputs={"Fac": v})
                    n.color_ramp.color_mode = mode
                    n.color_ramp.hue_interpolation = hue
                    n.color_ramp.interpolation = interp
                    set_ramp(n.color_ramp, RAMP)
                    P.store((n, "Color"), "FLOAT_VECTOR")
        return fn
    register(f"fm_color_ramp_{_mode.lower()}", 8, _make())


@case("fm_gamma_blackbody", check_attributes=attrs(4))
def _(b):
    P = Probe(b)
    ca, _ = color_inputs(P)
    g = P.lin(P.y, 1.2, 1.4)
    P.store((b.node("ShaderNodeGamma", inputs={"Color": ca, "Gamma": g}), "Color"), "FLOAT_VECTOR")
    neg = b.node("ShaderNodeVectorMath", operation="SUBTRACT", inputs={0: ca, 1: (0.5, 0.5, 0.5)})
    P.store((b.node("ShaderNodeGamma", inputs={"Color": (neg, "Vector"), "Gamma": 0.0}), "Color"), "FLOAT_VECTOR")
    temp = P.lin(P.x, 4200.0, 6500.0)  # ~ [-500, 13500]
    P.store((b.node("ShaderNodeBlackbody", inputs={"Temperature": temp}), "Color"), "FLOAT_VECTOR")
    P.store((b.node("ShaderNodeBlackbody", inputs={"Temperature": 1500.0}), "Color"), "FLOAT_VECTOR")
    P.done()


@case("fm_xyz_value", check_attributes=attrs(5))
def _(b):
    P = Probe(b)
    val = b.node("ShaderNodeValue")
    val.outputs[0].default_value = 0.37
    comb = b.node("ShaderNodeCombineXYZ", inputs={"X": P.y, "Y": (val, "Value"), "Z": P.x})
    P.store((comb, "Vector"), "FLOAT_VECTOR")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (comb, "Vector")})
    P.store((sep, "X"))
    P.store((sep, "Y"))
    P.store((sep, "Z"))
    P.store((b.node("ShaderNodeCombineXYZ", inputs={"X": 1.5, "Z": P.z}), "Vector"), "FLOAT_VECTOR")
    P.done()


@case("fm_color_to_float_implicit", check_attributes=attrs(2))
def _(b):
    # Color -> float implicit conversion is luminance, vector -> float is the average.
    P = Probe(b)
    ca, _ = color_inputs(P)
    mix = b.node("ShaderNodeMix", data_type="RGBA", inputs={"Factor_Float": 0.3, "A_Color": ca, "B_Color": (0.2, 0.7, 0.1, 1.0)})
    P.store((b.node("ShaderNodeMath", operation="ADD", inputs={0: (mix, "Result_Color"), 1: 0.0}), "Value"))
    P.store((b.node("ShaderNodeMath", operation="ADD", inputs={0: ca, 1: 0.0}), "Value"))
    P.done()


# --- Textures ---------------------------------------------------------------------

VORONOI_OUTPUTS = {
    "1D": ("Distance", "Color", "W"),
    "2D": ("Distance", "Color", "Position"),
    "3D": ("Distance", "Color", "Position"),
    "4D": ("Distance", "Color", "Position", "W"),
}


def voronoi_store(P, node, dims, feature):
    if feature == "DISTANCE_TO_EDGE":
        P.store((node, "Distance"))
        return 1
    if feature == "N_SPHERE_RADIUS":
        P.store((node, "Radius"))
        return 1
    count = 0
    for out in VORONOI_OUTPUTS[dims]:
        P.store((node, out), "FLOAT_VECTOR" if out in ("Color", "Position") else "FLOAT")
        count += 1
    return count


def voronoi_count(dims, feature):
    return 1 if feature in ("DISTANCE_TO_EDGE", "N_SPHERE_RADIUS") else len(VORONOI_OUTPUTS[dims])


for _dims in ("1D", "2D", "3D", "4D"):
    for _feature in ("F1", "F2", "SMOOTH_F1", "DISTANCE_TO_EDGE", "N_SPHERE_RADIUS"):
        _metrics = ("EUCLIDEAN",) if _feature in ("DISTANCE_TO_EDGE", "N_SPHERE_RADIUS") or _dims == "1D" else \
            ("EUCLIDEAN", "MANHATTAN", "CHEBYCHEV", "MINKOWSKI")
        def _make(dims=_dims, feature=_feature, metrics=_metrics):
            def fn(b, P):
                w = P.lin(P.z, 1.3, 0.2)
                for metric in metrics:
                    n = b.node("ShaderNodeTexVoronoi", voronoi_dimensions=dims, feature=feature, distance=metric,
                               inputs={"Vector": P.P, "W": w, "Scale": 2.3, "Detail": 0.0, "Randomness": 0.8,
                                       "Smoothness": 0.7, "Exponent": 1.5})
                    voronoi_store(P, n, dims, feature)
            return fn
        register(f"fm_voronoi_{_dims.lower()}_{_feature.lower()}", voronoi_count(_dims, _feature) * len(_metrics), _make())

for _dims in ("1D", "2D", "3D", "4D"):
    for _feature in ("F1", "F2", "SMOOTH_F1", "DISTANCE_TO_EDGE"):
        def _make(dims=_dims, feature=_feature):
            def fn(b, P):
                w = P.lin(P.z, 1.3, 0.2)
                for normalize in (False, True):
                    n = b.node("ShaderNodeTexVoronoi", voronoi_dimensions=dims, feature=feature, normalize=normalize,
                               inputs={"Vector": P.P, "W": w, "Scale": 1.7, "Detail": 2.5, "Roughness": 0.6,
                                       "Lacunarity": 2.2, "Randomness": 0.9, "Smoothness": 0.4})
                    voronoi_store(P, n, dims, feature)
            return fn
        register(f"fm_voronoi_fractal_{_dims.lower()}_{_feature.lower()}", 2 * voronoi_count(_dims, _feature), _make())


@case("fm_voronoi_default_vector", check_attributes=attrs(3))
def _(b):
    # Unlinked Vector defaults to the position field; linked scale / randomness fields.
    P = Probe(b)
    n = b.node("ShaderNodeTexVoronoi", inputs={"Scale": P.lin(P.x, 0.5, 2.0), "Randomness": P.lin(P.y, 0.3, 0.6)})
    voronoi_store(P, n, "3D", "F1")
    P.done()


@case("fm_tex_gradient", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    v = P.vlin(P.P, (0.6, 0.5, 0.4), (0.3, 0.2, 0.1))
    for gtype in ("LINEAR", "QUADRATIC", "EASING", "DIAGONAL", "SPHERICAL", "QUADRATIC_SPHERE", "RADIAL"):
        P.store((b.node("ShaderNodeTexGradient", gradient_type=gtype, inputs={"Vector": v}), "Fac"))
    P.store((b.node("ShaderNodeTexGradient", gradient_type="DIAGONAL"), "Color"), "FLOAT_VECTOR")
    P.done()


@case("fm_tex_wave_bands", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    for direction in ("X", "Y", "Z", "DIAGONAL"):
        for profile in ("SIN", "SAW") if direction != "DIAGONAL" else ("TRI", "SIN"):
            n = b.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction=direction, wave_profile=profile,
                       inputs={"Vector": P.P, "Scale": 1.3, "Distortion": 0.0, "Phase Offset": 0.4})
            P.store((n, "Fac"))
    P.done()


@case("fm_tex_wave_rings", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    for direction in ("X", "Y", "Z", "SPHERICAL"):
        for profile in ("TRI", "SAW"):
            n = b.node("ShaderNodeTexWave", wave_type="RINGS", rings_direction=direction, wave_profile=profile,
                       inputs={"Vector": P.P, "Scale": 0.9, "Distortion": 0.0})
            P.store((n, "Fac"))
    P.done()


@case("fm_tex_wave_distortion", check_attributes=attrs(4))
def _(b):
    P = Probe(b)
    n = b.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X",
               inputs={"Vector": P.P, "Scale": 1.1, "Distortion": 3.5, "Detail": 2.5, "Detail Scale": 1.4, "Detail Roughness": 0.6})
    P.store((n, "Fac"))
    P.store((n, "Color"), "FLOAT_VECTOR")
    n = b.node("ShaderNodeTexWave", wave_type="RINGS", rings_direction="SPHERICAL", wave_profile="TRI",
               inputs={"Scale": 0.7, "Distortion": P.lin(P.x, 2.0, 1.0), "Detail": 1.0})
    P.store((n, "Fac"))
    n = b.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL", wave_profile="SAW",
               inputs={"Vector": P.P, "Scale": 1.2, "Distortion": -2.0, "Detail": 0.0, "Detail Scale": 2.0})
    P.store((n, "Fac"))
    P.done()


@case("fm_tex_magic", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    for depth, dist in ((0, 1.0), (1, 1.5), (2, 1.0), (4, 2.5), (7, 0.8), (10, 1.2), (3, 0.0)):
        n = b.node("ShaderNodeTexMagic", turbulence_depth=depth, inputs={"Vector": P.P, "Scale": 1.6, "Distortion": dist})
        P.store((n, "Color"), "FLOAT_VECTOR")
    P.store((b.node("ShaderNodeTexMagic", inputs={"Scale": 2.0}), "Fac"))
    P.done()


@case("fm_tex_checker", check_attributes=attrs(3))
def _(b):
    P = Probe(b)
    n = b.node("ShaderNodeTexChecker", inputs={"Vector": P.P, "Scale": 2.7, "Color1": (0.9, 0.2, 0.1, 1.0), "Color2": (0.1, 0.3, 0.8, 1.0)})
    P.store((n, "Fac"))
    P.store((n, "Color"), "FLOAT_VECTOR")
    P.store((b.node("ShaderNodeTexChecker", inputs={"Scale": 3.3}), "Fac"))
    P.done()


@case("fm_tex_brick", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    for offset, ofreq, squash, sfreq, smooth in ((0.5, 2, 1.0, 2, 0.0), (0.3, 3, 1.6, 2, 0.4), (0.7, 1, 0.6, 3, 1.0), (0.5, 0, 1.0, 2, 0.2)):
        n = b.node("ShaderNodeTexBrick", offset=offset, offset_frequency=ofreq, squash=squash, squash_frequency=sfreq,
                   inputs={"Vector": P.P, "Scale": 2.2, "Mortar Size": 0.05, "Mortar Smooth": smooth, "Bias": 0.1,
                           "Brick Width": 0.6, "Row Height": 0.3, "Color1": (0.8, 0.2, 0.1, 1.0),
                           "Color2": (0.2, 0.5, 0.9, 1.0), "Mortar": (0.1, 0.1, 0.1, 1.0)})
        P.store((n, "Fac"))
        P.store((n, "Color"), "FLOAT_VECTOR")
    P.done()


@case("fm_tex_gabor", check_attributes=attrs(9))
def _(b):
    P = Probe(b)
    for gtype, aniso, orient in (("2D", 0.0, 0.0), ("2D", 0.7, 0.8), ("3D", 1.0, (0.3, 0.5, 0.8))):
        inputs = {"Vector": P.P, "Scale": 3.1, "Frequency": 2.2, "Anisotropy": aniso}
        inputs["Orientation 2D" if gtype == "2D" else "Orientation 3D"] = orient
        n = b.node("ShaderNodeTexGabor", gabor_type=gtype, inputs=inputs)
        for out in ("Value", "Phase", "Intensity"):
            P.store((n, out))
    P.done()


@case("fm_tex_gabor_3d_isotropic", check_attributes=attrs(3))
def _(b):
    P = Probe(b)
    n = b.node("ShaderNodeTexGabor", gabor_type="3D", inputs={"Vector": P.P, "Scale": 2.0, "Frequency": 1.5, "Anisotropy": 0.4, "Orientation 3D": (0.0, 1.0, 1.0)})
    for out in ("Value", "Phase", "Intensity"):
        P.store((n, out))
    P.done()


@case("fm_radial_tiling", check_attributes=attrs(8))
def _(b):
    P = Probe(b)
    for sides, roundness, normalize in ((5.0, 0.0, False), (3.4, 0.6, True)):
        n = b.node("ShaderNodeRadialTiling", normalize=normalize, inputs={"Vector": P.P, "Sides": sides, "Roundness": roundness})
        P.store((n, "Segment Coordinates"), "FLOAT_VECTOR")
        P.store((n, "Segment ID"))
        P.store((n, "Segment Width"))
        P.store((n, "Segment Rotation"))
    P.done()


@case("fm_tex_noise_default_vector", check_attributes=attrs(2))
def _(b):
    P = Probe(b)
    n = b.node("ShaderNodeTexNoise", inputs={"Scale": 1.7})
    P.store((n, "Fac"))
    P.store((n, "Color"), "FLOAT_VECTOR")
    P.done()
