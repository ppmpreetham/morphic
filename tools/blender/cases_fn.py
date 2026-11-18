# Function-node parity cases (auto-loaded by generate_parity_goldens.py), prefix "fn_".
# `case`, `Builder`, `find_socket`, `new_case_tree`, `math` are injected globals.
#
# Most cases evaluate fields on a 6-point Mesh Line and store each result with Store Named
# Attribute (compared via check_attributes: domain, count, sum and absolute sum). Inputs are
# derived from the index so each element gets a different value.

COUNT = 6


class Chain:
    """Stores a sequence of named attributes on one geometry."""

    def __init__(self, b, count=COUNT):
        self.b = b
        line = b.node("GeometryNodeMeshLine", inputs={"Count": count, "Offset": (0.5, 0.25, 1.0)})
        self.node, self.socket = line, "Mesh"
        self.names = []

    def store(self, name, node, socket, data_type="FLOAT"):
        st = self.b.node("GeometryNodeStoreNamedAttribute", data_type=data_type, domain="POINT",
                         inputs={"Geometry": (self.node, self.socket), "Name": name})
        self.b.link(node, socket, st, "Value")
        self.node, self.socket = st, "Geometry"
        self.names.append(name)
        return st

    def out(self):
        self.b.out(self.node, self.socket)


def idx(b):
    return b.node("GeometryNodeInputIndex")


def imath(b, op, a, c=None, d=None):
    """Integer math; a/c/d are (node, socket) tuples or ints."""
    return b.node("FunctionNodeIntegerMath", operation=op, inputs={k: v for k, v in ((0, a), (1, c), (2, d)) if v is not None})


def fmath(b, op, a, c=None):
    return b.node("ShaderNodeMath", operation=op, inputs={k: v for k, v in ((0, a), (1, c)) if v is not None})


def ivalue(b, scale, offset):
    """Integer field index * scale + offset."""
    return imath(b, "MULTIPLY_ADD", (idx(b), "Index"), scale, offset)


def fvalue(b, scale, offset):
    """Float field index * scale + offset."""
    return b.node("ShaderNodeMath", operation="MULTIPLY_ADD", inputs={0: (idx(b), "Index"), 1: scale, 2: offset})


def vec(b, x, y, z):
    """Combine XYZ where each component is a constant or (node, socket)."""
    return b.node("ShaderNodeCombineXYZ", inputs={"X": x, "Y": y, "Z": z})


def euler_field(b):
    """Per-element Euler angles that include values beyond +-pi (exercise canonicalization)."""
    return vec(b, (fvalue(b, 0.9, -0.5), 0), (fvalue(b, 0.25, 0.3), 0), (fvalue(b, -0.55, 1.1), 0))


def rot_field(b):
    return b.node("FunctionNodeEulerToRotation", inputs={"Euler": (euler_field(b), "Vector")})


def rotate_probe(b, rot_node, rot_socket="Rotation", vector=(1.0, 2.0, 3.0)):
    return b.node("FunctionNodeRotateVector", inputs={"Vector": vector, "Rotation": (rot_node, rot_socket)})


def store_rotation(chain, name, rot_node, rot_socket="Rotation"):
    """Rotation results are compared through a rotated vector (representation independent)
    and through Blender's quaternion components (sign sensitive)."""
    b = chain.b
    chain.store(name + "_v", rotate_probe(b, rot_node, rot_socket), "Vector", "FLOAT_VECTOR")
    q = b.node("FunctionNodeRotationToQuaternion")
    b.link(rot_node, rot_socket, q, "Rotation")
    quat = vec(b, (q, "X"), (q, "Y"), (q, "Z"))
    chain.store(name + "_q", quat, "Vector", "FLOAT_VECTOR")
    chain.store(name + "_w", q, "W", "FLOAT")


# --- integers -----------------------------------------------------------------

_INT_OPS = ["ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD", "ABSOLUTE", "NEGATE", "POWER",
            "MINIMUM", "MAXIMUM", "SIGN", "DIVIDE_ROUND", "DIVIDE_FLOOR", "DIVIDE_CEIL",
            "FLOORED_MODULO", "MODULO", "GCD", "LCM"]


def _int_math_case(ops, name):
    def build(b):
        chain = Chain(b)
        a = (ivalue(b, 5, -13), "Value")
        c = (ivalue(b, 1, -2), "Value")
        d = (idx(b), "Index")
        for op in ops:
            if op == "POWER":
                node = imath(b, op, (ivalue(b, 1, -3), "Value"), (idx(b), "Index"))
            else:
                node = imath(b, op, a, c, d)
            chain.store(op.lower(), node, "Value", "INT")
        chain.out()
    case(name, check_attributes=[op.lower() for op in ops])(build)


_int_math_case(_INT_OPS[:9], "fn_int_math_a")
_int_math_case(_INT_OPS[9:], "fn_int_math_b")


@case("fn_int_math_negative_divisor", check_attributes=["div_round", "div_floor", "div_ceil", "fmod", "mod"])
def _(b):
    chain = Chain(b)
    a = (ivalue(b, -7, 16), "Value")
    c = (ivalue(b, -1, -1), "Value")
    for name, op in (("div_round", "DIVIDE_ROUND"), ("div_floor", "DIVIDE_FLOOR"), ("div_ceil", "DIVIDE_CEIL"),
                     ("fmod", "FLOORED_MODULO"), ("mod", "MODULO")):
        chain.store(name, imath(b, op, a, c), "Value", "INT")
    chain.out()


@case("fn_bit_math", check_attributes=["and", "or", "xor", "not", "shift", "rotate"])
def _(b):
    chain = Chain(b)
    a = (ivalue(b, 1234567, -3000001), "Value")
    c = (ivalue(b, 77777, 12345), "Value")
    sh = (ivalue(b, 7, -20), "Value")
    for op in ("AND", "OR", "XOR", "NOT"):
        node = b.node("FunctionNodeBitMath", operation=op, inputs={"A": a, "B": c})
        chain.store(op.lower(), node, "Value", "INT")
    small = (ivalue(b, 3, 5), "Value")
    for op in ("SHIFT", "ROTATE"):
        node = b.node("FunctionNodeBitMath", operation=op, inputs={"A": small, "Shift": sh})
        chain.store(op.lower(), node, "Value", "INT")
    chain.out()


@case("fn_float_to_int", check_attributes=["round", "floor", "ceiling", "truncate", "round_h", "floor_h", "ceiling_h", "truncate_h"])
def _(b):
    chain = Chain(b)
    f1 = (fvalue(b, 1.37, -3.4), "Value")
    f2 = (fvalue(b, 1.0, -2.5), "Value")
    for mode in ("ROUND", "FLOOR", "CEILING", "TRUNCATE"):
        chain.store(mode.lower(), b.node("FunctionNodeFloatToInt", rounding_mode=mode, inputs={"Float": f1}), "Integer", "INT")
        chain.store(mode.lower() + "_h", b.node("FunctionNodeFloatToInt", rounding_mode=mode, inputs={"Float": f2}), "Integer", "INT")
    chain.out()


def _hash_mod(b, node):
    return imath(b, "FLOORED_MODULO", (node, "Hash"), 997)


@case("fn_hash_value", check_attributes=["h_int", "h_float", "h_vec", "h_col", "h_rot", "h_mat", "h_str"])
def _(b):
    chain = Chain(b)
    seed = (ivalue(b, 3, 1), "Value")
    h = b.node("FunctionNodeHashValue", data_type="INT", inputs={"Value": (ivalue(b, 11, -20), "Value"), "Seed": 5})
    chain.store("h_int", _hash_mod(b, h), "Value", "INT")
    h = b.node("FunctionNodeHashValue", data_type="FLOAT", inputs={"Value": (fvalue(b, 0.37, -1.0), "Value"), "Seed": seed})
    chain.store("h_float", _hash_mod(b, h), "Value", "INT")
    v = vec(b, (fvalue(b, 0.5, 0), "Value"), 1.25, (fvalue(b, -0.3, 2), "Value"))
    h = b.node("FunctionNodeHashValue", data_type="VECTOR", inputs={"Value": (v, "Vector"), "Seed": 2})
    chain.store("h_vec", _hash_mod(b, h), "Value", "INT")
    col = b.node("FunctionNodeCombineColor", inputs={"Red": (fvalue(b, 0.1, 0.2), "Value"), "Green": 0.5, "Blue": 0.25, "Alpha": 1.0})
    h = b.node("FunctionNodeHashValue", data_type="RGBA", inputs={"Value": (col, "Color"), "Seed": 3})
    chain.store("h_col", _hash_mod(b, h), "Value", "INT")
    # Hashes depend on exact float bits: use a quaternion that is exactly unit length.
    h = b.node("FunctionNodeHashValue", data_type="ROTATION", inputs={"Seed": seed})
    q = b.node("FunctionNodeQuaternionToRotation", inputs={"W": 0.5, "X": -0.5, "Y": 0.5, "Z": 0.5})
    b.link(q, "Rotation", h, "Value")
    chain.store("h_rot", _hash_mod(b, h), "Value", "INT")
    ct = b.node("FunctionNodeCombineTransform", inputs={"Translation": (v, "Vector"), "Scale": (1, 2, 3)})
    h = b.node("FunctionNodeHashValue", data_type="MATRIX", inputs={"Seed": 7})
    b.link(ct, "Transform", h, "Value")
    chain.store("h_mat", _hash_mod(b, h), "Value", "INT")
    h = b.node("FunctionNodeHashValue", data_type="STRING", inputs={"Value": "hello world", "Seed": seed})
    chain.store("h_str", _hash_mod(b, h), "Value", "INT")
    chain.out()


@case("fn_random_value", check_attributes=["r_float", "r_int", "r_vec", "r_bool", "r_float_id", "r_int_id", "r_vec_id", "r_bool_id"])
def _(b):
    chain = Chain(b, count=10)
    ident = (ivalue(b, 3, 7), "Value")
    for suffix, extra in (("", {}), ("_id", {"ID": ident})):
        r = b.node("FunctionNodeRandomValue", data_type="FLOAT", inputs={"Min_001": -2.0, "Max_001": 3.5, "Seed": 12, **extra})
        chain.store("r_float" + suffix, r, "Value_001", "FLOAT")
        r = b.node("FunctionNodeRandomValue", data_type="INT", inputs={"Min_002": -5, "Max_002": 40, "Seed": 3, **extra})
        chain.store("r_int" + suffix, r, "Value_002", "INT")
        r = b.node("FunctionNodeRandomValue", data_type="FLOAT_VECTOR", inputs={"Min": (-1, 0, 2), "Max": (1, 5, 3), "Seed": 9, **extra})
        chain.store("r_vec" + suffix, r, "Value", "FLOAT_VECTOR")
        r = b.node("FunctionNodeRandomValue", data_type="BOOLEAN", inputs={"Probability": 0.35, "Seed": 21, **extra})
        chain.store("r_bool" + suffix, r, "Value_003", "BOOLEAN")
    chain.out()


@case("fn_input_nodes", check_attributes=["i_int", "i_bool", "i_col", "i_vec", "i_rot", "i_lb", "i_tab", "i_str"])
def _(b):
    chain = Chain(b)
    chain.store("i_int", b.node("FunctionNodeInputInt", integer=-17), "Integer", "INT")
    chain.store("i_bool", b.node("FunctionNodeInputBool", boolean=True), "Boolean", "BOOLEAN")
    chain.store("i_col", b.node("FunctionNodeInputColor", value=(0.2, 0.4, 0.8, 0.5)), "Color", "FLOAT_VECTOR")
    chain.store("i_vec", b.node("FunctionNodeInputVector", vector=(1.5, -2.0, 0.25)), "Vector", "FLOAT_VECTOR")
    r = b.node("FunctionNodeInputRotation", rotation_euler=(0.3, 2.9, -2.4))
    chain.store("i_rot", b.node("FunctionNodeRotationToEuler", inputs={"Rotation": (r, "Rotation")}), "Euler", "FLOAT_VECTOR")
    sc = b.node("FunctionNodeInputSpecialCharacters")
    chain.store("i_lb", b.node("FunctionNodeStringLength", inputs={"String": (sc, "Line Break")}), "Length", "INT")
    chain.store("i_tab", b.node("FunctionNodeStringLength", inputs={"String": (sc, "Tab")}), "Length", "INT")
    s = b.node("FunctionNodeInputString", string="héllo wörld!")
    chain.store("i_str", b.node("FunctionNodeStringLength", inputs={"String": (s, "String")}), "Length", "INT")
    chain.out()


# --- switches -----------------------------------------------------------------

def _cond(b):
    return b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": (idx(b), "Index"), "B": 2.5})


@case("fn_switch_fields", check_attributes=["s_float", "s_int", "s_bool", "s_vec", "s_col", "s_rot", "s_mat", "s_str"])
def _(b):
    chain = Chain(b)
    cond = (_cond(b), "Result")

    def sw(kind, false=None, true=None):
        node = b.node("GeometryNodeSwitch", input_type=kind)
        b.link(cond[0], cond[1], node, "Switch")
        for key, value in (("False", false), ("True", true)):
            if value is None:
                continue
            if isinstance(value, tuple) and len(value) == 2 and hasattr(value[0], "outputs"):
                b.link(value[0], value[1], node, key)
            else:
                find_socket(node.inputs, key).default_value = value
        return node

    chain.store("s_float", sw("FLOAT", (fvalue(b, 1.5, 0.25), "Value"), -4.0), "Output", "FLOAT")
    chain.store("s_int", sw("INT", 9, (ivalue(b, -3, 2), "Value")), "Output", "INT")
    chain.store("s_bool", sw("BOOLEAN", True, False), "Output", "BOOLEAN")
    chain.store("s_vec", sw("VECTOR", (vec(b, (idx(b), "Index"), 1, 2), "Vector"), (3, -1, 0.5)), "Output", "FLOAT_VECTOR")
    chain.store("s_col", sw("RGBA", (0.1, 0.2, 0.3, 1.0), (0.9, 0.8, 0.7, 1.0)), "Output", "FLOAT_VECTOR")
    sr = sw("ROTATION", (rot_field(b), "Rotation"), (0.4, -0.2, 1.3))
    chain.store("s_rot", rotate_probe(b, sr, "Output"), "Vector", "FLOAT_VECTOR")
    m1 = b.node("FunctionNodeCombineTransform", inputs={"Translation": (1, 2, 3), "Scale": (2, 2, 2)})
    m2 = b.node("FunctionNodeCombineTransform", inputs={"Translation": (vec(b, (idx(b), "Index"), 0, 0), "Vector")})
    sm = sw("MATRIX", (m1, "Transform"), (m2, "Transform"))
    chain.store("s_mat", b.node("FunctionNodeTransformPoint", inputs={"Vector": (1, 1, 1), "Transform": (sm, "Output")}), "Vector", "FLOAT_VECTOR")
    ss = b.node("GeometryNodeSwitch", input_type="STRING", inputs={"Switch": True, "False": "ab", "True": "abcdefg"})
    chain.store("s_str", b.node("FunctionNodeStringLength", inputs={"String": (ss, "Output")}), "Length", "INT")
    chain.out()


@case("fn_switch_geometry")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1, 2, 3)})
    grid = b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 3, "Vertices Y": 4})
    flag = b.node("FunctionNodeInputBool", boolean=True)
    sw = b.node("GeometryNodeSwitch", input_type="GEOMETRY", inputs={"Switch": (flag, "Boolean"), "False": (cube, "Mesh"), "True": (grid, "Mesh")})
    sw2 = b.node("GeometryNodeSwitch", input_type="GEOMETRY", inputs={"Switch": False, "False": (sw, "Output"), "True": (cube, "Mesh")})
    b.out(sw2, "Output")


def _index_switch(b, data_type, values, index):
    node = b.node("GeometryNodeIndexSwitch", data_type=data_type)
    while len([s for s in node.inputs if s.identifier.startswith("Item_")]) < len(values):
        node.index_switch_items.new()
    b.link(index[0], index[1], node, "Index")
    for i, value in enumerate(values):
        key = "Item_%d" % i
        if isinstance(value, tuple) and len(value) == 2 and hasattr(value[0], "outputs"):
            b.link(value[0], value[1], node, key)
        elif value is not None:
            find_socket(node.inputs, key).default_value = value
    return node


@case("fn_index_switch", check_attributes=["x_float", "x_int", "x_bool", "x_vec", "x_col", "x_rot", "x_mat", "x_str", "x_oob"])
def _(b):
    chain = Chain(b)
    i3 = (imath(b, "FLOORED_MODULO", (idx(b), "Index"), 3), "Value")
    chain.store("x_float", _index_switch(b, "FLOAT", [1.5, (fvalue(b, 2, 0.5), "Value"), -3.0], i3), "Output", "FLOAT")
    chain.store("x_int", _index_switch(b, "INT", [4, 7, (ivalue(b, 5, 1), "Value")], i3), "Output", "INT")
    chain.store("x_bool", _index_switch(b, "BOOLEAN", [True, False, True], i3), "Output", "BOOLEAN")
    chain.store("x_vec", _index_switch(b, "VECTOR", [(1, 0, 0), (0, 2, 0), (vec(b, 0, 0, (idx(b), "Index")), "Vector")], i3), "Output", "FLOAT_VECTOR")
    chain.store("x_col", _index_switch(b, "RGBA", [(0.1, 0.2, 0.3, 1), (0.4, 0.5, 0.6, 1), (0.7, 0.8, 0.9, 1)], i3), "Output", "FLOAT_VECTOR")
    xr = _index_switch(b, "ROTATION", [(0.1, 0.2, 0.3), (rot_field(b), "Rotation"), (1.0, -1.0, 2.0)], i3)
    chain.store("x_rot", rotate_probe(b, xr, "Output"), "Vector", "FLOAT_VECTOR")
    m0 = b.node("FunctionNodeCombineTransform", inputs={"Translation": (1, 0, 0)})
    m1 = b.node("FunctionNodeCombineTransform", inputs={"Scale": (1, 2, 3)})
    xm = _index_switch(b, "MATRIX", [(m0, "Transform"), (m1, "Transform"), None], i3)
    chain.store("x_mat", b.node("FunctionNodeTransformPoint", inputs={"Vector": (1, 1, 1), "Transform": (xm, "Output")}), "Vector", "FLOAT_VECTOR")
    one = b.node("FunctionNodeInputInt", integer=1)
    xs = _index_switch(b, "STRING", ["a", "abcd", "abcdefgh"], (one, "Integer"))
    chain.store("x_str", b.node("FunctionNodeStringLength", inputs={"String": (xs, "Output")}), "Length", "INT")
    oob = (ivalue(b, 1, -1), "Value")
    chain.store("x_oob", _index_switch(b, "FLOAT", [10.0, 20.0, 30.0], oob), "Output", "FLOAT")
    chain.out()


@case("fn_index_switch_geometry")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    grid = b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 3, "Vertices Y": 4})
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 9})
    two = b.node("FunctionNodeInputInt", integer=2)
    node = _index_switch(b, "GEOMETRY", [(cube, "Mesh"), (grid, "Mesh"), (circle, "Curve")], (two, "Integer"))
    b.out(node, "Output")


# --- rotations ----------------------------------------------------------------

@case("fn_rotation_conversions", check_attributes=["eul", "qw", "qxyz", "aa_axis", "aa_angle", "aa2rot_v", "aa2rot_q", "aa2rot_w", "q2rot_v", "q2rot_q", "q2rot_w", "inv_v", "inv_q", "inv_w", "rv"])
def _(b):
    chain = Chain(b)
    r = rot_field(b)
    chain.store("eul", b.node("FunctionNodeRotationToEuler", inputs={"Rotation": (r, "Rotation")}), "Euler", "FLOAT_VECTOR")
    q = b.node("FunctionNodeRotationToQuaternion", inputs={"Rotation": (r, "Rotation")})
    chain.store("qw", q, "W", "FLOAT")
    chain.store("qxyz", vec(b, (q, "X"), (q, "Y"), (q, "Z")), "Vector", "FLOAT_VECTOR")
    aa = b.node("FunctionNodeRotationToAxisAngle", inputs={"Rotation": (r, "Rotation")})
    chain.store("aa_axis", aa, "Axis", "FLOAT_VECTOR")
    chain.store("aa_angle", aa, "Angle", "FLOAT")
    axis = vec(b, (fvalue(b, 1, -2), "Value"), 1.0, 0.5)
    a2r = b.node("FunctionNodeAxisAngleToRotation", inputs={"Axis": (axis, "Vector"), "Angle": (fvalue(b, 1.3, -2.0), "Value")})
    store_rotation(chain, "aa2rot", a2r)
    q2r = b.node("FunctionNodeQuaternionToRotation", inputs={"W": (fvalue(b, 1, -2.5), "Value"), "X": 1.0, "Y": 0.5, "Z": (fvalue(b, 0.3, 0), "Value")})
    store_rotation(chain, "q2rot", q2r)
    inv = b.node("FunctionNodeInvertRotation", inputs={"Rotation": (r, "Rotation")})
    store_rotation(chain, "inv", inv)
    chain.store("rv", rotate_probe(b, r), "Vector", "FLOAT_VECTOR")
    chain.out()


@case("fn_rotate_rotation", check_attributes=["glob_v", "glob_q", "glob_w", "loc_v", "loc_q", "loc_w", "glob_eul", "loc_eul"])
def _(b):
    chain = Chain(b)
    r = rot_field(b)
    by = b.node("FunctionNodeAxisAngleToRotation", inputs={"Axis": (0.3, -1, 0.7), "Angle": (fvalue(b, 0.8, 0.4), "Value")})
    for space, name in (("GLOBAL", "glob"), ("LOCAL", "loc")):
        node = b.node("FunctionNodeRotateRotation", rotation_space=space, inputs={"Rotation": (r, "Rotation"), "Rotate By": (by, "Rotation")})
        store_rotation(chain, name, node)
        chain.store(name + "_eul", b.node("FunctionNodeRotationToEuler", inputs={"Rotation": (node, "Rotation")}), "Euler", "FLOAT_VECTOR")
    chain.out()


_AXES_PAIRS = [("Z", "X"), ("X", "Y"), ("Y", "X"), ("Z", "Y"), ("X", "Z"), ("Y", "Z")]


@case("fn_axes_to_rotation", check_attributes=[f"ax_{p}{s}_{k}".lower() for p, s in _AXES_PAIRS for k in ("v", "q", "w")] + ["ax_zero_v", "ax_par_v", "ax_prim_v"])
def _(b):
    chain = Chain(b)
    prim = vec(b, (fvalue(b, 0.4, -1), "Value"), 0.5, 1.0)
    sec = vec(b, 1.0, (fvalue(b, -0.3, 0.2), "Value"), 0.25)
    for p, s in _AXES_PAIRS:
        node = b.node("FunctionNodeAxesToRotation", primary_axis=p, secondary_axis=s, inputs={"Primary Axis": (prim, "Vector"), "Secondary Axis": (sec, "Vector")})
        store_rotation(chain, f"ax_{p}{s}".lower(), node)
    zero = b.node("FunctionNodeAxesToRotation", inputs={"Primary Axis": (0, 0, 0), "Secondary Axis": (sec, "Vector")})
    chain.store("ax_zero_v", rotate_probe(b, zero), "Vector", "FLOAT_VECTOR")
    # Exactly parallel axes (cross product is exactly zero, so the orthogonal fallback is used).
    par = b.node("FunctionNodeAxesToRotation", inputs={"Primary Axis": (0, 0, 2), "Secondary Axis": (0, 0, 5)})
    chain.store("ax_par_v", rotate_probe(b, par), "Vector", "FLOAT_VECTOR")
    only = b.node("FunctionNodeAxesToRotation", inputs={"Primary Axis": (prim, "Vector"), "Secondary Axis": (0, 0, 0)})
    chain.store("ax_prim_v", rotate_probe(b, only), "Vector", "FLOAT_VECTOR")
    chain.out()


_ALIGN = [(axis, pivot) for axis in ("X", "Y", "Z") for pivot in ("AUTO", "X", "Y", "Z")]


@case("fn_align_rotation_to_vector", check_attributes=[f"al_{a}_{p}".lower() for a, p in _ALIGN] + ["al_zero", "al_par"])
def _(b):
    chain = Chain(b)
    r = rot_field(b)
    target = vec(b, (fvalue(b, 0.5, -1.2), "Value"), 0.7, (fvalue(b, -0.2, 0.4), "Value"))
    factor = (fvalue(b, 0.15, 0.2), "Value")
    for axis, pivot in _ALIGN:
        node = b.node("FunctionNodeAlignRotationToVector", axis=axis, pivot_axis=pivot, inputs={"Rotation": (r, "Rotation"), "Factor": factor, "Vector": (target, "Vector")})
        chain.store(f"al_{axis}_{pivot}".lower(), rotate_probe(b, node), "Vector", "FLOAT_VECTOR")
    zero = b.node("FunctionNodeAlignRotationToVector", inputs={"Rotation": (r, "Rotation"), "Vector": (0, 0, 0)})
    chain.store("al_zero", rotate_probe(b, zero), "Vector", "FLOAT_VECTOR")
    # Vector parallel to the rotated main axis (fallback cross product branch).
    par = b.node("FunctionNodeAlignRotationToVector", axis="Z", inputs={"Vector": (0, 0, -2)})
    chain.store("al_par", rotate_probe(b, par), "Vector", "FLOAT_VECTOR")
    chain.out()


@case("fn_align_euler_to_vector", check_attributes=[f"ae_{a}_{p}".lower() for a, p in _ALIGN])
def _(b):
    chain = Chain(b)
    e = euler_field(b)
    target = vec(b, (fvalue(b, 0.5, -1.2), "Value"), 0.7, (fvalue(b, -0.2, 0.4), "Value"))
    factor = (fvalue(b, 0.15, 0.2), "Value")
    for axis, pivot in _ALIGN:
        node = b.node("FunctionNodeAlignEulerToVector", axis=axis, pivot_axis=pivot, inputs={"Rotation": (e, "Vector"), "Factor": factor, "Vector": (target, "Vector")})
        chain.store(f"ae_{axis}_{pivot}".lower(), node, "Rotation", "FLOAT_VECTOR")
    chain.out()


@case("fn_rotate_euler", check_attributes=["re_euler_object", "re_euler_local", "re_axis_angle_object", "re_axis_angle_local"])
def _(b):
    chain = Chain(b)
    e = euler_field(b)
    by = vec(b, 0.3, (fvalue(b, 0.4, -0.6), "Value"), 1.2)
    for rtype in ("EULER", "AXIS_ANGLE"):
        for space in ("OBJECT", "LOCAL"):
            node = b.node("FunctionNodeRotateEuler", rotation_type=rtype, space=space)
            b.link(e, "Vector", node, "Rotation")
            if rtype == "EULER":
                b.link(by, "Vector", node, "Rotate By")
            else:
                b.link(by, "Vector", node, "Axis")
                b.link(fvalue(b, 0.7, -1.0), "Value", node, "Angle")
            chain.store(f"re_{rtype}_{space}".lower(), node, "Rotation", "FLOAT_VECTOR")
    chain.out()


# --- matrices -----------------------------------------------------------------

def _combine_matrix(b, field=True):
    """A general (non-orthogonal, translated) matrix whose entries depend on the index."""
    entries = {
        "Column 1 Row 1": 2.0, "Column 1 Row 2": 0.5, "Column 1 Row 3": -0.25,
        "Column 2 Row 1": 0.3, "Column 2 Row 2": 1.5, "Column 2 Row 3": 0.4,
        "Column 3 Row 1": -0.6, "Column 3 Row 2": 0.2, "Column 3 Row 3": 1.1,
        "Column 4 Row 1": 1.0, "Column 4 Row 2": -2.0, "Column 4 Row 3": 0.5,
    }
    node = b.node("FunctionNodeCombineMatrix", inputs=entries)
    if field:
        b.link(fvalue(b, 0.35, 0.8), "Value", node, "Column 2 Row 2")
        b.link(fvalue(b, -0.5, 0.25), "Value", node, "Column 4 Row 3")
        b.link(fvalue(b, 0.2, -0.3), "Value", node, "Column 1 Row 3")
    return node


def _point(b):
    return vec(b, (fvalue(b, 0.3, -0.7), "Value"), 1.25, (fvalue(b, -0.4, 0.9), "Value"))


@case("fn_matrix_basic", check_attributes=["tp", "td", "pp", "pp_persp", "det", "tr", "mul", "inv", "inv_ok", "sing_ok", "sing_tp", "sep_c1", "sep_c4", "sep_r4"])
def _(b):
    chain = Chain(b)
    m = _combine_matrix(b)
    p = _point(b)

    def tp(matrix, socket="Matrix", vector=None):
        return b.node("FunctionNodeTransformPoint", inputs={"Vector": vector or (p, "Vector"), "Transform": (matrix, socket)})

    chain.store("tp", tp(m), "Vector", "FLOAT_VECTOR")
    chain.store("td", b.node("FunctionNodeTransformDirection", inputs={"Direction": (p, "Vector"), "Transform": (m, "Matrix")}), "Direction", "FLOAT_VECTOR")
    chain.store("pp", b.node("FunctionNodeProjectPoint", inputs={"Vector": (p, "Vector"), "Transform": (m, "Matrix")}), "Vector", "FLOAT_VECTOR")
    persp = b.node("FunctionNodeCombineMatrix", inputs={"Column 1 Row 1": 1.5, "Column 2 Row 2": 2.0, "Column 3 Row 3": -1.2, "Column 3 Row 4": -1.0, "Column 4 Row 3": -0.4, "Column 4 Row 4": 0.0, "Column 1 Row 4": 0.1})
    chain.store("pp_persp", b.node("FunctionNodeProjectPoint", inputs={"Vector": (p, "Vector"), "Transform": (persp, "Matrix")}), "Vector", "FLOAT_VECTOR")
    chain.store("det", b.node("FunctionNodeMatrixDeterminant", inputs={"Matrix": (m, "Matrix")}), "Determinant", "FLOAT")
    chain.store("tr", tp(b.node("FunctionNodeTransposeMatrix", inputs={"Matrix": (m, "Matrix")})), "Vector", "FLOAT_VECTOR")
    other = b.node("FunctionNodeCombineTransform", inputs={"Translation": (0.5, 1, -1), "Rotation": (0.3, 0.2, 0.9), "Scale": (1, 2, 0.5)})
    mul = b.node("FunctionNodeMatrixMultiply")
    b.link(m, "Matrix", mul, "Matrix")
    b.link(other, "Transform", mul, "Matrix_001")
    chain.store("mul", tp(mul), "Vector", "FLOAT_VECTOR")
    inv = b.node("FunctionNodeInvertMatrix", inputs={"Matrix": (m, "Matrix")})
    chain.store("inv", tp(inv), "Vector", "FLOAT_VECTOR")
    chain.store("inv_ok", inv, "Invertible", "BOOLEAN")
    sing = b.node("FunctionNodeCombineMatrix", inputs={"Column 1 Row 1": 1.0, "Column 2 Row 2": 0.0, "Column 3 Row 3": 2.0, "Column 4 Row 1": 3.0})
    b.link(fvalue(b, 1, -2), "Value", sing, "Column 2 Row 2")
    sinv = b.node("FunctionNodeInvertMatrix", inputs={"Matrix": (sing, "Matrix")})
    chain.store("sing_ok", sinv, "Invertible", "BOOLEAN")
    chain.store("sing_tp", tp(sinv), "Vector", "FLOAT_VECTOR")
    sep = b.node("FunctionNodeSeparateMatrix", inputs={"Matrix": (mul, "Matrix")})
    chain.store("sep_c1", vec(b, (sep, "Column 1 Row 1"), (sep, "Column 1 Row 2"), (sep, "Column 1 Row 3")), "Vector", "FLOAT_VECTOR")
    chain.store("sep_c4", vec(b, (sep, "Column 4 Row 1"), (sep, "Column 4 Row 2"), (sep, "Column 4 Row 3")), "Vector", "FLOAT_VECTOR")
    sep2 = b.node("FunctionNodeSeparateMatrix", inputs={"Matrix": (persp, "Matrix")})
    chain.store("sep_r4", vec(b, (sep2, "Column 1 Row 4"), (sep2, "Column 3 Row 4"), (sep2, "Column 4 Row 4")), "Vector", "FLOAT_VECTOR")
    chain.out()


@case("fn_matrix_transform", check_attributes=["ct", "ct_trs", "st_t", "st_r_v", "st_r_q", "st_r_w", "st_s", "st_neg_s", "st_neg_r_v", "ct_rot_only", "ct_scale_only", "ct_loc_only", "st_gen_r_v", "st_gen_s"])
def _(b):
    chain = Chain(b)
    p = _point(b)
    r = rot_field(b)
    scale = vec(b, (fvalue(b, 0.3, 0.5), "Value"), 2.0, 0.75)
    ct = b.node("FunctionNodeCombineTransform", inputs={"Translation": (p, "Vector"), "Rotation": (r, "Rotation"), "Scale": (scale, "Vector")})
    chain.store("ct", b.node("FunctionNodeTransformPoint", inputs={"Vector": (1, 2, 3), "Transform": (ct, "Transform")}), "Vector", "FLOAT_VECTOR")
    chain.store("ct_trs", b.node("FunctionNodeTransformDirection", inputs={"Direction": (1, -1, 0.5), "Transform": (ct, "Transform")}), "Direction", "FLOAT_VECTOR")
    st = b.node("FunctionNodeSeparateTransform", inputs={"Transform": (ct, "Transform")})
    chain.store("st_t", st, "Translation", "FLOAT_VECTOR")
    store_rotation(chain, "st_r", st)
    chain.store("st_s", st, "Scale", "FLOAT_VECTOR")
    neg = b.node("FunctionNodeCombineTransform", inputs={"Rotation": (r, "Rotation"), "Scale": (-1.5, 0.5, 2.0)})
    st2 = b.node("FunctionNodeSeparateTransform", inputs={"Transform": (neg, "Transform")})
    chain.store("st_neg_s", st2, "Scale", "FLOAT_VECTOR")
    chain.store("st_neg_r_v", rotate_probe(b, st2), "Vector", "FLOAT_VECTOR")
    ro = b.node("FunctionNodeCombineTransform", inputs={"Rotation": (r, "Rotation")})
    chain.store("ct_rot_only", b.node("FunctionNodeTransformPoint", inputs={"Vector": (1, 2, 3), "Transform": (ro, "Transform")}), "Vector", "FLOAT_VECTOR")
    so = b.node("FunctionNodeCombineTransform", inputs={"Scale": (scale, "Vector")})
    chain.store("ct_scale_only", b.node("FunctionNodeTransformPoint", inputs={"Vector": (1, 2, 3), "Transform": (so, "Transform")}), "Vector", "FLOAT_VECTOR")
    lo = b.node("FunctionNodeCombineTransform", inputs={"Translation": (p, "Vector")})
    chain.store("ct_loc_only", b.node("FunctionNodeTransformPoint", inputs={"Vector": (1, 2, 3), "Transform": (lo, "Transform")}), "Vector", "FLOAT_VECTOR")
    st3 = b.node("FunctionNodeSeparateTransform", inputs={"Transform": (_combine_matrix(b), "Matrix")})
    chain.store("st_gen_r_v", rotate_probe(b, st3), "Vector", "FLOAT_VECTOR")
    chain.store("st_gen_s", st3, "Scale", "FLOAT_VECTOR")
    chain.out()


@case("fn_matrix_svd", check_attributes=["svd_s", "svd_u", "svd_v", "svd_u_det"])
def _(b):
    chain = Chain(b)
    m = _combine_matrix(b)
    svd = b.node("FunctionNodeMatrixSVD", inputs={"Matrix": (m, "Matrix")})
    chain.store("svd_s", svd, "S", "FLOAT_VECTOR")
    chain.store("svd_u", b.node("FunctionNodeTransformDirection", inputs={"Direction": (1, 2, 3), "Transform": (svd, "U")}), "Direction", "FLOAT_VECTOR")
    chain.store("svd_v", b.node("FunctionNodeTransformDirection", inputs={"Direction": (1, 2, 3), "Transform": (svd, "V")}), "Direction", "FLOAT_VECTOR")
    chain.store("svd_u_det", b.node("FunctionNodeMatrixDeterminant", inputs={"Matrix": (svd, "U")}), "Determinant", "FLOAT")
    chain.out()


@case("fn_matrix_transform_geometry")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1, 2, 0.5)})
    ct = b.node("FunctionNodeCombineTransform", inputs={"Translation": (1, -2, 0.5), "Rotation": (0.4, 0.1, 1.2), "Scale": (1.5, 0.5, 2.0)})
    t = b.node("GeometryNodeTransform", inputs={"Geometry": (cube, "Mesh"), "Mode": "Matrix", "Transform": (ct, "Transform")})
    b.out(t, "Geometry")


# --- strings ------------------------------------------------------------------

def _len(b, node, socket="String"):
    return b.node("FunctionNodeStringLength", inputs={"String": (node, socket)})


def _str(b, text):
    return b.node("FunctionNodeInputString", string=text)


@case("fn_string_basic", check_attributes=["len", "slice", "slice_oob", "replace", "find_first", "find_count", "find_none", "starts", "ends", "contains", "nstarts", "join"])
def _(b):
    chain = Chain(b)
    s = _str(b, "the banana bandana")
    chain.store("len", _len(b, s), "Length", "INT")
    chain.store("slice", _len(b, b.node("FunctionNodeSliceString", inputs={"String": (s, "String"), "Position": 4, "Length": 6})), "Length", "INT")
    chain.store("slice_oob", _len(b, b.node("FunctionNodeSliceString", inputs={"String": (s, "String"), "Position": 15, "Length": 10})), "Length", "INT")
    chain.store("replace", _len(b, b.node("FunctionNodeReplaceString", inputs={"String": (s, "String"), "Find": "an", "Replace": "ANN"})), "Length", "INT")
    f = b.node("FunctionNodeFindInString", inputs={"String": (s, "String"), "Search": "ana"})
    chain.store("find_first", f, "First Found", "INT")
    chain.store("find_count", f, "Count", "INT")
    f2 = b.node("FunctionNodeFindInString", inputs={"String": (s, "String"), "Search": "xyz"})
    chain.store("find_none", f2, "First Found", "INT")
    for name, op, key in (("starts", "Starts With", "the b"), ("ends", "Ends With", "dana"), ("contains", "Contains", "nana"), ("nstarts", "Starts With", "banana")):
        chain.store(name, b.node("FunctionNodeMatchString", inputs={"String": (s, "String"), "Operation": op, "Key": key}), "Result", "BOOLEAN")
    join = b.node("GeometryNodeStringJoin", inputs={"Delimiter": ", "})
    b.link(_str(b, "alpha"), "String", join, "Strings")
    b.link(_str(b, "be"), "String", join, "Strings")
    b.link(s, "String", join, "Strings")
    chain.store("join", _len(b, join), "Length", "INT")
    chain.out()


_VTS_FLOATS = [(20.123, 2), (-46.73, 2), (1234.5678, 0), (0.125, 2), (2.5, 0), (-0.25, 1), (3.0, 4), (-0.0001, 2)]
_VTS_INTS = [700, -263, 2147483647, 0]


@case("fn_string_values", check_attributes=[f"vts_len{i}" for i in range(len(_VTS_FLOATS))] + [f"vts_rt{i}" for i in range(len(_VTS_FLOATS))] + [f"vts_int_len{i}" for i in range(len(_VTS_INTS))] + ["vts_int_rt", "stv_f", "stv_f_len", "stv_i", "stv_i_len", "stv_bad_len", "utf8_slice", "utf8_find"])
def _(b):
    chain = Chain(b)
    for i, (value, decimals) in enumerate(_VTS_FLOATS):
        vf = b.node("FunctionNodeValueToString", data_type="FLOAT", inputs={"Value": value, "Decimals": decimals})
        chain.store(f"vts_len{i}", _len(b, vf), "Length", "INT")
        chain.store(f"vts_rt{i}", b.node("FunctionNodeStringToValue", data_type="FLOAT", inputs={"String": (vf, "String")}), "Value", "FLOAT")
    for i, value in enumerate(_VTS_INTS):
        vi = b.node("FunctionNodeValueToString", data_type="INT", inputs={"Value": value})
        chain.store(f"vts_int_len{i}", _len(b, vi), "Length", "INT")
        if i == 1:
            chain.store("vts_int_rt", b.node("FunctionNodeStringToValue", data_type="INT", inputs={"String": (vi, "String")}), "Value", "INT")
    sf = b.node("FunctionNodeStringToValue", data_type="FLOAT", inputs={"String": "-12.5e1xyz"})
    chain.store("stv_f", sf, "Value", "FLOAT")
    chain.store("stv_f_len", sf, "Length", "INT")
    si = b.node("FunctionNodeStringToValue", data_type="INT", inputs={"String": "  42abc"})
    chain.store("stv_i", si, "Value", "INT")
    chain.store("stv_i_len", si, "Length", "INT")
    si2 = b.node("FunctionNodeStringToValue", data_type="INT", inputs={"String": "-77 apples"})
    chain.store("stv_bad_len", si2, "Length", "INT")
    u = _str(b, "añb€cdé")
    chain.store("utf8_slice", _len(b, b.node("FunctionNodeSliceString", inputs={"String": (u, "String"), "Position": 1, "Length": 3})), "Length", "INT")
    chain.store("utf8_find", b.node("FunctionNodeFindInString", inputs={"String": (u, "String"), "Search": "cd"}), "First Found", "INT")
    chain.out()


def _format(b, fmt, items):
    node = b.node("FunctionNodeFormatString", inputs={"Format": fmt})
    for name, kind, value in items:
        node.format_items.new(kind, name)
        sock = node.inputs[name]
        if isinstance(value, tuple) and len(value) == 2 and hasattr(value[0], "outputs"):
            b.link(value[0], value[1], node, sock.identifier)
        else:
            sock.default_value = value
    return node


_FMT_FLOATS = [-2.1, 0.1, 1e20, 1.5e-5, 123456789.0, -2.0, 0.0, 3.14159]
_FMT_CASES = [
    ("f_auto", "n={} f={}", [("a", "INT", -9), ("b", "FLOAT", 0.5)]),
    ("f_named", "{y}/{x}", [("x", "INT", -9), ("y", "STRING", "abc")]),
    ("f_index", "{1}{0}{1}", [("x", "INT", 42), ("y", "STRING", "ab")]),
    ("f_prec", "{:.3f}", [("v", "FLOAT", 4.15)]),
    ("f_width", "[{v:>9.2f}]", [("v", "FLOAT", -1.85)]),
    ("f_int_fmt", "{v:x}|{v:+05d}|{v:b}|{v:X}|{v:o}", [("v", "INT", -45)]),
    ("f_int_pad", "{v:08}|{v:<6}|{v:^7}|{v: d}", [("v", "INT", 1234)]),
    ("f_str", "<{s:*^11}>", [("s", "STRING", "mid")]),
    ("f_str_prec", "{s:.2}|{s:>6}", [("s", "STRING", "hello")]),
    ("f_dyn", "{v:{w}.{p}f}", [("v", "FLOAT", 2.71828), ("w", "INT", 10), ("p", "INT", 3)]),
    ("f_sci", "{v:e}|{v:.2E}|{v:g}|{v:.3g}", [("v", "FLOAT", 12345.678)]),
    ("f_escape", "{{{}}}", [("v", "INT", 12)]),
    ("f_bad", "{z}", [("v", "INT", 12)]),
]


@case("fn_format_string", check_attributes=[c[0] for c in _FMT_CASES] + [f"f_float_default{i}" for i in range(len(_FMT_FLOATS))] + ["f_rt"])
def _(b):
    chain = Chain(b)
    for name, fmt, items in _FMT_CASES:
        node = _format(b, fmt, items)
        chain.store(name, _len(b, node), "Length", "INT")
        if name == "f_prec":
            chain.store("f_rt", b.node("FunctionNodeStringToValue", data_type="FLOAT", inputs={"String": (node, "String")}), "Value", "FLOAT")
    for i, value in enumerate(_FMT_FLOATS):
        chain.store(f"f_float_default{i}", _len(b, _format(b, "{}", [("v", "FLOAT", value)])), "Length", "INT")
    chain.out()


# --- colors -------------------------------------------------------------------

@case("fn_color", check_attributes=["c_rgb", "c_hsv", "c_hsl", "s_rgb", "s_hsv", "s_hsl", "s_alpha", "rt_hsv", "rt_hsl"])
def _(b):
    chain = Chain(b)
    h = (fvalue(b, 0.19, 0.03), "Value")
    s = (fvalue(b, -0.15, 0.95), "Value")
    v = (fvalue(b, 0.12, 0.2), "Value")
    for mode in ("RGB", "HSV", "HSL"):
        c = b.node("FunctionNodeCombineColor", mode=mode, inputs={"Red": h, "Green": s, "Blue": v, "Alpha": 0.5})
        chain.store("c_" + mode.lower(), c, "Color", "FLOAT_VECTOR")
    col = b.node("FunctionNodeCombineColor", mode="RGB", inputs={"Red": (fvalue(b, 0.17, 0.05), "Value"), "Green": (fvalue(b, -0.13, 0.8), "Value"), "Blue": 0.45, "Alpha": 0.7})
    for mode in ("RGB", "HSV", "HSL"):
        sep = b.node("FunctionNodeSeparateColor", mode=mode, inputs={"Color": (col, "Color")})
        chain.store("s_" + mode.lower(), vec(b, (sep, 0), (sep, 1), (sep, 2)), "Vector", "FLOAT_VECTOR")
        if mode == "RGB":
            chain.store("s_alpha", sep, "Alpha", "FLOAT")
        else:
            back = b.node("FunctionNodeCombineColor", mode=mode, inputs={"Red": (sep, 0), "Green": (sep, 1), "Blue": (sep, 2)})
            chain.store("rt_" + mode.lower(), back, "Color", "FLOAT_VECTOR")
    chain.out()


# --- interop with geometry nodes that consume rotations / matrices ------------------------------

@case("fn_interop_instance_rotation")
def _(b):
    pts = b.node("GeometryNodeMeshLine", inputs={"Count": 5, "Offset": (1.5, 0, 0)})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1, 0.5, 0.25)})
    rot = b.node("FunctionNodeAxesToRotation", primary_axis="X", secondary_axis="Z",
                 inputs={"Primary Axis": (vec(b, 1.0, (fvalue(b, 0.4, -0.8), "Value"), 0.3), "Vector"), "Secondary Axis": (0, 0.2, 1)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (pts, "Mesh"), "Instance": (cube, "Mesh"), "Rotation": (rot, "Rotation")})
    b.out(b.node("GeometryNodeRealizeInstances", inputs={"Geometry": (iop, "Instances")}))


@case("fn_interop_set_instance_transform")
def _(b):
    pts = b.node("GeometryNodeMeshLine", inputs={"Count": 4, "Offset": (0, 2, 0)})
    cube = b.node("GeometryNodeMeshCube")
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (pts, "Mesh"), "Instance": (cube, "Mesh")})
    ct = b.node("FunctionNodeCombineTransform", inputs={"Translation": (vec(b, (fvalue(b, 0.7, 0), "Value"), 0, 1), "Vector"),
                                                         "Rotation": (rot_field(b), "Rotation"), "Scale": (1, 0.5, 2)})
    sit = b.node("GeometryNodeSetInstanceTransform", inputs={"Instances": (iop, "Instances"), "Transform": (ct, "Transform")})
    b.out(b.node("GeometryNodeRealizeInstances", inputs={"Geometry": (sit, "Instances")}))
