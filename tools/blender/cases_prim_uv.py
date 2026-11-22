# Parity cases for the "UV Map" output of the mesh primitives (prefix primuv_).
# Each case stores the UV Map field on the CORNER domain as FLOAT2 ("uv") plus an order-sensitive
# probe uv * (corner_index + 1) ("uvi").
# Injected globals: case, Builder, find_socket, new_case_tree, math.


def _probe(b, prim, order=True):
    """Store UV Map (and uv * (index + 1)) of primitive node `prim` on its mesh."""
    geo = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT2", domain="CORNER",
                 inputs={"Geometry": (prim, "Mesh"), "Name": "uv", "Value": (prim, "UV Map")})
    if order:
        idx = b.node("GeometryNodeInputIndex")
        k = b.node("ShaderNodeMath", operation="ADD", inputs={0: (idx, "Index"), 1: 1.0})
        sc = b.node("ShaderNodeVectorMath", operation="SCALE",
                    inputs={0: (prim, "UV Map"), "Scale": (k, "Value")})
        geo = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT2", domain="CORNER",
                     inputs={"Geometry": (geo, "Geometry"), "Name": "uvi", "Value": (sc, "Vector")})
    b.out(geo)


def _reg(name, build, order=True):
    attrs = ["uv", "uvi"] if order else ["uv"]
    case("primuv_" + name, check_attributes=attrs)(lambda b: build(b, order))


# --- Grid ---------------------------------------------------------------------------------
def _grid(sx, sy, vx, vy):
    def build(b, order):
        _probe(b, b.node("GeometryNodeMeshGrid", inputs={"Size X": sx, "Size Y": sy,
                                                         "Vertices X": vx, "Vertices Y": vy}), order)
    return build


_reg("grid_default", _grid(1, 1, 3, 3))
_reg("grid_rect", _grid(2.5, 0.7, 5, 4))
_reg("grid_line", _grid(2, 2, 4, 1))

# --- Cube -----------------------------------------------------------------------------------
def _cube(size, vx, vy, vz):
    def build(b, order):
        _probe(b, b.node("GeometryNodeMeshCube", inputs={"Size": size, "Vertices X": vx,
                                                         "Vertices Y": vy, "Vertices Z": vz}), order)
    return build


_reg("cube_default", _cube((1, 1, 1), 2, 2, 2))
_reg("cube_333", _cube((2, 1.5, 1), 3, 3, 3))
_reg("cube_234", _cube((1, 2, 3), 2, 3, 4))
_reg("cube_432", _cube((1.3, 0.6, 2.2), 4, 3, 2))
_reg("cube_444", _cube((1, 1, 1), 4, 4, 4))
_reg("cube_flat_xy", _cube((1, 2, 3), 3, 4, 1))
_reg("cube_flat_xz", _cube((1, 2, 3), 3, 1, 4))
_reg("cube_flat_yz", _cube((1, 2, 3), 1, 3, 4))

# --- Cylinder ---------------------------------------------------------------------------------
def _cyl(fill, verts=8, side=1, fill_seg=1, radius=1.0, depth=2.0):
    def build(b, order):
        _probe(b, b.node("GeometryNodeMeshCylinder", fill_type=fill,
                         inputs={"Vertices": verts, "Side Segments": side, "Fill Segments": fill_seg,
                                 "Radius": radius, "Depth": depth}), order)
    return build


for _fill in ("NONE", "NGON", "TRIANGLE_FAN"):
    _reg("cylinder_" + _fill.lower(), _cyl(_fill))
    _reg("cylinder_segs_" + _fill.lower(), _cyl(_fill, verts=7, side=3, fill_seg=2, radius=0.8, depth=1.5))
_reg("cylinder_default", _cyl("NGON", verts=32))

# --- Cone -----------------------------------------------------------------------------------
def _cone(fill, verts=8, side=1, fill_seg=1, top=0.0, bottom=1.0, depth=2.0):
    def build(b, order):
        _probe(b, b.node("GeometryNodeMeshCone", fill_type=fill,
                         inputs={"Vertices": verts, "Side Segments": side, "Fill Segments": fill_seg,
                                 "Radius Top": top, "Radius Bottom": bottom, "Depth": depth}), order)
    return build


for _fill in ("NONE", "NGON", "TRIANGLE_FAN"):
    _reg("cone_" + _fill.lower(), _cone(_fill))
    _reg("cone_segs_" + _fill.lower(), _cone(_fill, verts=6, side=3, fill_seg=2))
    _reg("cone_trunc_" + _fill.lower(), _cone(_fill, verts=7, side=2, fill_seg=3, top=0.4, bottom=1.2))
    _reg("cone_inverted_" + _fill.lower(), _cone(_fill, verts=5, side=2, fill_seg=2, top=0.9, bottom=0.0))
_reg("cone_default", _cone("NGON", verts=32))

# --- UV Sphere --------------------------------------------------------------------------------
def _uvs(segments, rings, radius=1.0):
    def build(b, order):
        _probe(b, b.node("GeometryNodeMeshUVSphere", inputs={"Segments": segments, "Rings": rings,
                                                             "Radius": radius}), order)
    return build


_reg("uv_sphere_small", _uvs(3, 2))
_reg("uv_sphere_mid", _uvs(7, 5, 0.6))
_reg("uv_sphere_default", _uvs(32, 16))
_reg("uv_sphere_large", _uvs(64, 40, 2.0))

# --- Ico Sphere -------------------------------------------------------------------------------
def _ico(subdivisions, radius=1.0):
    def build(b, order):
        _probe(b, b.node("GeometryNodeMeshIcoSphere", inputs={"Subdivisions": subdivisions,
                                                              "Radius": radius}), order)
    return build


_reg("ico_1", _ico(1))
_reg("ico_2", _ico(2, 0.7))
_reg("ico_3", _ico(3))


# --- Replacements for mo_uv_tangent / mo_uv_pack_islands (those read a named "uv_map" that
# Blender primitives never create, so they test zero UVs). These wire the UV Map socket. ------
@case("primuv_tangent_grid", check_attributes=["tan"])
def _(b):
    g = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 3, "Vertices Y": 3})
    tan = b.node("GeometryNodeUVTangent", inputs={"UV": (g, "UV Map")})
    b.out(b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="CORNER",
                 inputs={"Geometry": (g, "Mesh"), "Name": "tan", "Value": (tan, "Tangent")}))


@case("primuv_tangent_uv_sphere", check_attributes=["tan"])
def _(b):
    s = b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 8, "Rings": 5})
    tan = b.node("GeometryNodeUVTangent", inputs={"UV": (s, "UV Map")})
    b.out(b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="CORNER",
                 inputs={"Geometry": (s, "Mesh"), "Name": "tan", "Value": (tan, "Tangent")}))


@case("primuv_pack_islands_cube", check_attributes=["uv"])
def _(b):
    c = b.node("GeometryNodeMeshCube")
    pack = b.node("GeometryNodeUVPackIslands", inputs={"UV": (c, "UV Map"), "Rotate": False})
    b.out(b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT2", domain="CORNER",
                 inputs={"Geometry": (c, "Mesh"), "Name": "uv", "Value": (pack, "UV")}))
