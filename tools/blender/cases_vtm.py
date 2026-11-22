# Volume to Mesh / Grid to Mesh adaptivity parity cases (auto-loaded by generate_parity_goldens.py).
# `case`, `Builder`, `find_socket`, `new_case_tree`, `math` are injected globals.

ADAPTIVITIES = (("000", 0.0), ("010", 0.1), ("025", 0.25), ("050", 0.5), ("100", 1.0))


def _sphere_density(b):
    pos = b.node("GeometryNodeInputPosition")
    length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
    return b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 1.0, 1: (length, "Value")})


def _v2m(b, volume, adaptivity, threshold, **extra):
    inputs = {"Volume": volume, "Threshold": threshold, "Adaptivity": adaptivity}
    inputs.update(extra)
    return b.node("GeometryNodeVolumeToMesh", inputs=inputs)


def _m2v_sphere(b):
    sphere = b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 16, "Rings": 8, "Radius": 1.0})
    return b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (sphere, "Mesh"), "Voxel Amount": 24, "Interior Band Width": 0.5})


def _m2v_torus(b):
    rail = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 24, "Radius": 1.0})
    profile = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 8, "Radius": 0.35})
    tube = b.node("GeometryNodeCurveToMesh", inputs={"Curve": (rail, "Curve"), "Profile Curve": (profile, "Curve")})
    return b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (tube, "Mesh"), "Resolution Mode": "Size", "Voxel Size": 0.1, "Interior Band Width": 0.1})


def _const_cube(b):
    return b.node("GeometryNodeVolumeCube", inputs={"Min": (-1, -1.5, -0.5), "Max": (1, 1, 1), "Resolution X": 20, "Resolution Y": 24, "Resolution Z": 14})


def _fog_sphere(b):
    density = _sphere_density(b)
    return b.node("GeometryNodeVolumeCube", inputs={"Density": (density, "Value"), "Resolution X": 20, "Resolution Y": 20, "Resolution Z": 20})


def _sdf_sphere(b, subdivisions=2, voxel=0.15, band=4):
    ico = b.node("GeometryNodeMeshIcoSphere", inputs={"Radius": 1.0, "Subdivisions": subdivisions})
    return b.node("GeometryNodeMeshToSDFGrid", inputs={"Mesh": (ico, "Mesh"), "Voxel Size": voxel, "Band Width": band})


def _register(suffix, value):
    @case(f"vtm_m2v_sphere_{suffix}")
    def _(b):
        vol = _m2v_sphere(b)
        b.out(_v2m(b, (vol, "Volume"), value, 0.3))

    @case(f"vtm_m2v_torus_{suffix}")
    def _(b):
        vol = _m2v_torus(b)
        b.out(_v2m(b, (vol, "Volume"), value, 0.1))

    @case(f"vtm_cube_{suffix}")
    def _(b):
        cube = _const_cube(b)
        b.out(_v2m(b, (cube, "Volume"), value, 0.1))

    @case(f"vtm_fog_{suffix}")
    def _(b):
        cube = _fog_sphere(b)
        b.out(_v2m(b, (cube, "Volume"), value, 0.2))

    @case(f"vtm_sdf_grid_{suffix}")
    def _(b):
        sdf = _sdf_sphere(b)
        b.out(b.node("GeometryNodeGridToMesh", inputs={"Grid": (sdf, "SDF Grid"), "Threshold": 0.17, "Adaptivity": value}))

    @case(f"vtm_sdf_grid_iso0_{suffix}")
    def _(b):
        sdf = _sdf_sphere(b, 2, 0.2, 3)
        b.out(b.node("GeometryNodeGridToMesh", inputs={"Grid": (sdf, "SDF Grid"), "Threshold": 0.0, "Adaptivity": value}))

    @case(f"vtm_amount_{suffix}")
    def _(b):
        cube = _fog_sphere(b)
        b.out(_v2m(b, (cube, "Volume"), value, 0.3, **{"Resolution Mode": "Amount", "Voxel Amount": 14}))

    @case(f"vtm_size_{suffix}")
    def _(b):
        vol = _m2v_sphere(b)
        b.out(_v2m(b, (vol, "Volume"), value, 0.1, **{"Resolution Mode": "Size", "Voxel Size": 0.07}))


for _suffix, _value in ADAPTIVITIES:
    _register(_suffix, _value)
