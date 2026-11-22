# Mesh to SDF Grid / Mesh to Volume float-precision parity cases (voxels exactly on the surface).
# `case`, `Builder`, `find_socket`, `new_case_tree`, `math` are injected globals.


def _ico(b, subdivisions=3, radius=1.0):
    return b.node("GeometryNodeMeshIcoSphere", inputs={"Radius": radius, "Subdivisions": subdivisions})


def _uv_sphere(b, radius=1.0):
    return b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 32, "Rings": 16, "Radius": radius})


def _sdf_to_mesh(b, mesh, voxel, threshold=0.0, band=3):
    sdf = b.node("GeometryNodeMeshToSDFGrid", inputs={"Mesh": (mesh, "Mesh"), "Voxel Size": voxel, "Band Width": band})
    return b.node("GeometryNodeGridToMesh", inputs={"Grid": (sdf, "SDF Grid"), "Threshold": threshold})


def _vol_to_mesh(b, mesh, voxel, threshold=0.0, interior=0.2):
    vol = b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (mesh, "Mesh"), "Resolution Mode": "Size", "Voxel Size": voxel, "Interior Band Width": interior})
    return b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (vol, "Volume"), "Threshold": threshold})


@case("sdfp_ico3_sdf_v010_t0")
def _(b):
    b.out(_sdf_to_mesh(b, _ico(b), 0.1))


@case("sdfp_ico3_sdf_v020_t0")
def _(b):
    b.out(_sdf_to_mesh(b, _ico(b), 0.2))


@case("sdfp_ico2_sdf_v010_t0")
def _(b):
    b.out(_sdf_to_mesh(b, _ico(b, 2), 0.1))


@case("sdfp_ico3_sdf_v025_t0")
def _(b):
    b.out(_sdf_to_mesh(b, _ico(b), 0.25))


@case("sdfp_ico3_vol_v010_t0")
def _(b):
    b.out(_vol_to_mesh(b, _ico(b), 0.1, 0.0))


@case("sdfp_ico3_vol_v010_t05")
def _(b):
    b.out(_vol_to_mesh(b, _ico(b), 0.1, 0.5))


@case("sdfp_cube_aligned_sdf_t0")
def _(b):
    # Faces at +-1 lie exactly on voxel centers (voxel 0.25).
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (2.0, 2.0, 2.0)})
    b.out(_sdf_to_mesh(b, cube, 0.25))


@case("sdfp_cube_aligned_sdf_v010_t0")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (2.0, 2.0, 2.0)})
    b.out(_sdf_to_mesh(b, cube, 0.1))


@case("sdfp_cube_aligned_vol_t0")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (2.0, 2.0, 2.0)})
    b.out(_vol_to_mesh(b, cube, 0.25, 0.0))


@case("sdfp_uv_sphere_sdf_v025_t0")
def _(b):
    b.out(_sdf_to_mesh(b, _uv_sphere(b), 0.25))


@case("sdfp_uv_sphere_sdf_v010_t0")
def _(b):
    b.out(_sdf_to_mesh(b, _uv_sphere(b), 0.1))


@case("sdfp_uv_sphere_vol_v010_t0")
def _(b):
    b.out(_vol_to_mesh(b, _uv_sphere(b), 0.1, 0.0))
