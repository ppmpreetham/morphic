# Volume / grid / SDF parity cases (auto-loaded by generate_parity_goldens.py).
# `case`, `Builder`, `find_socket`, `new_case_tree`, `math` are injected globals.
#
# Grid outputs are made visible either by meshing them (Grid to Mesh / Volume to Mesh)
# or by storing them into a volume (Store Named Grid); volume components are summarized
# per grid (active voxel count, value sums, world bounds of the active voxels).


def store_grid(b, grid_node, socket, name="grid", data_type="FLOAT", volume=None):
    inputs = {"Name": name, "Grid": (grid_node, socket)}
    if volume is not None:
        inputs["Volume"] = volume
    return b.node("GeometryNodeStoreNamedGrid", data_type=data_type, inputs=inputs)


def out_grid(b, grid_node, socket, name="grid", data_type="FLOAT"):
    b.out(store_grid(b, grid_node, socket, name, data_type), "Volume")


def ico(b, radius=1.0, subdivisions=2):
    return b.node("GeometryNodeMeshIcoSphere", inputs={"Radius": radius, "Subdivisions": subdivisions})


def sdf_sphere(b, radius=1.0, voxel=0.2, band=3, offset=None):
    sphere = ico(b, radius, 2)
    mesh = sphere
    if offset is not None:
        mesh = b.node("GeometryNodeTransform", inputs={"Geometry": (sphere, "Mesh"), "Translation": offset})
        return b.node("GeometryNodeMeshToSDFGrid", inputs={"Mesh": (mesh, "Geometry"), "Voxel Size": voxel, "Band Width": band})
    return b.node("GeometryNodeMeshToSDFGrid", inputs={"Mesh": (mesh, "Mesh"), "Voxel Size": voxel, "Band Width": band})


def grid_to_mesh(b, grid_node, socket="Grid", threshold=0.0):
    return b.node("GeometryNodeGridToMesh", inputs={"Grid": (grid_node, socket), "Threshold": threshold})


# --- Volume Cube --------------------------------------------------------------

@case("vg_volume_cube_default")
def _(b):
    b.out(b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 6, "Resolution Y": 5, "Resolution Z": 4}))


@case("vg_volume_cube_to_mesh")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 8, "Resolution Y": 8, "Resolution Z": 8})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (cube, "Volume"), "Threshold": 0.1}))


@case("vg_volume_cube_large_to_mesh")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Min": (-1, -2, -0.5), "Max": (2, 1, 1.5), "Resolution X": 40, "Resolution Y": 33, "Resolution Z": 20})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (cube, "Volume"), "Threshold": 0.5}))


@case("vg_volume_cube_sphere_field")
def _(b):
    pos = b.node("GeometryNodeInputPosition")
    length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
    density = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 1.0, 1: (length, "Value")})
    cube = b.node("GeometryNodeVolumeCube", inputs={"Density": (density, "Value"), "Resolution X": 16, "Resolution Y": 16, "Resolution Z": 16})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (cube, "Volume"), "Threshold": 0.2}))


@case("vg_volume_cube_sphere_field_volume")
def _(b):
    pos = b.node("GeometryNodeInputPosition")
    length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
    density = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 1.0, 1: (length, "Value")})
    b.out(b.node("GeometryNodeVolumeCube", inputs={"Density": (density, "Value"), "Background": 0.0, "Resolution X": 12, "Resolution Y": 10, "Resolution Z": 9}))


@case("vg_volume_cube_background")
def _(b):
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    cube = b.node("GeometryNodeVolumeCube", inputs={"Density": (sep, "X"), "Background": 0.25, "Resolution X": 9, "Resolution Y": 4, "Resolution Z": 3})
    b.out(cube)


@case("vg_volume_to_mesh_amount")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 8, "Resolution Y": 8, "Resolution Z": 8})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (cube, "Volume"), "Resolution Mode": "Amount", "Voxel Amount": 5, "Threshold": 0.1}))


@case("vg_volume_to_mesh_size")
def _(b):
    pos = b.node("GeometryNodeInputPosition")
    length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
    density = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 1.0, 1: (length, "Value")})
    cube = b.node("GeometryNodeVolumeCube", inputs={"Density": (density, "Value"), "Resolution X": 12, "Resolution Y": 12, "Resolution Z": 12})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (cube, "Volume"), "Resolution Mode": "Size", "Voxel Size": 0.25, "Threshold": 0.3}))


# --- Mesh to Volume -----------------------------------------------------------

@case("vg_mesh_to_volume_cube")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (2, 2, 2)})
    b.out(b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (cube, "Mesh"), "Resolution Mode": "Size", "Voxel Size": 0.25, "Interior Band Width": 0.2}))


@case("vg_mesh_to_volume_cube_to_mesh")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (2, 2, 2)})
    vol = b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (cube, "Mesh"), "Resolution Mode": "Size", "Voxel Size": 0.25, "Interior Band Width": 0.2})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (vol, "Volume"), "Threshold": 0.1}))


@case("vg_mesh_to_volume_sphere_amount")
def _(b):
    sphere = b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 16, "Rings": 8, "Radius": 1.0})
    vol = b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (sphere, "Mesh"), "Voxel Amount": 24, "Interior Band Width": 0.5, "Density": 2.0})
    b.out(vol)


@case("vg_mesh_to_volume_sphere_to_mesh")
def _(b):
    sphere = b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 16, "Rings": 8, "Radius": 1.0})
    vol = b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (sphere, "Mesh"), "Voxel Amount": 24, "Interior Band Width": 0.5})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (vol, "Volume"), "Threshold": 0.3}))


@case("vg_mesh_to_volume_torus_like")
def _(b):
    rail = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 24, "Radius": 1.0})
    profile = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 8, "Radius": 0.35})
    tube = b.node("GeometryNodeCurveToMesh", inputs={"Curve": (rail, "Curve"), "Profile Curve": (profile, "Curve")})
    vol = b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (tube, "Mesh"), "Resolution Mode": "Size", "Voxel Size": 0.1, "Interior Band Width": 0.1})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (vol, "Volume"), "Threshold": 0.1}))


# --- Mesh to SDF / density grids ---------------------------------------------

@case("vg_mesh_to_sdf_grid_store")
def _(b):
    out_grid(b, sdf_sphere(b, 1.0, 0.2, 3), "SDF Grid", "sdf")


@case("vg_mesh_to_sdf_grid_to_mesh")
def _(b):
    b.out(grid_to_mesh(b, sdf_sphere(b, 1.0, 0.2, 3), "SDF Grid", 0.0))


@case("vg_mesh_to_sdf_cube_to_mesh")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1.5, 1.0, 0.8)})
    sdf = b.node("GeometryNodeMeshToSDFGrid", inputs={"Mesh": (cube, "Mesh"), "Voxel Size": 0.1, "Band Width": 2})
    b.out(grid_to_mesh(b, sdf, "SDF Grid", 0.0))


@case("vg_mesh_to_sdf_threshold")
def _(b):
    b.out(grid_to_mesh(b, sdf_sphere(b, 1.0, 0.15, 4), "SDF Grid", 0.17))


@case("vg_mesh_to_density_grid")
def _(b):
    sphere = ico(b, 1.0, 2)
    density = b.node("GeometryNodeMeshToDensityGrid", inputs={"Mesh": (sphere, "Mesh"), "Voxel Size": 0.2, "Gradient Width": 0.3, "Density": 1.5})
    out_grid(b, density, "Density Grid", "density")


# --- Points ------------------------------------------------------------------

def three_points(b):
    return b.node("GeometryNodeMeshLine", inputs={"Count": 3, "Start Location": (-0.6, 0, 0), "Offset": (0.6, 0.1, 0)})


@case("vg_points_to_volume")
def _(b):
    pts = three_points(b)
    b.out(b.node("GeometryNodePointsToVolume", inputs={"Points": (pts, "Mesh"), "Resolution Mode": "Size", "Voxel Size": 0.1, "Radius": 0.4, "Density": 1.0}))


@case("vg_points_to_volume_to_mesh")
def _(b):
    pts = three_points(b)
    vol = b.node("GeometryNodePointsToVolume", inputs={"Points": (pts, "Mesh"), "Resolution Mode": "Size", "Voxel Size": 0.1, "Radius": 0.4})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (vol, "Volume"), "Threshold": 0.1}))


@case("vg_points_to_volume_amount")
def _(b):
    pts = three_points(b)
    vol = b.node("GeometryNodePointsToVolume", inputs={"Points": (pts, "Mesh"), "Voxel Amount": 20, "Radius": 0.3, "Density": 2.0})
    b.out(vol)


@case("vg_points_to_sdf_grid")
def _(b):
    pts = three_points(b)
    sdf = b.node("GeometryNodePointsToSDFGrid", inputs={"Points": (pts, "Mesh"), "Voxel Size": 0.1, "Radius": 0.4})
    out_grid(b, sdf, "SDF Grid", "sdf")


@case("vg_points_to_sdf_grid_to_mesh")
def _(b):
    pts = three_points(b)
    sdf = b.node("GeometryNodePointsToSDFGrid", inputs={"Points": (pts, "Mesh"), "Voxel Size": 0.1, "Radius": 0.4})
    b.out(grid_to_mesh(b, sdf, "SDF Grid", 0.0))


@case("vg_points_to_sdf_grid_radius_field")
def _(b):
    pts = three_points(b)
    idx = b.node("GeometryNodeInputIndex")
    rad = b.node("ShaderNodeMath", operation="MULTIPLY_ADD", inputs={0: (idx, "Index"), 1: 0.1, 2: 0.25})
    sdf = b.node("GeometryNodePointsToSDFGrid", inputs={"Points": (pts, "Mesh"), "Voxel Size": 0.08, "Radius": (rad, "Value")})
    b.out(grid_to_mesh(b, sdf, "SDF Grid", 0.0))


# --- SDF operations ------------------------------------------------------------

def two_spheres(b):
    a = sdf_sphere(b, 1.0, 0.15, 3)
    c = sdf_sphere(b, 0.8, 0.15, 3, offset=(0.9, 0.2, 0.1))
    return a, c


def sdf_boolean(b, operation):
    a, c = two_spheres(b)
    node = b.node("GeometryNodeSDFGridBoolean", operation=operation)
    if operation == "DIFFERENCE":
        b.link(a, "SDF Grid", node, "Grid 1")
        b.link(c, "SDF Grid", node, "Grid 2")
    else:
        b.link(a, "SDF Grid", node, "Grid")
        b.link(c, "SDF Grid", node, "Grid")
    return node


@case("vg_sdf_boolean_union")
def _(b):
    b.out(grid_to_mesh(b, sdf_boolean(b, "UNION"), "Grid"))


@case("vg_sdf_boolean_intersect")
def _(b):
    b.out(grid_to_mesh(b, sdf_boolean(b, "INTERSECT"), "Grid"))


@case("vg_sdf_boolean_difference")
def _(b):
    b.out(grid_to_mesh(b, sdf_boolean(b, "DIFFERENCE"), "Grid"))


@case("vg_sdf_boolean_union_store")
def _(b):
    out_grid(b, sdf_boolean(b, "UNION"), "Grid", "union")


@case("vg_sdf_offset")
def _(b):
    off = b.node("GeometryNodeSDFGridOffset", inputs={"Grid": (sdf_sphere(b, 1.0, 0.15, 3), "SDF Grid"), "Distance": 0.2})
    b.out(grid_to_mesh(b, off, "Grid"))


@case("vg_sdf_offset_negative")
def _(b):
    off = b.node("GeometryNodeSDFGridOffset", inputs={"Grid": (sdf_sphere(b, 1.0, 0.15, 3), "SDF Grid"), "Distance": -0.25})
    b.out(grid_to_mesh(b, off, "Grid"))


@case("vg_sdf_fillet")
def _(b):
    node = b.node("GeometryNodeSDFGridFillet", inputs={"Grid": (sdf_boolean(b, "UNION"), "Grid"), "Iterations": 2})
    b.out(grid_to_mesh(b, node, "Grid"))


@case("vg_sdf_mean")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1.5, 1.5, 1.5)})
    sdf = b.node("GeometryNodeMeshToSDFGrid", inputs={"Mesh": (cube, "Mesh"), "Voxel Size": 0.1, "Band Width": 3})
    node = b.node("GeometryNodeSDFGridMean", inputs={"Grid": (sdf, "SDF Grid"), "Width": 2, "Iterations": 2})
    b.out(grid_to_mesh(b, node, "Grid"))


@case("vg_sdf_median")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1.5, 1.5, 1.5)})
    sdf = b.node("GeometryNodeMeshToSDFGrid", inputs={"Mesh": (cube, "Mesh"), "Voxel Size": 0.1, "Band Width": 3})
    node = b.node("GeometryNodeSDFGridMedian", inputs={"Grid": (sdf, "SDF Grid"), "Width": 1, "Iterations": 2})
    b.out(grid_to_mesh(b, node, "Grid"))


@case("vg_sdf_laplacian")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1.5, 1.5, 1.5)})
    sdf = b.node("GeometryNodeMeshToSDFGrid", inputs={"Mesh": (cube, "Mesh"), "Voxel Size": 0.1, "Band Width": 3})
    node = b.node("GeometryNodeSDFGridLaplacian", inputs={"Grid": (sdf, "SDF Grid"), "Iterations": 3})
    b.out(grid_to_mesh(b, node, "Grid"))


@case("vg_sdf_mean_curvature")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1.5, 1.5, 1.5)})
    sdf = b.node("GeometryNodeMeshToSDFGrid", inputs={"Mesh": (cube, "Mesh"), "Voxel Size": 0.1, "Band Width": 3})
    node = b.node("GeometryNodeSDFGridMeanCurvature", inputs={"Grid": (sdf, "SDF Grid"), "Iterations": 3})
    b.out(grid_to_mesh(b, node, "Grid"))


# --- Distribution ------------------------------------------------------------

@case("vg_distribute_in_volume_random", approx_count=0.15)
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (2, 2, 2)})
    vol = b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (cube, "Mesh"), "Resolution Mode": "Size", "Voxel Size": 0.2, "Interior Band Width": 0.2})
    b.out(b.node("GeometryNodeDistributePointsInVolume", inputs={"Volume": (vol, "Volume"), "Density": 20, "Seed": 3}), "Points")


@case("vg_distribute_in_volume_grid")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (2, 2, 2)})
    vol = b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (cube, "Mesh"), "Resolution Mode": "Size", "Voxel Size": 0.2, "Interior Band Width": 0.2})
    b.out(b.node("GeometryNodeDistributePointsInVolume", inputs={"Volume": (vol, "Volume"), "Mode": "Grid", "Spacing": (0.3, 0.3, 0.3), "Threshold": 0.1}), "Points")


@case("vg_distribute_in_grid_random", approx_count=0.15)
def _(b):
    sdf = sdf_sphere(b, 1.0, 0.2, 3)
    b.out(b.node("GeometryNodeDistributePointsInGrid", inputs={"Grid": (sdf, "SDF Grid"), "Density": 30, "Seed": 1}), "Points")


@case("vg_distribute_in_grid_grid")
def _(b):
    pos = b.node("GeometryNodeInputPosition")
    length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
    density = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 1.0, 1: (length, "Value")})
    cube = b.node("GeometryNodeVolumeCube", inputs={"Density": (density, "Value"), "Resolution X": 10, "Resolution Y": 10, "Resolution Z": 10})
    grid = b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density"})
    b.out(b.node("GeometryNodeDistributePointsInGrid", mode="DENSITY_GRID", inputs={"Grid": (grid, "Grid"), "Spacing": (0.25, 0.25, 0.25), "Threshold": 0.3}), "Points")


# --- Grid utilities ------------------------------------------------------------

@case("vg_grid_to_points")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 4, "Resolution Y": 3, "Resolution Z": 5, "Min": (0, 0, 0), "Max": (1, 1, 2)})
    grid = b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density"})
    b.out(b.node("GeometryNodeGridToPoints", inputs={"Grid": (grid, "Grid")}), "Points")


@case("vg_get_named_grid_remove")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 4, "Resolution Y": 4, "Resolution Z": 4})
    grid = b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density", "Remove": False})
    stored = store_grid(b, grid, "Grid", "copy", "FLOAT", volume=(grid, "Volume"))
    b.out(stored, "Volume")


@case("vg_store_named_grid_replace")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 4, "Resolution Y": 4, "Resolution Z": 4})
    sdf = sdf_sphere(b, 1.0, 0.25, 2)
    stored = store_grid(b, sdf, "SDF Grid", "density", "FLOAT", volume=(cube, "Volume"))
    b.out(stored, "Volume")


@case("vg_grid_info")
def _(b):
    sdf = sdf_sphere(b, 1.0, 0.25, 2)
    info = b.node("GeometryNodeGridInfo", data_type="FLOAT", inputs={"Grid": (sdf, "SDF Grid")})
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 2})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"X": (info, "Background Value")})
    sp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": (comb, "Vector")})
    tr = b.node("GeometryNodeTransform", inputs={"Mode": "Matrix", "Geometry": (sp, "Geometry"), "Transform": (info, "Transform")})
    b.out(tr)


@case("vg_sample_grid")
def _(b):
    sdf = sdf_sphere(b, 1.0, 0.2, 3)
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 7, "Vertices Y": 7})
    pos = b.node("GeometryNodeInputPosition")
    sample = b.node("GeometryNodeSampleGrid", data_type="FLOAT", inputs={"Grid": (sdf, "SDF Grid"), "Position": (pos, "Position")})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (sample, "Value")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (grid, "Mesh"), "Offset": (comb, "Vector")}))


@case("vg_sample_grid_index")
def _(b):
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    cube = b.node("GeometryNodeVolumeCube", inputs={"Density": (sep, "Y"), "Resolution X": 5, "Resolution Y": 5, "Resolution Z": 5})
    grid = b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density"})
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 6, "Offset": (0, 0, 0.2)})
    idx = b.node("GeometryNodeInputIndex")
    sample = b.node("GeometryNodeSampleGridIndex", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "X": 1, "Y": (idx, "Index"), "Z": 2})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"X": (sample, "Value")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": (comb, "Vector")}))


@case("vg_mesh_to_sdf_fine_store")
def _(b):
    out_grid(b, sdf_sphere(b, 1.0, 0.15, 4), "SDF Grid", "sdf")


# --- Generic grid operators ----------------------------------------------------

def density_cube_grid(b, res=10, field="sphere", vmin=(-1, -1, -1), vmax=(1, 1, 1)):
    pos = b.node("GeometryNodeInputPosition")
    if field == "sphere":
        length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
        density = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 1.0, 1: (length, "Value")})
        socket = "Value"
    elif field == "x":
        density = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
        socket = "X"
    else:
        density = b.node("ShaderNodeValue")
        density.outputs[0].default_value = 1.0
        socket = "Value"
    cube = b.node("GeometryNodeVolumeCube", inputs={"Density": (density, socket), "Min": vmin, "Max": vmax, "Resolution X": res, "Resolution Y": res, "Resolution Z": res})
    return b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density"})


@case("vg_grid_mean")
def _(b):
    grid = density_cube_grid(b, 10)
    node = b.node("GeometryNodeGridMean", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Width": 1, "Iterations": 2})
    out_grid(b, node, "Grid")


@case("vg_grid_median")
def _(b):
    grid = density_cube_grid(b, 9)
    node = b.node("GeometryNodeGridMedian", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Width": 1, "Iterations": 1})
    out_grid(b, node, "Grid")


@case("vg_grid_laplacian")
def _(b):
    grid = density_cube_grid(b, 9)
    node = b.node("GeometryNodeGridLaplacian", inputs={"Grid": (grid, "Grid")})
    out_grid(b, node, "Laplacian")


@case("vg_grid_gradient")
def _(b):
    grid = density_cube_grid(b, 9)
    node = b.node("GeometryNodeGridGradient", inputs={"Grid": (grid, "Grid")})
    out_grid(b, node, "Gradient", "grad", "VECTOR_FLOAT")


@case("vg_grid_divergence")
def _(b):
    grid = density_cube_grid(b, 9)
    grad = b.node("GeometryNodeGridGradient", inputs={"Grid": (grid, "Grid")})
    node = b.node("GeometryNodeGridDivergence", inputs={"Grid": (grad, "Gradient")})
    out_grid(b, node, "Divergence")


@case("vg_grid_curl")
def _(b):
    grid = density_cube_grid(b, 9, field="x")
    grad = b.node("GeometryNodeGridGradient", inputs={"Grid": (grid, "Grid")})
    node = b.node("GeometryNodeGridCurl", inputs={"Grid": (grad, "Gradient")})
    out_grid(b, node, "Curl", "curl", "VECTOR_FLOAT")


@case("vg_grid_clip")
def _(b):
    grid = density_cube_grid(b, 12)
    node = b.node("GeometryNodeGridClip", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Min X": 2, "Min Y": 1, "Min Z": 0, "Max X": 7, "Max Y": 20, "Max Z": 5})
    out_grid(b, node, "Grid")


@case("vg_grid_prune_threshold")
def _(b):
    grid = density_cube_grid(b, 20, field="const")
    node = b.node("GeometryNodeGridPrune", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Mode": "Threshold", "Threshold": 0.3})
    out_grid(b, node, "Grid")


@case("vg_grid_prune_sdf")
def _(b):
    node = b.node("GeometryNodeGridPrune", data_type="FLOAT", inputs={"Grid": (sdf_sphere(b, 1.0, 0.2, 3), "SDF Grid"), "Mode": "SDF"})
    out_grid(b, node, "Grid")


@case("vg_grid_voxelize")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 20, "Resolution Y": 18, "Resolution Z": 17})
    grid = b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density"})
    node = b.node("GeometryNodeGridVoxelize", data_type="FLOAT", inputs={"Grid": (grid, "Grid")})
    b.out(b.node("GeometryNodeGridToPoints", data_type="FLOAT", inputs={"Grid": (node, "Grid")}), "Points")


@case("vg_grid_dilate")
def _(b):
    grid = density_cube_grid(b, 6)
    node = b.node("GeometryNodeGridDilateAndErode", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Steps": 2})
    out_grid(b, node, "Grid")


@case("vg_grid_dilate_vertex")
def _(b):
    grid = density_cube_grid(b, 6)
    node = b.node("GeometryNodeGridDilateAndErode", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Steps": 1, "Connectivity": "Vertex"})
    out_grid(b, node, "Grid")


@case("vg_grid_erode")
def _(b):
    grid = density_cube_grid(b, 7)
    node = b.node("GeometryNodeGridDilateAndErode", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Steps": -2})
    out_grid(b, node, "Grid")


@case("vg_set_grid_background")
def _(b):
    grid = density_cube_grid(b, 6)
    node = b.node("GeometryNodeSetGridBackground", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Background": 0.5})
    out_grid(b, node, "Grid")


@case("vg_set_grid_transform")
def _(b):
    grid = density_cube_grid(b, 5)
    comb = b.node("FunctionNodeCombineTransform", inputs={"Translation": (1, 2, 3), "Scale": (0.5, 0.25, 2)})
    node = b.node("GeometryNodeSetGridTransform", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Transform": (comb, "Transform")})
    out_grid(b, node, "Grid")


@case("vg_set_grid_transform_to_mesh")
def _(b):
    grid = density_cube_grid(b, 10)
    comb = b.node("FunctionNodeCombineTransform", inputs={"Translation": (1, 0, 0), "Rotation": (0.3, 0.2, 0.1), "Scale": (0.2, 0.2, 0.2)})
    node = b.node("GeometryNodeSetGridTransform", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Transform": (comb, "Transform")})
    b.out(grid_to_mesh(b, node, "Grid", 0.2))


@case("vg_grid_info_background")
def _(b):
    grid = density_cube_grid(b, 5)
    bg = b.node("GeometryNodeSetGridBackground", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Background": 0.75})
    info = b.node("GeometryNodeGridInfo", data_type="FLOAT", inputs={"Grid": (bg, "Grid")})
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 3})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Y": (info, "Background Value")})
    sp = b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": (comb, "Vector")})
    b.out(b.node("GeometryNodeTransform", inputs={"Mode": "Matrix", "Geometry": (sp, "Geometry"), "Transform": (info, "Transform")}))


def sample_case(b, interpolation):
    grid = density_cube_grid(b, 7)
    mesh = b.node("GeometryNodeMeshGrid", inputs={"Size X": 1.7, "Size Y": 1.3, "Vertices X": 9, "Vertices Y": 7})
    pos = b.node("GeometryNodeInputPosition")
    sample = b.node("GeometryNodeSampleGrid", data_type="FLOAT", inputs={"Grid": (grid, "Grid"), "Position": (pos, "Position"), "Interpolation": interpolation})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (sample, "Value")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (mesh, "Mesh"), "Offset": (comb, "Vector")}))


@case("vg_sample_grid_nearest")
def _(b):
    sample_case(b, "Nearest Neighbor")


@case("vg_sample_grid_quadratic")
def _(b):
    sample_case(b, "Triquadratic")


@case("vg_sample_grid_vector")
def _(b):
    grid = density_cube_grid(b, 7)
    grad = b.node("GeometryNodeGridGradient", inputs={"Grid": (grid, "Grid")})
    mesh = b.node("GeometryNodeMeshGrid", inputs={"Size X": 1.5, "Size Y": 1.5, "Vertices X": 6, "Vertices Y": 6})
    pos = b.node("GeometryNodeInputPosition")
    sample = b.node("GeometryNodeSampleGrid", data_type="VECTOR", inputs={"Grid": (grad, "Gradient"), "Position": (pos, "Position")})
    scale = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: (sample, "Value"), "Scale": 0.1})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (mesh, "Mesh"), "Offset": (scale, "Vector")}))


@case("vg_grid_to_points_tiles", check_attributes=["val", "ext"])
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Density": 2.0, "Min": (0, 0, 0), "Max": (2, 2, 2), "Resolution X": 20, "Resolution Y": 18, "Resolution Z": 17})
    grid = b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density"})
    pts = b.node("GeometryNodeGridToPoints", data_type="FLOAT", inputs={"Grid": (grid, "Grid")})
    s1 = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", inputs={"Geometry": (pts, "Points"), "Name": "val", "Value": (pts, "Value")})
    s2 = b.node("GeometryNodeStoreNamedAttribute", data_type="INT", inputs={"Geometry": (s1, "Geometry"), "Name": "ext", "Value": (pts, "Extent")})
    b.out(s2)


@case("vg_grid_to_points_coords")
def _(b):
    grid = density_cube_grid(b, 5)
    pts = b.node("GeometryNodeGridToPoints", data_type="FLOAT", inputs={"Grid": (grid, "Grid")})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"X": (pts, "X"), "Y": (pts, "Z"), "Z": (pts, "Value")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (pts, "Points"), "Offset": (comb, "Vector")}))


# --- Geometry integration ---------------------------------------------------------

@case("vg_transform_volume")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 6, "Resolution Y": 6, "Resolution Z": 6})
    tr = b.node("GeometryNodeTransform", inputs={"Geometry": (cube, "Volume"), "Translation": (1, 2, 0), "Rotation": (0, 0, 0.5), "Scale": (2, 1, 1)})
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (tr, "Geometry"), "Threshold": 0.1}))


@case("vg_join_volumes")
def _(b):
    a = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 4, "Resolution Y": 4, "Resolution Z": 4})
    c = b.node("GeometryNodeVolumeCube", inputs={"Min": (2, 0, 0), "Max": (3, 1, 1), "Resolution X": 5, "Resolution Y": 3, "Resolution Z": 3})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(c, "Volume", join, "Geometry")
    b.link(a, "Volume", join, "Geometry")
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (join, "Geometry"), "Threshold": 0.1}))


@case("vg_mesh_to_volume_transformed_mesh")
def _(b):
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (1, 2, 0.6)})
    tr = b.node("GeometryNodeTransform", inputs={"Geometry": (cube, "Mesh"), "Translation": (0.3, -0.2, 0.5), "Rotation": (0.4, 0.3, 0.2)})
    vol = b.node("GeometryNodeMeshToVolume", inputs={"Mesh": (tr, "Geometry"), "Resolution Mode": "Size", "Voxel Size": 0.08, "Interior Band Width": 0.3})
    b.out(vol)


@case("vg_volume_to_mesh_multi_grid")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Resolution X": 5, "Resolution Y": 5, "Resolution Z": 5})
    sdf = sdf_sphere(b, 0.8, 0.2, 2, offset=(3, 0, 0))
    stored = store_grid(b, sdf, "SDF Grid", "sdf", "FLOAT", volume=(cube, "Volume"))
    b.out(b.node("GeometryNodeVolumeToMesh", inputs={"Volume": (stored, "Volume"), "Threshold": 0.05}))


# --- Field to Grid / Voxel Index -------------------------------------------------

def field_to_grid(b, topology_node, topology_socket, items, topology_type="FLOAT"):
    node = b.node("GeometryNodeFieldToGrid", data_type=topology_type)
    for data_type, name in items:
        node.grid_items.new(data_type, name)
    b.link(topology_node, topology_socket, node, "Topology")
    return node


@case("vg_field_to_grid_float_position")
def _(b):
    topo = density_cube_grid(b, 6)
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    f2g = field_to_grid(b, topo, "Grid", [("FLOAT", "Value")])
    b.link(sep, "X", f2g, "Field_0")
    out_grid(b, f2g, "Grid_0", "x")


@case("vg_field_to_grid_tiles_background")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Min": (0, 0, 0), "Max": (2, 2, 2), "Resolution X": 20, "Resolution Y": 18, "Resolution Z": 17})
    topo = b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density"})
    pos = b.node("GeometryNodeInputPosition")
    length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
    f2g = field_to_grid(b, topo, "Grid", [("FLOAT", "Dist")])
    b.link(length, "Value", f2g, "Field_0")
    out_grid(b, f2g, "Grid_0", "dist")


@case("vg_field_to_grid_voxel_index_int")
def _(b):
    topo = density_cube_grid(b, 5)
    vidx = b.node("GeometryNodeInputVoxelIndex")
    add = b.node("FunctionNodeIntegerMath", operation="ADD", inputs={0: (vidx, "X"), 1: (vidx, "Z")})
    f2g = field_to_grid(b, topo, "Grid", [("INT", "Index")])
    b.link(add, "Value", f2g, "Field_0")
    out_grid(b, f2g, "Grid_0", "idx", "INT")


@case("vg_field_to_grid_vector_bool")
def _(b):
    topo = density_cube_grid(b, 6)
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    cmp_ = b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": (sep, "Y"), "B": 0.1})
    f2g = field_to_grid(b, topo, "Grid", [("VECTOR", "Pos"), ("BOOLEAN", "Upper")])
    b.link(pos, "Position", f2g, "Field_0")
    b.link(cmp_, "Result", f2g, "Field_1")
    v = store_grid(b, f2g, "Grid_0", "pos", "VECTOR_FLOAT")
    b.out(store_grid(b, f2g, "Grid_1", "upper", "BOOLEAN", volume=(v, "Volume")), "Volume")


@case("vg_field_to_grid_tile_index")
def _(b):
    cube = b.node("GeometryNodeVolumeCube", inputs={"Min": (0, 0, 0), "Max": (2, 2, 2), "Resolution X": 17, "Resolution Y": 9, "Resolution Z": 9})
    topo = b.node("GeometryNodeGetNamedGrid", data_type="FLOAT", inputs={"Volume": (cube, "Volume"), "Name": "density"})
    vidx = b.node("GeometryNodeInputVoxelIndex")
    sw = b.node("FunctionNodeIntegerMath", operation="MULTIPLY", inputs={0: (vidx, "Extent X"), 1: (vidx, "Y")})
    f2g = field_to_grid(b, topo, "Grid", [("INT", "Ext")])
    b.link(sw, "Value", f2g, "Field_0")
    out_grid(b, f2g, "Grid_0", "ext", "INT")


@case("vg_field_to_grid_sdf_topology_to_mesh")
def _(b):
    sdf = sdf_sphere(b, 1.0, 0.2, 3)
    pos = b.node("GeometryNodeInputPosition")
    length = b.node("ShaderNodeVectorMath", operation="LENGTH", inputs={0: (pos, "Position")})
    sub = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: (length, "Value"), 1: 0.7})
    f2g = field_to_grid(b, sdf, "SDF Grid", [("FLOAT", "Sphere")])
    b.link(sub, "Value", f2g, "Field_0")
    b.out(grid_to_mesh(b, f2g, "Grid_0", 0.0))
