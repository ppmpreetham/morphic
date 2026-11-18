# The default scene shown in Morphic (prefix "sample_"). Its golden file is also copied to
# src/engine/samples/scatterRingShowcase.json, so the sample is verified against Blender.
# Loaded by generate_parity_goldens.py, which injects `case`, `Builder`, `find_socket`,
# `new_case_tree` and `math`.


def _input(tree, name, socket_type, default, minimum=None, maximum=None, subtype=None, description=""):
    socket = tree.interface.new_socket(name, in_out="INPUT", socket_type=socket_type)
    if subtype is not None:
        socket.subtype = subtype
    if minimum is not None:
        socket.min_value = minimum
    if maximum is not None:
        socket.max_value = maximum
    socket.default_value = default
    socket.description = description
    return socket


@case("sample_scatter_ring", approx_count=0.25)  # noqa: F821
def _(b):
    tree = b.tree
    _input(tree, "Density", "NodeSocketFloat", 1.1, 0.0, 10.0, description="Cubes per square meter of ground")
    _input(tree, "Seed", "NodeSocketInt", 11, 0, 1000, description="Random seed for the scatter")
    _input(tree, "Cube Size", "NodeSocketFloat", 1.0, 0.1, 3.0, "FACTOR", "Scale of the scattered cubes")
    _input(tree, "Show Cubes", "NodeSocketBool", True, description="Scatter cubes on the ground")
    _input(tree, "Ring Radius", "NodeSocketFloat", 3.9, 0.5, 8.0, "DISTANCE", "Radius of the ring")
    _input(tree, "Ring Thickness", "NodeSocketFloat", 0.14, 0.01, 1.0, "DISTANCE", "Thickness of the ring tube")
    _input(tree, "Ring Height", "NodeSocketFloat", 0.4, -2.0, 4.0, "DISTANCE", "Height of the ring above the ground")
    _input(tree, "Smoothing", "NodeSocketInt", 1, 0, 3, description="Subdivision Surface level")
    gi = b.input

    ground = b.node("GeometryNodeMeshGrid", inputs={"Size X": 10, "Size Y": 10, "Vertices X": 14, "Vertices Y": 14})
    dist = b.node("GeometryNodeDistributePointsOnFaces", distribute_method="RANDOM", inputs={"Mesh": (ground, "Mesh")})
    b.link(gi, "Density", dist, "Density")
    b.link(gi, "Seed", dist, "Seed")
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.22, 0.45, 0.22)})
    rnd = b.node("FunctionNodeRandomValue", data_type="FLOAT", inputs={"Min_001": 0.55, "Max_001": 1.35, "Seed": 91})
    size = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (rnd, "Value_001")})
    b.link(gi, "Cube Size", size, 1)
    comb = b.node("ShaderNodeCombineXYZ")
    for axis in ("X", "Y", "Z"):
        b.link(size, "Value", comb, axis)
    iop = b.node(
        "GeometryNodeInstanceOnPoints",
        inputs={"Points": (dist, "Points"), "Instance": (cube, "Mesh"), "Rotation": (dist, "Rotation"), "Scale": (comb, "Vector")},
    )
    b.link(gi, "Show Cubes", iop, "Selection")
    realize = b.node("GeometryNodeRealizeInstances", inputs={"Geometry": (iop, "Instances")})

    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 18})
    b.link(gi, "Ring Radius", circle, "Radius")
    resample = b.node("GeometryNodeResampleCurve", inputs={"Curve": (circle, "Curve"), "Count": 64})
    profile = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 12})
    b.link(gi, "Ring Thickness", profile, "Radius")
    c2m = b.node("GeometryNodeCurveToMesh", inputs={"Curve": (resample, "Curve"), "Profile Curve": (profile, "Curve")})
    lift = b.node("ShaderNodeCombineXYZ")
    b.link(gi, "Ring Height", lift, "Z")
    move = b.node("GeometryNodeTransform", inputs={"Geometry": (c2m, "Mesh"), "Translation": (lift, "Vector")})

    join = b.node("GeometryNodeJoinGeometry")
    b.link(move, "Geometry", join, "Geometry")
    b.link(realize, "Geometry", join, "Geometry")
    smooth = b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (join, "Geometry")})
    b.link(gi, "Smoothing", smooth, "Level")
    b.out(smooth)
