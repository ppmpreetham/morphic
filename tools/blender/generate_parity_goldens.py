# Generate Blender-evaluated golden fixtures for the runtime parity suite.
#
#   blender --background --factory-startup --python tools/blender/generate_parity_goldens.py -- \
#       --output tests/golden [--only substring]
#
# Every case builds a node tree from scratch inside Blender, evaluates it through
# the depsgraph, and writes tests/golden/<case>.json with the exported trees and a
# per-component summary of the evaluated geometry set.

import argparse
import json
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gn_serialize import collect_groups  # noqa: E402


# ---------------------------------------------------------------------------
# Tree-building helpers
# ---------------------------------------------------------------------------

class Builder:
    def __init__(self, tree):
        self.tree = tree
        self.nodes = tree.nodes
        self.links = tree.links
        self.output = next(node for node in tree.nodes if node.bl_idname == "NodeGroupOutput")
        self.input = next(node for node in tree.nodes if node.bl_idname == "NodeGroupInput")

    def node(self, idname, name=None, inputs=None, **props):
        node = self.nodes.new(idname)
        if name:
            node.name = name
        for key, value in props.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            socket = find_socket(node.inputs, key)
            if isinstance(value, tuple) and len(value) == 2 and hasattr(value[0], "outputs"):
                self.link(value[0], value[1], node, key)
            else:
                socket.default_value = value
        return node

    def link(self, from_node, from_socket, to_node, to_socket):
        self.links.new(find_socket(from_node.outputs, from_socket), find_socket(to_node.inputs, to_socket))

    def out(self, node, socket=None):
        if socket is None:
            socket = next(s for s in node.outputs if s.type == "GEOMETRY").identifier
        self.link(node, socket, self.output, "Geometry")


def find_socket(sockets, key):
    if isinstance(key, int):
        return sockets[key]
    enabled = [s for s in sockets if getattr(s, "enabled", True)]
    for pool in (enabled, list(sockets)):
        for socket in pool:
            if socket.identifier == key:
                return socket
        for socket in pool:
            if socket.name == key:
                return socket
    raise KeyError(f"socket {key!r} not in {[s.identifier for s in sockets]}")


def new_case_tree(name):
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    tree.nodes.new("NodeGroupInput").location = (-400, 0)
    tree.nodes.new("NodeGroupOutput").location = (400, 0)
    return tree


def set_position_offset(b, geometry, offset_node, offset_socket):
    node = b.node("GeometryNodeSetPosition", inputs={"Geometry": geometry, "Offset": (offset_node, offset_socket)})
    return node


# ---------------------------------------------------------------------------
# Cases. Each returns nothing; it wires its result into the group output.
# Tolerances: "approx_count" marks random-distribution cases whose element counts
# depend on Blender's RNG and are compared loosely.
# ---------------------------------------------------------------------------

CASES = {}


def case(name, **meta):
    def register(fn):
        CASES[name] = (fn, meta)
        return fn
    return register


@case("prim_cube")
def _(b):
    b.out(b.node("GeometryNodeMeshCube", inputs={"Size": (2, 3, 1), "Vertices X": 3, "Vertices Y": 2, "Vertices Z": 4}))


@case("prim_cube_default")
def _(b):
    b.out(b.node("GeometryNodeMeshCube"))


@case("prim_grid")
def _(b):
    b.out(b.node("GeometryNodeMeshGrid", inputs={"Size X": 4, "Size Y": 2, "Vertices X": 5, "Vertices Y": 3}))


@case("prim_circle_none")
def _(b):
    b.out(b.node("GeometryNodeMeshCircle", inputs={"Vertices": 12, "Radius": 2}, fill_type="NONE"))


@case("prim_circle_ngon")
def _(b):
    b.out(b.node("GeometryNodeMeshCircle", inputs={"Vertices": 12, "Radius": 2}, fill_type="NGON"))


@case("prim_circle_fan")
def _(b):
    b.out(b.node("GeometryNodeMeshCircle", inputs={"Vertices": 12, "Radius": 2}, fill_type="TRIANGLE_FAN"))


@case("prim_cylinder")
def _(b):
    b.out(b.node("GeometryNodeMeshCylinder", inputs={"Vertices": 16, "Side Segments": 3, "Fill Segments": 2, "Radius": 1.5, "Depth": 4}, fill_type="NGON"))


@case("prim_cylinder_fan")
def _(b):
    b.out(b.node("GeometryNodeMeshCylinder", inputs={"Vertices": 8, "Side Segments": 1, "Fill Segments": 1, "Radius": 1, "Depth": 2}, fill_type="TRIANGLE_FAN"))


@case("prim_cone")
def _(b):
    b.out(b.node("GeometryNodeMeshCone", inputs={"Vertices": 10, "Side Segments": 2, "Fill Segments": 1, "Radius Top": 0, "Radius Bottom": 1.2, "Depth": 3}, fill_type="NGON"))


@case("prim_frustum")
def _(b):
    b.out(b.node("GeometryNodeMeshCone", inputs={"Vertices": 10, "Side Segments": 1, "Fill Segments": 1, "Radius Top": 0.5, "Radius Bottom": 1.2, "Depth": 3}, fill_type="NGON"))


@case("prim_uv_sphere")
def _(b):
    b.out(b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 12, "Rings": 6, "Radius": 1.5}))


@case("prim_ico_sphere")
def _(b):
    b.out(b.node("GeometryNodeMeshIcoSphere", inputs={"Radius": 2, "Subdivisions": 2}))


@case("prim_line_offset")
def _(b):
    b.out(b.node("GeometryNodeMeshLine", inputs={"Count": 7, "Start Location": (1, 0, 0), "Offset": (0, 0.5, 0.25)}))


@case("curve_line")
def _(b):
    b.out(b.node("GeometryNodeCurvePrimitiveLine", inputs={"Start": (0, 0, 0), "End": (1, 2, 3)}))


@case("curve_circle")
def _(b):
    b.out(b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 9, "Radius": 2}))


@case("curve_quad")
def _(b):
    b.out(b.node("GeometryNodeCurvePrimitiveQuadrilateral", inputs={"Width": 3, "Height": 1}))


@case("curve_star")
def _(b):
    b.out(b.node("GeometryNodeCurveStar", inputs={"Points": 6, "Inner Radius": 1, "Outer Radius": 2, "Twist": 0.3}))


@case("curve_spiral")
def _(b):
    b.out(b.node("GeometryNodeCurveSpiral", inputs={"Resolution": 16, "Rotations": 2, "Start Radius": 1, "End Radius": 2, "Height": 2}))


@case("curve_resample")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 8, "Radius": 1})
    b.out(b.node("GeometryNodeResampleCurve", inputs={"Curve": (circle, "Curve"), "Count": 20}))


@case("curve_to_mesh_tube")
def _(b):
    rail = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 16, "Radius": 3})
    profile = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 6, "Radius": 0.25})
    b.out(b.node("GeometryNodeCurveToMesh", inputs={"Curve": (rail, "Curve"), "Profile Curve": (profile, "Curve")}))


@case("curve_to_mesh_open")
def _(b):
    rail = b.node("GeometryNodeCurvePrimitiveLine", inputs={"Start": (0, 0, 0), "End": (0, 0, 4)})
    resample = b.node("GeometryNodeResampleCurve", inputs={"Curve": (rail, "Curve"), "Count": 5})
    profile = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 8, "Radius": 0.5})
    b.out(b.node("GeometryNodeCurveToMesh", inputs={"Curve": (resample, "Curve"), "Profile Curve": (profile, "Curve"), "Fill Caps": True}))


@case("curve_to_mesh_wire")
def _(b):
    rail = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 10, "Radius": 1})
    b.out(b.node("GeometryNodeCurveToMesh", inputs={"Curve": (rail, "Curve")}))


@case("curve_to_points")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 12, "Radius": 1})
    b.out(b.node("GeometryNodeCurveToPoints", inputs={"Curve": (circle, "Curve"), "Count": 7}), "Points")


@case("fill_curve")
def _(b):
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 10, "Radius": 1})
    b.out(b.node("GeometryNodeFillCurve", inputs={"Curve": (circle, "Curve")}))


@case("transform_geometry")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    b.out(b.node("GeometryNodeTransform", inputs={"Geometry": (cube, "Mesh"), "Translation": (1, 2, 3), "Rotation": (0.3, 0.5, 0.7), "Scale": (1, 2, 0.5)}))


@case("join_meshes")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    sphere = b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 8, "Rings": 4})
    move = b.node("GeometryNodeTransform", inputs={"Geometry": (sphere, "Mesh"), "Translation": (3, 0, 0)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(move, "Geometry", join, "Geometry")
    b.link(cube, "Mesh", join, "Geometry")
    b.out(join)


@case("set_position_math")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 4, "Size Y": 4, "Vertices X": 9, "Vertices Y": 9})
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    sin = b.node("ShaderNodeMath", operation="SINE", inputs={0: (sep, "X")})
    mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (sin, "Value"), 1: 0.5})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (mul, "Value")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (grid, "Mesh"), "Offset": (comb, "Vector")}))


@case("set_position_vector_math")
def _(b):
    sphere = b.node("GeometryNodeMeshIcoSphere", inputs={"Radius": 1, "Subdivisions": 2})
    pos = b.node("GeometryNodeInputPosition")
    norm = b.node("ShaderNodeVectorMath", operation="NORMALIZE", inputs={0: (pos, "Position")})
    scale = b.node("ShaderNodeVectorMath", operation="SCALE", inputs={0: (norm, "Vector"), "Scale": 2.0})
    cross = b.node("ShaderNodeVectorMath", operation="CROSS_PRODUCT", inputs={0: (scale, "Vector"), 1: (0.2, 0.1, 1.0)})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (sphere, "Mesh"), "Position": (scale, "Vector"), "Offset": (cross, "Vector")}))


@case("set_position_index_map_range")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 10, "Offset": (1, 0, 0)})
    idx = b.node("GeometryNodeInputIndex")
    mr = b.node("ShaderNodeMapRange", inputs={"Value": (idx, "Index"), "From Min": 0, "From Max": 9, "To Min": -1, "To Max": 3})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (mr, "Result")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": (comb, "Vector")}))


@case("noise_displace")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 4, "Size Y": 4, "Vertices X": 11, "Vertices Y": 11})
    pos = b.node("GeometryNodeInputPosition")
    noise = b.node("ShaderNodeTexNoise", inputs={"Vector": (pos, "Position"), "Scale": 1.5, "Detail": 2})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (noise, "Fac")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (grid, "Mesh"), "Offset": (comb, "Vector")}))


@case("random_value_displace")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 4, "Size Y": 4, "Vertices X": 6, "Vertices Y": 6})
    rnd = b.node("FunctionNodeRandomValue", data_type="FLOAT", inputs={"Min_001": -0.5, "Max_001": 0.5, "Seed": 3})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (rnd, "Value_001")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (grid, "Mesh"), "Offset": (comb, "Vector")}))


@case("random_vector_displace")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 4, "Vertices Y": 4})
    rnd = b.node("FunctionNodeRandomValue", data_type="FLOAT_VECTOR", inputs={"Min": (-1, -1, 0), "Max": (1, 1, 2), "Seed": 7})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (grid, "Mesh"), "Offset": (rnd, "Value")}))


@case("delete_geometry_compare")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 4, "Size Y": 4, "Vertices X": 5, "Vertices Y": 5})
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    cmp_ = b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": (sep, "X"), "B": 0.5})
    b.out(b.node("GeometryNodeDeleteGeometry", domain="POINT", inputs={"Geometry": (grid, "Mesh"), "Selection": (cmp_, "Result")}))


@case("delete_faces")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 4, "Size Y": 4, "Vertices X": 5, "Vertices Y": 5})
    idx = b.node("GeometryNodeInputIndex")
    mod = b.node("ShaderNodeMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 2})
    b.out(b.node("GeometryNodeDeleteGeometry", domain="FACE", inputs={"Geometry": (grid, "Mesh"), "Selection": (mod, "Value")}))


@case("separate_geometry")
def _(b):
    sphere = b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 16, "Rings": 8})
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    cmp_ = b.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN", inputs={"A": (sep, "Z"), "B": 0.0})
    b.out(b.node("GeometryNodeSeparateGeometry", domain="FACE", inputs={"Geometry": (sphere, "Mesh"), "Selection": (cmp_, "Result")}), "Selection")


@case("extrude_faces")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 3, "Vertices Y": 3})
    b.out(b.node("GeometryNodeExtrudeMesh", mode="FACES", inputs={"Mesh": (grid, "Mesh"), "Offset Scale": 0.5}))


@case("extrude_faces_individual")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 3, "Vertices Y": 3})
    b.out(b.node("GeometryNodeExtrudeMesh", mode="FACES", inputs={"Mesh": (grid, "Mesh"), "Offset Scale": 0.5, "Individual": True}))


@case("extrude_vertices")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 4, "Offset": (1, 0, 0)})
    b.out(b.node("GeometryNodeExtrudeMesh", mode="VERTICES", inputs={"Mesh": (line, "Mesh"), "Offset": (0, 0, 1), "Offset Scale": 1}))


@case("extrude_edges")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 4, "Offset": (1, 0, 0)})
    b.out(b.node("GeometryNodeExtrudeMesh", mode="EDGES", inputs={"Mesh": (line, "Mesh"), "Offset": (0, 0, 1), "Offset Scale": 1}))


@case("subdivide_mesh")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    b.out(b.node("GeometryNodeSubdivideMesh", inputs={"Mesh": (cube, "Mesh"), "Level": 2}))


@case("subdivision_surface")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    b.out(b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (cube, "Mesh"), "Level": 2}))


@case("triangulate")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    b.out(b.node("GeometryNodeTriangulate", inputs={"Mesh": (cube, "Mesh")}))


@case("dual_mesh")
def _(b):
    ico = b.node("GeometryNodeMeshIcoSphere", inputs={"Subdivisions": 1})
    b.out(b.node("GeometryNodeDualMesh", inputs={"Mesh": (ico, "Mesh")}))


@case("flip_faces")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    b.out(b.node("GeometryNodeFlipFaces", inputs={"Mesh": (cube, "Mesh")}))


@case("merge_by_distance")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 1, "Size Y": 1, "Vertices X": 11, "Vertices Y": 11})
    b.out(b.node("GeometryNodeMergeByDistance", inputs={"Geometry": (grid, "Mesh"), "Distance": 0.15}))


@case("split_edges")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    b.out(b.node("GeometryNodeSplitEdges", inputs={"Mesh": (cube, "Mesh")}))


@case("scale_elements")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 3, "Vertices Y": 3})
    b.out(b.node("GeometryNodeScaleElements", domain="FACE", inputs={"Geometry": (grid, "Mesh"), "Scale": 0.5}))


@case("convex_hull")
def _(b):
    sphere = b.node("GeometryNodeMeshUVSphere", inputs={"Segments": 8, "Rings": 5})
    b.out(b.node("GeometryNodeConvexHull", inputs={"Geometry": (sphere, "Mesh")}), "Convex Hull")


@case("mesh_to_points")
def _(b):
    cube = b.node("GeometryNodeMeshCube")
    b.out(b.node("GeometryNodeMeshToPoints", mode="FACES", inputs={"Mesh": (cube, "Mesh")}), "Points")


@case("mesh_to_curve")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Vertices X": 3, "Vertices Y": 3})
    b.out(b.node("GeometryNodeMeshToCurve", inputs={"Mesh": (grid, "Mesh")}), "Curve")


@case("points_node")
def _(b):
    idx = b.node("GeometryNodeInputIndex")
    comb = b.node("ShaderNodeCombineXYZ", inputs={"X": (idx, "Index")})
    b.out(b.node("GeometryNodePoints", inputs={"Count": 5, "Position": (comb, "Vector")}), "Points")


@case("instance_on_points_realized")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 4, "Size Y": 4, "Vertices X": 3, "Vertices Y": 3})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.3, 0.3, 0.3)})
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (grid, "Mesh"), "Instance": (cube, "Mesh"), "Rotation": (0, 0, 0.4), "Scale": (1, 1, 2)})
    b.out(b.node("GeometryNodeRealizeInstances", inputs={"Geometry": (iop, "Instances")}))


@case("instance_on_points")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 4, "Size Y": 4, "Vertices X": 3, "Vertices Y": 3})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.3, 0.3, 0.3)})
    b.out(b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (grid, "Mesh"), "Instance": (cube, "Mesh")}), "Instances")


@case("distribute_random", approx_count=0.2)
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 10, "Size Y": 10, "Vertices X": 14, "Vertices Y": 14})
    b.out(b.node("GeometryNodeDistributePointsOnFaces", distribute_method="RANDOM", inputs={"Mesh": (grid, "Mesh"), "Density": 1.1, "Seed": 11}), "Points")


@case("distribute_on_sphere", approx_count=0.2)
def _(b):
    sphere = b.node("GeometryNodeMeshUVSphere", inputs={"Radius": 2})
    b.out(b.node("GeometryNodeDistributePointsOnFaces", distribute_method="RANDOM", inputs={"Mesh": (sphere, "Mesh"), "Density": 5}), "Points")


@case("capture_and_store", check_attributes=["height"])
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 2, "Size Y": 2, "Vertices X": 5, "Vertices Y": 5})
    idx = b.node("GeometryNodeInputIndex")
    store = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT", inputs={"Geometry": (grid, "Mesh"), "Name": "height", "Value": (idx, "Index")})
    named = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT", inputs={"Name": "height"})
    mul = b.node("ShaderNodeMath", operation="MULTIPLY", inputs={0: (named, "Attribute"), 1: 0.1})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (mul, "Value")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (store, "Geometry"), "Offset": (comb, "Vector")}))


@case("sample_index")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 6, "Offset": (1, 0, 0)})
    pos = b.node("GeometryNodeInputPosition")
    idx = b.node("GeometryNodeInputIndex")
    rev = b.node("ShaderNodeMath", operation="SUBTRACT", inputs={0: 5, 1: (idx, "Index")})
    samp = b.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT", inputs={"Geometry": (line, "Mesh"), "Value": (pos, "Position"), "Index": (rev, "Value")})
    add = b.node("ShaderNodeVectorMath", operation="ADD", inputs={0: (samp, "Value"), 1: (0, 0, 1)})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Position": (add, "Vector")}))


@case("accumulate_field")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 6, "Offset": (1, 0, 0)})
    idx = b.node("GeometryNodeInputIndex")
    acc = b.node("GeometryNodeAccumulateField", data_type="FLOAT", domain="POINT", inputs={"Value": (idx, "Index")})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (acc, "Leading")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": (comb, "Vector")}))


@case("attribute_statistic")
def _(b):
    grid = b.node("GeometryNodeMeshGrid", inputs={"Size X": 3, "Size Y": 2})
    pos = b.node("GeometryNodeInputPosition")
    sep = b.node("ShaderNodeSeparateXYZ", inputs={"Vector": (pos, "Position")})
    stat = b.node("GeometryNodeAttributeStatistic", data_type="FLOAT", domain="POINT", inputs={"Geometry": (grid, "Mesh"), "Attribute": (sep, "X")})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (stat, "Max")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (grid, "Mesh"), "Offset": (comb, "Vector")}))


@case("switch_and_integer_math")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 8, "Offset": (1, 0, 0)})
    idx = b.node("GeometryNodeInputIndex")
    imod = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (idx, "Index"), 1: 3})
    cmp_ = b.node("FunctionNodeCompare", data_type="INT", operation="EQUAL", inputs={"A_INT": (imod, "Value"), "B_INT": 0})
    sw = b.node("GeometryNodeSwitch", input_type="VECTOR", inputs={"Switch": (cmp_, "Result"), "False": (0, 0, 0), "True": (0, 0, 1)})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": (sw, "Output")}))


@case("mix_float")
def _(b):
    line = b.node("GeometryNodeMeshLine", inputs={"Count": 5, "Offset": (1, 0, 0)})
    idx = b.node("GeometryNodeInputIndex")
    div = b.node("ShaderNodeMath", operation="DIVIDE", inputs={0: (idx, "Index"), 1: 4})
    mix = b.node("ShaderNodeMix", data_type="FLOAT", inputs={"Factor_Float": (div, "Value"), "A_Float": 1, "B_Float": 3})
    comb = b.node("ShaderNodeCombineXYZ", inputs={"Z": (mix, "Result_Float")})
    b.out(b.node("GeometryNodeSetPosition", inputs={"Geometry": (line, "Mesh"), "Offset": (comb, "Vector")}))


@case("bounding_box")
def _(b):
    sphere = b.node("GeometryNodeMeshUVSphere", inputs={"Radius": 1.3})
    move = b.node("GeometryNodeTransform", inputs={"Geometry": (sphere, "Mesh"), "Translation": (1, 0, 0.5)})
    b.out(b.node("GeometryNodeBoundBox", inputs={"Geometry": (move, "Geometry")}), "Bounding Box")


@case("nested_group")
def _(b):
    inner = new_case_tree("Inner Offset")
    ib = Builder(inner)
    inner.interface.new_socket("Height", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    comb = ib.node("ShaderNodeCombineXYZ")
    ib.link(ib.input, "Height", comb, "Z")
    setp = ib.node("GeometryNodeSetPosition")
    ib.link(ib.input, "Geometry", setp, "Geometry")
    ib.link(comb, "Vector", setp, "Offset")
    ib.out(setp)

    cube = b.node("GeometryNodeMeshCube")
    group = b.node("GeometryNodeGroup")
    group.node_tree = inner
    b.link(cube, "Mesh", group, "Geometry")
    find_socket(group.inputs, "Height").default_value = 2.5
    b.out(group, "Geometry")


@case("repeat_zone")
def _(b):
    rin = b.nodes.new("GeometryNodeRepeatInput")
    rout = b.nodes.new("GeometryNodeRepeatOutput")
    rin.pair_with_output(rout)
    find_socket(rin.inputs, "Iterations").default_value = 4
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.5, 0.5, 0.5)})
    b.link(cube, "Mesh", rin, "Geometry")
    move = b.node("GeometryNodeTransform", inputs={"Translation": (1, 0, 0)})
    b.link(rin, "Geometry", move, "Geometry")
    join = b.node("GeometryNodeJoinGeometry")
    b.link(move, "Geometry", join, "Geometry")
    b.link(rin, "Geometry", join, "Geometry")
    b.link(join, "Geometry", rout, "Geometry")
    b.out(rout, "Geometry")


@case("scatter_ring_showcase", approx_count=0.25)
def _(b):
    # Mirrors src/engine/sampleGraph.ts.
    ground = b.node("GeometryNodeMeshGrid", inputs={"Size X": 10, "Size Y": 10, "Vertices X": 14, "Vertices Y": 14})
    dist = b.node("GeometryNodeDistributePointsOnFaces", distribute_method="RANDOM", inputs={"Mesh": (ground, "Mesh"), "Density": 1.1, "Seed": 11})
    cube = b.node("GeometryNodeMeshCube", inputs={"Size": (0.22, 0.45, 0.22)})
    rnd = b.node("FunctionNodeRandomValue", data_type="FLOAT", inputs={"Min_001": 0.55, "Max_001": 1.35, "Seed": 91})
    comb = b.node("ShaderNodeCombineXYZ")
    for axis in ("X", "Y", "Z"):
        b.link(rnd, "Value_001", comb, axis)
    iop = b.node("GeometryNodeInstanceOnPoints", inputs={"Points": (dist, "Points"), "Instance": (cube, "Mesh"), "Rotation": (dist, "Rotation"), "Scale": (comb, "Vector")})
    realize = b.node("GeometryNodeRealizeInstances", inputs={"Geometry": (iop, "Instances")})
    circle = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 18, "Radius": 3.9})
    resample = b.node("GeometryNodeResampleCurve", inputs={"Curve": (circle, "Curve"), "Count": 64})
    radius = b.node("GeometryNodeSetCurveRadius", inputs={"Curve": (resample, "Curve"), "Radius": 0.12})
    profile = b.node("GeometryNodeCurvePrimitiveCircle", inputs={"Resolution": 12, "Radius": 0.14})
    c2m = b.node("GeometryNodeCurveToMesh", inputs={"Curve": (radius, "Curve"), "Profile Curve": (profile, "Curve")})
    lift = b.node("GeometryNodeTransform", inputs={"Geometry": (c2m, "Mesh"), "Translation": (0, 0.4, 0)})
    join = b.node("GeometryNodeJoinGeometry")
    b.link(lift, "Geometry", join, "Geometry")
    b.link(realize, "Geometry", join, "Geometry")
    b.out(b.node("GeometryNodeSubdivisionSurface", inputs={"Mesh": (join, "Geometry"), "Level": 1}))


# Extra case modules: every tools/blender/cases_*.py may use `case`, `Builder`,
# `find_socket`, `new_case_tree` from this module (injected as globals).
def _load_case_modules():
    import glob
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    for path in sorted(glob.glob(os.path.join(here, "cases_*.py"))):
        spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
        module = importlib.util.module_from_spec(spec)
        module.case = case
        module.Builder = Builder
        module.find_socket = find_socket
        module.new_case_tree = new_case_tree
        module.math = math
        spec.loader.exec_module(module)


_load_case_modules()


# ---------------------------------------------------------------------------
# Evaluation + summaries
# ---------------------------------------------------------------------------

def _bounds_and_checksum(positions):
    if not positions:
        return {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}, 0.0
    mins = [min(p[axis] for p in positions) for axis in range(3)]
    maxs = [max(p[axis] for p in positions) for axis in range(3)]
    checksum = sum(p[0] + p[1] + p[2] for p in positions)
    return {"min": [round(v, 4) for v in mins], "max": [round(v, 4) for v in maxs]}, round(checksum, 4)


def _attribute_vectors(attributes, name):
    attribute = attributes.get(name)
    if attribute is None:
        return []
    return [tuple(item.vector) for item in attribute.data]


def _attribute_summary(attributes, names):
    """Domain, element count, sum and absolute sum of every component of each named attribute."""
    result = {}
    for name in names:
        attribute = attributes.get(name)
        if attribute is None:
            continue
        total = 0.0
        absolute = 0.0
        for item in attribute.data:
            for key in ("value", "vector", "color"):
                if hasattr(item, key):
                    raw = getattr(item, key)
                    break
            else:
                continue
            values = list(raw) if hasattr(raw, "__len__") and not isinstance(raw, str) else [raw]
            for value in values:
                number = float(value)
                total += number
                absolute += abs(number)
        result[name] = {
            "domain": attribute.domain,
            "count": len(attribute.data),
            "sum": round(total, 4),
            "absSum": round(absolute, 4),
        }
    return result


def summarize_geometry_set(geometry, attribute_names=()):
    summary = _summarize_components(geometry)
    if attribute_names:
        components = {
            "mesh": geometry.mesh,
            "pointcloud": geometry.pointcloud,
            "curves": geometry.curves,
            "instances": geometry.instances_pointcloud(),
        }
        for key, data in components.items():
            if summary.get(key) is not None and data is not None:
                attributes = _attribute_summary(data.attributes, attribute_names)
                if attributes:
                    summary[key]["attributes"] = attributes
    return summary


def _summarize_components(geometry):
    summary = {"mesh": None, "pointcloud": None, "curves": None, "instances": None}

    mesh = geometry.mesh
    if mesh is not None and len(mesh.vertices) > 0:
        positions = [tuple(v.co) for v in mesh.vertices]
        bounds, checksum = _bounds_and_checksum(positions)
        summary["mesh"] = {
            "point": len(mesh.vertices),
            "edge": len(mesh.edges),
            "face": len(mesh.polygons),
            "corner": len(mesh.loops),
            "bounds": bounds,
            "positionChecksum": checksum,
        }

    pointcloud = geometry.pointcloud
    if pointcloud is not None and len(pointcloud.points) > 0:
        positions = _attribute_vectors(pointcloud.attributes, "position")
        bounds, checksum = _bounds_and_checksum(positions)
        summary["pointcloud"] = {"point": len(positions), "bounds": bounds, "positionChecksum": checksum}

    curves = geometry.curves
    if curves is not None and len(curves.points) > 0:
        positions = _attribute_vectors(curves.attributes, "position")
        bounds, checksum = _bounds_and_checksum(positions)
        summary["curves"] = {
            "point": len(curves.points),
            "splines": len(curves.curves),
            "cyclic": [bool(v.value) for v in curves.attributes["cyclic"].data] if "cyclic" in curves.attributes else [False] * len(curves.curves),
            "bounds": bounds,
            "positionChecksum": checksum,
        }

    instances = geometry.instances_pointcloud()
    if instances is not None and len(instances.points) > 0:
        summary["instances"] = {
            "count": len(instances.points),
            "references": len(geometry.instance_references()),
        }

    volume_summary = _summarize_volume(getattr(geometry, "volume", None))
    if volume_summary is not None:
        summary["volume"] = volume_summary

    return summary


def _summarize_volume(volume):
    """Per-grid summary of a volume component (read back through the bundled openvdb module)."""
    if volume is None or len(volume.grids) == 0:
        return None
    import tempfile
    import openvdb

    path = os.path.join(tempfile.gettempdir(), f"parity_volume_{os.getpid()}.vdb")
    volume.grids.save(path)
    vdb_grids = openvdb.readAll(path)[0]
    try:
        os.remove(path)
    except OSError:
        pass
    grids = []
    for grid in vdb_grids:
        total = 0.0
        absolute = 0.0
        active = 0
        for item in grid.citerOnValues():
            value = item.value
            components = value if isinstance(value, tuple) else (float(value),)
            for component in components:
                total += float(component) * item.count
                absolute += abs(float(component)) * item.count
            active += item.count
        background = grid.background
        bbox = grid.evalActiveVoxelBoundingBox() if active > 0 else None
        bounds = None
        if bbox is not None:
            corners = [
                grid.transform.indexToWorld((x, y, z))
                for x in (bbox[0][0], bbox[1][0])
                for y in (bbox[0][1], bbox[1][1])
                for z in (bbox[0][2], bbox[1][2])
            ]
            bounds = {
                "min": [round(min(c[axis] for c in corners), 5) for axis in range(3)],
                "max": [round(max(c[axis] for c in corners), 5) for axis in range(3)],
            }
        grids.append({
            "name": grid.name,
            "type": grid.valueTypeName,
            "class": str(grid.gridClass),
            "background": list(background) if isinstance(background, tuple) else float(background),
            "activeVoxels": active,
            "sum": round(total, 4),
            "absSum": round(absolute, 4),
            "bounds": bounds,
            "voxelSize": [round(v, 6) for v in grid.transform.voxelSize()],
        })
    return {"grids": grids}


def run_case(name, fn, meta, output_dir):
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for group in list(bpy.data.node_groups):
        bpy.data.node_groups.remove(group)

    mesh = bpy.data.meshes.new(f"{name}_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    tree = new_case_tree(name)
    modifier = obj.modifiers.new("GeometryNodes", "NODES")
    modifier.node_group = tree
    fn(Builder(tree))
    # Inputs added while building were created on the modifier with zero values; reset them
    # to the group defaults so a case evaluates with the defaults it declares.
    for item in tree.interface.items_tree:
        if getattr(item, "item_type", "") == "SOCKET" and item.in_out == "INPUT" and hasattr(item, "default_value"):
            if item.identifier in modifier.keys():
                try:
                    modifier[item.identifier] = item.default_value
                except (TypeError, ValueError):
                    pass

    depsgraph = bpy.context.evaluated_depsgraph_get()
    depsgraph.update()
    evaluated = obj.evaluated_get(depsgraph)
    # Cases opt into attribute comparison with case(..., check_attributes=["name", ...]).
    summary = summarize_geometry_set(evaluated.evaluated_geometry(), meta.get("check_attributes", ()))

    document = {
        "name": name,
        "blender_version": bpy.app.version_string,
        "tolerance": {key: value for key, value in meta.items()},
        "trees": collect_groups(tree),
        "expected": summary,
    }
    path = os.path.join(output_dir, f"{name}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
    print(f"[parity] wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--only", default=None)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    os.makedirs(args.output, exist_ok=True)

    failures = 0
    for name, (fn, meta) in CASES.items():
        if args.only and args.only not in name:
            continue
        try:
            run_case(name, fn, meta, args.output)
        except Exception as error:  # keep going so one broken case doesn't block the rest
            failures += 1
            print(f"[parity] FAILED {name}: {error!r}")
    print(f"[parity] done, {failures} failures")


main()
