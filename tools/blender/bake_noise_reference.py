# Bake reference values for src/engine/blender/noise.ts from a real Blender build.
#
# Usage (from repo root):
#   "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe" --background --factory-startup \
#       --python tools/blender/bake_noise_reference.py -- --output tests/fixtures/noise_reference.json
#
# Builds Geometry Nodes trees that evaluate Noise Texture / White Noise Texture / Random Value
# fields on a vertex-only mesh (one point per sample position, plus a per-point "w" attribute and
# an "myid" int attribute), stores each result with Store Named Attribute, evaluates through the
# depsgraph and dumps inputs + outputs. Also bakes Distribute Points on Faces (RANDOM) output
# positions / ids for a few meshes, densities and seeds.

import argparse
import json
import math
import random
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
parser = argparse.ArgumentParser()
parser.add_argument("--output", default="tests/fixtures/noise_reference.json")
args = parser.parse_args(argv)

# --------------------------------------------------------------------------------------------
# Sample points
# --------------------------------------------------------------------------------------------

rnd = random.Random(1234)
points = [
    (0.0, 0.0, 0.0),
    (1.0, 1.0, 1.0),
    (0.5, -0.5, 0.25),
    (-1.0, 2.0, -3.0),
    (1234.567, -89.1, 0.001),
    (2.5e6, -1.5e6, 3.0e5),
    (-1.2e6, 7.0e5, -2.0e6),
    (0.999999, 1e-7, -1e-7),
    (17.25, -42.125, 99.5),
]
while len(points) < 48:
    points.append(tuple(rnd.uniform(-4.0, 4.0) for _ in range(3)))
ws = [rnd.uniform(-5.0, 5.0) for _ in points]
ws[0] = 0.0
ws[5] = 1.3e6
myids = [rnd.randint(-100000, 100000) for _ in points]


def new_mesh_object(name, verts, faces=()):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(list(verts), [], list(faces))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def inp(node, identifier):
    for s in node.inputs:
        if s.identifier == identifier:
            return s
    raise KeyError(identifier)


def new_tree(name):
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = tree.nodes.new("NodeGroupInput")
    gout = tree.nodes.new("NodeGroupOutput")
    return tree, gin, gout


class Chain:
    """Chain of Store Named Attribute nodes between group input and output."""

    def __init__(self, tree, gin, gout):
        self.tree = tree
        self.last = gin.outputs[0]
        self.gout = gout

    def store(self, name, data_type, socket):
        node = self.tree.nodes.new("GeometryNodeStoreNamedAttribute")
        node.data_type = data_type
        node.domain = "POINT"
        node.inputs["Name"].default_value = name
        self.tree.links.new(self.last, node.inputs["Geometry"])
        self.tree.links.new(socket, node.inputs["Value"])
        self.last = node.outputs["Geometry"]

    def finish(self):
        self.tree.links.new(self.last, self.gout.inputs[0])


obj = new_mesh_object("NoisePoints", points)
mesh = obj.data
attr_w = mesh.attributes.new("w", "FLOAT", "POINT")
attr_w.data.foreach_set("value", ws)
attr_id = mesh.attributes.new("myid", "INT", "POINT")
attr_id.data.foreach_set("value", myids)

tree, gin, gout = new_tree("NoiseRef")
chain = Chain(tree, gin, gout)
pos_node = tree.nodes.new("GeometryNodeInputPosition")
w_node = tree.nodes.new("GeometryNodeInputNamedAttribute")
w_node.data_type = "FLOAT"
w_node.inputs["Name"].default_value = "w"
id_node = tree.nodes.new("GeometryNodeInputNamedAttribute")
id_node.data_type = "INT"
id_node.inputs["Name"].default_value = "myid"

# --------------------------------------------------------------------------------------------
# Noise texture cases
# --------------------------------------------------------------------------------------------

noise_cases = []
types = ["FBM", "MULTIFRACTAL", "HYBRID_MULTIFRACTAL", "HETERO_TERRAIN", "RIDGED_MULTIFRACTAL"]
dims = ["1D", "2D", "3D", "4D"]
base = dict(scale=5.0, detail=2.0, roughness=0.5, lacunarity=2.0, offset=0.0, gain=1.0, distortion=0.0)
for dim in dims:
    for t in types:
        noise_cases.append(dict(base, dimensions=dim, type=t, normalize=True))
        noise_cases.append(
            dict(
                dimensions=dim,
                type=t,
                normalize=False,
                scale=1.7,
                detail=3.4,
                roughness=0.62,
                lacunarity=2.3,
                offset=0.8,
                gain=1.4,
                distortion=0.35,
            )
        )
# A few extra combos.
noise_cases.append(dict(base, dimensions="3D", type="FBM", normalize=True, detail=0.0, scale=0.37))
noise_cases.append(dict(base, dimensions="3D", type="FBM", normalize=True, detail=15.0, roughness=0.9))
noise_cases.append(dict(base, dimensions="3D", type="FBM", normalize=False, detail=20.0, roughness=-1.0, distortion=2.5))
noise_cases.append(dict(base, dimensions="4D", type="FBM", normalize=True, detail=7.75, lacunarity=1.5, distortion=-1.25))
noise_cases.append(dict(base, dimensions="2D", type="RIDGED_MULTIFRACTAL", normalize=False, detail=5.5, offset=1.0, gain=2.0))
noise_cases.append(dict(base, dimensions="1D", type="HYBRID_MULTIFRACTAL", normalize=False, detail=6.3, offset=0.2, gain=3.0))

for i, case in enumerate(noise_cases):
    node = tree.nodes.new("ShaderNodeTexNoise")
    node.noise_dimensions = case["dimensions"]
    node.noise_type = case["type"]
    node.normalize = case["normalize"]
    for key, sock in [
        ("scale", "Scale"),
        ("detail", "Detail"),
        ("roughness", "Roughness"),
        ("lacunarity", "Lacunarity"),
        ("offset", "Offset"),
        ("gain", "Gain"),
        ("distortion", "Distortion"),
    ]:
        for s in node.inputs:
            if s.identifier == sock:
                s.default_value = case[key]
    tree.links.new(pos_node.outputs[0], inp(node, "Vector"))
    tree.links.new(w_node.outputs[0], inp(node, "W"))
    chain.store(f"nf_{i}", "FLOAT", node.outputs["Fac"])
    chain.store(f"nc_{i}", "FLOAT_VECTOR", node.outputs["Color"])

# --------------------------------------------------------------------------------------------
# White noise cases
# --------------------------------------------------------------------------------------------

for dim in dims:
    node = tree.nodes.new("ShaderNodeTexWhiteNoise")
    node.noise_dimensions = dim
    tree.links.new(pos_node.outputs[0], inp(node, "Vector"))
    tree.links.new(w_node.outputs[0], inp(node, "W"))
    chain.store(f"wv_{dim}", "FLOAT", node.outputs["Value"])
    chain.store(f"wc_{dim}", "FLOAT_VECTOR", node.outputs["Color"])

# --------------------------------------------------------------------------------------------
# Random value cases
# --------------------------------------------------------------------------------------------

random_cases = [
    dict(data_type="FLOAT", min=0.0, max=1.0, seed=0, use_id=False),
    dict(data_type="FLOAT", min=-3.5, max=7.25, seed=42, use_id=False),
    dict(data_type="FLOAT", min=2.0, max=-1.0, seed=-17, use_id=True),
    dict(data_type="INT", min=0, max=100, seed=0, use_id=False),
    dict(data_type="INT", min=-50, max=50, seed=9, use_id=True),
    dict(data_type="INT", min=10, max=-10, seed=3, use_id=False),
    dict(data_type="INT", min=-100000, max=100000, seed=-9999, use_id=False),
    dict(data_type="FLOAT_VECTOR", min=[0.0, 0.0, 0.0], max=[1.0, 1.0, 1.0], seed=0, use_id=False),
    dict(data_type="FLOAT_VECTOR", min=[-1.0, 2.0, -5.0], max=[1.0, -2.0, 5.0], seed=1234, use_id=True),
    dict(data_type="BOOLEAN", probability=0.5, seed=0, use_id=False),
    dict(data_type="BOOLEAN", probability=0.2, seed=77, use_id=True),
]
store_types = {"FLOAT": "FLOAT", "INT": "INT", "FLOAT_VECTOR": "FLOAT_VECTOR", "BOOLEAN": "BOOLEAN"}
out_index = {"FLOAT_VECTOR": 0, "FLOAT": 1, "INT": 2, "BOOLEAN": 3}
min_index = {"FLOAT_VECTOR": 0, "FLOAT": 2, "INT": 4}
for i, case in enumerate(random_cases):
    node = tree.nodes.new("FunctionNodeRandomValue")
    node.data_type = case["data_type"]
    if case["data_type"] == "BOOLEAN":
        node.inputs[6].default_value = case["probability"]
    else:
        mi = min_index[case["data_type"]]
        node.inputs[mi].default_value = case["min"]
        node.inputs[mi + 1].default_value = case["max"]
    node.inputs["Seed"].default_value = case["seed"]
    if case["use_id"]:
        tree.links.new(id_node.outputs[0], node.inputs["ID"])
    chain.store(f"rv_{i}", store_types[case["data_type"]], node.outputs[out_index[case["data_type"]]])

chain.finish()
mod = obj.modifiers.new("GN", "NODES")
mod.node_group = tree

# --------------------------------------------------------------------------------------------
# Distribute points on faces cases
# --------------------------------------------------------------------------------------------


def grid_mesh(nx, ny, size_x, size_y):
    verts, faces = [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x = -size_x / 2 + size_x * i / nx
            y = -size_y / 2 + size_y * j / ny
            z = 0.15 * math.sin(2.1 * x) * math.cos(1.3 * y)
            verts.append((x, y, z))
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
    return verts, faces


grid_verts, grid_faces = grid_mesh(4, 3, 2.0, 1.5)
tri_verts = [
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (1.3, 1.1, 0.4),
    (2.5, -0.2, 0.1),
    (3.0, 1.0, -0.3),
    # Dart-shaped (concave) quad whose reflex corner is corner 1, so the 0-2 diagonal lies
    # outside the face and tessellation flips to the 1-3 diagonal.
    (-1.0, 1.0, 0.0),
    (-2.5, 0.5, 0.0),
    (-2.0, 2.0, 0.0),
    (-3.0, 0.0, 0.0),
]
tri_faces = [(0, 1, 2), (1, 3, 2), (1, 4, 5, 3), (6, 7, 8, 9)]

distribute_meshes = {
    "grid": (grid_verts, grid_faces),
    "tris": (tri_verts, tri_faces),
}
distribute_cases = []
for mesh_name in distribute_meshes:
    for density, seed in [(10.0, 0), (37.5, 7), (100.0, -3), (3.3, 123456)]:
        distribute_cases.append(dict(mesh=mesh_name, density=density, seed=seed, density_field=None))
    # Per-vertex density field: density = (x + 2) * 8
    distribute_cases.append(dict(mesh=mesh_name, density=None, seed=5, density_field="(x+2)*8"))

distribute_objects = []
for ci, case in enumerate(distribute_cases):
    verts, faces = distribute_meshes[case["mesh"]]
    dobj = new_mesh_object(f"Dist_{ci}", verts, faces)
    dtree, dgin, dgout = new_tree(f"DistTree_{ci}")
    dist = dtree.nodes.new("GeometryNodeDistributePointsOnFaces")
    dist.distribute_method = "RANDOM"
    dist.inputs["Seed"].default_value = case["seed"]
    if case["density_field"]:
        p = dtree.nodes.new("GeometryNodeInputPosition")
        sep = dtree.nodes.new("ShaderNodeSeparateXYZ")
        add = dtree.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        add.inputs[1].default_value = 2.0
        mul = dtree.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = 8.0
        dtree.links.new(p.outputs[0], sep.inputs[0])
        dtree.links.new(sep.outputs[0], add.inputs[0])
        dtree.links.new(add.outputs[0], mul.inputs[0])
        dtree.links.new(mul.outputs[0], dist.inputs["Density"])
    else:
        dist.inputs["Density"].default_value = case["density"]
    dtree.links.new(dgin.outputs[0], dist.inputs["Mesh"])
    dtree.links.new(dist.outputs["Points"], dgout.inputs[0])
    dmod = dobj.modifiers.new("GN", "NODES")
    dmod.node_group = dtree
    distribute_objects.append(dobj)

# --------------------------------------------------------------------------------------------
# Evaluate
# --------------------------------------------------------------------------------------------

depsgraph = bpy.context.evaluated_depsgraph_get()


def read_attr(attributes, name):
    attr = attributes[name]
    out = []
    for item in attr.data:
        if attr.data_type in ("FLOAT_VECTOR",):
            out.append([float(v) for v in item.vector])
        elif attr.data_type == "FLOAT_COLOR":
            out.append([float(v) for v in item.color])
        elif attr.data_type == "BOOLEAN":
            out.append(bool(item.value))
        elif attr.data_type == "INT":
            out.append(int(item.value))
        else:
            out.append(float(item.value))
    return out


eval_obj = obj.evaluated_get(depsgraph)
eval_mesh = eval_obj.data
attrs = eval_mesh.attributes
# Read back the float32 positions as Blender stores them.
positions = read_attr(attrs, "position")
w_values = read_attr(attrs, "w")
id_values = read_attr(attrs, "myid")

result = {
    "blender_version": bpy.app.version_string,
    "points": positions,
    "w": w_values,
    "myid": id_values,
    "noise": [],
    "white_noise": [],
    "random_value": [],
    "distribute": [],
}
for i, case in enumerate(noise_cases):
    result["noise"].append(dict(case, fac=read_attr(attrs, f"nf_{i}"), color=read_attr(attrs, f"nc_{i}")))
for dim in dims:
    result["white_noise"].append(
        dict(dimensions=dim, value=read_attr(attrs, f"wv_{dim}"), color=read_attr(attrs, f"wc_{dim}"))
    )
for i, case in enumerate(random_cases):
    result["random_value"].append(dict(case, value=read_attr(attrs, f"rv_{i}")))

for ci, (case, dobj) in enumerate(zip(distribute_cases, distribute_objects)):
    ev = dobj.evaluated_get(depsgraph)
    geom = ev.evaluated_geometry()
    pc = geom.pointcloud
    src = dobj.data
    entry = dict(case)
    entry["verts"] = [list(v.co) for v in src.vertices]
    entry["faces"] = [list(p.vertices) for p in src.polygons]
    if pc is None:
        entry["positions"] = []
        entry["ids"] = []
    else:
        entry["positions"] = read_attr(pc.attributes, "position")
        entry["ids"] = read_attr(pc.attributes, "id")
    result["distribute"].append(entry)

with open(args.output, "w") as f:
    json.dump(result, f)
print("wrote", args.output, "noise cases", len(noise_cases), "distribute cases", len(distribute_cases))
for e in result["distribute"]:
    print(e["mesh"], e["density"], e["seed"], len(e["positions"]))
