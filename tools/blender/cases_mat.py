# Material input cases (prefix "mat_"). Loaded by generate_parity_goldens.py, which injects
# `case`, `Builder`, `find_socket`, `new_case_tree` and `math`.
import bpy


def _material(name):
    return bpy.data.materials.get(name) or bpy.data.materials.new(name)


@case("mat_input_material_set", check_attributes=["material_index"])  # noqa: F821
def _(b):
    red = _material("Red")
    blue = _material("Blue")
    cube = b.node("GeometryNodeMeshCube")
    first = b.node("GeometryNodeInputMaterial")
    first.material = red
    second = b.node("GeometryNodeInputMaterial")
    second.material = blue
    index = b.node("GeometryNodeInputIndex")
    modulo = b.node("FunctionNodeIntegerMath", operation="MODULO", inputs={0: (index, "Index"), 1: 2})
    set_all = b.node("GeometryNodeSetMaterial", inputs={"Geometry": (cube, "Mesh"), "Material": (first, "Material")})
    set_odd = b.node(
        "GeometryNodeSetMaterial",
        inputs={"Geometry": (set_all, "Geometry"), "Selection": (modulo, "Value"), "Material": (second, "Material")},
    )
    b.out(set_odd)
