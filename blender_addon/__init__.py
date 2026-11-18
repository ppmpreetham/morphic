# Morphic Exporter: send an object's Geometry Nodes setup to Morphic.
#
# Adds a "Morphic" tab to the Geometry Node Editor sidebar (N) and File > Export >
# Morphic Geometry Nodes (.json). The exported file can be dropped onto Morphic.
#
# The serialization code (gn_payload, gn_serialize, gn_scene) is shared with
# tools/blender/ and copied into the package by tools/build-addon.mjs.

import json

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy_extras.io_utils import ExportHelper

from .gn_payload import build_payload, find_nodes_modifier


def _target_object(context):
    obj = context.object
    if obj is not None and find_nodes_modifier(obj) is not None:
        return obj
    return None


def _document(context, include_scene):
    obj = _target_object(context)
    if obj is None:
        raise ValueError("Select an object with a Geometry Nodes modifier")
    return obj, build_payload(obj, include_scene=include_scene)


class MORPHIC_OT_export(bpy.types.Operator, ExportHelper):
    """Save the active object's Geometry Nodes setup as a file Morphic can open"""

    bl_idname = "morphic.export"
    bl_label = "Export to Morphic"
    bl_options = {"REGISTER"}

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    include_scene: BoolProperty(
        name="Include Scene Data",
        description="Also export the object's mesh, other objects, cameras and collections "
        "so Object Info, Collection Info and similar nodes work in Morphic",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        return _target_object(context) is not None

    def invoke(self, context, event):
        obj = _target_object(context)
        if obj is not None:
            self.filepath = bpy.path.clean_name(obj.name) + self.filename_ext
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        try:
            obj, document = _document(context, self.include_scene)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        with open(self.filepath, "w", encoding="utf-8") as handle:
            json.dump(document, handle)
        self.report({"INFO"}, f'Exported "{obj.name}" for Morphic')
        return {"FINISHED"}


class MORPHIC_OT_copy(bpy.types.Operator):
    """Copy the active object's Geometry Nodes setup to the clipboard, to paste into Morphic's JSON panel"""

    bl_idname = "morphic.copy"
    bl_label = "Copy for Morphic"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return _target_object(context) is not None

    def execute(self, context):
        try:
            obj, document = _document(context, True)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        context.window_manager.clipboard = json.dumps(document)
        self.report({"INFO"}, f'Copied "{obj.name}" for Morphic')
        return {"FINISHED"}


class MORPHIC_OT_open(bpy.types.Operator):
    """Open Morphic in the web browser"""

    bl_idname = "morphic.open"
    bl_label = "Open Morphic"

    def execute(self, context):
        preferences = context.preferences.addons[__package__].preferences
        bpy.ops.wm.url_open(url=preferences.morphic_url)
        return {"FINISHED"}


class MorphicPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    morphic_url: StringProperty(
        name="Morphic URL",
        description="Where Morphic runs. 'bun run dev' serves it at http://localhost:5173",
        default="http://localhost:5173",
    )

    def draw(self, context):
        self.layout.prop(self, "morphic_url")


class MORPHIC_PT_panel(bpy.types.Panel):
    bl_label = "Morphic"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Morphic"

    @classmethod
    def poll(cls, context):
        return getattr(context.space_data, "tree_type", "") == "GeometryNodeTree"

    def draw(self, context):
        layout = self.layout
        obj = _target_object(context)
        if obj is None:
            layout.label(text="Select an object with a", icon="INFO")
            layout.label(text="Geometry Nodes modifier")
        else:
            modifier = find_nodes_modifier(obj)
            box = layout.box()
            box.label(text=obj.name, icon="OBJECT_DATA")
            box.label(text=modifier.node_group.name, icon="GEOMETRY_NODES")

        column = layout.column(align=True)
        column.scale_y = 1.3
        column.operator(MORPHIC_OT_export.bl_idname, icon="EXPORT")
        column.operator(MORPHIC_OT_copy.bl_idname, icon="COPYDOWN")
        layout.operator(MORPHIC_OT_open.bl_idname, icon="URL")
        layout.label(text="Drop the file onto Morphic to view it.")


def _menu_export(self, context):
    self.layout.operator(MORPHIC_OT_export.bl_idname, text="Morphic Geometry Nodes (.json)")


CLASSES = (
    MorphicPreferences,
    MORPHIC_OT_export,
    MORPHIC_OT_copy,
    MORPHIC_OT_open,
    MORPHIC_PT_panel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_export.append(_menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(_menu_export)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
