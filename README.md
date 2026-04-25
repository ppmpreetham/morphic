# Your Cool Name

A clean-room web runtime for Blender Geometry Nodes built with React, Three Fiber, Three.js TSL, and TypeGPU. The current goal is to accept exported Geometry Node trees, evaluate them in a Blender-like dependency order, preserve domain-aware geometry state, and preview the result in a live browser workbench.

This repository also includes:

- Blender source under `blender/` for behavior reference.
- A separate `threegn/` project for inspiration only. Its EPL-2.0 code is not copied into the runtime.
- A Blender exporter under `tools/blender/export_geometry_nodes.py`.

## Reality Check

This project is no longer the stock Vite template. It now has a working procedural runtime, nested group execution, live scene inputs, a JSON editor/importer, and a growing node library.

It is still not full Blender parity. Some nodes are implemented as practical web-runtime equivalents, not exact Blender solver ports. The biggest remaining gaps are listed explicitly below.

## Done

- [x] Dependency graph execution
- [x] Nested group execution across imported node trees
- [x] Group Input geometry passthrough
- [x] Group Input field/value passthrough for nested groups
- [x] GeoState domain buffers for point/edge/face/corner/instance
- [x] Selection mask packing
- [x] Implicit Blender-style float/vector/bool coercions
- [x] Live JSON editor and file upload
- [x] Live Scene Time input from canvas
- [x] Live Active Camera input from canvas
- [x] Live Mouse Position and Mouse Ray inputs from canvas
- [x] Viewport transform input from canvas
- [x] Double-sided preview material to avoid face culling artifacts
- [x] Math node runtime
- [x] Vector Math node runtime
- [x] Map Range node runtime
- [x] Compare node runtime
- [x] Boolean Math node runtime
- [x] Mix node runtime
- [x] Switch node runtime
- [x] Random Value node runtime
- [x] Named Attribute input
- [x] Capture Attribute
- [x] Store Named Attribute
- [x] Transfer Attribute
- [x] Position input
- [x] Normal input
- [x] Radius input
- [x] Index input
- [x] ID input
- [x] Edge Smooth input
- [x] Face Smooth input
- [x] Face Planar input
- [x] Spline Parameter input
- [x] Spline Resolution input
- [x] Spline Cyclic input
- [x] Curve Handle Positions input
- [x] Scene Time input
- [x] Active Camera input
- [x] Self Object input
- [x] Is Viewport input
- [x] Mouse Position input
- [x] Mouse Raycast input
- [x] Viewport Transform input
- [x] Object Info
- [x] Collection Info
- [x] Index Switch
- [x] Points
- [x] Geometry to Instance
- [x] Instances to Points
- [x] Instance on Points
- [x] Realize Instances
- [x] Join Geometry
- [x] Separate Geometry
- [x] Delete Geometry
- [x] Set Position
- [x] Set Point Radius
- [x] Set ID
- [x] Set Material
- [x] Transform Geometry
- [x] Mesh Boolean
- [x] Extrude Mesh
- [x] Subdivision Surface
- [x] Bounding Box
- [x] Raycast
- [x] Geometry Proximity
- [x] Mesh Primitive Cube
- [x] Mesh Primitive Grid
- [x] Mesh Primitive UV Sphere
- [x] Mesh Primitive Cylinder
- [x] Mesh Primitive Cone
- [x] Mesh Primitive Ico Sphere
- [x] Curve Primitive Line
- [x] Curve Primitive Circle
- [x] Curve Primitive Quadrilateral
- [x] Curve to Mesh
- [x] Mesh to Curve
- [x] Resample Curve
- [x] Trim Curve
- [x] Set Curve Radius
- [x] Set Curve Tilt
- [x] Set Spline Resolution
- [x] Reverse Curve
- [x] Fill Curve
- [x] Mesh to SDF Grid
- [x] SDF Grid Boolean
- [x] SDF Grid Fillet
- [x] Grid to Mesh

## Still Pending At The System Level

- [ ] Exact 1:1 parity for every implemented node against Blender C++ behavior
- [ ] Full GPU execution for heavy geometry operators instead of CPU clean-room fallbacks plus TypeGPU upload
- [ ] Full root-level Group Input UI for arbitrary exported modifier parameters
- [ ] Full RGBA, rotation, matrix, string, material, collection, image, and menu socket propagation through every node path
- [ ] Blender-matching domain interpolation for every attribute/field transfer edge case
- [ ] Image Texture parity for interpolation, extension, color space, and sampling details
- [ ] Simulation zones, repeat zones, bake zones, and persistent frame-to-frame state
- [ ] Tool nodes and editor-only Blender tool context behavior
- [ ] Bundle/list/grid families from newer Blender node systems
- [ ] Exhaustive test corpus against Blender exports for numeric parity

## Notes On Approximate Implementations

- `Mesh Boolean`, `Extrude Mesh`, `Subdivision Surface`, and the current SDF bridge are working runtime equivalents, not guaranteed exact Blender solver parity.
- Nested group execution works for the current runtime value families that the evaluator understands: geometry, float/bool/vector fields, scene objects, matrices, and SDF grids.
- The preview is intentionally double-sided so generated faces do not disappear from backface culling while the runtime is still stabilizing.

## Blender Exporter

Run the exporter from Blender with:

```bash
blender --background my_scene.blend --python tools/blender/export_geometry_nodes.py -- --output //geometry-node-groups.json
```

The exporter now serializes:

- Node groups
- Nodes
- Socket defaults
- Socket links
- Display metadata
- Node mode/operation flags
- Nested group references via `node_tree`

## Pending Blender Geometry Source Inventory

The following source-backed geometry node features are still pending or not yet matched 1:1 in this runtime. This list is derived from `blender/source/blender/nodes/geometry/nodes/node_geo_*.cc`.

- [ ] node_geo_accumulate_field.cc
- [ ] node_geo_attribute_domain_size.cc
- [ ] node_geo_attribute_statistic.cc
- [ ] node_geo_bake.cc
- [ ] node_geo_blur_attribute.cc
- [ ] node_geo_bone_info.cc
- [ ] node_geo_camera_info.cc
- [ ] node_geo_closure.cc
- [ ] node_geo_collection_children.cc
- [ ] node_geo_combine_bundle.cc
- [ ] node_geo_common.cc
- [ ] node_geo_convex_hull.cc
- [ ] node_geo_cube_grid_topology.cc
- [ ] node_geo_curve_endpoint_selection.cc
- [ ] node_geo_curve_fillet.cc
- [ ] node_geo_curve_handle_type_selection.cc
- [ ] node_geo_curve_length.cc
- [ ] node_geo_curve_primitive_arc.cc
- [ ] node_geo_curve_primitive_bezier_segment.cc
- [ ] node_geo_curve_primitive_quadratic_bezier.cc
- [ ] node_geo_curve_primitive_spiral.cc
- [ ] node_geo_curve_primitive_star.cc
- [ ] node_geo_curve_sample.cc
- [ ] node_geo_curve_set_handle_type.cc
- [ ] node_geo_curve_spline_type.cc
- [ ] node_geo_curve_subdivide.cc
- [ ] node_geo_curve_to_points.cc
- [ ] node_geo_curve_topology_curve_of_point.cc
- [ ] node_geo_curve_topology_points_of_curve.cc
- [ ] node_geo_curves_to_grease_pencil.cc
- [ ] node_geo_deform_curves_on_surface.cc
- [ ] node_geo_distribute_points_in_grid.cc
- [ ] node_geo_distribute_points_in_volume.cc
- [ ] node_geo_dual_mesh.cc
- [ ] node_geo_duplicate_elements.cc
- [ ] node_geo_edge_paths_to_curves.cc
- [ ] node_geo_edge_paths_to_selection.cc
- [ ] node_geo_edge_split.cc
- [ ] node_geo_edges_to_face_groups.cc
- [ ] node_geo_enable_output.cc
- [ ] node_geo_evaluate_at_index.cc
- [ ] node_geo_evaluate_closure.cc
- [ ] node_geo_evaluate_on_domain.cc
- [ ] node_geo_field_average.cc
- [ ] node_geo_field_min_and_max.cc
- [ ] node_geo_field_to_grid.cc
- [ ] node_geo_field_to_list.cc
- [ ] node_geo_field_variance.cc
- [ ] node_geo_flip_faces.cc
- [ ] node_geo_foreach_geometry_element.cc
- [ ] node_geo_get_bundle_item.cc
- [ ] node_geo_get_geometry_bundle.cc
- [ ] node_geo_get_named_grid.cc
- [ ] node_geo_gizmo_dial.cc
- [ ] node_geo_gizmo_linear.cc
- [ ] node_geo_gizmo_transform.cc
- [ ] node_geo_grease_pencil_to_curves.cc
- [ ] node_geo_grid_advect.cc
- [ ] node_geo_grid_clip.cc
- [ ] node_geo_grid_curl.cc
- [ ] node_geo_grid_dilate_erode.cc
- [ ] node_geo_grid_divergence.cc
- [ ] node_geo_grid_gradient.cc
- [ ] node_geo_grid_info.cc
- [ ] node_geo_grid_laplacian.cc
- [ ] node_geo_grid_mean.cc
- [ ] node_geo_grid_median.cc
- [ ] node_geo_grid_prune.cc
- [ ] node_geo_grid_to_points.cc
- [ ] node_geo_grid_voxelize.cc
- [ ] node_geo_image.cc
- [ ] node_geo_image_info.cc
- [ ] node_geo_image_texture.cc
- [ ] node_geo_import_csv.cc
- [ ] node_geo_import_obj.cc
- [ ] node_geo_import_ply.cc
- [ ] node_geo_import_stl.cc
- [ ] node_geo_import_text.cc
- [ ] node_geo_import_vdb.cc
- [ ] node_geo_index_of_nearest.cc
- [ ] node_geo_input_collection.cc
- [ ] node_geo_input_font.cc
- [ ] node_geo_input_instance_bounds.cc
- [ ] node_geo_input_instance_rotation.cc
- [ ] node_geo_input_instance_scale.cc
- [ ] node_geo_input_instance_transform.cc
- [ ] node_geo_input_material.cc
- [ ] node_geo_input_material_index.cc
- [ ] node_geo_input_mesh_edge_angle.cc
- [ ] node_geo_input_mesh_edge_neighbors.cc
- [ ] node_geo_input_mesh_edge_vertices.cc
- [ ] node_geo_input_mesh_face_area.cc
- [ ] node_geo_input_mesh_face_neighbors.cc
- [ ] node_geo_input_mesh_island.cc
- [ ] node_geo_input_mesh_vertex_neighbors.cc
- [ ] node_geo_input_named_layer_selection.cc
- [ ] node_geo_input_object.cc
- [ ] node_geo_input_shortest_edge_paths.cc
- [ ] node_geo_input_spline_length.cc
- [ ] node_geo_input_voxel_index.cc
- [ ] node_geo_interpolate_curves.cc
- [ ] node_geo_join_bundle.cc
- [ ] node_geo_list_get_item.cc
- [ ] node_geo_list_length.cc
- [ ] node_geo_material_replace.cc
- [ ] node_geo_material_selection.cc
- [ ] node_geo_menu_switch.cc
- [ ] node_geo_merge_by_distance.cc
- [ ] node_geo_merge_layers.cc
- [ ] node_geo_mesh_face_group_boundaries.cc
- [ ] node_geo_mesh_primitive_circle.cc
- [ ] node_geo_mesh_primitive_line.cc
- [ ] node_geo_mesh_subdivide.cc
- [ ] node_geo_mesh_to_density_grid.cc
- [ ] node_geo_mesh_to_points.cc
- [ ] node_geo_mesh_to_volume.cc
- [ ] node_geo_mesh_topology_corners_of_edge.cc
- [ ] node_geo_mesh_topology_corners_of_face.cc
- [ ] node_geo_mesh_topology_corners_of_vertex.cc
- [ ] node_geo_mesh_topology_edges_of_corner.cc
- [ ] node_geo_mesh_topology_edges_of_vertex.cc
- [ ] node_geo_mesh_topology_face_of_corner.cc
- [ ] node_geo_mesh_topology_offset_corner_in_face.cc
- [ ] node_geo_mesh_topology_vertex_of_corner.cc
- [ ] node_geo_offset_point_in_curve.cc
- [ ] node_geo_points_to_curves.cc
- [ ] node_geo_points_to_sdf_grid.cc
- [ ] node_geo_points_to_vertices.cc
- [ ] node_geo_points_to_volume.cc
- [ ] node_geo_remove_attribute.cc
- [ ] node_geo_rename_attribute.cc
- [ ] node_geo_repeat.cc
- [ ] node_geo_rotate_instances.cc
- [ ] node_geo_sample_grid.cc
- [ ] node_geo_sample_grid_index.cc
- [ ] node_geo_sample_index.cc
- [ ] node_geo_sample_nearest.cc
- [ ] node_geo_sample_nearest_surface.cc
- [ ] node_geo_sample_sound_frequencies.cc
- [ ] node_geo_sample_uv_surface.cc
- [ ] node_geo_scale_elements.cc
- [ ] node_geo_scale_instances.cc
- [ ] node_geo_sdf_grid_laplacian.cc
- [ ] node_geo_sdf_grid_mean.cc
- [ ] node_geo_sdf_grid_mean_curvature.cc
- [ ] node_geo_sdf_grid_median.cc
- [ ] node_geo_sdf_grid_offset.cc
- [ ] node_geo_separate_bundle.cc
- [ ] node_geo_separate_components.cc
- [ ] node_geo_set_curve_handles.cc
- [ ] node_geo_set_curve_normal.cc
- [ ] node_geo_set_geometry_bundle.cc
- [ ] node_geo_set_geometry_name.cc
- [ ] node_geo_set_grease_pencil_color.cc
- [ ] node_geo_set_grease_pencil_depth_mode.cc
- [ ] node_geo_set_grease_pencil_softness.cc
- [ ] node_geo_set_grid_background.cc
- [ ] node_geo_set_grid_transform.cc
- [ ] node_geo_set_instance_transform.cc
- [ ] node_geo_set_material_index.cc
- [ ] node_geo_set_mesh_normal.cc
- [ ] node_geo_set_nurbs_order.cc
- [ ] node_geo_set_nurbs_weight.cc
- [ ] node_geo_set_shade_smooth.cc
- [ ] node_geo_set_spline_cyclic.cc
- [ ] node_geo_simulation.cc
- [ ] node_geo_sort_elements.cc
- [ ] node_geo_split_to_instances.cc
- [ ] node_geo_store_bundle_item.cc
- [ ] node_geo_store_named_grid.cc
- [ ] node_geo_string_join.cc
- [ ] node_geo_string_to_curves.cc
- [ ] node_geo_tool_3d_cursor.cc
- [ ] node_geo_tool_active_element.cc
- [ ] node_geo_tool_face_set.cc
- [ ] node_geo_tool_selection.cc
- [ ] node_geo_tool_set_face_set.cc
- [ ] node_geo_tool_set_selection.cc
- [ ] node_geo_translate_instances.cc
- [ ] node_geo_triangulate.cc
- [ ] node_geo_uv_pack_islands.cc
- [ ] node_geo_uv_tangent.cc
- [ ] node_geo_uv_unwrap.cc
- [ ] node_geo_viewer.cc
- [ ] node_geo_volume_cube.cc
- [ ] node_geo_volume_to_mesh.cc
- [ ] node_geo_warning.cc
