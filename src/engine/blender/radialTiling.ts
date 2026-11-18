/**
 * Port of Blender's Radial Tiling (rounded polygon) math, blenlib/intern/radial_tiling_shared.hh
 * with ADAPT_TO_GEOMETRY_NODES (geometry-nodes variant incl. the full-roundness irregular case).
 * Mechanically translated from the C++ source; evaluated in float64 (Blender uses float32, the
 * difference is far below the parity tolerance for this smooth function).
 */
/* eslint-disable prefer-const, no-useless-assignment */

interface P2 {
  x: number
  y: number
}

const M_PI_F = Math.PI
const M_2PI_F = 2 * Math.PI
const atan2f = Math.atan2
const atanf = Math.atan
const tanf = Math.tan
const cosf = Math.cos
const sinf = Math.sin
const sqrtf = Math.sqrt
const fabsf = Math.abs
const floorf = Math.floor
const fractf = (a: number) => a - Math.floor(a)
const sqr = (a: number) => a * a
const mix = (a: number, b: number, t: number) => a * (1 - t) + b * t
const b2f = (b: boolean) => (b ? 1 : 0)
const mkP2 = (x: number, y: number): P2 => ({ x, y })
const mk4 = (x: number, y: number, z: number, w: number) => [x, y, z, w]

function fullRoundnessIrregularCircular(calculate_r_gon_parameter_field: boolean, normalize_r_gon_parameter: boolean, r_gon_sides: number, coord: P2, l_coord: number): number[]
{
  let x_axis_A_coord = atan2f(coord.y, coord.x) + b2f(coord.y < 0.0) * M_2PI_F;
  let segment_divider_A_angle_bisector = M_PI_F / r_gon_sides;
  let segment_divider_A_next_segment_divider = (2.0) * segment_divider_A_angle_bisector;
  let segment_id = floorf(x_axis_A_coord / segment_divider_A_next_segment_divider);
  let segment_divider_A_coord = x_axis_A_coord -
                                  segment_id * segment_divider_A_next_segment_divider;
  let last_angle_bisector_A_x_axis = M_PI_F -
                                       floorf(r_gon_sides) * segment_divider_A_angle_bisector;
  let last_segment_divider_A_x_axis = (2.0) * last_angle_bisector_A_x_axis;
  let l_last_circle_radius = tanf(last_angle_bisector_A_x_axis) /
                               tanf((0.5) * (segment_divider_A_angle_bisector +
                                                  last_angle_bisector_A_x_axis));
  const last_circle_center = mkP2(
      cosf(last_angle_bisector_A_x_axis) -
          l_last_circle_radius * cosf(last_angle_bisector_A_x_axis),
      l_last_circle_radius * sinf(last_angle_bisector_A_x_axis) -
          sinf(last_angle_bisector_A_x_axis));
  const outer_last_bevel_start = { x: last_circle_center.x + l_last_circle_radius * cosf(segment_divider_A_angle_bisector), y: last_circle_center.y + l_last_circle_radius * sinf(segment_divider_A_angle_bisector) };
  let x_axis_A_outer_last_bevel_start = atanf(outer_last_bevel_start.y /
                                                outer_last_bevel_start.x);
  let outer_last_bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                                  x_axis_A_outer_last_bevel_start;
  if ((x_axis_A_coord >= x_axis_A_outer_last_bevel_start) &&
      (x_axis_A_coord < M_2PI_F - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start))
  {
    if ((x_axis_A_coord >=
         M_2PI_F - last_segment_divider_A_x_axis - segment_divider_A_angle_bisector) ||
        (x_axis_A_coord < segment_divider_A_angle_bisector))
    {
      let l_angle_bisector = (0.0);
      let r_gon_parameter = (0.0);
      l_angle_bisector = l_coord *
                         cosf(segment_divider_A_angle_bisector - segment_divider_A_coord);
      let effective_roundness = (1.0) - tanf(segment_divider_A_angle_bisector -
                                                    x_axis_A_outer_last_bevel_start) /
                                                   tanf(segment_divider_A_angle_bisector);
      let spline_start_outer_last_bevel_start = ((1.0) - effective_roundness) *
                                                  x_axis_A_outer_last_bevel_start;
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector *
                          tanf(fabsf(segment_divider_A_angle_bisector - segment_divider_A_coord));
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -(1.0);
        }
        if (normalize_r_gon_parameter) {
          let normalize_based_on_l_angle_bisector =
              l_angle_bisector * tanf(outer_last_bevel_start_A_angle_bisector) +
              spline_start_outer_last_bevel_start * ((0.5) * l_angle_bisector + (0.5)) +
              effective_roundness * x_axis_A_outer_last_bevel_start;
          r_gon_parameter /= normalize_based_on_l_angle_bisector;
        }
      }
      return mk4(l_angle_bisector,
                         r_gon_parameter,
                         segment_divider_A_angle_bisector,
                         segment_id * segment_divider_A_next_segment_divider +
                             segment_divider_A_angle_bisector);
    }
    else {
      let r_gon_parameter = (0.0);
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = fabsf(segment_divider_A_angle_bisector - segment_divider_A_coord);
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -(1.0);
        }
        if (normalize_r_gon_parameter) {
          r_gon_parameter /= segment_divider_A_angle_bisector;
        }
      }
      return mk4(l_coord,
                         r_gon_parameter,
                         segment_divider_A_angle_bisector,
                         segment_id * segment_divider_A_next_segment_divider +
                             segment_divider_A_angle_bisector);
    }
  }
  else {
    let nearest_segment_divider_MSA_coord = atan2f(coord.y, coord.x);
    if ((x_axis_A_coord >=
         M_2PI_F - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start) &&
        (x_axis_A_coord < M_2PI_F - last_angle_bisector_A_x_axis))
    {
      nearest_segment_divider_MSA_coord += last_segment_divider_A_x_axis;
      nearest_segment_divider_MSA_coord *= -(1.0);
    }
    let l_angle_bisector = (0.0);
    let r_gon_parameter = (0.0);
    let max_unit_parameter = (0.0);
    let x_axis_A_angle_bisector = (0.0);
    let l_coord_R_l_last_angle_bisector =
        sinf(nearest_segment_divider_MSA_coord) * last_circle_center.y +
        cosf(nearest_segment_divider_MSA_coord) * last_circle_center.x +
        sqrtf(sqr(sinf(nearest_segment_divider_MSA_coord) * last_circle_center.y +
                  cosf(nearest_segment_divider_MSA_coord) * last_circle_center.x) +
              sqr(l_last_circle_radius) - sqr(last_circle_center.x) - sqr(last_circle_center.y));
    let l_angle_bisector_R_l_last_angle_bisector = cosf(segment_divider_A_angle_bisector) /
                                                     cosf(last_angle_bisector_A_x_axis);
    l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_coord /
                       l_coord_R_l_last_angle_bisector;
    if (nearest_segment_divider_MSA_coord < (0.0)) {
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector *
                          (last_angle_bisector_A_x_axis + nearest_segment_divider_MSA_coord);
        if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
          r_gon_parameter *= -(1.0);
        }
        if (normalize_r_gon_parameter) {
          r_gon_parameter /= l_angle_bisector_R_l_last_angle_bisector *
                             last_angle_bisector_A_x_axis;
        }
      }
      max_unit_parameter = l_angle_bisector_R_l_last_angle_bisector * last_angle_bisector_A_x_axis;
      x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                last_angle_bisector_A_x_axis;
    }
    else {
      let effective_roundness = (1.0) - tanf(segment_divider_A_angle_bisector -
                                                    x_axis_A_outer_last_bevel_start) /
                                                   tanf(segment_divider_A_angle_bisector);
      let spline_start_outer_last_bevel_start = ((1.0) - effective_roundness) *
                                                  x_axis_A_outer_last_bevel_start;
      if (calculate_r_gon_parameter_field) {
        let coord_A_bevel_start = x_axis_A_outer_last_bevel_start -
                                    fabsf(nearest_segment_divider_MSA_coord);
        r_gon_parameter = l_coord * sinf(outer_last_bevel_start_A_angle_bisector);
        if (coord_A_bevel_start < spline_start_outer_last_bevel_start) {
          r_gon_parameter +=
              l_coord * cosf(outer_last_bevel_start_A_angle_bisector) * coord_A_bevel_start +
              (0.5) * ((1.0) - l_coord * cosf(outer_last_bevel_start_A_angle_bisector)) *
                  sqr(coord_A_bevel_start) / spline_start_outer_last_bevel_start;
        }
        else {
          r_gon_parameter += spline_start_outer_last_bevel_start *
                                 ((0.5) * l_coord *
                                      cosf(outer_last_bevel_start_A_angle_bisector) -
                                  (0.5)) +
                             coord_A_bevel_start;
        }
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -(1.0);
        }
        if (normalize_r_gon_parameter) {
          let normalize_based_on_l_angle_bisector =
              l_angle_bisector * tanf(outer_last_bevel_start_A_angle_bisector) +
              spline_start_outer_last_bevel_start * ((0.5) * l_angle_bisector + (0.5)) +
              effective_roundness * x_axis_A_outer_last_bevel_start;
          let normalize_based_on_l_coord =
              l_coord * sinf(outer_last_bevel_start_A_angle_bisector) +
              spline_start_outer_last_bevel_start *
                  ((0.5) * l_coord * cosf(outer_last_bevel_start_A_angle_bisector) +
                   (0.5)) +
              effective_roundness * x_axis_A_outer_last_bevel_start;
          r_gon_parameter /= mix(normalize_based_on_l_angle_bisector,
                                 normalize_based_on_l_coord,
                                 coord_A_bevel_start / x_axis_A_outer_last_bevel_start);
        }
      }
      max_unit_parameter = segment_divider_A_angle_bisector;
      x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                segment_divider_A_angle_bisector;
    }
    return mk4(
        l_angle_bisector, r_gon_parameter, max_unit_parameter, x_axis_A_angle_bisector);
  }
}
function irregularCircular(calculate_r_gon_parameter_field: boolean, calculate_max_unit_parameter: boolean, normalize_r_gon_parameter: boolean, r_gon_sides: number, r_gon_roundness: number, coord: P2, l_coord: number): number[]
{
  let x_axis_A_coord = atan2f(coord.y, coord.x) + b2f(coord.y < 0.0) * M_2PI_F;
  let segment_divider_A_angle_bisector = M_PI_F / r_gon_sides;
  let segment_divider_A_next_segment_divider = (2.0) * segment_divider_A_angle_bisector;
  let segment_id = floorf(x_axis_A_coord / segment_divider_A_next_segment_divider);
  let segment_divider_A_coord = x_axis_A_coord -
                                  segment_id * segment_divider_A_next_segment_divider;
  let segment_divider_A_bevel_start = segment_divider_A_angle_bisector -
                                        atanf(((1.0) - r_gon_roundness) *
                                              tanf(segment_divider_A_angle_bisector));
  let last_angle_bisector_A_x_axis = M_PI_F -
                                       floorf(r_gon_sides) * segment_divider_A_angle_bisector;
  let last_segment_divider_A_x_axis = (2.0) * last_angle_bisector_A_x_axis;
  let inner_last_bevel_start_A_x_axis = last_angle_bisector_A_x_axis -
                                          atanf(((1.0) - r_gon_roundness) *
                                                tanf(last_angle_bisector_A_x_axis));
  let l_last_circle_radius = r_gon_roundness * tanf(last_angle_bisector_A_x_axis) /
                               tanf((0.5) * (segment_divider_A_angle_bisector +
                                                  last_angle_bisector_A_x_axis));
  const last_circle_center = mkP2(
      (cosf(inner_last_bevel_start_A_x_axis) /
       cosf(last_angle_bisector_A_x_axis - inner_last_bevel_start_A_x_axis)) -
          l_last_circle_radius * cosf(last_angle_bisector_A_x_axis),
      l_last_circle_radius * sinf(last_angle_bisector_A_x_axis) -
          (sinf(inner_last_bevel_start_A_x_axis) /
           cosf(last_angle_bisector_A_x_axis - inner_last_bevel_start_A_x_axis)));
  const outer_last_bevel_start = { x: last_circle_center.x + l_last_circle_radius * cosf(segment_divider_A_angle_bisector), y: last_circle_center.y + l_last_circle_radius * sinf(segment_divider_A_angle_bisector) };
  let x_axis_A_outer_last_bevel_start = atanf(outer_last_bevel_start.y /
                                                outer_last_bevel_start.x);
  let outer_last_bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                                  x_axis_A_outer_last_bevel_start;
  if ((x_axis_A_coord >= x_axis_A_outer_last_bevel_start) &&
      (x_axis_A_coord < M_2PI_F - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start))
  {
    let bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                         segment_divider_A_bevel_start;
    if (((segment_divider_A_coord >= segment_divider_A_bevel_start) &&
         (segment_divider_A_coord <
          segment_divider_A_next_segment_divider - segment_divider_A_bevel_start)) ||
        (x_axis_A_coord >=
         M_2PI_F - last_segment_divider_A_x_axis - segment_divider_A_bevel_start) ||
        (x_axis_A_coord < segment_divider_A_bevel_start))
    {
      let l_angle_bisector = (0.0);
      let r_gon_parameter = (0.0);
      let max_unit_parameter = (0.0);
      l_angle_bisector = l_coord *
                         cosf(segment_divider_A_angle_bisector - segment_divider_A_coord);
      let spline_start_A_bevel_start = ((1.0) - r_gon_roundness) *
                                         segment_divider_A_bevel_start;
      if ((x_axis_A_coord >=
           M_2PI_F - last_segment_divider_A_x_axis - segment_divider_A_angle_bisector) ||
          (x_axis_A_coord < segment_divider_A_angle_bisector))
      {
        let effective_roundness = (1.0) - tanf(segment_divider_A_angle_bisector -
                                                      x_axis_A_outer_last_bevel_start) /
                                                     tanf(segment_divider_A_angle_bisector);
        let spline_start_outer_last_bevel_start = ((1.0) - effective_roundness) *
                                                    x_axis_A_outer_last_bevel_start;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tanf(fabsf(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -(1.0);
          }
          if (normalize_r_gon_parameter) {
            let normalize_based_on_l_angle_bisector =
                l_angle_bisector * tanf(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    ((0.5) * l_angle_bisector + (0.5)) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
      }
      else {
        let spline_start_A_bevel_start = ((1.0) - r_gon_roundness) *
                                           segment_divider_A_bevel_start;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tanf(fabsf(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -(1.0);
          }
          if (normalize_r_gon_parameter) {
            let normalize_based_on_l_angle_bisector =
                l_angle_bisector * tanf(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * ((0.5) * l_angle_bisector + (0.5)) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
      }
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector *
                          tanf(fabsf(segment_divider_A_angle_bisector - segment_divider_A_coord));
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -(1.0);
        }
        if (normalize_r_gon_parameter) {
          if ((x_axis_A_coord >=
               M_2PI_F - last_segment_divider_A_x_axis - segment_divider_A_angle_bisector) ||
              (x_axis_A_coord < segment_divider_A_angle_bisector))
          {
            let effective_roundness = (1.0) - tanf(segment_divider_A_angle_bisector -
                                                          x_axis_A_outer_last_bevel_start) /
                                                         tanf(segment_divider_A_angle_bisector);
            let spline_start_outer_last_bevel_start = ((1.0) - effective_roundness) *
                                                        x_axis_A_outer_last_bevel_start;
            let normalize_based_on_l_angle_bisector =
                l_angle_bisector * tanf(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    ((0.5) * l_angle_bisector + (0.5)) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
          else {
            let spline_start_A_bevel_start = ((1.0) - r_gon_roundness) *
                                               segment_divider_A_bevel_start;
            let normalize_based_on_l_angle_bisector =
                l_angle_bisector * tanf(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * ((0.5) * l_angle_bisector + (0.5)) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = tanf(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                             r_gon_roundness * segment_divider_A_bevel_start;
      }
      return mk4(l_angle_bisector,
                         r_gon_parameter,
                         max_unit_parameter,
                         segment_id * segment_divider_A_next_segment_divider +
                             segment_divider_A_angle_bisector);
    }
    else {
      let nearest_segment_divider_SA_coord = segment_divider_A_coord -
                                               b2f(segment_divider_A_coord > segment_divider_A_angle_bisector) *
                                                   segment_divider_A_next_segment_divider;
      let l_angle_bisector = (0.0);
      let r_gon_parameter = (0.0);
      let max_unit_parameter = (0.0);
      let l_circle_center = ((1.0) - r_gon_roundness) /
                              cosf(segment_divider_A_angle_bisector);
      let l_coord_R_l_bevel_start = cosf(nearest_segment_divider_SA_coord) * l_circle_center +
                                      sqrtf(sqr(cosf(nearest_segment_divider_SA_coord) *
                                                l_circle_center) +
                                            sqr(r_gon_roundness) - sqr(l_circle_center));
      l_angle_bisector = l_coord / l_coord_R_l_bevel_start;
      let spline_start_A_bevel_start = ((1.0) - r_gon_roundness) *
                                         segment_divider_A_bevel_start;
      if (calculate_r_gon_parameter_field) {
        let coord_A_bevel_start = segment_divider_A_bevel_start -
                                    fabsf(nearest_segment_divider_SA_coord);
        r_gon_parameter = l_coord * sinf(bevel_start_A_angle_bisector);
        if (coord_A_bevel_start < spline_start_A_bevel_start) {
          r_gon_parameter += l_coord * cosf(bevel_start_A_angle_bisector) * coord_A_bevel_start +
                             (0.5) *
                                 ((1.0) - l_coord * cosf(bevel_start_A_angle_bisector)) *
                                 sqr(coord_A_bevel_start) / spline_start_A_bevel_start;
        }
        else {
          r_gon_parameter += spline_start_A_bevel_start *
                                 ((0.5) * l_coord * cosf(bevel_start_A_angle_bisector) -
                                  (0.5)) +
                             coord_A_bevel_start;
        }
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -(1.0);
        }
        if (normalize_r_gon_parameter) {
          let normalize_based_on_l_angle_bisector =
              l_angle_bisector * tanf(bevel_start_A_angle_bisector) +
              spline_start_A_bevel_start * ((0.5) * l_angle_bisector + (0.5)) +
              r_gon_roundness * segment_divider_A_bevel_start;
          let normalize_based_on_l_coord =
              l_coord * sinf(bevel_start_A_angle_bisector) +
              spline_start_A_bevel_start *
                  ((0.5) * l_coord * cosf(bevel_start_A_angle_bisector) + (0.5)) +
              r_gon_roundness * segment_divider_A_bevel_start;
          r_gon_parameter /= mix(normalize_based_on_l_angle_bisector,
                                 normalize_based_on_l_coord,
                                 coord_A_bevel_start / segment_divider_A_bevel_start);
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = tanf(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                             r_gon_roundness * segment_divider_A_bevel_start;
      }
      return mk4(l_angle_bisector,
                         r_gon_parameter,
                         max_unit_parameter,
                         segment_id * segment_divider_A_next_segment_divider +
                             segment_divider_A_angle_bisector);
    }
  }
  else {
    let inner_last_bevel_start_A_last_angle_bisector = last_angle_bisector_A_x_axis -
                                                         inner_last_bevel_start_A_x_axis;
    if ((x_axis_A_coord >=
         M_2PI_F - last_segment_divider_A_x_axis + inner_last_bevel_start_A_x_axis) &&
        (x_axis_A_coord < M_2PI_F - inner_last_bevel_start_A_x_axis))
    {
      let l_angle_bisector = (0.0);
      let r_gon_parameter = (0.0);
      let max_unit_parameter = (0.0);
      let l_angle_bisector_R_l_last_angle_bisector = cosf(segment_divider_A_angle_bisector) /
                                                       cosf(last_angle_bisector_A_x_axis);
      let l_last_angle_bisector = l_coord *
                                    cosf(last_angle_bisector_A_x_axis - segment_divider_A_coord);
      l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
      let spline_start_A_bevel_start = ((1.0) - r_gon_roundness) *
                                         inner_last_bevel_start_A_x_axis;
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                          tanf(fabsf(last_angle_bisector_A_x_axis - segment_divider_A_coord));
        if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
          r_gon_parameter *= -(1.0);
        }
        if (normalize_r_gon_parameter) {
          let normalize_based_on_l_l_angle_bisector =
              l_angle_bisector_R_l_last_angle_bisector *
              (l_last_angle_bisector * tanf(inner_last_bevel_start_A_last_angle_bisector) +
               spline_start_A_bevel_start * ((0.5) * l_last_angle_bisector + (0.5)) +
               r_gon_roundness * inner_last_bevel_start_A_x_axis);
          r_gon_parameter /= normalize_based_on_l_l_angle_bisector;
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = tanf(inner_last_bevel_start_A_last_angle_bisector) +
                             l_angle_bisector_R_l_last_angle_bisector *
                                 (spline_start_A_bevel_start *
                                      (((0.5) / l_angle_bisector_R_l_last_angle_bisector) +
                                       (0.5)) +
                                  r_gon_roundness * inner_last_bevel_start_A_x_axis);
      }
      return mk4(l_angle_bisector,
                         r_gon_parameter,
                         max_unit_parameter,
                         segment_id * segment_divider_A_next_segment_divider +
                             last_angle_bisector_A_x_axis);
    }
    else {
      let nearest_segment_divider_MSA_coord = atan2f(coord.y, coord.x);
      if ((x_axis_A_coord >=
           M_2PI_F - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start) &&
          (x_axis_A_coord < M_2PI_F - last_angle_bisector_A_x_axis))
      {
        nearest_segment_divider_MSA_coord += last_segment_divider_A_x_axis;
        nearest_segment_divider_MSA_coord *= -(1.0);
      }
      let l_angle_bisector = (0.0);
      let r_gon_parameter = (0.0);
      let max_unit_parameter = (0.0);
      let x_axis_A_angle_bisector = (0.0);
      let l_coord_R_l_last_angle_bisector =
          sinf(nearest_segment_divider_MSA_coord) * last_circle_center.y +
          cosf(nearest_segment_divider_MSA_coord) * last_circle_center.x +
          sqrtf(sqr(sinf(nearest_segment_divider_MSA_coord) * last_circle_center.y +
                    cosf(nearest_segment_divider_MSA_coord) * last_circle_center.x) +
                sqr(l_last_circle_radius) - sqr(last_circle_center.x) - sqr(last_circle_center.y));
      let l_angle_bisector_R_l_last_angle_bisector = cosf(segment_divider_A_angle_bisector) /
                                                       cosf(last_angle_bisector_A_x_axis);
      let l_last_angle_bisector = l_coord / l_coord_R_l_last_angle_bisector;
      l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
      if (nearest_segment_divider_MSA_coord < (0.0)) {
        let spline_start_A_bevel_start = ((1.0) - r_gon_roundness) *
                                           inner_last_bevel_start_A_x_axis;
        if (calculate_r_gon_parameter_field) {
          let coord_A_bevel_start = inner_last_bevel_start_A_x_axis -
                                      fabsf(nearest_segment_divider_MSA_coord);
          r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_coord *
                            sinf(inner_last_bevel_start_A_last_angle_bisector);
          if (coord_A_bevel_start < spline_start_A_bevel_start) {
            r_gon_parameter +=
                l_angle_bisector_R_l_last_angle_bisector *
                (l_coord * cosf(inner_last_bevel_start_A_last_angle_bisector) *
                     coord_A_bevel_start +
                 (0.5) *
                     ((1.0) - l_coord * cosf(inner_last_bevel_start_A_last_angle_bisector)) *
                     sqr(coord_A_bevel_start) / spline_start_A_bevel_start);
          }
          else {
            r_gon_parameter += l_angle_bisector_R_l_last_angle_bisector *
                               (spline_start_A_bevel_start *
                                    ((0.5) * l_coord *
                                         cosf(inner_last_bevel_start_A_last_angle_bisector) -
                                     (0.5)) +
                                coord_A_bevel_start);
          }
          if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
            r_gon_parameter *= -(1.0);
          }
          if (normalize_r_gon_parameter) {
            let normalize_based_on_l_l_angle_bisector =
                l_last_angle_bisector * tanf(inner_last_bevel_start_A_last_angle_bisector) +
                spline_start_A_bevel_start * ((0.5) * l_last_angle_bisector + (0.5)) +
                r_gon_roundness * inner_last_bevel_start_A_x_axis;
            let normalize_based_on_l_coord =
                l_coord * sinf(inner_last_bevel_start_A_last_angle_bisector) +
                spline_start_A_bevel_start *
                    ((0.5) * l_coord * cosf(inner_last_bevel_start_A_last_angle_bisector) +
                     (0.5)) +
                r_gon_roundness * inner_last_bevel_start_A_x_axis;
            r_gon_parameter /= l_angle_bisector_R_l_last_angle_bisector *
                               mix(normalize_based_on_l_l_angle_bisector,
                                   normalize_based_on_l_coord,
                                   coord_A_bevel_start / inner_last_bevel_start_A_x_axis);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tanf(inner_last_bevel_start_A_last_angle_bisector) +
                               l_angle_bisector_R_l_last_angle_bisector *
                                   (spline_start_A_bevel_start *
                                        (((0.5) / l_angle_bisector_R_l_last_angle_bisector) +
                                         (0.5)) +
                                    r_gon_roundness * inner_last_bevel_start_A_x_axis);
        }
        x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                  last_angle_bisector_A_x_axis;
      }
      else {
        let effective_roundness = (1.0) - tanf(segment_divider_A_angle_bisector -
                                                      x_axis_A_outer_last_bevel_start) /
                                                     tanf(segment_divider_A_angle_bisector);
        let spline_start_outer_last_bevel_start = ((1.0) - effective_roundness) *
                                                    x_axis_A_outer_last_bevel_start;
        if (calculate_r_gon_parameter_field) {
          let coord_A_bevel_start = x_axis_A_outer_last_bevel_start -
                                      fabsf(nearest_segment_divider_MSA_coord);
          r_gon_parameter = l_coord * sinf(outer_last_bevel_start_A_angle_bisector);
          if (coord_A_bevel_start < spline_start_outer_last_bevel_start) {
            r_gon_parameter += l_coord * cosf(outer_last_bevel_start_A_angle_bisector) *
                                   coord_A_bevel_start +
                               (0.5) *
                                   ((1.0) -
                                    l_coord * cosf(outer_last_bevel_start_A_angle_bisector)) *
                                   sqr(coord_A_bevel_start) / spline_start_outer_last_bevel_start;
          }
          else {
            r_gon_parameter += spline_start_outer_last_bevel_start *
                                   ((0.5) * l_coord *
                                        cosf(outer_last_bevel_start_A_angle_bisector) -
                                    (0.5)) +
                               coord_A_bevel_start;
          }
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -(1.0);
          }
          if (normalize_r_gon_parameter) {
            let normalize_based_on_l_angle_bisector =
                l_angle_bisector * tanf(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    ((0.5) * l_angle_bisector + (0.5)) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            let normalize_based_on_l_coord =
                l_coord * sinf(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    ((0.5) * l_coord * cosf(outer_last_bevel_start_A_angle_bisector) +
                     (0.5)) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            r_gon_parameter /= mix(normalize_based_on_l_angle_bisector,
                                   normalize_based_on_l_coord,
                                   coord_A_bevel_start / x_axis_A_outer_last_bevel_start);
          }
        }
        if (calculate_max_unit_parameter) {
          let bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                               segment_divider_A_bevel_start;
          let spline_start_A_bevel_start = ((1.0) - r_gon_roundness) *
                                             segment_divider_A_bevel_start;
          max_unit_parameter = tanf(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                               r_gon_roundness * segment_divider_A_bevel_start;
        }
        x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                  segment_divider_A_angle_bisector;
      }
      return mk4(
          l_angle_bisector, r_gon_parameter, max_unit_parameter, x_axis_A_angle_bisector);
    }
  }
}
export function calculateOutVariables(calculate_r_gon_parameter_field: boolean, calculate_max_unit_parameter: boolean, normalize_r_gon_parameter: boolean, r_gon_sides: number, r_gon_roundness: number, coord: P2): number[]
{
  let l_coord = sqrtf(sqr(coord.x) + sqr(coord.y));
  let out_variables: number[] = []
  if (fractf(r_gon_sides) == (0.0)) {
    let x_axis_A_coord = atan2f(coord.y, coord.x) + b2f(coord.y < 0.0) * M_2PI_F;
    let segment_divider_A_angle_bisector = M_PI_F / r_gon_sides;
    let segment_divider_A_next_segment_divider = (2.0) * segment_divider_A_angle_bisector;
    let segment_id = floorf(x_axis_A_coord / segment_divider_A_next_segment_divider);
    let segment_divider_A_coord = x_axis_A_coord -
                                    segment_id * segment_divider_A_next_segment_divider;
    if (r_gon_roundness == (0.0)) {
      let l_angle_bisector = (0.0);
      let r_gon_parameter = (0.0);
      let max_unit_parameter = (0.0);
      l_angle_bisector = l_coord *
                         cosf(segment_divider_A_angle_bisector - segment_divider_A_coord);
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector *
                          tanf(fabsf(segment_divider_A_angle_bisector - segment_divider_A_coord));
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -(1.0);
        }
        if (normalize_r_gon_parameter && (r_gon_sides != (2.0))) {
          r_gon_parameter /= l_angle_bisector * tanf(segment_divider_A_angle_bisector);
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = (r_gon_sides != (2.0)) ? tanf(segment_divider_A_angle_bisector) :
                                                           (0.0);
      }
      out_variables = mk4(l_angle_bisector,
                                  r_gon_parameter,
                                  max_unit_parameter,
                                  segment_id * segment_divider_A_next_segment_divider +
                                      segment_divider_A_angle_bisector);
    }
    else if (r_gon_roundness == (1.0)) {
      let r_gon_parameter = (0.0);
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = fabsf(segment_divider_A_angle_bisector - segment_divider_A_coord);
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -(1.0);
        }
        if (normalize_r_gon_parameter) {
          r_gon_parameter /= segment_divider_A_angle_bisector;
        }
      }
      out_variables = mk4(l_coord,
                                  r_gon_parameter,
                                  segment_divider_A_angle_bisector,
                                  segment_id * segment_divider_A_next_segment_divider +
                                      segment_divider_A_angle_bisector);
    }
    else {
      let segment_divider_A_bevel_start = segment_divider_A_angle_bisector -
                                            atanf(((1.0) - r_gon_roundness) *
                                                  tanf(segment_divider_A_angle_bisector));
      let bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                           segment_divider_A_bevel_start;
      if ((segment_divider_A_coord >=
           segment_divider_A_next_segment_divider - segment_divider_A_bevel_start) ||
          (segment_divider_A_coord < segment_divider_A_bevel_start))
      {
        let nearest_segment_divider_SA_coord = segment_divider_A_coord -
                                                 b2f(segment_divider_A_coord > segment_divider_A_angle_bisector) *
                                                     segment_divider_A_next_segment_divider;
        let l_angle_bisector = (0.0);
        let r_gon_parameter = (0.0);
        let max_unit_parameter = (0.0);
        let l_circle_center = ((1.0) - r_gon_roundness) /
                                cosf(segment_divider_A_angle_bisector);
        let l_coord_R_l_bevel_start = cosf(nearest_segment_divider_SA_coord) * l_circle_center +
                                        sqrtf(sqr(cosf(nearest_segment_divider_SA_coord) *
                                                  l_circle_center) +
                                              sqr(r_gon_roundness) - sqr(l_circle_center));
        l_angle_bisector = l_coord / l_coord_R_l_bevel_start;
        let spline_start_A_bevel_start = ((1.0) - r_gon_roundness) *
                                           segment_divider_A_bevel_start;
        if (calculate_r_gon_parameter_field) {
          let coord_A_bevel_start = segment_divider_A_bevel_start -
                                      fabsf(nearest_segment_divider_SA_coord);
          r_gon_parameter = l_coord * sinf(bevel_start_A_angle_bisector);
          if (coord_A_bevel_start < spline_start_A_bevel_start) {
            r_gon_parameter += l_coord * cosf(bevel_start_A_angle_bisector) * coord_A_bevel_start +
                               (0.5) *
                                   ((1.0) - l_coord * cosf(bevel_start_A_angle_bisector)) *
                                   sqr(coord_A_bevel_start) / spline_start_A_bevel_start;
          }
          else {
            r_gon_parameter += spline_start_A_bevel_start *
                                   ((0.5) * l_coord * cosf(bevel_start_A_angle_bisector) -
                                    (0.5)) +
                               coord_A_bevel_start;
          }
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -(1.0);
          }
          if (normalize_r_gon_parameter) {
            let normalize_based_on_l_angle_bisector =
                l_angle_bisector * tanf(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * ((0.5) * l_angle_bisector + (0.5)) +
                r_gon_roundness * segment_divider_A_bevel_start;
            let normalize_based_on_l_coord =
                l_coord * sinf(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start *
                    ((0.5) * l_coord * cosf(bevel_start_A_angle_bisector) + (0.5)) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= mix(normalize_based_on_l_angle_bisector,
                                   normalize_based_on_l_coord,
                                   coord_A_bevel_start / segment_divider_A_bevel_start);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tanf(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                               r_gon_roundness * segment_divider_A_bevel_start;
        }
        out_variables = mk4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        segment_divider_A_angle_bisector);
      }
      else {
        let l_angle_bisector = (0.0);
        let r_gon_parameter = (0.0);
        let max_unit_parameter = (0.0);
        l_angle_bisector = l_coord *
                           cosf(segment_divider_A_angle_bisector - segment_divider_A_coord);
        let spline_start_A_bevel_start = ((1.0) - r_gon_roundness) *
                                           segment_divider_A_bevel_start;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tanf(fabsf(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -(1.0);
          }
          if (normalize_r_gon_parameter) {
            let normalize_based_on_l_angle_bisector =
                l_angle_bisector * tanf(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * ((0.5) * l_angle_bisector + (0.5)) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tanf(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                               r_gon_roundness * segment_divider_A_bevel_start;
        }
        out_variables = mk4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        segment_divider_A_angle_bisector);
      }
    }
  }
  else {
    if (r_gon_roundness == (0.0)) {
      let x_axis_A_coord = atan2f(coord.y, coord.x) + b2f(coord.y < 0.0) * M_2PI_F;
      let segment_divider_A_angle_bisector = M_PI_F / r_gon_sides;
      let segment_divider_A_next_segment_divider = (2.0) * segment_divider_A_angle_bisector;
      let segment_id = floorf(x_axis_A_coord / segment_divider_A_next_segment_divider);
      let segment_divider_A_coord = x_axis_A_coord -
                                      segment_id * segment_divider_A_next_segment_divider;
      let last_angle_bisector_A_x_axis = M_PI_F -
                                           floorf(r_gon_sides) * segment_divider_A_angle_bisector;
      let last_segment_divider_A_x_axis = (2.0) * last_angle_bisector_A_x_axis;
      if (x_axis_A_coord < M_2PI_F - last_segment_divider_A_x_axis) {
        let l_angle_bisector = (0.0);
        let r_gon_parameter = (0.0);
        let max_unit_parameter = (0.0);
        l_angle_bisector = l_coord *
                           cosf(segment_divider_A_angle_bisector - segment_divider_A_coord);
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tanf(fabsf(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -(1.0);
          }
          if (normalize_r_gon_parameter) {
            r_gon_parameter /= l_angle_bisector * tanf(segment_divider_A_angle_bisector);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tanf(segment_divider_A_angle_bisector);
        }
        out_variables = mk4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        segment_divider_A_angle_bisector);
      }
      else {
        let l_angle_bisector = (0.0);
        let r_gon_parameter = (0.0);
        let max_unit_parameter = (0.0);
        let l_angle_bisector_R_l_last_angle_bisector = cosf(segment_divider_A_angle_bisector) /
                                                         cosf(last_angle_bisector_A_x_axis);
        let l_last_angle_bisector = l_coord *
                                      cosf(last_angle_bisector_A_x_axis - segment_divider_A_coord);
        l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                            tanf(fabsf(last_angle_bisector_A_x_axis - segment_divider_A_coord));
          if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
            r_gon_parameter *= -(1.0);
          }
          if (normalize_r_gon_parameter) {
            r_gon_parameter /= l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                               tanf(last_angle_bisector_A_x_axis);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tanf(last_angle_bisector_A_x_axis);
        }
        out_variables = mk4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        last_angle_bisector_A_x_axis);
      }
    }
    else if (r_gon_roundness == (1.0)) {
      out_variables = fullRoundnessIrregularCircular(
          calculate_r_gon_parameter_field, normalize_r_gon_parameter, r_gon_sides, coord, l_coord);
    }
    else {
      out_variables = irregularCircular(calculate_r_gon_parameter_field,
                                                                 calculate_max_unit_parameter,
                                                                 normalize_r_gon_parameter,
                                                                 r_gon_sides,
                                                                 r_gon_roundness,
                                                                 coord,
                                                                 l_coord);
    }
  }
  if ((coord.x == (0.0)) && (coord.y == (0.0))) {
    out_variables[1] = (0.0);
  }
  if (normalize_r_gon_parameter) {
    out_variables[1] = (0.5) * out_variables[1] + (0.5);
  }
  else {
    out_variables[0] -= (1.0);
  }
  return out_variables;
}
export function calculateOutSegmentId(r_gon_sides: number, coord: P2): number
{
  return floorf(r_gon_sides *
                ((atan2f(coord.y, coord.x) / M_2PI_F) + b2f(coord.y < 0.0)));
}

/** Node wrapper: returns [l_angle_bisector (- 1 unless normalized), r_gon_parameter, segment width, segment rotation]. */
export function radialTiling(
  _calculateParameterField: boolean,
  _calculateMaxUnitParameter: boolean,
  normalize: boolean,
  sides: number,
  roundness: number,
  coord: [number, number],
): number[] {
  return calculateOutVariables(true, true, normalize, sides, roundness, { x: coord[0], y: coord[1] })
}

export function radialTilingSegmentId(sides: number, coord: [number, number]) {
  return calculateOutSegmentId(sides, { x: coord[0], y: coord[1] })
}
