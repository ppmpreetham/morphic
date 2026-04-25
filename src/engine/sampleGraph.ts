import type { BlenderNode, BlenderNodeTree, BlenderSocket, SocketType, Vec3 } from './types'

type SocketValue = boolean | number | string | Vec3 | null

function input(
  name: string,
  type: SocketType,
  value?: SocketValue,
  identifier = name,
  isMultiInput = false,
): BlenderSocket {
  return {
    name,
    identifier,
    type,
    value,
    links: [],
    is_multi_input: isMultiInput,
  }
}

function output(
  name: string,
  type: SocketType,
  value?: SocketValue,
  identifier = name,
): BlenderSocket {
  return {
    name,
    identifier,
    type,
    value,
    links: [],
  }
}

function node(
  name: string,
  type: string,
  inputs: BlenderSocket[],
  outputs: BlenderSocket[],
  extra: Partial<BlenderNode> = {},
): BlenderNode {
  return {
    name,
    label: extra.label ?? '',
    default_label: extra.default_label ?? name,
    type,
    inputs,
    outputs,
    ...extra,
  }
}

function link(
  nodes: Map<string, BlenderNode>,
  fromNode: string,
  fromSocket: string,
  toNode: string,
  toSocket: string,
) {
  const source = nodes.get(fromNode)
  const target = nodes.get(toNode)
  if (!source || !target) {
    return
  }

  const sourceSocket = source.outputs.find(
    (socket) => socket.identifier === fromSocket || socket.name === fromSocket,
  )
  const targetSocket = target.inputs.find(
    (socket) => socket.identifier === toSocket || socket.name === toSocket,
  )

  if (!sourceSocket || !targetSocket) {
    return
  }

  sourceSocket.links.push({ node: toNode, socket: targetSocket.identifier })
  targetSocket.links.push({ node: fromNode, socket: sourceSocket.identifier })
}

const nodes = new Map<string, BlenderNode>([
  [
    'Ground',
    node(
      'Ground',
      'MESH_PRIMITIVE_GRID',
      [
        input('Size X', 'VALUE', 10, 'Size X'),
        input('Size Y', 'VALUE', 10, 'Size Y'),
        input('Vertices X', 'INT', 18, 'Vertices X'),
        input('Vertices Y', 'INT', 18, 'Vertices Y'),
      ],
      [output('Mesh', 'GEOMETRY', null, 'Mesh')],
      { default_label: 'Grid' },
    ),
  ],
  [
    'Scatter Density',
    node('Scatter Density', 'VALUE', [], [output('Value', 'VALUE', 1.65, 'Value')], {
      default_label: 'Value',
      label: 'density',
    }),
  ],
  [
    'Scatter Seed',
    node('Scatter Seed', 'VALUE', [], [output('Value', 'VALUE', 11, 'Value')], {
      default_label: 'Value',
      label: 'seed',
    }),
  ],
  [
    'Distribute Points',
    node(
      'Distribute Points',
      'DISTRIBUTE_POINTS_ON_FACES',
      [
        input('Mesh', 'GEOMETRY', null, 'Mesh'),
        input('Selection', 'BOOLEAN', true, 'Selection'),
        input('Density', 'VALUE', 1.65, 'Density'),
        input('Seed', 'INT', 11, 'Seed'),
      ],
      [
        output('Points', 'GEOMETRY', null, 'Points'),
        output('Normal', 'VECTOR', [0, 1, 0], 'Normal'),
        output('Rotation', 'VECTOR', [0, 0, 0], 'Rotation'),
      ],
      {
        default_label: 'Distribute Points on Faces',
        mode: 'RANDOM',
      },
    ),
  ],
  [
    'Instance Cube',
    node(
      'Instance Cube',
      'MESH_PRIMITIVE_CUBE',
      [input('Size', 'VECTOR', [0.22, 0.45, 0.22], 'Size')],
      [output('Mesh', 'GEOMETRY', null, 'Mesh')],
      { default_label: 'Cube' },
    ),
  ],
  [
    'Scale Random',
    node(
      'Scale Random',
      'RANDOM_VALUE',
      [
        input('Min', 'VALUE', 0.55, 'Min'),
        input('Max', 'VALUE', 1.35, 'Max'),
        input('Seed', 'INT', 91, 'Seed'),
      ],
      [output('Value', 'VALUE', 0, 'Value')],
      {
        default_label: 'Random Value',
        data_type: 'FLOAT',
      },
    ),
  ],
  [
    'Uniform Scale',
    node(
      'Uniform Scale',
      'COMBXYZ',
      [
        input('X', 'VALUE', 1, 'X'),
        input('Y', 'VALUE', 1, 'Y'),
        input('Z', 'VALUE', 1, 'Z'),
      ],
      [output('Vector', 'VECTOR', [1, 1, 1], 'Vector')],
      { default_label: 'Combine XYZ' },
    ),
  ],
  [
    'Instance on Points',
    node(
      'Instance on Points',
      'INSTANCE_ON_POINTS',
      [
        input('Points', 'GEOMETRY', null, 'Points'),
        input('Selection', 'BOOLEAN', true, 'Selection'),
        input('Instance', 'GEOMETRY', null, 'Instance'),
        input('Pick Instance', 'BOOLEAN', false, 'Pick Instance'),
        input('Instance Index', 'INT', 0, 'Instance Index'),
        input('Rotation', 'VECTOR', [0, 0, 0], 'Rotation'),
        input('Scale', 'VECTOR', [1, 1, 1], 'Scale'),
      ],
      [output('Instances', 'GEOMETRY', null, 'Instances')],
      { default_label: 'Instance on Points' },
    ),
  ],
  [
    'Realize',
    node(
      'Realize',
      'REALIZE_INSTANCES',
      [input('Geometry', 'GEOMETRY', null, 'Geometry')],
      [output('Geometry', 'GEOMETRY', null, 'Geometry')],
      { default_label: 'Realize Instances' },
    ),
  ],
  [
    'Main Circle',
    node(
      'Main Circle',
      'CURVE_PRIMITIVE_CIRCLE',
      [
        input('Resolution', 'INT', 28, 'Resolution'),
        input('Radius', 'VALUE', 3.9, 'Radius'),
      ],
      [output('Curve', 'GEOMETRY', null, 'Curve')],
      {
        default_label: 'Curve Circle',
        mode: 'RADIUS',
      },
    ),
  ],
  [
    'Resample Circle',
    node(
      'Resample Circle',
      'RESAMPLE_CURVE',
      [
        input('Curve', 'GEOMETRY', null, 'Curve'),
        input('Selection', 'BOOLEAN', true, 'Selection'),
        input('Count', 'INT', 96, 'Count'),
        input('Length', 'VALUE', 0.1, 'Length'),
      ],
      [output('Curve', 'GEOMETRY', null, 'Curve')],
      {
        default_label: 'Resample Curve',
        mode: 'COUNT',
        keep_last_segment: true,
      },
    ),
  ],
  [
    'Set Curve Radius',
    node(
      'Set Curve Radius',
      'SET_CURVE_RADIUS',
      [
        input('Curve', 'GEOMETRY', null, 'Curve'),
        input('Selection', 'BOOLEAN', true, 'Selection'),
        input('Radius', 'VALUE', 0.12, 'Radius'),
      ],
      [output('Curve', 'GEOMETRY', null, 'Curve')],
      { default_label: 'Set Curve Radius' },
    ),
  ],
  [
    'Profile Circle',
    node(
      'Profile Circle',
      'CURVE_PRIMITIVE_CIRCLE',
      [
        input('Resolution', 'INT', 12, 'Resolution'),
        input('Radius', 'VALUE', 0.14, 'Radius'),
      ],
      [output('Curve', 'GEOMETRY', null, 'Curve')],
      {
        default_label: 'Curve Circle',
        label: 'profile',
        mode: 'RADIUS',
      },
    ),
  ],
  [
    'Curve to Mesh',
    node(
      'Curve to Mesh',
      'CURVE_TO_MESH',
      [
        input('Curve', 'GEOMETRY', null, 'Curve'),
        input('Profile Curve', 'GEOMETRY', null, 'Profile Curve'),
        input('Scale', 'VALUE', 1, 'Scale'),
        input('Fill Caps', 'BOOLEAN', false, 'Fill Caps'),
      ],
      [output('Mesh', 'GEOMETRY', null, 'Mesh')],
      { default_label: 'Curve to Mesh' },
    ),
  ],
  [
    'Ring Lift',
    node(
      'Ring Lift',
      'TRANSFORM',
      [
        input('Geometry', 'GEOMETRY', null, 'Geometry'),
        input('Translation', 'VECTOR', [0, 0.4, 0], 'Translation'),
        input('Rotation', 'VECTOR', [0, 0, 0], 'Rotation'),
        input('Scale', 'VECTOR', [1, 1, 1], 'Scale'),
      ],
      [output('Geometry', 'GEOMETRY', null, 'Geometry')],
      { default_label: 'Transform Geometry' },
    ),
  ],
  [
    'Join',
    node(
      'Join',
      'JOIN_GEOMETRY',
      [input('Geometry', 'GEOMETRY', null, 'Geometry', true)],
      [output('Geometry', 'GEOMETRY', null, 'Geometry')],
      { default_label: 'Join Geometry' },
    ),
  ],
  [
    'Subdivision',
    node(
      'Subdivision',
      'SUBDIVISION_SURFACE',
      [
        input('Mesh', 'GEOMETRY', null, 'Mesh'),
        input('Level', 'INT', 1, 'Level'),
      ],
      [output('Mesh', 'GEOMETRY', null, 'Mesh')],
      { default_label: 'Subdivision Surface' },
    ),
  ],
  [
    'Group Output',
    node(
      'Group Output',
      'GROUP_OUTPUT',
      [input('Geometry', 'GEOMETRY', null, 'Geometry')],
      [],
      { default_label: 'Group Output' },
    ),
  ],
])

link(nodes, 'Ground', 'Mesh', 'Distribute Points', 'Mesh')
link(nodes, 'Scatter Density', 'Value', 'Distribute Points', 'Density')
link(nodes, 'Scatter Seed', 'Value', 'Distribute Points', 'Seed')

link(nodes, 'Scale Random', 'Value', 'Uniform Scale', 'X')
link(nodes, 'Scale Random', 'Value', 'Uniform Scale', 'Y')
link(nodes, 'Scale Random', 'Value', 'Uniform Scale', 'Z')

link(nodes, 'Distribute Points', 'Points', 'Instance on Points', 'Points')
link(nodes, 'Distribute Points', 'Rotation', 'Instance on Points', 'Rotation')
link(nodes, 'Instance Cube', 'Mesh', 'Instance on Points', 'Instance')
link(nodes, 'Uniform Scale', 'Vector', 'Instance on Points', 'Scale')
link(nodes, 'Instance on Points', 'Instances', 'Realize', 'Geometry')

link(nodes, 'Main Circle', 'Curve', 'Resample Circle', 'Curve')
link(nodes, 'Resample Circle', 'Curve', 'Set Curve Radius', 'Curve')
link(nodes, 'Set Curve Radius', 'Curve', 'Curve to Mesh', 'Curve')
link(nodes, 'Profile Circle', 'Curve', 'Curve to Mesh', 'Profile Curve')
link(nodes, 'Curve to Mesh', 'Mesh', 'Ring Lift', 'Geometry')

link(nodes, 'Realize', 'Geometry', 'Join', 'Geometry')
link(nodes, 'Ring Lift', 'Geometry', 'Join', 'Geometry')
link(nodes, 'Join', 'Geometry', 'Subdivision', 'Mesh')
link(nodes, 'Subdivision', 'Mesh', 'Group Output', 'Geometry')

export const sampleNodeTree: BlenderNodeTree = {
  name: 'Scatter Ring Showcase',
  nodes: Array.from(nodes.values()),
}
