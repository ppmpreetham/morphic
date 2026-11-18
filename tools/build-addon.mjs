// Packages the Blender add-on (blender_addon/ + the shared serializers in tools/blender/)
// into public/morphic-blender-addon.zip, which Blender installs via
// Preferences > Get Extensions > Install from Disk. The web app serves the same file.
//
//   node tools/build-addon.mjs
import { mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { dirname, join } from "node:path"
import { fileURLToPath } from "node:url"
import { deflateRawSync } from "node:zlib"

const root = join(dirname(fileURLToPath(import.meta.url)), "..")
const output = join(root, "public", "morphic-blender-addon.zip")

const files = [
  ["blender_manifest.toml", "blender_addon/blender_manifest.toml"],
  ["__init__.py", "blender_addon/__init__.py"],
  ["gn_payload.py", "tools/blender/gn_payload.py"],
  ["gn_serialize.py", "tools/blender/gn_serialize.py"],
  ["gn_scene.py", "tools/blender/gn_scene.py"],
]

const crcTable = Array.from({ length: 256 }, (_, n) => {
  let c = n
  for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
  return c >>> 0
})

function crc32(buffer) {
  let crc = 0xffffffff
  for (const byte of buffer) crc = crcTable[(crc ^ byte) & 0xff] ^ (crc >>> 8)
  return (crc ^ 0xffffffff) >>> 0
}

// Fixed timestamp keeps the archive byte-identical between builds.
const DOS_TIME = 0
const DOS_DATE = (2026 - 1980) << 9 | 1 << 5 | 1

const local = []
const central = []
let offset = 0
for (const [name, source] of files) {
  const data = readFileSync(join(root, source))
  const compressed = deflateRawSync(data, { level: 9 })
  const nameBytes = Buffer.from(name, "utf8")
  const crc = crc32(data)

  const header = Buffer.alloc(30)
  header.writeUInt32LE(0x04034b50, 0)
  header.writeUInt16LE(20, 4) // version needed
  header.writeUInt16LE(0x0800, 6) // UTF-8 names
  header.writeUInt16LE(8, 8) // deflate
  header.writeUInt16LE(DOS_TIME, 10)
  header.writeUInt16LE(DOS_DATE, 12)
  header.writeUInt32LE(crc, 14)
  header.writeUInt32LE(compressed.length, 18)
  header.writeUInt32LE(data.length, 22)
  header.writeUInt16LE(nameBytes.length, 26)
  local.push(header, nameBytes, compressed)

  const entry = Buffer.alloc(46)
  entry.writeUInt32LE(0x02014b50, 0)
  entry.writeUInt16LE(20, 4) // version made by
  entry.writeUInt16LE(20, 6)
  entry.writeUInt16LE(0x0800, 8)
  entry.writeUInt16LE(8, 10)
  entry.writeUInt16LE(DOS_TIME, 12)
  entry.writeUInt16LE(DOS_DATE, 14)
  entry.writeUInt32LE(crc, 16)
  entry.writeUInt32LE(compressed.length, 20)
  entry.writeUInt32LE(data.length, 24)
  entry.writeUInt16LE(nameBytes.length, 28)
  entry.writeUInt32LE(offset, 42)
  central.push(entry, nameBytes)

  offset += header.length + nameBytes.length + compressed.length
}

const centralSize = central.reduce((sum, part) => sum + part.length, 0)
const end = Buffer.alloc(22)
end.writeUInt32LE(0x06054b50, 0)
end.writeUInt16LE(files.length, 8)
end.writeUInt16LE(files.length, 10)
end.writeUInt32LE(centralSize, 12)
end.writeUInt32LE(offset, 16)

mkdirSync(dirname(output), { recursive: true })
writeFileSync(output, Buffer.concat([...local, ...central, end]))
console.log(`Blender add-on -> ${output}`)
