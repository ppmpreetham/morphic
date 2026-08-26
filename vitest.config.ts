import { fileURLToPath } from "node:url"
import { defineConfig } from "vitest/config"

export default defineConfig({
  resolve: {
    // three-mesh-bvh ships an ESM build whose internal self-imports break under
    // Node; tests mock it (see tests/mocks.ts), so pin resolutions to ESM here.
    alias: [
      {
        find: /^three-mesh-bvh$/,
        replacement: fileURLToPath(
          new URL("./node_modules/three-mesh-bvh/src/index.js", import.meta.url),
        ),
      },
    ],
  },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    setupFiles: ["./tests/mocks.ts"],
    testTimeout: 30000,
    server: {
      deps: {
        inline: [/three-mesh-bvh/, /three-bvh-csg/],
      },
    },
  },
})
