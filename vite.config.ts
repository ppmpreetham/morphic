import { defineConfig } from 'vite'
import react, { reactCompilerPreset } from '@vitejs/plugin-react'
import babel from '@rolldown/plugin-babel'
import typegpu from 'unplugin-typegpu/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    typegpu(),
    react(),
    babel({ presets: [reactCompilerPreset()] })
  ],
  build: {
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('node_modules')) {
            return
          }
          if (id.includes('@react-three/drei')) {
            return 'drei-vendor'
          }
          if (id.includes('@react-three/fiber')) {
            return 'fiber-vendor'
          }
          if (id.includes('react') || id.includes('scheduler')) {
            return 'react-vendor'
          }
          if (id.includes('three')) {
            return 'three-vendor'
          }
          if (id.includes('typegpu')) {
            return 'typegpu-vendor'
          }
        },
      },
    },
  },
})
