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
})
