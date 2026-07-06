import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev server proxies /api to the FastAPI observability backend so the UI can
// call same-origin during development; the production build is static and the
// backend can serve it directly.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5892,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8848', changeOrigin: true },
    },
  },
  build: { outDir: 'dist' },
})
