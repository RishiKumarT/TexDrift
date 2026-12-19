import { defineConfig } from 'vite'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [tailwindcss()],
  server: {
    proxy: {
      '/api': process.env.API_PROXY || 'http://api:8000',
      '/health': process.env.API_PROXY || 'http://api:8000',
    },
  },
})
