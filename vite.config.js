import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    host: '127.0.0.1',
    port: 5173,
  },
  // MediaPipe wasm files are large; let Vite serve them as static assets.
  assetsInclude: ['**/*.wasm', '**/*.task'],
});
