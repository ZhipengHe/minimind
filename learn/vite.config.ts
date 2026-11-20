import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'node:path';

// The lessons import source files from the repository root (the model, the
// trainers, the tokenizer), so the dev server may read one level above learn/.
export default defineConfig({
  plugins: [react()],
  resolve: { alias: { '@repo': resolve(__dirname, '..') } },
  server: { port: 5173, strictPort: true, fs: { allow: ['..'] }, watch: { ignored: ['**/.taste-skill/**', '**/shots/**'] } },
  // Only the lesson app has dependencies to pre-bundle; the home page loads the design kit as plain files.
  optimizeDeps: { entries: ['lessons/index.html'] },
  build: {
    // public/assets holds the design kit, so bundled files go elsewhere.
    assetsDir: 'bundle',
    rollupOptions: {
      input: {
        home: resolve(__dirname, 'index.html'),
        lessons: resolve(__dirname, 'lessons/index.html'),
      },
    },
  },
});
