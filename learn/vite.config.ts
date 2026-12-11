import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'node:path';

// The lessons import source files from the repository root (the model, the
// trainers, the tokenizer), so the dev server may read one level above learn/.
export default defineConfig({
  plugins: [react()],
  resolve: { alias: { '@repo': resolve(__dirname, '..') } },
  server: { port: 5173, strictPort: true, fs: { allow: ['..'] }, watch: { ignored: ['**/.taste-skill/**', '**/shots/**'] } },
  // The page is named, so the dependency scan does not wander into the ignored folders beside it.
  optimizeDeps: { entries: ['index.html'] },
});
