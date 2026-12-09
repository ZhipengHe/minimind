// Checks every lesson against the repository as it is now:
//   - each code excerpt and each note still finds its line in the source file,
//   - each citation points at a reference that exists,
//   - each experiment's result file is present,
//   - each result file passes the checks its lesson registered (a Chinese reply with no English line, for one).
// It renders every lesson once on the server, where those problems are collected.
// Run with `pnpm check` from learn/.
import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToString } from 'react-dom/server';
import { createServer } from 'vite';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const server = await createServer({ root, appType: 'custom', logLevel: 'error', server: { middlewareMode: true } });
let failed = 0;
try {
  const { lessons } = await server.ssrLoadModule('/src/lessons/index.ts');
  const { excerptProblems } = await server.ssrLoadModule('/src/lib/excerpt.ts');
  const { experimentFiles, resultChecks } = await server.ssrLoadModule('/src/components.tsx');
  for (const lesson of lessons) {
    if (!lesson.page) continue;
    excerptProblems.length = 0;
    experimentFiles.clear();
    const problems = [];
    try {
      renderToString(createElement(lesson.page));
    } catch (error) {
      problems.push(`does not render: ${error.message}`);
    }
    problems.push(...excerptProblems);
    for (const file of experimentFiles) {
      if (!existsSync(resolve(root, 'public/results', file))) problems.push(`result file missing: public/results/${file}`);
    }
    console.log(`${problems.length ? 'FAIL' : 'ok  '} ${lesson.slug}`);
    for (const p of problems) console.log(`     ${p}`);
    failed += problems.length;
  }
  for (const check of resultChecks) {
    const file = resolve(root, 'public/results', check.file);
    if (!existsSync(file)) continue;
    const problems = check.problems(JSON.parse(readFileSync(file, 'utf8')));
    console.log(`${problems.length ? 'FAIL' : 'ok  '} results/${check.file}`);
    for (const p of problems) console.log(`     ${p}`);
    failed += problems.length;
  }
} finally {
  await server.close();
}
if (failed) {
  console.error(`${failed} problem${failed === 1 ? '' : 's'}`);
  process.exit(1);
}
