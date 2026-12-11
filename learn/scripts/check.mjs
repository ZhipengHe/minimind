// Checks every lesson against the repository as it is now:
//   - each code excerpt and each note still finds its line in the source file,
//   - each citation points at a reference that exists,
//   - each experiment's result file is present,
//   - each result file passes the checks its lesson registered (a Chinese reply with no English line, for one),
//   - every repository file outside learn/ is as it is at the MiniMind commit named in src/versions.ts,
//   - the path printed above each excerpt is the file the excerpt was read from.
// It renders every lesson once on the server, where the first problems are collected.
// Run with `pnpm check` from learn/.
//
// `pnpm compare <ref>` (for example `pnpm compare upstream/master` after `git fetch upstream`) checks
// nothing. It lists the files that differ between that commit and <ref>, and under each the pages
// and scripts that use it: the work a move to <ref> would start from.
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToString } from 'react-dom/server';
import { createServer } from 'vite';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const repo = resolve(root, '..');
const git = (...args) => execFileSync('git', args, { cwd: repo, encoding: 'utf8' });

/** Repository files that differ between a commit and the working tree, or another commit: [status, path]. */
function changed(from, to) {
  const out = git('diff', '--name-status', '--no-renames', from, ...(to ? [to] : []), '--', '.', ':(exclude)learn');
  return out.split('\n').filter(Boolean).map(line => line.split('\t'));
}

/** Which pages and scripts of the course use which repository file, read from their imports. */
function users() {
  const map = new Map();
  const add = (path, user) => map.set(path, [...new Set([...(map.get(path) ?? []), user])]);
  for (const name of readdirSync(resolve(root, 'src'), { recursive: true })) {
    if (!/\.tsx?$/.test(name)) continue;
    const text = readFileSync(resolve(root, 'src', name), 'utf8');
    for (const [, path] of text.matchAll(/from '@repo\/([^'?]+)/g)) add(path, `src/${name.replaceAll('\\', '/')}`);
  }
  for (const name of readdirSync(resolve(root, 'lab'))) {
    if (!name.endsWith('.py')) continue;
    const text = readFileSync(resolve(root, 'lab', name), 'utf8');
    for (const [, pkg, mod] of text.matchAll(/^\s*from (trainer|model|dataset|scripts)\.(\w+) import/gm)) add(`${pkg}/${mod}.py`, `lab/${name}`);
    for (const [, pkg, mods] of text.matchAll(/^\s*from (trainer|model|dataset|scripts) import ([\w, ]+)/gm)) {
      for (const mod of mods.split(',')) add(`${pkg}/${mod.trim().split(' ')[0]}.py`, `lab/${name}`);
    }
    for (const [, trainer] of text.matchAll(/\b(train_\w+)\.py\b/g)) add(`trainer/${trainer}.py`, `lab/${name}`);
  }
  return map;
}

/** Excerpts whose printed path is not the file they were read from, per lesson file. */
function misnamedExcerpts() {
  const problems = [];
  for (const name of readdirSync(resolve(root, 'src/lessons'))) {
    if (!name.endsWith('.tsx')) continue;
    const text = readFileSync(resolve(root, 'src/lessons', name), 'utf8');
    const imported = new Map([...text.matchAll(/import (\w+) from '@repo\/([^'?]+)\?raw'/g)].map(([, variable, path]) => [variable, path]));
    const excerpts = [...text.matchAll(/<Code\s+source=\{(\w+)\}\s+file="([^"]+)"/g)];
    const written = text.split('<Code').length - 1;
    if (excerpts.length !== written) problems.push(`${name}: ${written - excerpts.length} of ${written} excerpts are written in a form this check cannot read`);
    for (const [, variable, file] of excerpts) {
      if (imported.get(variable) !== file) problems.push(`${name}: an excerpt is headed ${file} and shows ${imported.get(variable) ?? `the unknown source ${variable}`}`);
    }
  }
  return problems;
}

const report = (name, problems) => {
  console.log(`${problems.length ? 'FAIL' : 'ok  '} ${name}`);
  for (const p of problems) console.log(`     ${p}`);
  return problems.length;
};
const server = await createServer({ root, appType: 'custom', logLevel: 'error', server: { middlewareMode: true } });
let failed = 0;
try {
  const { minimind, short } = await server.ssrLoadModule('/src/versions.ts');
  const usedBy = users();
  const used = path => (usedBy.has(path) ? `, used by ${usedBy.get(path).join(', ')}` : '');
  if (process.argv[2] === '--against') {
    const ref = process.argv[3];
    if (!ref) throw new Error('name what to compare with: pnpm compare upstream/master');
    const files = changed(minimind.commit, ref);
    console.log(`${files.length} file${files.length === 1 ? '' : 's'} outside learn/ differ between MiniMind ${short(minimind.commit)} and ${ref}`);
    for (const [status, path] of files) console.log(`  ${{ A: 'added  ', D: 'removed' }[status] ?? 'changed'} ${path}${used(path)}`);
    process.exit(0);
  }
  failed += report(`MiniMind ${short(minimind.commit)} is the code in the repository`, changed(minimind.commit)
    .filter(([status, path]) => status !== 'A' || usedBy.has(path))
    .map(([status, path]) => `${path} ${{ A: 'is not in that commit', D: 'is in that commit and not here' }[status] ?? 'differs from that commit'}${used(path)}`));
  failed += report('excerpt headings', misnamedExcerpts());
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
