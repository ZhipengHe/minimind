# MiniMind Workbook

A course on how a small language model is built and trained, read from the code of
[MiniMind](https://github.com/jingyaogong/minimind). The site is at <https://minimind.zhipenghe.me>.

This folder is the whole course. Everything outside it is MiniMind's own code, kept as it is at the
commit named in `src/versions.ts`. The course is one reader's study of that code and is not
MiniMind's own tutorial.

## Run the site

Needs Node.js and pnpm.

```sh
cd learn
pnpm install
pnpm dev      # http://localhost:5173
```

`pnpm build` type-checks the code and writes the static site to `dist/`.

## What is where

| Path | Holds |
| --- | --- |
| `src/lessons/` | The Overview and the 14 lessons: one main file per page, with its figures and interactive parts in the files beside it |
| `src/versions.ts` | The MiniMind commit and the Hugging Face revisions the course reads |
| `src/references.ts` | Every paper the lessons cite |
| `src/changes.ts` | The entries of the site's list of changes |
| `lab/` | One Python script per lesson: it runs MiniMind's code and writes the lesson's measurements |
| `public/results/` | Those measurements as JSON. Every measured number on a page is drawn from here |
| `scripts/check.mjs` | The check described below |
| `reviews/` | The review record of each lesson |
| `PROGRESS.md` | The working record and the rules the course is built by |
| `wrangler.jsonc` | The deployment settings |

## Measure again

Reading the site needs no download and no GPU, because the pages show saved measurements. To make
a lesson's measurements again, run its script from the repository root, in the Python environment
of MiniMind (`requirements.txt`):

```sh
uv run --python .venv python learn/lab/tokenizer.py
```

Most scripts need the released weights or the training data, and those of lessons 7 to 13 train
models on a GPU. The line under each lesson's title says what that lesson needs, and the Overview
lists what each run cost.

## Check

```sh
pnpm check
```

It fails when a code excerpt no longer matches its file in MiniMind, when a citation or a result
file is missing, or when a file outside `learn/` differs from the commit in `src/versions.ts`.

`pnpm compare upstream/master` changes nothing. It lists what a newer MiniMind would change and
which pages use each changed file. `PROGRESS.md` has the steps for moving to a newer MiniMind.

## Deploy

The site is served by a Cloudflare Worker as static files. A merge into the `learn` branch deploys
it. A pull request against `learn` gets its own preview address, posted as a comment on the pull
request.

## Record a change

When a change is one a returning reader would notice, add an entry to `src/changes.ts` in the same
pull request. The site shows the entries on its Changes page.

## Licence and credit

The text and figures are under CC BY 4.0, the code under Apache-2.0: see [LICENSE.md](LICENSE.md).
The model, the training code, the data and the released weights are the work of jingyaogong and
the contributors of MiniMind.
