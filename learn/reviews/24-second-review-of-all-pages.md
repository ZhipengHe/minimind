# Second review of all pages

An independent review of the Overview, lessons 1 to 14, the list of changes and the footer.
Nothing but this file was changed. MiniMind's code was read at the pinned commit `96de892`
(the checkout has no difference from it outside `learn/`, and the commit's date is 26 November
2026, as `learn/src/versions.ts` says).

Each finding gives: the place, the kind (wrong, misleading, unclear, broken, cosmetic), what is
wrong, the evidence, and the smallest change that fixes it. Within a page the most serious
finding comes first.

## Overview

Checked: the parameter count and its three parts against a count of `model/model_minimind.py`
(63,912,192; 70.1%, 22.2%, 7.7%), every learning rate and default against the trainers'
`argparse` lines, the checkpoint names, the hours and downloads totals, the line counts and the
tool-conversation share against `public/results/data.json`.

1. **Place:** `learn/src/lessons/Overview.tsx:33-34`, opening paragraph.
   **Kind:** misleading.
   **What:** "written directly in PyTorch, with no higher-level library hiding a step" is too
   strong. The model class inherits from the `transformers` library and takes its activation
   from it, and lesson 1 itself says the tokenizer's merges run inside a Rust library.
   **Evidence:** `model/model_minimind.py:3-5` (imports `PreTrainedModel`, `GenerationMixin`,
   `PretrainedConfig`, `ACT2FN`), `model/model_minimind.py:239`; `trainer/train_tokenizer.py`
   (the `tokenizers` library trains the merges).
   **Fix:** "the model and every training loop are written out in PyTorch; `transformers` supplies
   only the base class, the tokenizer loader and the saving format".

2. **Place:** `learn/src/lessons/OverviewFigures.tsx:460`, figure title "What the course's runs
   cost on this machine" (and the same phrase "on this machine" in lessons 2 and 4).
   **Kind:** unclear.
   **What:** A reader of a public site has no "this machine". The title does not say which
   machine the hours belong to.
   **Evidence:** the title string itself; the card is named only in the text below the figure, `Overview.tsx:129`.
   **Fix:** name the card in the title ("on one RTX 4500 Ada", as `Overview.tsx:129` says).

## 1. Tokenizer

Checked: the merge count and the first merges against `model/tokenizer.json`, the 36 special
tokens against `trainer/train_tokenizer.py`, the worked counts in the merge demo, the
embedding-table arithmetic, every number against `public/results/tokenizer.json`, the README
figures quoted, the Zouhar bound and the GPT-2 claims.

1. **Place:** `learn/src/references.ts`, entry `zouhar2023`, shown under "Sources" of lesson 1.
   **Kind:** wrong.
   **What:** The venue reads "ACL 2023". The paper is in *Findings of ACL 2023*, a separate
   volume. The registry writes "Findings of EMNLP" for three other entries, so the difference is
   one the list itself makes.
   **Evidence:** DOI 10.18653/v1/2023.findings-acl.38 (ACL Anthology id `2023.findings-acl.38`;
   OpenAlex W4385571315 gives the same volume).
   **Fix:** change the venue to "Findings of ACL 2023".

2. **Place:** `learn/src/lessons/Tokenizer.tsx:490`, section on the rank and frequency chart.
   **Kind:** cosmetic.
   **What:** The text says the slope holds "up to rank 1,000", but the slope was fitted on ranks
   10 to 1,000.
   **Evidence:** `learn/public/results/tokenizer.json`, key `slope_ranks_10_to_1000`.
   **Fix:** "between ranks 10 and 1,000".

## 2. Data

Checked: every note on `PretrainDataset`, `SFTDataset` and the pre- and post-processing against
`dataset/lm_dataset.py`; the three quoted papers; every number against
`public/results/data.json` (perplexity 5.74, 0.692 bits per byte, 19.4% truncated, 39.2%
padding, 83.5% graded, the end-marker losses).

1. **Place:** `learn/src/lessons/DataDemos.tsx:155-161`, the figure "Maximum length: what is cut
   against what is wasted".
   **Kind:** cosmetic.
   **What:** The histogram has a label for the horizontal range only. Bar heights have no axis and
   no unit; counts appear only in hover text, which a touch reader never sees.
   **Evidence:** the markup at those lines has no vertical axis or label.
   **Fix:** add "share of samples" with one or two ticks, or print the tallest bar's value.

## 3. Embeddings and the residual stream

Checked: every note against `model/model_minimind.py` (embedding, tied output layer, RMSNorm,
the block's two additions), and every number against `public/results/residual.json` (row norms,
stream growth of 19 times, cosines, norm gains, the lens table, the France logit rebuilt from
its formula).

1. **Place:** `learn/src/lessons/Embeddings.tsx:467`, note on the learning-rate schedule excerpt.
   **Kind:** cosmetic.
   **What:** The note says the angle is 0 at step 0, which gives the full learning rate. The
   excerpt it annotates says the loops pass one-based steps and that step 0 is before the first
   update, so the first update never has the full rate exactly.
   **Evidence:** `trainer/trainer_utils.py:59` (the docstring quoted in the excerpt).
   **Fix:** "at the first step the angle is almost 0, so the rate is almost the full one".

## 4. Attention

Checked: every note against `model/model_minimind.py` (the fast-path condition, the mask, key
and value repetition, the query and key norms, the rotation, the cache), and every number
against `public/results/attention.json` (cache sizes, spreads, RoPE pairs, the YaRN counts of 9,
12 and 27 pairs recomputed from the code, the window measurements, the pair test, the copy
losses). The cache stepper's counts were recomputed by hand and are right.

1. **Place:** `learn/src/lessons/Attention.tsx:708-711`, section on the trained window.
   **Kind:** unclear.
   **What:** "In a sample of 5,000 pretraining texts ... 14.5% have their end marker in the last
   place" sits badly beside lesson 2, which says 19.4% of pretraining texts are cut at the same
   340-token window. The two samples differ: this one is the first 5,000 lines of the file, the
   other a uniform random 4,000. The page says neither.
   **Evidence:** `learn/lab/attention.py:172` (`islice(f, 5000)`); `learn/lab/data.py:37-39,77`;
   `learn/src/lessons/Data.tsx:425-427`; `data.json` `truncated_share` 0.194.
   **Fix:** write "the first 5,000 lines of the pretraining file" and add that lesson 2's 19.4%
   comes from a random sample.

2. **Place:** `learn/src/lessons/Attention.tsx:764`, text under the copy experiment.
   **Kind:** cosmetic.
   **What:** "After that the loss climbs steadily" although the measured loss dips once on the
   way (0.54 to 0.49 at the eighth copy).
   **Evidence:** `learn/public/results/attention.json`, the copies series.
   **Fix:** drop "steadily".

## 5. Feed-forward and MoE

Checked: every code note against `model/model_minimind.py:132-177` (the gated layer, the width
rule 768π rounded up to 2,432, the router, the weight of exactly 1, the balance loss and its
default coefficient 0.0005), the worked example in the box on the balance loss (0.93), the
gradient formula, the quotations, and the fixed sentences against
`public/results/feedforward.json` (the answers of the four predictions, "5 of 8 blocks", "7 of
8 blocks", the loss bounds of 6.61 and 8.76).

No finding. The words "a consistent but small difference" for a mixture that is lower in 21 of
31 conversations (`FeedForward.tsx:810`) read as too strong to this reviewer, but the first
review of the lesson chose that word (`learn/reviews/05-feed-forward.md`, row 13), so it is
left as decided.

## 6. Decoding and sampling

Checked: every code note against `generate()` at `model/model_minimind.py:262-292` (the order
temperature, penalty, top-k, top-p, draw; the shifted mask; the end-marker handling), the
defaults of each caller against its source, the worked numbers in "Check yourself" (one in
twenty thousand at temperature 0.01), and the quotations and table values from Holtzman et al.

1. **Place:** `learn/src/lessons/Decoding.tsx:771` and the table below it, section "One function,
   several sets of defaults".
   **Kind:** misleading.
   **What:** The page counts four files that call `generate()` and lists their settings. A fifth
   file is missing: the web demo, which passes a temperature from a slider that opens at 0.90 and
   a fixed top-p of 0.85, a pair equal to none of the five rows. A reader who chats through the
   demo samples with settings the table does not show.
   **Evidence:** `scripts/web_demo.py:381` and `:412` (`Thread(target=model.generate, ...)`),
   `:276` (slider 0.6 to 1.2, default 0.90), `:377` (`"top_p": 0.85`). The list is built in
   `learn/lab/decoding.py:123`, which does not read that file. One qualification belongs in the
   fix: the demo loads only a transformers folder (`web_demo.py:201-204`), so its call reaches
   MiniMind's own `generate()` when the folder keeps MiniMind's class and the library's
   `generate` when the folder is the default Qwen3 one (lesson 14, "The same weights in another
   layout"). The same holds for `eval_llm.py` and the server when they are given a folder.
   **Fix:** add a row for `scripts/web_demo.py` (temperature 0.9, top-p 0.85) with that
   qualification, or say that the count leaves the web demo out and why.

## 7. Pretraining

Checked: every note on the loop against `trainer/train_pretrain.py:24-71` and on the schedule
against `trainer/trainer_utils.py:57-63`, the step and update counts (1,270,238 texts, 39,695
steps, 4,962 updates), the 19ε bound, the account of the three files written at a save against
`lm_checkpoint`, the box on several GPUs, the five answers of "Check yourself", and the
quotations. The fixed sentences agree with `public/results/pretraining.json`. No finding in the
text.

## 8. Fine-tuning

Checked: the claim that the trainer differs from the pretraining trainer in the dataset class,
the names and six defaults, by a line-by-line `diff` of the two files (true); the notes on
`init_model` against `trainer/trainer_utils.py`; the sums of learning rates (1.36 and 0.31); the
shares 20% and 20% against `dataset/lm_dataset.py:27,35,149`; "250 times lower" for lesson 11;
the README quotation (`README_en.md:735`); the run's two interruptions against
`public/results/fine_tuning.json`. No finding in the text.

## 9. LoRA

Checked: every code note against `model/model_lora.py` (70 lines, as the page says) and
`trainer/train_lora.py` (the rule that only square linear layers get an adapter, which in this
model means the query and output projections, 16 layers; the scale of 1 when no α is given; the
defaults of 10 epochs, rate 1e-4, batch 32, window 340; `torch.compile` switched off at
`train_lora.py:159-161`), the count of eight runs, the length 8.88 of the fresh A matrices, the
quotations from Hu et al., and the fixed sentences against `public/results/lora.json`. One finding,
in the reference list.

1. **Place:** `learn/src/references.ts`, entry `aghajanyan2021`, shown under "Sources" of lesson 9.
   **Kind:** cosmetic.
   **What:** The entry gives the venue as ACL 2021 and the authors as "Aghajanyan, Zettlemoyer and
   Gupta". That is the order of the arXiv version. The ACL 2021 paper lists Aghajanyan, Gupta,
   Zettlemoyer.
   **Evidence:** DOI 10.18653/v1/2021.acl-long.568 (OpenAlex W3118216348 lists Aghajanyan, Gupta,
   Zettlemoyer).
   **Fix:** reorder the authors to match the cited venue.

## 10. Distillation

Checked: every code note against `trainer/train_distillation.py:25-90` and its defaults at
`:144-168` (six epochs, rate 5e-6, α 0.5, temperature 1.5, MoE teacher, the teacher run outside
`autocast`), the closed form of the gradient on one score, the size of the small student
(9,834,240 weights, recounted from the model code), the 96,000 training conversations and 3,000
steps, the README wording on black-box and white-box distillation (`README_en.md:770-772`), and
the quotations from Hinton et al. and Sanh et al. No finding in the text.

## 11. Preference tuning with DPO

Checked: every code note against `trainer/train_dpo.py:24-49,53-81,124-147` (the summed
log-probabilities, the halves of the batch, β 0.15 reaching the loss through the call at
`:214`, rate 4e-8 with its help text), the dataset's removal of the empty thinking block in
four pairs of five (`dataset/lm_dataset.py:149`), the spacings of the three number formats
(recomputed: 9.3e-10, 7.6e-6 and 6.1e-5 around 0.015), "one in eight" halfway values, the 4,042
steps with a last batch of two pairs, σ(−1) = 0.27, the README wording (`README_en.md:493,996`)
and the quotations from Rafailov et al. No finding in the text.

## 12. PPO, GRPO and CISPO

Checked: the reward terms against `trainer/train_ppo.py:45-66` and their copy in
`trainer/train_grpo.py`, the reward model's clip at ±3 (`trainer/trainer_utils.py:205`), the
notes on the rollout engine, the GRPO and CISPO loss lines (`train_grpo.py:119-137`) and
defaults (rate 3e-7, groups of 6, batch 2, β 0.1, caps 0.2 and 5), the sign of the logged KL
column (`train_grpo.py:153`), the logged advantage spread 1.0445 = √(12/11), the PPO notes (the
critic as a second copy at `train_ppo.py:380-381`, γ 1 and λ 0.95, two passes, the early stop
that multiplies the loss by zero while the optimizer still steps), the arithmetic on λ (half
every 13.5 tokens, 0.95^200), the fixed seed, the 19,502 prompts and the run sizes against
`public/results/policy_gradients.json`, and the README sentences quoted
(`README_en.md:1153,1170,1191`). No finding in the text.

## 13. Tool use with agentic RL

Checked: the six tools, the 15 cities and the fallback for an unknown city, the converter's
factors (1.8 and 0.5556 with no offset of 32), the error strings, the three turns passed as a
literal at `trainer/train_agent.py:247`, the mask the rollout builds (zeros for the prompt, the
tool results, the template and the end tokens), every branch of `calculate_rewards`, the
packing and the cut at `train_agent.py:255-258`, the end-token search and the loss at
`train_agent.py:280-325`, the log columns at `:331-339`, the defaults (rate 3e-7, 4 rollouts,
768 new tokens, limit 2,500, thinking ratio 0.1), the five "Check your understanding" answers
against the code, the README sentences quoted (`README_en.md:156,1213`), and the 39,988 rows
(20,000 with tools), 400 training prompts, 400 steps at 50 times the rate against
`public/results/agentic_rl.json`. No finding in the text.

## 14. Evaluation and serving

Checked: every note on `eval_llm.py` (the seed drawn per prompt, the bare prompt for a
pretrained file, the cap of 8,192), on `scripts/convert_model.py` (eleven configuration fields,
strict loading into the Qwen3 class, 16-bit folder, the second converter that keeps MiniMind's
class and writes the older weight format) and on `scripts/serve_openai_api.py` (the request
class, the streamer and its queue, the thread with no stop signal, the two finish reasons, the
tag held back across pieces, the address 0.0.0.0:8998, temperature 0 turned into greedy
decoding as lesson 6 says), the README's command, table and rule of √2
(`README_en.md:1617-1651`), the arithmetic of the "Check yourself" answers (0.6 points of 2,376
questions is 14; a split of 4 to 18 has a two-sided chance of 0.0043), the 7,787 questions of
ARC, the 52 subjects of C-Eval, and the fixed sentences on the stream (no `[DONE]` line, no
usage count, no id) against `public/results/serving.json`.

1. **Place:** `learn/src/lessons/Serving.tsx:301-305`, section "One row of the table, run
   again".
   **Kind:** cosmetic.
   **What:** "Two of its options decide what the model reads" introduces two options, and the
   second, `dtype=auto`, does not change what the model reads. It sets the number type of the
   arithmetic, as the same sentence goes on to say.
   **Evidence:** the paragraph itself; `README_en.md:1617` for the command.
   **Fix:** "Two of its options decide what is measured", or "One option decides what the model
   reads and one decides the arithmetic".

2. **Place:** `learn/src/lessons/ServingDemos.tsx:80-84`, the figure "ARC-Easy, test split".
   **Kind:** cosmetic.
   **What:** The number beside each candidate has no name and no unit (it is a sum of
   log-probabilities in nats, or that sum per character), and the bar next to it is not drawn
   from zero: the lowest candidate always gets 8% of the track and the highest all of it. For
   the first question, scores of −42.6 and −49.9 are drawn as a full bar and a stub.
   **Evidence:** `ServingDemos.tsx:83` (`8 + 92 * (value − low) / (high − low)`), and the rendered
   figure for question 1.
   **Fix:** head the column "sum of log-probabilities, nats" (or "nats per character" under the
   other rule) and say under the figure that the bars run from the lowest candidate to the
   highest.

3. **Place:** `learn/src/lessons/Serving.tsx:858`, first note on the converter's code.
   **Kind:** cosmetic.
   **What:** "Eleven numbers describe the architecture". The dictionary has eleven entries, of
   which ten are numbers and one is a flag.
   **Evidence:** `scripts/convert_model.py:43-55`, last entry `tie_word_embeddings`.
   **Fix:** "Eleven settings" or "Ten numbers and one flag".

## Changes page and footer

Checked: the one dated entry of `learn/src/changes.ts` against the pinned commit and its date
in `learn/src/versions.ts`, the licence names in the footer against `learn/LICENSE.md` and the
repository's `LICENSE`, and the page at both widths. No finding.

## Closing

### Findings that span pages

1. **Place:** lesson 6 ("One function, several sets of defaults") and lesson 14 (the opening and
   "A server in one file").
   **Kind:** unclear.
   **What:** The course reads three of the five files in `scripts/` and never says the other two
   exist. `scripts/web_demo.py` is the chat page the README's quick start tells a reader to run,
   and `scripts/chat_api.py` is a client for the very server lesson 14 reads. Lesson 14 says the
   repository answers "how does another program talk to it" with "a converter and a small web
   server", so a reader who opens the folder finds two programs the last lesson gave no place.
   **Evidence:** `scripts/` holds `chat_api.py`, `convert_model.py`, `eval_toolcall.py`,
   `serve_openai_api.py`, `web_demo.py`; `README_en.md:291-293` (the quick start); a search of
   `learn/src/` finds neither `web_demo` nor `chat_api`.
   **Fix:** one sentence in lesson 14 that names both files and says what each is, together with
   the row asked for under lesson 6.

2. **Place:** every structure diagram drawn with the shared boxes (`learn/src/figures.tsx:419`,
   class `fig-box__sub` at `learn/src/figures.css:122`), on all lesson pages.
   **Kind:** cosmetic.
   **What:** At a window of 400 px the second line of each box and the labels on the arrows are
   drawn at about 8 px (measured 7.9 to 8.3 px on every lesson page), because the drawing is
   scaled down as a whole. The text can still be read on a sharp screen but is well under the
   13 px of the figure notes. The wide diagrams that scroll sideways inside their frame keep
   the same small size.
   **Evidence:** measured in the rendered pages at 400 px with the type size multiplied by the
   drawing's scale; `figures.css:122` sets 11 px before scaling.
   **Fix:** give the scrolling frame a larger least width on narrow windows so that the scale
   stays near 1, or raise the label size in the narrow layout.

The wording "on this machine" (Overview finding 2) recurs in the experiment captions of
lessons 7 to 14. Naming the card once on each of those pages, or linking to the Overview's
table, settles all of them.

### What was checked, and how

- The fifteen lesson files, the list of changes and the footer were read in source in full.
  The figure and demo files were read where a statement in the text depended on them. They
  were not all read line by line.
- The pages were rendered from this worktree on port 5184 at 1280 px and 400 px. On all 16
  routes at both widths: no horizontal overflow of the page, no element outside the window
  that is not inside a scrolling frame, no formula that failed to typeset, no console error,
  and no "undefined" or "NaN" in the text.
- Controls were tested mechanically: a script pressed every button, moved every slider to both
  ends, chose in every choice and opened every folded section, and loaded every experiment's
  result. That shows no control raises an error and no result is missing. It does not show
  that each control teaches what it should, which was judged by hand only for the controls
  named in the findings.
- Figures were checked by a script over the rendered pages at 1280 px with every result
  loaded (about 300 figure frames). It listed each frame without a drawing, a chart or a
  control, and each chart without an axis title. Outside the code listings it found three
  frames to look at, and all three are real figures: the Overview's learning-rate plot, lesson
  13's reward ledger and lesson 14's scored question. No frame holds only a list or a table.
  The bar charts carry their quantity and unit in the title and print each value beside its
  bar. Whether every chart shows what its caption says was not checked figure by figure.
- Reference entries were compared with the publishers' records through OpenAlex for 39 of the
  94 entries, chosen as the conference and journal papers whose venue or author list could be
  mistaken (all 39 found; two findings above). The other 55, mostly arXiv preprints, technical
  reports and books, were checked from memory only. All 94 entries are cited by at least one
  page.
- No em dash stands inside a sentence anywhere in `learn/src/`. The three that exist are
  table cells that mean "not applicable".
- The earlier records in `learn/reviews/` were searched for each finding after the findings
  were formed, and the matching rows were read. They were not read from end to end. Two
  findings were dropped: the opening value of the length slider in lesson 2 (already
  corrected, and my reading of the code was wrong) and the word "consistent" in lesson 5
  (decided by the first review). The first review of lesson 6 counted the callers of
  `generate()` as four files, so the finding there is new.

### What could not be checked

- Quotations from papers were checked against memory of the papers, not against their text.
  Three are worth a look by whoever holds the PDFs: the YaRN sentence at
  `learn/src/lessons/Attention.tsx:968-969`, the "regularized less" sentence from Loshchilov and
  Hutter in lesson 7, and the sentence on task clusters from Wei et al. in lesson 8.
- No training and no script of `learn/lab/` was run, so the result files were taken as given.
  Their numbers were compared with the text and, where the arithmetic is closed, recomputed.
- The README's claim about how its sample replies were made, repeated in lesson 14's first
  section, has no source in the repository to check it against.
- The appearance of the pages was judged from measurements and four screenshots, not from a
  full visual pass of every figure at both widths.
