# Independent review: the overview (lesson 0)

Reviewer: a fresh Fable 5.2 agent, read-only, 2026-12-11, against commit `6956b24`, where the page was prose, two lists and two tables. It checked every number and statement of `learn/src/lessons/Overview.tsx` against `model/model_minimind.py`, `learn/public/results/residual.json`, the argument defaults of the eight trainers, the files in `dataset/` (lines counted, sizes measured, first lines read), every `out/runs/local_*/run.json`, the split records in `out/data/`, the downloads in `out/`, and the header and first paragraph of each lesson. Then it read the prose as a first-time reader. It ran nothing on the GPU and did not open the page in a browser.
Each finding below was checked again before it was acted on. Status values: open, fixed, answered.

Outcome: the arithmetic stood (parameter counts, line counts, file sizes, hours and run counts per lesson, trainer defaults, file names). 25 findings, all fixed. After the review the lists and tables were replaced by five figures (`OverviewFigures.tsx`), which no reviewer has read.

## Findings, most serious first

| # | Kind | Finding | Status |
|---|---|---|---|
| 1 | misleading | The cost table gave the extent of a run only for lessons 7 and 8, so the hours of lessons 10, 12 and 13 read as the cost of a default run. They are cut down: lesson 10 reads 96,000 of 905,718 conversations once (default six passes), lessons 12 and 13 train on 400 conversations each (`out/data/distill_split.json`, `rl_split.json`, `agent_split.json`). The page now says so. | fixed |
| 2 | wrong | Lesson 14 was listed with no downloads. Its script reads two copies of the published model folder and one add-on in `out/downloads` (0.27 GB) and fetches two benchmark test sets. The downloads chart has the row and the total is 8.2 GB; the test sets are named as not counted. Lesson 14's own header has the same gap and is not changed here. | fixed |
| 3 | wrong | Lesson 7 uses two pretraining runs: `local_pretrain` (8,310 s) and `local_pretrain_first_steps` (347 s). The chart says 2 runs and 2.4 hours, and the total is 27.1 hours. | fixed |
| 4 | gap | CISPO, the default loss of `train_grpo.py` and part of lesson 12's title, was never named. The lesson 12 card names it. | fixed |
| 5 | wrong | "Lessons 9 to 13 work from the released chat model" does not hold for six of lesson 10's seven runs, which train a small student from random numbers with the released model as teacher. Reworded. | fixed |
| 6 | unsupported | "Other programs shared the card during the two long runs" is recorded for the fine-tuning run only. The sentence now speaks of the fine-tuning run alone. | fixed |
| 7 | unsupported | "so as not to undo what the model already does" was given as the reason for the small learning rates without a source. The page now quotes the one stated reason, the help text of `train_dpo.py` ("避免遗忘", to avoid forgetting), which the reviewer's search had missed. | fixed |
| 8 | imprecise | "A second model gives each reply a score" left out the fixed rule terms of the reward. The card and the figure say "a reward model's rating plus a few fixed rules". | fixed |
| 9 | imprecise | "19,502 lines" and "39,988 lines" did not say what a line is. Now "conversations, used for their questions" and "conversations, 20,000 of them with tools" (counted). | fixed |
| 10 | wrong | "Every parameter starts as a random number" is not true of the norm weights, which start at one. Removed. | fixed |
| 11 | wrong | "A stage loads the parameters from a file" is not true of the first stage. Reworded. | fixed |
| 12 | overstated | "lessons 1 to 6 read it from the first line to the last". Reworded to "follow it from the text going in to the token coming out". | fixed |
| 13 | unclear | Three unclear referents in the sentence on the two long runs. Rewritten with the runs named. | fixed |
| 14 | wrong | "the information thins out" from top to bottom is false at distillation, which is told more. The paragraph now splits the stages in two groups. | fixed |
| 15 | contradiction | "a right answer at each position" against "for part of the text". Now "at each position they count". | fixed |
| 16 | wrong | "The fourth column tells the same story from the other side." It does not. The learning rates have their own figure and paragraph. | fixed |
| 17 | wrong | "nothing in the code above": there was no code above. | fixed |
| 18 | unclear | "most of them share the loop" before any training loop was named. Now "the same training steps". | fixed |
| 19 | unclear | "the finished model" has no referent after five parallel files. Now "the released chat model". | fixed |
| 20 | gap | The opening promises one path, the figure ends in five separate stages. The page says they are separate ends and that lesson 13 trains tool use with a reward. | fixed |
| 21 | unclear | "A second model" meant the teacher in one row and the reward model in the next. Each is named. | fixed |
| 22 | unclear | "Score" carried four meanings. It is kept for the model's 6,400 outputs; the others are "probability", "reward" and "benchmark result". | fixed |
| 23 | gap | "decoder-only", LoRA, DPO, PPO, GRPO and RL were never written out. They are, once each. "Agentic RL" is kept as the short name of lesson 13. | fixed |
| 24 | misleading | The ReAct citation stood beside the stage name as if the paper introduced the training method. It now stands beside "the loop of replies and tool calls". | fixed |
| 25 | filler | "Two things about this picture are worth holding on to", "quickly", and the sentence on bracketed numbers said twice. Cut. | fixed |

Other gaps the reviewer listed for a first-time reader: the mixture-of-experts variant (now in the feed-forward panel and the distillation card), where order and accumulation enter (the attention and add panels), that the fine-tuning file already contains tool calls (the fine-tuning card, about 9% by `learn/public/results/data.json`), and whether the lessons must be read in order (one sentence). What to expect of a model this small, and whether the measurement scripts of lessons 7 to 13 need a GPU, are not answered on the page.

## Not checked by the reviewer

The GPU time of the measurement scripts, the size of lesson 14's benchmark downloads, the two universal statements ("every result says which kind it came from", "an English reading stands beside it"), the content of the cited papers, and the rendered page.
