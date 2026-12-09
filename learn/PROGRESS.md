# Course build: progress and rules

This file is the working record for building the 14 lessons. Read it first when resuming work.

## Rules

- Every change stays inside `learn/`. Upstream files are read, never edited.
- Datasets, weights and run outputs are local only (`dataset/*.jsonl`, `out/`, `checkpoints/` are excluded from git). Stage files by path; never `git add -A`.
- The repository's trainer scripts run unmodified. Scripts in `learn/lab/` only launch them, parse their logs and probe the resulting models.
- A number that comes from a run is rendered from the JSON in `learn/public/results/`, never typed into the lesson text. Results from the author's released weights are labelled as such, apart from this machine's runs.
- References live in one registry (`learn/src/references.ts`), each verified once against the paper's own page. Classic, canonical sources first; a recent paper only where no classic covers the point.
- Released weights are in `out/released/`, the reward model in `out/reward/`, this machine's runs in `out/runs/<name>/`.

## Definition of done, for every lesson

1. The lesson reads the real code: every `<Code>` note carries a text anchor, and `pnpm check` passes.
2. At least one experiment in `learn/lab/` ran on this machine and wrote its JSON; the page loads it on request.
3. At least one interactive demo that explains the lesson's central mechanism.
4. Predict-first questions whose answers were computed, not recalled.
5. Theory sized to the topic: derivations where the lesson is about a formula, experiments where it is about behaviour.
6. Sources verified against their own pages, with back-references working.
7. `pnpm exec tsc --noEmit` passes and the page was opened in a browser and exercised.
8. An independent reviewer (fresh agent, Fable 5.2) checked it against the code and the papers; each finding was verified and then fixed or answered.
9. Committed.

## Status

| # | Lesson | Reads | State |
|---|---|---|---|
| 1 | Tokenizer | `trainer/train_tokenizer.py` | done: written, reviewed, findings applied (`reviews/01-tokenizer.md`) |
| 2 | Data and the objective | `dataset/lm_dataset.py` | done: written, reviewed, findings applied (`reviews/02-data.md`) |
| 3 | Embeddings, norms and the residual stream | `model/model_minimind.py` | done: written, reviewed, findings applied (`reviews/03-embeddings.md`) |
| 4 | Attention and RoPE | `model/model_minimind.py` | done: written, reviewed, review applied (`reviews/04-attention.md`); rerun after the local pretraining run, which added the control row |
| 5 | Feed-forward and MoE | `model/model_minimind.py` | done: written, reviewed, review applied (`reviews/05-feed-forward.md`) |
| 6 | Decoding and sampling | `model/model_minimind.py` | written and committed; independent review requested, findings to be applied to `reviews/06-decoding.md` |
| 7 | Pretraining | `trainer/train_pretrain.py` | page and script written (`lab/pretraining.py`); waiting on the experiment; the findings on context, memory and clipping are still to be written from its numbers |
| 8 | Supervised fine-tuning | `trainer/train_full_sft.py` | script drafted and not yet run (`lab/fine_tuning.py`); references added; page not started |
| 9 | LoRA | `trainer/train_lora.py`, `model/model_lora.py` | not started |
| 10 | Distillation | `trainer/train_distillation.py` | not started |
| 11 | Preference tuning with DPO | `trainer/train_dpo.py` | not started |
| 12 | PPO, GRPO and CISPO | `trainer/train_ppo.py`, `trainer/train_grpo.py` | not started |
| 13 | Tool use with agentic RL | `trainer/train_agent.py`, `trainer/rollout_engine.py` | not started |
| 14 | Evaluation and serving | `eval_llm.py`, `scripts/serve_openai_api.py` | not started |

## Groundwork before Lesson 2

- [x] Downloads finished (datasets, released weights, reward model); log in `out/downloads.log`
- [x] Lesson 1 review findings verified and applied
- [x] `<Code>` notes anchored by text (`show` and `notes` props), checked by `pnpm check`
- [x] Demo stage, player bar and timeline pulled out of `BpeLab` into shared pieces (`src/stage.tsx`)
- [x] Shared reference registry (`src/references.ts`)
- [x] Previous/next links and the done button generated from the lesson index (`src/main.tsx`)
- [x] Every trainer smoke-tested on this machine (all eight run unmodified; `train_agent.py` needs `--num_workers 0` on Windows, and the three RL trainers need `--reward_model_path ../out/reward/internlm2-1_8b-reward`)

## Runs on this machine

Trainers are launched through `learn/lab/run_trainer.py`, which runs them unmodified from `trainer/`, logs to `out/runs/<name>/train.log`, copies the weights at chosen steps to `out/runs/<name>/step_<n>.pth`, and writes `run.json` when the trainer exits. Nothing announces the end of a run, so look at the log at every lesson commit.

- Pretraining, one epoch of `pretrain_t2t_mini.jsonl` (39,695 steps), ran 2026-12-09 16:32 to 18:50 as `local_pretrain` and ended cleanly. Snapshots at steps 500, 1,000, 2,000, 4,000, 8,000, 16,000, 32,000 and 39,695 are in `out/runs/local_pretrain/`, the final weights in `out/local_pretrain_768.pth`, the full-precision resume file in `checkpoints/local_pretrain_768_resume.pth`. Its wall-clock time includes lab scripts that shared the GPU, so it is not a speed figure.
- Fine-tuning, one epoch of `sft_t2t_mini.jsonl` on those weights (56,608 steps), started 2026-12-09 18:51 as `local_sft` (a detached process, so nothing reports its end). Check: last lines of `out/runs/local_sft/train.log`, and `out/runs/local_sft/run.json` once it has ended. If it died, restart from the repository root with
  `.venv\Scripts\python.exe learn/lab/run_trainer.py local_sft --keep 500,1000,2000,4000,8000,16000,32000 -- train_full_sft.py --epochs 1 --save_weight local_sft --from_weight local_pretrain --save_interval 500 --from_resume 1`
- The trainer shuffles with `torch.randperm` under seed 42 plus the epoch number, so the texts of any step can be rebuilt. `lab/pretraining.py` checks this by recomputing the loss logged at step 500 (6.2251) from the snapshot of that step.
- A second pretraining run of the same command, `local_pretrain_first_steps`, logged every step and saved every 32 steps, and was stopped after step 536 (its `run.json` records exit code 1 for that reason). Its logged losses differ from the first run's by at most 0.005 at steps 100 to 500. Lesson 7 uses it for the first 500 steps.
- Lesson 9 runs are queued (2026-12-09 19:36, a detached process; its log is `queue_after_analysis.log` in the session scratchpad, and each run leaves `out/runs/<name>/run.json`). They start when the lesson 6 and 7 experiments end and run one at a time: `local_lora_medical_rank16`, `_rank1`, `_rank4`, `_rank64`, `_rank16_again`, `local_full_medical`, `local_lora_identity_10_epochs`, `local_lora_identity_50_epochs`, then the launcher checks for GRPO, PPO and the agent trainer. The commands are printed by `lab/lora.py prepare`, which also made the split in `out/data/lora_medical_*.jsonl` (392 repeated questions dropped, 1,000 conversations held out). All start from the released `full_sft` weights.
- Run at most one lab script beside the trainer. With four GPU jobs the card ran out of memory, everything slowed to a crawl and the lesson 6 experiment died with a CUDA memory error.
- While the GPU is training, do not record wall-clock figures (cache timing in lesson 4, speed in lessons 6 and 14): time on the CPU or wait. A CPU lab script running beside the trainer also slows its data loading.
- The launcher was exercised with pretraining, fine-tuning, LoRA, distillation and DPO on the small subsets in `out/data/` (2026-12-09). The checks with GRPO, PPO and the agent trainer were stopped before they ran, because four jobs had filled the GPU's memory; run them when the card is free, then remove `out/runs/launcher_check_*`, `out/launcher_check_*_768.pth` and `checkpoints/launcher_check_*`. A snapshot is only kept when the save falls on a logged step, so use a `--log_interval` that divides the `--save_interval`.

## Open facts to keep true

- The final whole-course review should be pointed at the changes no reviewer has read: the diffs of `f2e5615` and `a3eb7c5`, the lesson 3 review commit, `0e302e6` and `64adc9f` (reviews of lessons 4 and 5 applied), the corrections made on 2026-12-09 with lesson 6 (lesson 1: the piece count and the WordPiece source; lesson 4: the control row and "removes part of it"; lesson 5: the agreement question's ranges and the either-sign sentence), and the hand-written English lines in `FeedForwardDemos.tsx`.

- The home page says which lessons need downloads and how large the files are. Re-check those claims once the lessons are written (`sft_t2t_mini.jsonl` is 1.74 GB; the RL lessons need a 3.4 GB reward model).
- Lesson titles appear in `learn/index.html` (twice) and `learn/src/lessons/index.ts`. Lesson 12 covers CISPO as well, which is the default loss in `train_grpo.py` and `train_agent.py`.
- The distillation trainer's default teacher is the MoE model.

## Log

- 2026-12-09: plan agreed; downloads started; Lesson 1 sent for independent review.

## Reference pool (metadata confirmed in OpenAlex on 2026-12-09; add to `references.ts` when a lesson uses one, and read the paper before attributing a specific claim)

Lessons 2 to 6:
- Williams and Zipser (1989), A Learning Algorithm for Continually Running Fully Recurrent Neural Networks, Neural Computation, doi 10.1162/neco.1989.1.2.270
- S. Bengio, Vinyals, Jaitly, Shazeer (2015), Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks, NeurIPS 2015, arXiv 1506.03099
- He, Zhang, Ren, Sun (2016), Deep Residual Learning for Image Recognition, CVPR 2016, doi 10.1109/cvpr.2016.90
- Ba, Kiros, Hinton (2016), Layer Normalization, arXiv 1607.06450
- Zhang and Sennrich (2019), Root Mean Square Layer Normalization, NeurIPS 2019, arXiv 1910.07467
- Xiong et al. (2020), On Layer Normalization in the Transformer Architecture, ICML 2020, arXiv 2002.04745
- Bahdanau, Cho, Bengio (2014), Neural Machine Translation by Jointly Learning to Align and Translate, arXiv 1409.0473
- Su et al. (2021), RoFormer: Enhanced Transformer with Rotary Position Embedding, arXiv 2104.09864 (journal version: Neurocomputing, doi 10.1016/j.neucom.2023.127063)
- Ainslie et al. (2023), GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints, EMNLP 2023, doi 10.18653/v1/2023.emnlp-main.298
- Shazeer (2019), Fast Transformer Decoding: One Write-Head is All You Need, arXiv 1911.02150
- Peng, Quesnelle, Fan, Shippole (2024), YaRN: Efficient Context Window Extension of Large Language Models, ICLR 2024, arXiv 2309.00071
- Henry, Dachapally, Pawar, Chen (2020), Query-Key Normalization for Transformers, Findings of EMNLP 2020, doi 10.18653/v1/2020.findings-emnlp.379
- Dauphin, Fan, Auli, Grangier (2017), Language Modeling with Gated Convolutional Networks, ICML 2017
- Hendrycks and Gimpel (2016), Gaussian Error Linear Units (GELUs), arXiv 1606.08415
- Ramachandran, Zoph, Le (2017), Searching for Activation Functions, arXiv 1710.05941
- Elfwing, Uchibe, Doya (2018), Sigmoid-weighted linear units for neural network function approximation in reinforcement learning, Neural Networks, doi 10.1016/j.neunet.2017.12.012
- Shazeer (2020), GLU Variants Improve Transformer, arXiv 2002.05202
- Jacobs, Jordan, Nowlan, Hinton (1991), Adaptive Mixtures of Local Experts, Neural Computation, doi 10.1162/neco.1991.3.1.79
- Shazeer et al. (2017), Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer, arXiv 1701.06538
- Fedus, Zoph, Shazeer (2021), Switch Transformers, arXiv 2101.03961
- Y. Bengio, Léonard, Courville (2013), Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation, arXiv 1308.3432
- Holtzman, Buys, Du, Forbes, Choi (2020), The Curious Case of Neural Text Degeneration, ICLR 2020, arXiv 1904.09751
- Fan, Lewis, Dauphin (2018), Hierarchical Neural Story Generation, ACL 2018, doi 10.18653/v1/p18-1082
- Keskar, McCann, Varshney, Xiong, Socher (2019), CTRL, arXiv 1909.05858
- Not in OpenAlex, verify from the report itself: Radford, Narasimhan, Salimans, Sutskever (2018), Improving Language Understanding by Generative Pre-Training (GPT-1)
- 2026-12-09: all eight trainers smoke-tested. Trainers always load base weights from `out/<name>_768.pth`, so the released weights are copied there under their own names and this machine's runs use other `--save_weight` names. There is no step limit option; shorter runs use a subset file passed as `--data_path`.
- 2026-12-09: Lesson 2 written (`lab/data.py`, three demos on the shared stage). Shared demo pieces are in `src/stage.tsx`; `BpeLab.tsx` still has its own copies until the Lesson 1 review returns.
- 2026-12-09: Lesson 3 written (`lab/residual.py`: parameter ledger, stream sizes per block, logit lens on the released weights; three demos). Lesson 1 review saved to `reviews/01-tokenizer.md`.
- 2026-12-09: reviews of lessons 1 and 2 applied. Lessons learned for later ones: a quantity quoted per byte or per token must use the same tokens in numerator and denominator; explain a measured number only with a mechanism that a control measurement supports; a demo that shows an excerpt must say so; a prediction must not sit below the code or demo that answers it (`Predict` takes an `after` prop for that).
- 2026-12-09: review of lesson 3 applied. Lessons learned: with tied weights every embedding row is updated at every position, so row length says nothing about how often a token was seen; pool positions only when they behave alike (the start-marker position has a stream several times larger than the rest); when a few showcase prompts carry a claim, measure it over all positions as well; a lens-style readout shows only what is expressed in the output layer's coordinates; do not read a parameter share as "where the knowledge is", or "does not use X" as "does not need X".
- 2026-12-09: Lesson 4 written (`lab/attention.py`: rotation checks, query and key norms with and without, per-head patterns and one-at-a-time removal, cache equality, the window edge, YaRN on repeated passages; five demos). Found while measuring: the released weights predict an end marker with certainty near position 349, which points to a training window of about 351 rather than today's default of 340. When `out/runs/local_pretrain/run.json` exists, rerun `learn/lab/attention.py`: it then adds this machine's model to the window-edge table (expected peak near position 338), and the lesson text switches to the tested form by itself.
- 2026-12-09: Lesson 5 written (`lab/feedforward.py`: gate statistics per block, the key-value agreement test with a shuffled control, a unit explorer, MoE routing with a shuffled baseline, the balance term, the straight-through weight, router overrides, and a paired dense against MoE loss; three demos). Lessons learned from the advisor's reading of the plan: a swap test shows that parts are not interchangeable, not that they specialise; a statistic built from a maximum needs a permutation baseline, not the marginal share; a value under an even split is not a lower bound unless shown to be one; a gradient measured on finished weights says nothing about early training; glosses and readings of displayed examples are keyed by the displayed strings so a rerun cannot mismatch them.
- 2026-12-09: review of lesson 4 applied. The script gained the reviewer's controls and the page reads them. Lessons learned: a claim that a prediction can only have come from the context needs the same prediction without the context; an attention weight says where a head looked, and only weight times value says what it wrote, so decompose the output before calling a head a constant; an explanation that names a group of rotation pairs needs a test on that group alone (the pairs are not weights and can be changed one group at a time); read a learned position from the first place a probability crosses a threshold, not from its maximum; when two error rows share a cause, find the cause before describing their sizes; a removal test by zeroing needs a milder companion (replacement by the average).
- 2026-12-09: review of lesson 5 applied. Lessons learned: a swap or override test needs the removal control beside it (zero and average), or "arbitrary" and "untrained" are untested words; a statistic pooled over units says nothing about single units, so measure per unit before saying "these units"; say what a sample leaves out when the training loss saw something else (here padding, which the balance loss counts); when a paper is named as the source of a design, check where the code departs from it; a prediction's answer must not sit in an always-visible table or note nearby; options of a choice question should be ranges whose correct index is computed from the result; a new shuffle added to a script gets its own random stream, so that earlier draws and numbers stay as they were; every displayed excerpt in another language gets an English line keyed to the displayed text, and bytes the excerpt hides are not guessed at.
- 2026-12-09: Lesson 6 written (`lab/decoding.py`: 32 questions, 20 settings, candidate-set sizes under the three sets of defaults with a check against what `generate()` sampled from, the repetition penalty with the end marker spared, stopping; one demo, the sampler bench on real scores). Lessons learned: the replies in the fine-tuning file are largely model-written and were trained on, so call them reference replies and their loss a training loss; the loss of temperature-1 samples under the model that drew them is its entropy along its own text, so compare it with the entropy at the reference positions before calling the samples improbable; a filter lowers the loss partly by arithmetic; quote a paper's table column only as far as the paper defines it; put prediction buckets well away from the measured value (the greedy repetition ratio came out at 4.5 with an edge at 4).
