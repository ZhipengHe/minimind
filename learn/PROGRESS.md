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
| 3 | Embeddings, norms and the residual stream | `model/model_minimind.py` | written, committed; independent review in progress |
| 4 | Attention and RoPE | `model/model_minimind.py` | not started |
| 5 | Feed-forward and MoE | `model/model_minimind.py` | not started |
| 6 | Decoding and sampling | `model/model_minimind.py` | not started |
| 7 | Pretraining | `trainer/train_pretrain.py` | not started |
| 8 | Supervised fine-tuning | `trainer/train_full_sft.py` | not started |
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

## Open facts to keep true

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
