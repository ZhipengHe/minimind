# Independent review: Lesson 4 (attention and RoPE)

Reviewer: a fresh Fable 5.2 agent, read-only, 2026-12-09, against commit `9bce445`.
The reviewer ran its own CPU probes on `out/pretrain_768.pth` and on the mid-run snapshots in `out/runs/local_pretrain/`; it did not rerun `lab/attention.py`.
Each finding below is checked again before it is acted on. Status values: open, fixed, answered.

Outcome: every finding was reproduced before the page was changed. `lab/attention.py` now runs the reviewer's controls itself (the prediction without the first sentence, exact-angle shifts, unit gains, the start marker's value length and its share of each head's output, removal by averaging, and ten changes to groups of rotation pairs), and the page reads the new numbers from the result file. Two of the reviewer's four controls for K2 (a second start marker mid-text, and a marker mid-text with none at the start) are not in the script; the page says the script does not test what the distance is measured from. The row for this machine's pretraining run (K1) was added by rerunning the script after that run ended: the model trained with the default window of 340 first passes one half at position 338 and stays above through position 340, as the reading predicted. The rerun reproduced every other number of the result file unchanged, which was also the first full run of the pair-test code after its keys were added.

## Wrong

| # | Finding | Evidence given | Status |
|---|---|---|---|
| W1 | "predict 'mat' with probability 0.69, a word it can only have taken from earlier in the sentence" is false: the model predicts " mat" without the first sentence. | "The dog sat on the" alone gives " mat" 0.18 (top token); "The cat sat on the" 0.82. With the first sentence ending in "floor", "bed" or "chair", " mat" is still top (0.21, 0.13, 0.20). What holds: the first sentence lifts " mat" from 0.18 to 0.69. | fixed |
| W2 | "its top at 349 points to a window of about 351": the +2 rule is applied to the argmax, and the argmax sits one place past the trained position. | Snapshots of this machine's run (window 340): `step_4000` gives 338: 0.967, 339: 0.994, 340: 0.796; position 337 is 0.008 to 0.025. A 340 window gives a plateau at N−2 to N with its top at N−1, so the released plateau (348 to 350) reads as 350. The `mark` in the copies figure uses the same +2. Suggested: store the first position above 0.5 instead of the argmax. | fixed |
| W3 | "The third row is a thousand times larger": the table shows 3 × 10⁻⁵ and 1 × 10⁻³, a factor of 32. Rows 2 and 3 have the same cause: with float64 angles both drop to about 5e-7, so row 2 is the same 32-bit effect at smaller positions, not generic rounding. | Reviewer's rebuild of the table. | fixed |
| W4 | "Mostly a constant ... 80% of the head's output is that vector times a number" (check question 3, and "adds a fixed vector to the stream and reads only 20% from the actual text") is true of the weights and false of the output. | After the output projection the start marker's value in heads 5.1 and 5.2 has length 0.69 and 0.77 against 5.99 and 6.62 for other positions; the start-marker part is 8% and 15% of the squared length of those heads' output. Zeroing head 5.1 costs +0.048, deleting only its start-marker part +0.005, only its text part +0.047. | fixed |

## Weak

| # | Finding | Status |
|---|---|---|
| K1 | "The model has learned where its training texts were cut": the committed JSON has no control row. The snapshots supply it (a 340 run grows the plateau at 338 to 340 between steps 2,000 and 4,000). In the first 5,000 texts a 340 window puts the end marker at index 339 in 725 texts; the next most common index has 34. | fixed |
| K2 | "every token can work it out ... the angle between a token and that marker is the token's position" is asserted without a control. Reviewer's controls: slowing all pairs by 5% moves the plateau to 365 to 367; offsetting the whole table by 1,000 changes nothing; a second start marker mid-text does not reset it; a marker mid-text with none at position 0 gives no spike 349 later. | fixed |
| K3 | "They are what tells far positions apart" (the pairs that never complete a turn) is only partly so. Freezing pairs 22 to 48 changes the loss over positions 1 to 347 from 1.762 to 1.765; freezing 15 to 48 gives 2.160. The edge cue is in the fast pairs: slowing only pairs 1 to 9 by 5% moves the plateau; freezing 1 to 14 removes it. | fixed |
| K4 | Why the stretch helps: slowing the 27 slow pairs is no better than removing their rotation; the 12 ramp pairs give the whole gain on copies 4 to 9; the cost on ordinary text is from the 12 ramp pairs, not "39 of 48"; the cue is also carried by pairs 1 to 9, which the stretch leaves alone; "still at 0.87 on copy 20" passes over the loss tripling from its minimum. | fixed |
| K5 | "The removal test is consistent with that reading here" does not discriminate: heads 5.1 and 5.2 rank 26th and 34th of 56 by cost. The decomposition in W4 is the test that fits. | fixed |
| K6 | "the spread of the scores about doubled" in a sentence about gains: with gains set to 1 the trained spread is 1.39 to 1.66, so the doubling is about half gains and half learned alignment. | fixed |
| K7 | "three kinds of head stand out": in blocks 2 to 4 nearly every head still gives more to itself than to the previous token. | fixed |
| K8 | YaRN paper: "pairs the method with a short fine-tune" is half of it. The paper also reports use without fine-tuning and proposes dynamic scaling; the repository uses the fixed option, about which the paper warns of a discount at short lengths. The paper's ramp is linear in the number of turns, the code's in the pair index. | fixed |
| K9 | Predict "attention-shift" is answered by the paragraph above it ("Position enters only as m − n"), and is exact only for fixed query and key vectors. | fixed |
| K10 | "they do not even share code": the cached run's first step uses the fused routine. | fixed |

## Missing

| # | Finding | Status |
|---|---|---|
| M1 | The consequence of base 1e6 at this window: 27 of 48 pairs can be frozen for +0.003 loss. The lesson gives the base and no cost. | fixed |
| M2 | The `attention_mask` argument: what it does, that the pretraining trainer passes none, and that any padding disables the fused path. | fixed |
| M3 | A control for the removal test: replacing a head's output by its per-position mean keeps block 1 on top (0.29 to 0.79; block 2 at most 0.36). | fixed |
| M4 | The start-marker value lengths (see W4): the standard evidence for a sink. | fixed |
| M5 | One line on the two dropouts inside the function (0 by default). | fixed |

## Page code

| # | Finding | Status |
|---|---|---|
| P1 | `CacheStepper` caption: "compared against {length} stored keys"; `length − 1` are stored and one is new. | fixed |
| P2 | `plainScores` counts v² per pass, masked entries included; say which. | fixed |
| P3 | `Curves`: the two main series differ by colour only and the legend is hidden from assistive technology; only the end x-labels are drawn, so 349 cannot be read off; the tick formatter prints 0.03 and 0.08 for a 0.025 step (latent). | fixed |
| P4 | `AttentionMap`: the reading token is marked by outline colour only; `atEnd={false}` never disables "Next token". | fixed |
| P5 | `HeadGrid`: shading is scaled to the maximum, so under "Loss when removed" most cells get almost no tint; a negative value would break `color-mix` (latent). | fixed |
| P6 | `RotationDials`: the live caption re-announces on every slider step; the legend separates the hands by colour only; the hint needs "and every pair has the same length". | fixed |
| P7 | The paragraph "Switch the table through its measures" renders before the prediction is committed, while the table it refers to is hidden. | fixed |
| P8 | `laterPeaks` joins three or more with "and"; `sci` breaks at two-digit exponents (latent). | fixed |
| P9 | Script: `to_previous_token` averages rows 2 onward, the other shares rows 1 onward; unstated. | fixed |
| P10 | Typed numbers tied to script constants or data: "100 tokens repeated 20 times", "about 1,900 positions", "1,500" and "30,000", "a thousand times", "0.002 radians", "about three positions wide", "At 2,000 tokens ... 125 tokens", "block 4, heads 5 and 6, then block 5, heads 1 and 2". | fixed |

## Small

| # | Finding | Status |
|---|---|---|
| S1 | "In block 1, by a wide margin": head 2.2 (0.42) costs more than head 1.4 (0.34). | fixed |
| S2 | "mostly read the token they are standing on (47% to 60%)": 47% is not most. | fixed |
| S3 | "The remaining pairs move through a small arc": pair 31 covers 93% of a turn over the table. | fixed |
| S4 | "the same vector in every text, at every depth" means the same across texts at each depth. | fixed |
| S5 | Su et al.: the requirement is Section 3.1, the solution 3.2, the derivation 3.4.1. | fixed |
| S6 | The variance argument in the first prediction is footnote 4 of Vaswani et al.; cite it. | fixed |
| S7 | Note on the cached path: the mask covers the new columns, not "the new rows". | fixed |
| S8 | "1,769,472 weights per block" leaves out the 192 gains. | fixed |
| S9 | "sharpens the softmax a little": at s = 16 the paper's rule multiplies logits by 1.63. | fixed |
| S10 | The flag's help text in `eval_llm.py` and the API server says 4 times; the factor is 16. | fixed |

## Confirmed correct by the reviewer

- Code: all notes on the attention function, `repeat_kv`, the norms, the rotary table and `rotate_half`, the cache path, `start_pos`, `generate`, and the YaRN branch (9 unchanged, 12 ramp, 27 full).
- Numbers recomputed: loss 1.8337; all 64 removal costs; the three attention shares for all heads; block means; same keys 0.779 against 0.693; cache equality; the end-marker curve; repeated-passage losses both ways; ordinary-text 1.834 and 1.855; untrained spread; 14.3% of texts longer than the window.
- Mathematics: the variance argument, the bound, the worked untrained numbers, the rotary identity, norm before rotation, turn counts 14, 17 and 30, parameter and cache counts.
- Predictions 1, 3, 4, 5 and 6 are correct and not given away.
- Papers, from the arXiv PDFs: both Vaswani quotes verbatim; Bahdanau; Shazeer; Ainslie; Henry; Shaw; Su; Haviv; Clark; Michel; Jain and Wallace; Peng.

## Not checked by the reviewer

The page in a browser and the TypeScript build; the `maps` field beyond one row; publisher pages for venues and DOIs; cross-references to lessons 2 and 14; the finished local run (snapshots only).
