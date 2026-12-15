# Corrections after the two reviews of all pages

The record of what was done with each finding of `23-review-of-all-pages.md` (80 findings) and
`24-second-review-of-all-pages.md` (15 findings). Each finding was checked against the code at
MiniMind `5a183a6`, the result files, a small computation or the cited paper before the page
was changed. "Fixed" means the page was changed. "Answered" means the page stays, with the
reason. Findings are named by the review (23 or 24) and their order within the page's section.

## Overview

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 "only what came before it" | `model/model_minimind.py:129`, `triu(1)` keeps the diagonal | Fixed in the text and in the attention entry of the model drawing: a position sees itself and what came before it. |
| 23.2 one dot for PPO and GRPO | `trainer/train_ppo.py:306-307,397-398` | Fixed: the note under the chart gives the critic's rate of 5e-7. |
| 23.3 hours and sizes are typed in | `OverviewFigures.tsx`, `PROGRESS.md` (the hours are the sums of `out/runs/local_*/run.json`) | Answered: the chart is the record of the course's own runs, which a reader's rerun does not replace, and the sentence on rerunning speaks of each lesson's measurements. No change. |
| 24.1 "no higher-level library hiding a step" | `model/model_minimind.py:3-5,239` | Fixed: the sentence says what `transformers` supplies. |
| 24.2 "on this machine" in the cost figure | the figure | Fixed: the hours chart names the card. The same phrase in lessons 2 to 14 is handled page by page below. |
| 23, across the course, 3: what a lesson's script needs | `learn/lab/tokenizer.py:118-121`, `learn/lab/data.py:221-237` | Fixed: "How a lesson is built" says that a script leaves out measurements whose file is missing, with the two cases. |

## 1. Tokenizer

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 the most frequent pair as the greedy step | a count on "aaaaabcbcbc": "aa" is counted 4 times and saves 2 tokens, "bc" is counted 3 times and saves 3 | Fixed: only a pair of a token with itself can overlap, and the greedy reading is limited to the other pairs. |
| 23.2 control tokens "which plain text cannot contain" | `tokenizer.json` (all 36 control tokens absent from both samples), the page's own example of a written end marker | Fixed: their written form is in none of these records. |
| 23.3 the two spellings of "café" as unrelated inputs | `tokenizer.json`, `normalisation` (both begin 102, 4249) | Fixed: nothing in the tokenizer says they are the same text. |
| 23.4 vocabulary size "must equal" the tokenizer's | `model/model_minimind.py:206,246-253` | Fixed: the note gives both directions. |
| 23.5 "fewer than 100 times" beside "do not occur" | `learn/lab/tokenizer.py:181` (only tokens that occur are counted) | Fixed in the text and in the chart's key: 1 to 99 times. |
| 24.1 venue of Zouhar et al. | OpenAlex W4385571315, DOI 10.18653/v1/2023.findings-acl.38 | Fixed in `references.ts`: Findings of ACL 2023. |
| 24.2 slope "up to rank 1,000" | `tokenizer.json`, `slope_ranks_10_to_1000` | Fixed: between ranks 10 and 1,000. |

## 2. Data and the objective

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 a memorising model drives its loss towards zero | `dataset/lm_dataset.py:52-57` (every row begins with the start marker and its first text token is graded) | Fixed: the floor on a training file is lower, not absent, and what is left is where two texts share a beginning and part ways. |
| 23.2 "nothing in training ever rewarded copying" | `model/model_minimind.py:256-257` | Fixed: the model was never scored on the token it has just read, only on the one that follows. |
| 23.3 "ends a long text at its 340th token whatever the text says" | `learn/lab/data.py:211-229` (next-token scores on given rows, no generation), `data.json` (71 of 71 rows) | Fixed: limited to the rows where the end marker is the first choice, under greedy decoding. |
| 23.4 the classes "differ only in which labels are −100" | `dataset/lm_dataset.py:52-57,109-116` | Fixed: they build and cut their text differently and hand the loss one difference, and the table says "after the start marker". |
| 23.5 and 24.1 the histogram has no vertical scale | `DataDemos.tsx` | Fixed: the axis line names the bar height and the count of the tallest bar. |
| 24, Overview 2: "this machine" | the page | Fixed in both places: the course's pretraining run in lesson 7. |

## 3. Embeddings, norms and the residual stream

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 the self-score as a squared row length | `learn/lab/residual.py:293-295` (the lens applies the final norm), `residual.json` (final gains from 1.30 to 1.60) | Fixed: the answer says the final norm and its gains come first, states the squared-length argument for one gain, and gives the range of the learned gains. The folded derivation already marks the average gain as an approximation and stays. |
| 23.2 "every vector has RMS 1" and scale invariance | `model/model_minimind.py:56-60`, `residual.json` (`tiny_scale_change` 1.13) | Fixed: the note and the text under the demo name ε as the exception the measurement below shows, and the demo is said to leave out ε and the gains. |
| 23.3 "every row is trained by both roles" | `learn/lab/residual.py:289-292` (13 byte values no valid text contains) | Fixed: as an output direction at every position, as an input wherever its token is read. |
| 23.4 and 24.1 the full rate "at step 0" | `trainer/trainer_utils.py:57-63` (one-based steps) | Fixed in the text, the note and the question: the first update is a hair below the full rate, with no ramp. |

## 4. Attention and RoPE

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 the attention formula | `model/model_minimind.py:128-133` (scores are masked before the softmax, heads are joined before the output projection) | Fixed: the weights are normalised over the positions up to i, the formula is one head's weighted average, d is named, and the output matrix is introduced with the heads, where it applies. |
| 23.2 the angle "between" a pair of the query and of the key | a computation with q = (1, 0), k = (0, 1) and a quarter turn: the product is +1, an unsigned angle gives −1 | Fixed: the angle from the key's pair to the query's. |
| 23.3 the gains as a temperature | `model/model_minimind.py:54-60,104-105` (one gain per coordinate) | Fixed: a temperature when moved together, a weighting of directions when uneven. |
| 23.4 and 24.1 the window inference and the sample | `learn/lab/attention.py:172` (the first 5,000 lines), `data.json` (19.4% cut in a random sample) | Fixed: the sample is named as the first 5,000 texts with a pointer to lesson 2's random one, and the repeated passage is justified by its constant content, not by a claim about the file. The inference of the window stays as worded ("points to"), since the page tests it on the course's own model. |
| 23.5 and 24.2 "climbs steadily" | `attention.json`, the loss by copy (a fall after copy 4 and again at copy 8) | Fixed: the loss recovers, and the copy from which it rises every time is computed from the result. |
| 24, Overview 2: "this machine" | the page | Fixed in three places. |

## 5. Feed-forward and MoE

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 "the optimizer does not change" the ratio of the two gradients | `learn/lab/feedforward.py:490-514` (norms taken before any update), AdamW's per-weight scaling | Fixed: the ratio is called one of raw gradients, and the sentence says why the shares of an update can differ from it. |
| 23.2 a standard error on the difference between the two signs | `learn/lab/feedforward.py:148-159,202-218` (a few strongest activations per unit, shared positions) | Fixed: the two rates and their gap are reported, with the reason no error is put on the gap. |
| 23.3 "the product combines two different features" | `feedforward.json` (mean correlations 0.09 to 0.12) | Fixed: the product is not the square of one reading, which is all the number rules out. "Nearly uncorrelated" stays, as the first review of the lesson asked for it. |
| 23.4 y undefined, and "the gradient it would have had" | `model/model_minimind.py:165-173` | Fixed: y is named, and the answer says the router's weights receive a gradient through the probability. |
| 24 | | No finding. |

## 6. Decoding and sampling

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 the bar of "the other tokens" is clipped | `DecodingDemos.tsx:76-78` (the scale took the largest single token only) | Fixed: the scale also takes the two remainders. |
| 23.2 the loss of samples as "exactly" the entropy | `learn/lab/decoding.py` (a mean over drawn replies) | Fixed: the loss estimates the model's uncertainty along its own text. |
| 23.3 conditions of the forced-token test | `learn/lab/decoding.py:421-433` (end marker excluded, drawn in proportion within a part, up to 32 tokens) | Fixed: the three conditions are in the sentence that introduces the test. |
| 23.4 "temperature 1" alone, and zero refused | `model/model_minimind.py:262-263,273-283` | Fixed: "temperature 1 with nothing cut", and the note says the refusal applies when sampling. |
| 24.1 the web demo is missing from the callers of `generate()` | `scripts/web_demo.py:201-204,276,377,381,412` | Fixed: `learn/lab/decoding.py` reads the web demo too, the list of callers in `decoding.json` was rebuilt from it (no measured number changed), and the page describes the sixth row with the condition under which the call reaches MiniMind's own function. |

## 7. Pretraining

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 1 − 0.9^j as the share of a gradient applied | AdamW's update (the step also divides by the second average and scales by the rate), `learn/lab/pretraining.py:373-387` (no run with another optimizer) | Fixed: the share is called the gradient's weight in the running average, the chart's panel is renamed, and the explanation is called likely, with what it leaves out and that it was not tested. |
| 23.2 "each update rests on 256 texts" | `pretraining.json`, `run` (1,270,238 texts, 39,695 steps): the last update has 222 texts; `trainer/train_pretrain.py:36-44` | Fixed: the last update's count is computed from the run, with its division by eight. |
| 23.3 "no amount of the text's own tokens changes the prediction", "nothing about what follows what" | `learn/lab/pretraining.py:183-206` (means over targets) | Fixed: on average more context does not lower the loss, and the tests find no gain from what came before. |
| 23.4 "unseen text" in one epoch | `trainer/train_pretrain.py:153-156` (a permutation of rows) | Fixed where the claim is first made: rows not yet trained on, as far as the file does not repeat a text. |
| 23.5 the two count tables as raw counts | `learn/lab/pretraining.py:260-264` | Fixed: the smoothing of both tables is given where they are introduced. |
| 24 | | No finding in the text. The account of what a save writes changed with MiniMind `5a183a6` (two files, not three). |
| 24, Overview 2: "this machine" | the page | Fixed in four places. |

## 8. Supervised fine-tuning

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 questions "in the pretraining file word for word", "the true overlap can only be higher" | `learn/lab/fine_tuning.py:422-449` (the first 60 characters of a question, and 30 characters of the answer within 400 bytes) | Fixed: the text says what was searched for, and that the search can err both ways. |
| 23.2 "the single most probable continuation" | `learn/lab/fine_tuning.py:475` (greedy decoding) | Fixed in both places: the model's first choice at every token. |
| 23.3 "the first update moves every weight by the learning rate" | lesson 7's own exception for gradients near ε | Fixed in both places. |
| 23.4 a power of one half for a random walk | the rate falls through the run (`trainer/trainer_utils.py:57-63`) | Fixed: one half holds for steps of one size, which the sentence now says. |
| 24 | | No finding in the text. |
| 24, Overview 2: "this machine" | the page | Fixed in five places. |

## 9. LoRA

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 "one of them must be zero for BA to be zero" | a rank 2 pair computed in PyTorch: A with one row, B with the other column, neither zero, BA zero | Fixed: with one of them at zero BA is zero. |
| 23.2 errors of the two prices | `Lora.tsx` (the error of a price comes from its numerator alone), `learn/lab/lora.py:316-322` (runs share their evaluation rows) | Fixed by saying so where the rule of twice the error is stated. The comparison stays, as the first review of the lesson asked for prices with errors, and a paired error for the whole ratio would need the scoring run again. |
| 23.3 a file with missing keys leaves the adapter doing nothing | `model/model_lora.py:15-20,41-44` (one matrix can load without the other) | Fixed: a matrix the file does not name keeps its starting values, and an adapter that received neither still does nothing. |
| 23.4 "A begins to move" after the first update | `trainer/train_lora.py:135-147` (AdamW with weight decay moves A at once) | Fixed: a gradient reaches A after the first update. |
| 23.5 a cosine near zero shows different starting numbers | `learn/lab/lora.py:195-204` (two finished matrices) | Fixed: as two matrices begun from different random numbers would. |
| 24.1 author order of Aghajanyan et al. | OpenAlex W3118216348 (the ACL 2021 paper) | Fixed in `references.ts`. |
| 24, Overview 2: "this machine" | the page | Fixed in one place. The note on what a save writes changed with MiniMind `5a183a6`. |

## 10. Distillation

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 an Adam step "is bounded by the learning rate" | Kingma and Ba, section 2.1, read in the paper: two bounds, the larger one (learning rate × (1 − β₁)/√(1 − β₂), about 3.2 times the rate at the defaults) for a gradient that has been zero until now; "approximately bounded" in the common case; a step that does not change when the gradients are rescaled | Fixed in the Sources entry: roughly bounded, and unchanged when every gradient is rescaled. |
| 23.2 one rerun's difference called a floor for every comparison | `learn/lab/distillation.py:415-424` (the error is over held-out conversations of one pair of runs) | Fixed: the text says what one repeat changed and that the spread over repeats and over random starts was not measured. |
| 23.3 "the paper states the rule without deriving it" | Hinton et al., section 2.1, read in the paper: equations 2 to 4 end in (zᵢ − vᵢ)/(NT²), for a temperature high beside the logits and logits of mean zero | Fixed: the approximation and its two conditions are given as the paper's. The lesson's measurement at temperatures 1 to 4 stays. |
| 23.4 "the student that never saw a label" at α = 0 | `trainer/train_distillation.py:48-59,70-93` (the labels still give the text read and the positions graded) | Fixed in four places: the student with no loss on the labels. The note on α says what the labels still do. |
| 23.5 a confident teacher's soft target and the label | `trainer/train_distillation.py:25-36` (the teacher's distribution is built from its scores alone) | Fixed: the sentence holds where the teacher's token is the label. |
| 24 | | No finding in the text. |
| 24, Overview 2: "this machine" | the page | Fixed in three places. |

## 11. Preference tuning with DPO

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 a loss near ln 2 on held-back pairs "says the policy is still close to the reference" | `trainer/train_dpo.py:46-50`; computed: both replies 10 nats less probable under the policy, the gap unchanged, loss exactly ln 2 | Fixed: the loss says where the gap between the two replies stands, and the answer says why it cannot say more. |
| 23.2 "length … drops out" | `trainer/train_dpo.py:34-49` (sums over tokens); computed: every token 0.01 nats more probable moves a gap of 30 against 20 tokens by 0.1 | Fixed in the text and in the Check answer: what the starting model makes of the lengths cancels, and length still acts on the moves. |
| 23.3 the difference between two runs placed in the backward pass | `learn/lab/dpo.py:349-366` (losses and gradients are compared, activations are not) | Fixed here and in lesson 10: the fused function in 16 bits does not repeat, and which of its two passes differs was not tested. |
| 23.4 the derivative for one pair after a loss written as an average | `trainer/train_dpo.py:49-50` | Fixed: "the gradient for one pair is". |
| 23.5 "in Chinese and the rest in English" | `learn/lab/dpo.py:65` (any character from U+4E00 to U+9FFF) | Fixed: questions that contain Chinese characters, and questions that contain none. |
| 24 | | No finding in the text. |
| 24, Overview 2: "this machine" | the page | Fixed in two places. |

## 12. PPO, GRPO and CISPO

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 three differences from the paper's CISPO, "none of which matters at a ratio of 1" | `trainer/train_grpo.py:126-137`; MiniMax-M1, section 3.1, equations 4 and 5, read in the paper (one division by the tokens of the group, no penalty towards a reference, a cap written as 1 plus a setting) | Fixed: only the cap has no effect at a ratio of 1. The averaging per completion and the penalty act at any ratio. The equality of MiniMind's own two branches at a ratio of 1 stays, as both share the other two choices. |
| 23.2 the logged mean of log(reference/policy) called the divergence with its sign reversed | `trainer/train_grpo.py:153`, `trainer/rollout_engine.py:71-84` (temperature 0.8), `model/model_minimind.py:262` (the 50 most probable tokens, then a cumulative probability of 0.85) | Fixed: that holds for draws from the policy's own distribution, and these are not. The number is a sample average that can take either sign. |
| 23.3 the spread of the advantages said to be fixed, and the update said to ignore the scale of the reward | `trainer/train_grpo.py:115-118,155` (a group's advantages have a spread of s/(s + 0.0001), zero for a flat group) | Fixed in three places: the main text, the section on dividing by the spread, and the Check answer. |
| 23.4 "a zero loss gives a zero gradient" | `trainer/train_ppo.py:213-218` (the loss is multiplied by zero) | Fixed: the multiplication is what zeroes the gradients. |
| 23.5 the critic's prediction "not allowed to move far" | `trainer/train_ppo.py:204-207` (the larger of two squared errors) | Fixed in the code note. |
| 23.6 the term with the largest spread is "the term the training will mostly listen to" | `learn/lab/policy_gradients.py:245` (a spread over all completions, not within a group) | Fixed: the figure shows which term varies most, and the sentence says why that is not yet what the update follows. |
| 23.7 the history of the released weights stated as fact | `trainer/train_grpo.py:181` (files are saved in 16 bits), the lesson's own two runs | Fixed: given as the simplest account, in terms of the stored 16-bit values, and the conclusion drawn from it carries the same condition. |
| 24 | | No finding in the text. |
| 24, Overview 2: "this machine" | the page | Fixed in two places. |

## 13. Tool use with agentic RL

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 what each rollout of a training step was, read from the step's mean | `trainer/train_agent.py:126-136,337` (the log keeps one mean of graded tokens for a step; a rollout can hold more than one turn) | Fixed: the reading is given as the one the log fits, with what speaks for it (every step on these values, and the rollouts the last weights write), and the later sentences that built on it carry the same condition. |
| 23.2 "no update directly raises or lowers the probability of ending a turn" | `trainer/train_agent.py:126,280-287,319-325` (the softmax is taken over the whole vocabulary before the mask) | Fixed in both places: an end that was drawn is never credited or blamed, and an update on a graded token moves the end token at the same place the other way. |
| 23.3 a difference of −0.044 ± 0.204 read as equal rewards | `agentic_rl.json` (32 prompts) | Fixed in both places: the sample does not tell the means apart, and a real difference either way is not ruled out. |
| 23.4 the sum of a shaping reward along a path, and what it shows | Ng, Harada and Russell, sections 2.1 and 3, read in the paper (Theorem 1; with no discount, one absorbing state that every policy reaches) | Fixed: one sentence says why the end term is the same for every policy in the paper's two settings. |
| 23.5 what the parser and the checker accept | `trainer/train_agent.py:61-82,184-187` (JSON that is an object; arguments present and not empty; numbers within 10⁻⁶ after commas are removed; other values without regard to case) | Fixed in three code notes. |
| 23.6 "a ceiling set by the data" on the clock prompts | `trainer/train_agent.py:184-187,231-233` (a substring test on the final text) | Fixed: the limit is stated for an answer that reports the default zone's result and nothing else. |
| 23.7 "the same total" of learning rates | 400 steps at 50 times the rate against 19,994 steps | Fixed: nearly the same total. |
| 24 | | No finding in the text. |
| 24, Overview 2: "this machine" | the page, and the same phrase with a capital letter in lessons 4 and 8 | Fixed in eight places here, in the chart key of lesson 4's window figure and in one sentence of lesson 8. |

## 14. Evaluation and serving

| Finding | Checked against | Outcome |
|---|---|---|
| 23.1 an accuracy near 25% read as "a model that ignores the question" | `serving.json` (C-Eval: the released model takes C in 76.6% of the questions; a single letter is the key's in 23.0% to 26.2%) | Fixed: the accuracy cannot be told from guessing, and the text says what that does not show about how the model chooses. |
| 23.2 cost per token offered as the cause of a rule that divides by characters | `learn/lab/serving.py:761,785-786` (the rule divides by characters), `:812-820` (the averages are by tokens) | Fixed in the text (the likely source, not a computation of it) and in the Check answer (what happened on ARC-Easy). |
| 23.3 the start token "is" what separates the two wrappers | `serving.json` (825 against 841 right of 2,376, a remainder of −0.67 points; the ± 0.98 for the pair is the review's figure and was not recomputed) | Fixed: most of the difference comes with the token, and the remainder is a statement about the total. |
| 23.4 "a single afternoon of computing" | Overview (a fine-tuning run of 8.7 hours), lesson 12 (days of sampling for a default run) | Fixed: one graphics card ran every experiment, some cut short to fit. |
| 23.5 "the two classes compute the same function" | `scripts/convert_model.py:43-82`, `serving.json` (3 texts, 76 positions, largest difference 0.00006; the MoE branch repacks tensors) | Fixed in the text, the code note and the Check answer: agreement on the inputs tested, for the dense model. |
| 23.6 the charts by position leave out a fifth position | `learn/lab/serving.py:773-774,793` (`range(4)`), `serving.json` (4 questions with five options, 2,375 of 2,376 answers in the first four) | Fixed: the text says where the charts stop and what is beyond. |
| 23.7 differences between scores without a unit | `learn/lab/serving.py:842-844,856` | Fixed: nats, in three places. |
| 23.8 the header's requirements | `learn/lab/serving.py:39-41,57-66` | Fixed. |
| 23.9 and 24.2 the demo's unnamed scores and its bars | `ServingDemos.tsx` | Fixed: the two rules are labelled in nats, and the text under the figure says the bars run from the lowest candidate to the highest. |
| 24.1 "two of its options decide what the model reads" | the paragraph | Fixed: what is measured. |
| 24.3 "eleven numbers" | `scripts/convert_model.py:43-55` (ten numbers and a flag) | Fixed: eleven settings. |
| 24, across pages 1: two files of `scripts/` the course never names | `scripts/web_demo.py`, `scripts/chat_api.py` | Fixed: the last sentence of the opening names both. Lesson 6's table has had its row for the chat page since the corrections to that lesson. |
| 24, Overview 2: "this machine" | the page | Fixed in ten places. |

## Across the course

| Finding | Checked against | Outcome |
|---|---|---|
| 23, a section link opened in a new tab lands at the top | reproduced by reading `src/main.tsx` (the hash handler scrolled to the top and nothing read the second fragment); after the fix, in Chrome at 1280 px: `#/attention#cache` opened fresh puts the heading at the top of the reading area after the results have loaded, a link to another section of the same page moves there, a link to a section of another page opens that page at the section, and a link without a section opens at the top | Fixed in `src/main.tsx`. The section is found again while results lengthen the page above it, until the reader moves or four seconds pass. |
| 23, a code excerpt with several ranges links only the first | `src/components.tsx` | Fixed: one link for each range, checked on lesson 4's excerpts. |
| 23, what a lesson's script needs from other lessons | `learn/lab/tokenizer.py:118-132`, `learn/lab/data.py:211-221` | Fixed in the Overview (see its section above). |
| 24, the second line of a diagram box is about 8 px tall at 400 px | `src/figures.css` (11 units inside a drawing scaled to the window) | Not changed. A larger label does not fit its box, and a least width would make every diagram scroll sideways on a phone. This is a choice for the owner. |
| 24, the wording "this machine" on lessons 7 to 14 | every page, any capitalisation | Fixed on every page (see each section). One sentence keeps the idea in other words: lesson 14's server is bound so that only the computer it runs on can reach it. |
| the reference list | OpenAlex: 91 of the 94 entries sent, 88 resolved to a record with the same title (86 rated exact; two rated likely because the record is another version, RoFormer's journal article and Adam's 2014 preprint) | Compared as far as OpenAlex returns: the title, the venue and the first five authors. Several records are the preprint, with an earlier year than the venue the course cites. Rafailov et al. now has the author order NeurIPS prints. RoFormer keeps the order of the arXiv preprint it cites, which the journal version changes. Zouhar et al. and Aghajanyan et al. were corrected with lessons 1 and 9. The two OpenAI technical reports and the Transformer Circuits article are not indexed there, and the LessWrong post was not looked up. |
| three quotations (YaRN, Loshchilov and Hutter, Wei et al.) | the papers' text on arXiv | All three are word for word as printed, in the sense the lessons give them. No change. |

## What was not done

- No training run and no lab script that needs the graphics card was run. The launcher `lab/run_trainer.py` was tested with a stand-in trainer after MiniMind `5a183a6`, not with a real run.
- The corrected formulas and derivations (lessons 2, 4, 7, 12 and 13) have not been read by a second reviewer.
- The per-character cost of a candidate in lesson 14 was not computed; the text now says the per-token averages point to the likely source of the reversal.
