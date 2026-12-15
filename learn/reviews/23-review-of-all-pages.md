# MiniMind Workbook review

I found **80 issues** across the Overview, 14 lessons and shared components. I counted each finding once, including findings with more than one affected passage.

| Wrong | Misleading | Unclear | Broken | Cosmetic |
|---:|---:|---:|---:|---:|
| 33 | 32 | 10 | 3 | 2 |

### Five corrections to make first

Each link leads to the full finding, evidence and suggested correction at the start of the lesson’s section.

1. [**Lesson 4**](#4-attention-and-rope) needs causal normalization before attention pooling and a projection after concatenating heads.
2. [**Lesson 2**](#2-data-and-the-objective) needs the lower bound on empirical loss when identical prefixes admit different continuations.
3. [**Lesson 7**](#7-pretraining) mistakes first-moment coefficients for the fraction of an Adam update already applied.
4. [**Lesson 12**](#12-ppo-grpo-and-cispo) conflates equality of MiniMind’s two loss gradients with equivalence to the published CISPO objective.
5. [**Lesson 13**](#13-tool-use-with-agentic-rl) infers individual rollout histories from group means that admit several explanations.

Page and figure names are relative to `learn/src/lessons/`, result names to `learn/public/results/` and `src/` to `learn/`. Other paths start at the repository root. For single-line JSON files I give the relevant field or measurement alongside the line number. Reported ± figures denote one standard error unless stated otherwise.

## Overview

- **Wrong** · `Overview.tsx:35`, “The model is one function”, and `OverviewFigures.tsx:42`. “Only what came before it” excludes the query’s own position. The mask uses `triu(1)`, leaving the diagonal visible (`model/model_minimind.py:125–130`). Say “each position can attend to itself and all earlier positions.”

- **Misleading** · `OverviewFigures.tsx:390,399–416`, “What each stage is told”. The dot labelled PPO and GRPO gives 3 × 10⁻⁷ as the trainer rate. PPO sets that rate for the actor and 5 × 10⁻⁷ for the critic, with separate optimizers (`trainer/train_ppo.py:306–307,397–404`). Label the dot “PPO actor and GRPO” and mention the critic rate in the caption.

- **Unclear** · `OverviewFigures.tsx:425–441,461–462` and `Overview.tsx:109–114`, “What was run, and what it cost”. The totals round correctly to 26.3 hours and 8.2 GB, but both the rows and totals are literals. Rerunning the lesson scripts cannot update them as the surrounding text suggests. Mark these as a fixed snapshot and give its source, or derive them from saved measurements.

## 1. Tokenizer

- **Wrong** · `Tokenizer.tsx:155–161,191–194`, “How byte-pair encoding learns its vocabulary”. The most frequent pair need not save the most tokens in one step. In “aaaaabcbcbc”, aa occurs four times and saves two tokens, while bc occurs three times and saves three. The demo counts overlapping pairs then replaces disjoint pairs (`src/BpeLab.tsx:34–43,63–80`). Describe frequency as a heuristic for immediate savings.

- **Wrong** · `Tokenizer.tsx:518–519`, “Why only 6,400 tokens”. Plain text can contain control strings. The page’s own example encodes a literal end marker as ID 2 (`tokenizer.json:318–336`), and the pretraining loader passes raw text to the tokenizer (`dataset/lm_dataset.py:51–53`). Say all 36 were absent from this sample (`tokenizer.json:404–406`).

- **Wrong** · `Tokenizer.tsx:278–281`, “Why the base units are bytes”. The two forms of café are called unrelated unless both occur in training. Both start with IDs 102 and 4249 (`tokenizer.json:347–359`), so they share embeddings even before training (`model/model_minimind.py:206`). Say the suffixes differ and the tokenizer does not enforce equivalence.

- **Misleading** · `Tokenizer.tsx:413`, “Why only 6,400 tokens”. Only a table too small for an input ID causes an out-of-bounds lookup. A larger tied table adds output classes with no tokenizer entry (`model/model_minimind.py:206,246–253`). Explain both directions.

- **Unclear** · `Tokenizer.tsx:508–511,515–517`, “Why only 6,400 tokens”. “Fewer than 100” includes zero in ordinary usage, but the script counts positive frequencies separately from absent IDs (`learn/lab/tokenizer.py:175–188`). Label the two groups “1 to 99 occurrences” and “zero occurrences”.

## 2. Data and the objective

- **Wrong** · `Data.tsx:117–120`, “One objective: predict the next token”. Memorizing a finite file cannot drive next-token loss arbitrarily close to zero when identical prefixes have competing continuations. Every row starts with ID 1 and the first ordinary text token is graded (`dataset/lm_dataset.py:52–57`, `model/model_minimind.py:256–257`). Two equally frequent first tokens alone cost at least ln 2 nats at that position. Replace the claim with the empirical conditional entropy bound and specify when it can be zero.

- **Wrong** · `Data.tsx:239–242`, “The shift by one”. The unshifted loss of 11.4561 nats measures average same-position surprise (`data.json:1783–1786`). It cannot show inability to copy. Repetitions are rewarded whenever the next target repeats the input (`model/model_minimind.py:256–257`). Say that reproducing the current token is not the training objective.

- **Misleading** · `Data.tsx:485–491`, “Length, truncation and padding”. The script scores the next token on supplied prefixes, without generating a text (`learn/lab/data.py:211–229`). The end marker ranked first on 71 of 71 cut rows (`data.json:1767–1779`). Replace the universal stopping claim with this observation, conditional on reaching that position.

- **Wrong** · `Data.tsx:532,545`, “One loss, four stages”. The datasets also construct and truncate inputs differently. Pretraining reserves two marker slots, while SFT cuts an already formatted conversation (`dataset/lm_dataset.py:52–57,109–116`). Say they share a loss implementation, and qualify “every real token” with “after the start marker” (`model/model_minimind.py:256`).

- **Cosmetic** · `DataDemos.tsx:146–159`, “Length, truncation and padding”. The histogram identifies the cutoff but gives no visible vertical scale. Counts are available only in hover titles. Label the axis “examples” and mark zero and the peak count.

## 3. Embeddings, norms and the residual stream

- **Wrong** · `Embeddings.tsx:489–496,539–545`, “Reading the stream before the end”. The self-score is described as a squared row length and a competitor must supposedly be longer. The lens actually scores against the final normalized row (`learn/lab/residual.py:293–295`). Its coordinate gains range from 1.301 to 1.604 (`residual.json:1546–1549`), so the ordinary Euclidean length argument does not follow. Introduce the later formula here and mark the scalar-gain simplification as approximate. Keep the empirical 6,400 matches.

- **Wrong** · `Embeddings.tsx:357–365`, “Normalising without the mean”. Exact unit RMS and scale invariance conflict with the epsilon in `model/model_minimind.py:56–60` and the measured 1.13 maximum change at a scale of 0.001 (`residual.json:1441–1443`). Qualify the claim with “before the gain, when mean square greatly exceeds ε”, and label the demo as omitting ε and gains (`EmbeddingDemos.tsx:125–128`).

- **Wrong** · `Embeddings.tsx:588`, “Check yourself”. Every row is said to train in both roles. Thirteen byte IDs cannot occur in valid UTF-8 text (`residual.json:1564–1568`), so ordinary text never selects those input rows (`model/model_minimind.py:206,247`). Say every row participates in output scoring, while only looked-up rows receive the input contribution.

- **Misleading** · `Embeddings.tsx:449–450,465–469`, “Normalising without the mean”. The nominal maximum is at step zero. The trainer starts at one (`trainer/train_pretrain.py:26–29`, `trainer/trainer_utils.py:57–63`). Say “very near the maximum” and distinguish the schedule origin from the first batch.

## 4. Attention and RoPE

- **Wrong** · `Attention.tsx:142–146`, “One position asks, the others answer”. Only the value sum is restricted to j ≤ i. Read literally, the softmax over every key lets future keys change the denominator. Also, the 768-wide output projection cannot take one 96-wide head. MiniMind masks scores before softmax, then concatenates heads before projecting (`model/model_minimind.py:22–24,100–103,128–133`). Define d as 96, normalize over allowed keys, write each head’s weighted sum and apply Wₒ to their concatenation.

- **Wrong** · `Attention.tsx:343–347`, “Position as rotation”. An unsigned “angle between” loses the orientation needed inside the cosine. With q = (1,0), k = (0,1) and a positive quarter-turn of q, the true dot product is +1 but adding an unsigned π/2 gives −1. Define φᵢ = arg(qᵢ) − arg(kᵢ), consistent with `model/model_minimind.py:80–83`.

- **Misleading** · `Attention.tsx:269–277`, “A norm inside attention”. A temperature rescales all logits uniformly. Coordinate-specific learned gains before rotation can also reorder keys (`model/model_minimind.py:54–60,104–105,117–119`). Say the gains can change both direction and sharpness, and reserve the temperature analogy for uniform gains.

- **Misleading** · `Attention.tsx:713–724,736–740`, “Past the training length”. The released model’s first crossing at 348 supports an inferred window around 350. It does not establish the actual training history or exclude long texts from the entire file. The script inspects the first 5,000 rows and constructs repeated passages (`learn/lab/attention.py:170–179,368–378`, `attention.json:6–14`). Keep the window conditional and justify repetition by the content control alone.

- **Misleading** · `Attention.tsx:761–765`, “Past the training length”. After the spike on copy 4 the loss falls from 0.882 to 0.414 nats per token, and falls again between copies 7 and 8 (`attention.json:28331–28335`). Say the steady climb begins at copy 8.

## 5. Feed-forward and MoE

- **Wrong** · `FeedForward.tsx:697–712`, “How the router learns”. AdamW need not preserve the ratio of two gradient norms. The script takes norms before optimization (`learn/lab/feedforward.py:490–491,511–514`). The trainer adds losses and uses AdamW (`trainer/train_full_sft.py:35–36,133`), whose per-coordinate scaling and history can change relative sizes (`Pretraining.tsx:216–219`). Remove the claim about the optimizer and call these raw gradient ratios.

- **Misleading** · `FeedForward.tsx:327–331,361–368`, “Units as detectors that write”. The two-proportion standard error treats 6,139 positive and 6,021 negative activations as independent draws (`feedforward.json:305–311`). The script selects five extremes per unit from shared positions and splits them by sign (`learn/lab/feedforward.py:38,148–159,202–218`). Report the observed rates descriptively and omit the significance claim.

- **Misleading** · `FeedForward.tsx:268–271`, “The gated form in this repository”. Mean absolute correlations around 0.09 to 0.12 (`feedforward.json:32–116`, `learn/lab/feedforward.py:181`) do not establish distinct features for each unit. Say the two readings have weak linear association on average.

- **Unclear** · `FeedForward.tsx:656–664,853–855`, “How the router learns” and “Check yourself”. The equation leaves y undefined and “the gradient it would have had” conflates a local derivative with the full loss gradient. The forward multiplier is 1 instead of p, so the downstream derivative can change (`model/model_minimind.py:165–173`). Define y as the routed output and say only the multiplier’s local derivative equals that of p.

## 6. Decoding and sampling

- **Broken** · `DecodingDemos.tsx:72–78,153–166`, “Try the four numbers”. The axis uses only the largest individual token, then clips the combined “other” bar at 100% of the track. With the first set of logits (`decoding.json:1`, `bench.positions[0]`), “nothing changed” gives a 19.59% maximum and a 28.80% remainder. At temperature 2 the latter rises to 79.81%, while the legend still assigns 25% to a full track. Include both remainder masses in the scale calculation.

- **Misleading** · `Decoding.tsx:307–314`, “Temperature”. The expected surprisal of one unfiltered draw equals entropy. The observed mean loss of the samples is not that exact quantity, especially with EOS removed and varying lengths (`learn/lab/decoding.py:166–173,186–187,245–249`). In `decoding.json:1`, plain sampling has 1.714 nats/token loss versus 1.727 mean entropy across prompts. Distinguish the sample estimate from the direct entropy calculation.

- **Misleading** · `Decoding.tsx:524–529,538–544`, “Cutting the tail: top-k and top-p”. The forced-token experiment removes EOS before ranking, samples proportionally within each band and continues for **up to** 32 tokens, dropping empty continuations (`learn/lab/decoding.py:421–433`). State these conditions before equating its rank bands to the generator’s actual top-k cuts.

- **Unclear** · `Decoding.tsx:281–284,296,357`, “Temperature” and “Cutting the tail: top-k and top-p”. Temperature 1 alone still leaves top-k 50 and top-p 0.85 active, and zero is refused only for sampling (`model/model_minimind.py:262–263,273–283`). Give the full unfiltered settings and qualify the zero-temperature note.

## 7. Pretraining

- **Wrong** · `Pretraining.tsx:519–523,541–553` and `PretrainingFigures.tsx:393–398`, “Does one look leave a trace?”. The chart calls 1 − 0.9ʲ the share of a gradient already applied and attributes the measured delay to Adam. This is the cumulative weight in the uncorrected first moment. Parameter changes also depend on bias correction, the second moment and the rate (`Pretraining.tsx:216–225`). The script compares age groups without changing the optimizer (`learn/lab/pretraining.py:373–387`). Relabel the chart “Cumulative first-moment weight” and present momentum as a possible explanation.

- **Wrong** · `Pretraining.tsx:158–164`, “The loop”. Only the first 4,961 updates use 256 texts each. The last uses 222 (1,270,238 − 4,961 × 256), six full batches and one of 30 (`pretraining.json:1`, `run`, `trainer/trainer_utils.py:172–180`). The trainer divides each loss by eight even for the final seven batches (`trainer/train_pretrain.py:36–44`). Specify the exception and its scaling.

- **Misleading** · `Pretraining.tsx:432–442`, “What is learned first”. The reported small mean changes do not show that no predictions change or that the model knows nothing about adjacent tokens. Even the shortest standard intervention retains the immediate predecessor (`learn/lab/pretraining.py:48,183–206`). Say the tests find little average benefit from earlier context at those saves.

- **Misleading** · `Pretraining.tsx:117–121,584–589`, “Nothing new in the objective” and “Does one look leave a trace?”. A permutation visits each row once (`trainer/train_pretrain.py:153–156`). It does not establish unique texts or prefixes. Replace “unseen text” with “rows not yet sampled in this run” and avoid implying a held-out estimate.

- **Unclear** · `Pretraining.tsx:264–268,471–473`, “The run” and “What is learned first”. Raw counts would give infinite loss for unseen events. The reported baselines actually use add-one unigram smoothing and a 95% bigram, 5% unigram mixture (`learn/lab/pretraining.py:260–267`). Give those two rules with the first baseline chart.

## 8. Supervised fine-tuning

- **Misleading** · `FineTuning.tsx:261–273`, “What the data adds”. The reported 15/190 matches are for up to 60 opening characters (`fine_tuning.json:1`, `overlap`), not necessarily complete questions. The three answer-opening cases search for up to 30 answer characters in a byte window starting at a match, with no record boundary check (`learn/lab/fine_tuning.py:422–449`). Prefix collisions can overstate overlap. Use the figure’s “openings” wording, describe the three nearby matches and remove the lower-bound claim.

- **Wrong** · `FineTuning.tsx:401–403,1101–1103`, “Before the first step” and “Beside the released weights”. These completions are called the single most probable continuation. Greedy decoding maximizes one conditional probability at a time and need not maximize their product (`learn/lab/fine_tuning.py:475`, `model/model_minimind.py:269–285`). Call each a greedy completion.

- **Wrong** · `FineTuning.tsx:179–181,1002–1005`, “The same loop, started somewhere else” and “How far the weights moved”. The page says the first update moves every weight by the learning rate regardless of gradient size. Lesson 7 gives the ε exception (`Pretraining.tsx:239–244`). The 30.8% statistic compares a nominal rate with spacing, without measuring any update (`learn/lab/fine_tuning.py:521–528`). Say “a hypothetical move of one learning rate”.

- **Misleading** · `FineTuning.tsx:985–986`, “How far the weights moved”. A random walk with changing step sizes has RMS displacement proportional to the square root of the **sum of squared** sizes, not generally the square root of their sum. The rate decays here (`trainer/train_full_sft.py:26–30`, `trainer/trainer_utils.py:57–63`). Restrict the half-power analogy to equal step sizes.

## 9. LoRA

- **Wrong** · `Lora.tsx:1018–1021`, “Check yourself”. BA = 0 does not require either factor to be zero. For rank two, A can have only its first row nonzero and B only its second column nonzero. Their product vanishes by the multiplication in `model/model_lora.py:12–20`. Say zeroing B is a sufficient, convenient initialization that leaves a gradient path to B.

- **Misleading** · `Lora.tsx:84–95,466–472,540–549`, “Four ranks, and every weight”. The price comparison divides a numerator error by an estimated medical gain, ignoring uncertainty in that gain (`lora.json:1589,8598`) and combining runs as independent despite shared evaluation rows (`learn/lab/lora.py:316–322`). Drop the two-standard-error comparisons of these ratios or estimate paired uncertainty for the complete ratios.

- **Wrong** · `Lora.tsx:806`, “The file, and three ways to misuse it”. A partial match can activate an adapter. Loading only a trained B leaves a random A and generally gives a nonzero product (`model/model_lora.py:15–20,41–44`). Say missing keys keep their existing values and that an entirely unmatched file leaves fresh adapters inactive.

- **Misleading** · `Lora.tsx:229–232`, “A second matrix beside the first”. Zero task gradient on A does not mean A waits until the second update to move. AdamW includes A (`trainer/train_lora.py:135–147`) and decay is 0.01 (`lora.json:144–150`). Say A first receives a task gradient after B moves.

- **Misleading** · `Lora.tsx:957–962`, “A small file: who are you?”. The cosine near −0.003 compares two final A matrices (`lora.json:10944–10949`, `learn/lab/lora.py:195–204`). It cannot establish the released adapter’s initialization. Say the final matrices are nearly orthogonal, consistent with different starts.

## 10. Distillation

- **Wrong** · `Distillation.tsx:995`, “Sources”. Adam’s learning rate is presented as a strict upper bound on each step. [Kingma and Ba, §2.1](https://arxiv.org/pdf/1412.6980#page=3) and `FineTuning.tsx:182–186` explicitly allow larger steps for sparse gradients. Use “typical step scale”.

- **Misleading** · `Distillation.tsx:713–722`, “A small student, taught three ways”. One rerun difference of −0.00138 ± 0.00137 nats per token is called a floor for every comparison. The error is over held-out examples for one pair of runs, not variability over repeated training (`distillation.json:14400–14406`, `learn/lab/distillation.py:415–424`). Describe this as one observed difference and leave the run-to-run variation unknown.

- **Wrong** · `Distillation.tsx:425–431`, “Why the temperature is squared”. The paper does derive the high-temperature scaling. [Hinton et al., equations 2–4](https://arxiv.org/pdf/1503.02531#page=3) give (zᵢ − vᵢ)/(NT²) for separately centred logits. Attribute the approximation to them and retain the lesson’s finite-temperature check.

- **Misleading** · `Distillation.tsx:240,587,668–671`, “The loss” and “A small student, taught three ways”. At α = 0 the reference answers still supply the prefixes, labels select positions and the trainer computes CE (`trainer/train_distillation.py:48–59,70–93`). Replace “never saw a label” with “received no gradient from the hard-label loss”.

- **Misleading** · `Distillation.tsx:196–198`, “Two targets for one position”. A confident teacher can concentrate on a different token from the label. The teacher distribution uses logits alone (`trainer/train_distillation.py:25–36`). Add “when its top token matches the label”.

## 11. Preference tuning with DPO

- **Wrong** · `Dpo.tsx:879–880`, “Check yourself”. Mean held-out loss near ln 2 does not establish policy closeness. Both reply log-probabilities can fall by 10 nats while their difference stays fixed, giving exactly ln 2 (`trainer/train_dpo.py:46–50`). Say the average pair loss is near baseline and use a separate KL measurement to assess drift.

- **Wrong** · `Dpo.tsx:310–312,867–870`, “What the reference already prefers”. The baseline gap cancels, but length still enters the sum (`trainer/train_dpo.py:34–49`). If each graded log-probability increases by c, the change in gap is c times the length difference. Delete “length … drops out” and explain this residual dependence.

- **Misleading** · `Dpo.tsx:611,629`, “The default run”. Equal scalar losses cannot localise the difference to the backward pass. At identical initial policy and reference scores, every pair gives ln 2 even if both sets of scores change together (`trainer/train_dpo.py:46–50`). The lab compares scalar losses and gradients, without comparing forward activations (`learn/lab/dpo.py:349–366`, `dpo.json:100–117`). Report the observed gradient differences with fused attention and mark the backward-pass explanation as a hypothesis. Qualify the attribution in `Distillation.tsx:715–718` too.

- **Unclear** · `Dpo.tsx:210–215,242–245`, “From a judgment to a loss”. The derivative silently switches from an expectation to a single pair, whereas `trainer/train_dpo.py:49–50` returns a mean. Label the derivative “for one pair” or restore the expectation.

- **Misleading** · `Dpo.tsx:163–164`, “Pairs in place of labels”. The 8,895 count is from testing for any character in U+4E00 to U+9FFF (`learn/lab/dpo.py:65–69`, `dpo.json:3–9`). That test cannot classify the remainder as English. Describe the character test directly.

## 12. PPO, GRPO and CISPO

- **Wrong** · `PolicyGradients.tsx:558–563`, “CISPO: clip the weight, keep the gradient”. At current/old ratio 1, uneven lengths still give different token weights under per-completion versus pooled averaging, and the current policy may already differ from the frozen reference. Compare `trainer/train_grpo.py:126–137` with [MiniMax-M1, equation 4 and pp. 6–7](https://arxiv.org/pdf/2506.13585#page=6). Only the cap is immaterial here. Keep the equality claim limited to MiniMind’s two branches, which share both other choices.

- **Wrong** · `PolicyGradients.tsx:592–595`, “What the log of this trainer says”. GRPO’s logged mean log(reference/policy) is called the negative KL. Its expectation has that interpretation under the plain policy, while these draws use temperature and truncation (`trainer/train_grpo.py:153`, `trainer/rollout_engine.py:71–80`, `model/model_minimind.py:262,273–285`). Label it a signed sample average and remove the guaranteed drift interpretation.

- **Wrong** · `PolicyGradients.tsx:1309–1317,1342–1347`, “What dividing by the group’s spread does” and “Check yourself”. Advantage SD is s/(s + 0.0001) within a group, so scaling can matter and the log can detect flat groups (`trainer/train_grpo.py:115–118,155`). At s = 0.0001 this gives 0.5, and at zero it gives zero. Qualify both invariance claims with s ≫ 0.0001.

- **Wrong** · `PolicyGradients.tsx:1361`, “Check yourself”. A loss that evaluates to zero can have nonzero derivative, as with L(x) = x at zero. Here the trainer explicitly multiplies the expression by a constant zero (`trainer/train_ppo.py:213–218`). Say that this multiplication zeroes its gradient.

- **Misleading** · `PolicyGradients.tsx:709`, “Two passes, a clip and a stop”. The critic prediction may move outside the clip interval. The loss takes the larger of clipped and unclipped squared errors (`trainer/train_ppo.py:204–207`). Describe the cap on improvement credited by the objective.

- **Misleading** · `PolicyGradients.tsx:324–327`, “The reward”. The largest marginal SD need not identify the strongest training signal. A component constant within each prompt vanishes under group centring even with a large SD across prompts (`trainer/train_grpo.py:115–118`). Report the variability alone.

- **Misleading** · `PolicyGradients.tsx:1249–1269`, “The released weights”. Shared embedding values and similar displacements support a common history but cannot establish that the table was untouched during training or identify the starting checkpoint. Saving rounds parameters to half precision (`trainer/train_grpo.py:181`). Keep the caution against causal comparisons and describe the lineage as an inference.

## 13. Tool use with agentic RL

- **Wrong** · `AgenticRl.tsx:1165–1170,1247–1261,1288–1292`, “Training on this machine”. The page reconstructs individual training turns from a group mean. At step 86 the log gives 576 graded tokens on average (`agentic_rl.json:6039`). Four 576-token replies and three 768-token replies plus an empty reply both fit. Multiple turns can also total 768 (`trainer/train_agent.py:126–136,287,337`). Describe the pattern from step 83 as consistent with collapse and reserve individual counts for retained rollouts.

- **Wrong** · `AgenticRl.tsx:995–1003,1204`, “Which tokens an update touches”. The mask removes the term for a sampled end token. At a graded continuation the derivative of log p(chosen) with respect to the EOS logit is still −p(EOS), because the full softmax precedes selection and masking (`trainer/train_agent.py:126,275,280–287,319–325`). Say that the trainer gives no direct credit to the sampled stop action, while graded continuations can still change stopping odds at that prefix.

- **Misleading** · `AgenticRl.tsx:1230–1232,1315–1319`, “Training on this machine”. A difference of −0.044 ± 0.204 reward points over 32 prompts (`agentic_rl.json:3551–3556`) cannot establish equal rewards or rule out a disadvantage. Say the sample does not distinguish the means.

- **Misleading** · `AgenticRl.tsx:640–647`, “What the reward pays for”. For a finite path the displayed residual γᵀΦ(s_T) can vary with the endpoint or stopping time. The telescope alone cannot establish policy invariance. State a zero terminal potential for these episodes or explain the infinite discounted limit in [Ng et al., Theorem 1 and Corollary 2](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).

- **Wrong** · `AgenticRl.tsx:479,483,487`, “What the reward pays for”. The parser skips non-object JSON, some present but empty arguments fail, and the numeric checker removes commas and uses an absolute tolerance below 10⁻⁶ (`trainer/train_agent.py:61–82,184–187`). State these conditions and note that other matches ignore case.

- **Misleading** · `AgenticRl.tsx:778–789`, “Two sets of weights under the reward”. Wrong default clock values limit faithful reporting, but they impose no ceiling on the reward’s value-matching score. Listing multiple times can pass the substring check (`trainer/train_agent.py:184–187,231–233`). Restrict the claim to answers reporting only the default result.

- **Unclear** · `AgenticRl.tsx:1082–1087`, “Training on this machine”. The schedule totals are only approximate. Before cosine decay, 400 steps at 50 times the base rate amount to 20,000 steps at the base rate, compared with 19,994 in the default run (`agentic_rl.json:1639–1646`, `trainer/train_agent.py:332,451–452`). Say “nearly the same total”.

## 14. Evaluation and serving

- **Misleading** · `Serving.tsx:611–616`, “Two models on the same questions”. The 25% baseline is uniform guessing. It cannot diagnose ignoring the question. Always picking D scores 26.23%, while the base model scores 25.85% and picks C 76.60% of the time (`serving.json:824–842`). Report the adapter’s 4.83 ± 1.69 percentage point paired gain (`serving.json:913–922`) and compare against uniform guessing without inferring the models’ strategies.

- **Wrong** · `Serving.tsx:505,1200–1204`, “Short answers score higher” and “Check yourself”. Lower cost per token cannot explain a reversal under division by **characters** without the tokens-to-characters ratio. The analysis bins by tokens and averages per token (`learn/lab/serving.py:812–820`), but the picker divides by characters (lines 761,785–786). State the observed reversal on ARC-Easy and drop the general mechanism or show cost per character.

- **Misleading** · `Serving.tsx:421–428`, “The wrapper is part of the number”. Adding the start token recovers 5.68 percentage points, but the remaining comparison is −0.67 ± 0.98 points with 540 questions changing correctness (`serving.json:329,361–369`). Say it recovers most of the observed net gap and report the remaining uncertainty.

- **Wrong** · `Serving.tsx:1168–1172`, “Where the course ends”. The promise that each stage fits in an afternoon conflicts with the measured 8.7-hour fine-tuning run (`Overview.tsx:102–106`) and the projected days of sampling for default RL (`PolicyGradients.tsx:791–796`). Limit the claim to the shortened experiments that fit.

- **Misleading** · `Serving.tsx:888–890,1208–1213`, “The same weights in another layout” and “Check yourself”. Strict loading checks state keys and shapes. The numerical test covers three texts and 76 positions with a maximum logit difference of 0.0000602 (`scripts/convert_model.py:43–62,81`, `serving.json:1069–1075`). Report agreement on those inputs and scope the mapping to the dense model. The MoE branch repacks tensors (lines 64–80).

- **Wrong** · `Serving.tsx:511–517` and `ServingFigures.tsx:313–326`, “Short answers score higher”. The chart omits position five. Four questions have five choices, and the four displayed key shares cover 2,375 of 2,376 answers (`serving.json:36–50`, `learn/lab/serving.py:773–774,793`). Add the fifth position or state the omission and denominator.

- **Unclear** · `Serving.tsx:331–336`, “One row of the table, run again”. The mean 0.017 and maximum 0.14 are absolute log-likelihood differences, with the mean taken within each question first (`learn/lab/serving.py:842–844,856`, `serving.json:778–784`). Label them “absolute differences in nats” and specify the averaging unit.

- **Unclear** · `Serving.tsx:171`, “Evaluation and serving”. The requirements list only the released chat model. Repeating the comparisons also needs pretrained weights, the exam adapter and benchmark data (`learn/lab/serving.py:40–41,57–66,147,271`). List these inputs or link from the header to the relevant experiment instructions.

- **Cosmetic** · `ServingDemos.tsx:60–62,80–83,92`, “A test with an answer key”. Each question’s worst alternative gets an 8% bar and its best gets 100% regardless of the gap. No scale or unit tells readers this. Label the numbers as nats or nats per character and the bars as relative to that question’s range.

## Across the course and limits of the review

- **Broken** · `src/main.tsx:9,19,143–145`, “On this page” throughout. Ordinary clicks scroll by a handler, but opening a copied section link in a new tab loses its section. In Chrome, `#/attention#cache` opened at scroll position 0 with the target about 19,099 px below the top. Read the second fragment after the lesson renders and scroll to that heading on initial load and hash changes.

- **Broken** · `src/components.tsx:90–91` and `src/versions.ts:43–45`, “From the repository”. The link text lists every displayed range but the URL targets the first only. For example, the second range of “One position asks, the others answer” (`Attention.tsx:164–170`) includes the mask at `model/model_minimind.py:129`. Give each displayed range its own link.

- **Unclear** · `Tokenizer.tsx:93`, `Data.tsx:68` and `Overview.tsx:112–124`, lesson headers and “How a lesson is built”. Reading, reproducing the core examples and rebuilding every figure have different requirements. Lesson 1’s corpus section needs the pretraining file (`learn/lab/tokenizer.py:118–132`), and lesson 2’s local-model comparison needs lesson 7’s output (`learn/lab/data.py:211–221,236–237`). Explain this dependency once in the Overview and mark those results optional on a first pass.

**Checks performed.** I reviewed all 15 page sources and their supporting material against the checkout and saved results. `pnpm check` passed for the code pinned at `96de892`, excerpt paths and anchors, citation keys, server rendering, result presence and registered result checks. I checked the 94 bibliography records against OpenAlex and publication or author pages, and read relevant paper passages for disputed claims. I found no definite author, year or venue correction. The paper links above lead to the specific arguments that need correction.

**Browser checks.** I used Chrome against this worktree on port 5183 at 1280 px and 400 px. I checked all routes for overflow, overlapping labels and formula errors, submitted the 46 predictions and exercised sliders and option controls. I found no page-wide horizontal overflow. Wide equations had local scrolling. I stopped the review server.

**Limits.** I did not run training, lab scripts, downloads of models or datasets, or live serving benchmarks. I could check saved outputs and how the scripts produce them, but could not independently establish training history or reproduce the measurements. I checked numeric claims against the saved records and recalculated selected comparisons. I did not independently recompute every displayed value, check every quotation word for word or visually inspect every interaction state.
