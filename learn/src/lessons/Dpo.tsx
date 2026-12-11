import trainerSource from '@repo/trainer/train_dpo.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { Pair, englishFor, type PairExample } from './DpoDemos';
import { RunLines, type RunLine } from './RunLines';
import './pretraining.css';

interface Preference {
  logit: number; logit_standard_error: number; share_of_pairs_with_a_positive_logit: number; share_of_pairs_with_a_negative_logit: number; loss: number;
  chosen_change: number; chosen_change_standard_error: number; rejected_change: number; rejected_change_standard_error: number;
}
interface Cost {
  loss: number; reference_loss: number; loss_change: number; loss_change_standard_error: number;
  distance_from_the_reference: number; distance_from_the_reference_standard_error: number; agreement_with_the_reference: number;
}
interface Spread { batches: number; mean: number; standard_deviation: number; lowest: number; highest: number }
interface Run {
  name: string; command: string; finished: boolean; learning_rate: number; times_the_default_rate: number; summed_learning_rates: number;
  log: { steps: number[]; loss: number[] };
  logged_loss: { lines: number; mean: number; lowest: number; highest: number; standard_deviation: number } | null;
  snapshots: { step: number; held_out_pairs: Preference; conversations?: Cost }[];
  share_of_stored_values_unchanged?: number;
  from_the_trainer_s_own_weights?: { held_out_pairs: Preference; training_pairs: Preference; conversations?: Cost };
  logit_by_held_out_pair?: number[]; mean_move_of_a_weight?: number; share_of_weights_unchanged_in_32_bit?: number;
  held_out_batches?: {
    as_the_trainer_computes_it: Spread; in_32_bit: Spread;
    batch_losses_together?: { correlation: number; slope: number };
    moves_of_the_gap_by_pair?: {
      pairs: number; correlation: number; slope: number; mean_as_the_trainer_computes_it: number; mean_in_32_bit: number;
      standard_deviation_as_the_trainer_computes_it: number; standard_deviation_in_32_bit: number;
    };
  };
  share_the_16_bit_forward_pass_sees_changed?: { in_the_trainer_s_own_weights: number; in_the_saved_file: number };
}
interface ScoredSet { pairs: number; share_with_a_chinese_question: number; chosen_tokens_mean: number; rejected_tokens_mean: number }
interface DpoResult {
  data: {
    pairs_in_the_file: number; held_out: number; training: number; batch_size: number; steps: number; pairs_whose_two_replies_are_identical: number;
    pairs_with_a_chinese_question: number; window: number; held_out_pairs_scored: number; held_out_left_out_for_a_question_the_training_file_asks?: number; training_pairs_scored: number; conversations_scored: number; conversation_window: number;
    scored_sets?: { held_out: ScoredSet; training_sample: ScoredSet; first_lines_of_the_training_file: ScoredSet };
  };
  defaults: { beta: number; beta_of_the_function: number; learning_rate: number; epochs: number; batch_size: number; window: number; grad_clip: number; starts_from: string };
  before: {
    pairs: number; chosen_tokens_mean: number; rejected_tokens_mean: number; chosen_tokens_median: number; rejected_tokens_median: number;
    share_where_the_chosen_reply_is_longer: number; share_with_a_reply_cut_by_the_window: number; chosen_sum: number; rejected_sum: number;
    share_where_the_chosen_reply_has_the_higher_sum: number; share_where_the_shorter_reply_has_the_higher_sum: number;
    chosen_per_token: number; rejected_per_token: number; share_where_the_chosen_reply_is_higher_per_token: number;
    weight_a_loss_on_the_raw_gap_would_give?: {
      pairs_where_the_chosen_reply_is_longer: number; pairs_where_it_is_shorter: number; mean_where_the_chosen_reply_is_longer: number; mean_where_it_is_shorter: number;
      share_of_all_weight_on_pairs_with_the_longer_chosen_reply: number;
    };
  };
  examples: PairExample[];
  at_the_start: {
    loss_as_the_trainer_computes_it: number; loss_in_32_bit: number; log_2: number; type_of_the_scores_in_the_trainer: string; type_of_the_log_probabilities: string;
    gradient_as_the_trainer_computes_it: number; gradient_in_32_bit: number; cosine_between_the_two_gradients: number; clip: number;
    sum_of_absolute_values_of_the_gradient_in_32_bit: number; first_order_change_of_the_loss_at_the_first_update: number;
    share_of_gradient_entries_under_adam_s_epsilon?: { before_clipping: number; after_clipping: number; epsilon: number };
    share_of_weights_the_first_update_moves_by_less_than_half_the_rate?: number;
    the_same_gradient_computed_again?: {
      size: number; share_of_entries_that_differ: number; length_of_the_difference_over_the_length_of_the_gradient: number;
      size_in_the_previous_run_of_this_script: number | null;
      the_loss_is_the_same_both_times?: boolean;
      in_32_bit?: { share_of_entries_that_differ: number; length_of_the_difference_over_the_length_of_the_gradient: number; the_loss_is_the_same_both_times: boolean };
      with_attention_written_out?: { share_of_entries_that_differ: number; length_of_the_difference_over_the_length_of_the_gradient: number; size: number; cosine_with_the_gradient_through_the_fused_function: number };
    };
  };
  first_steps: {
    step: number; learning_rate: number; loss_the_trainer_would_log: number; the_same_loss_in_32_bit: number; share_of_weights_changed_so_far: number;
    share_changed_as_the_16_bit_forward_pass_sees_them: number; held_out_batch_as_the_trainer_computes_it: number; held_out_batch_in_32_bit: number;
    same_batch_after_the_update_as_the_trainer_computes_it: number; same_batch_after_the_update_in_32_bit: number;
    largest_beta_times_u_as_the_trainer_computes_it: number; largest_beta_times_u_in_32_bit: number; pair_weights_as_the_trainer_computes_them: number[];
  }[];
  identical_pair: { loss: number; gradient: number; gradient_of_another_pair: number } | null;
  grid: {
    weights: number; median_size_of_a_weight: number; median_spacing_in_32_bit: number; median_spacing_in_16_bit: number; median_spacing_in_the_16_bit_forward_pass: number; default_rate: number;
    lowest_rate_of_the_schedule: number; summed_learning_rates_of_the_default_run: number; share_a_step_of_the_default_rate_cannot_move: number;
    share_a_step_of_a_tenth_of_it_cannot_move: number; share_a_step_of_a_hundredth_of_it_cannot_move: number; share_the_whole_run_cannot_move_in_the_16_bit_file: number;
    share_exactly_between_two_values_of_the_16_bit_forward_pass: number; share_the_16_bit_forward_pass_holds_exactly: number;
  };
  runs: Run[];
  rerun: {
    logged_lines_compared: number; largest_difference_in_a_logged_loss: number; mean_difference_in_a_logged_loss: number; share_of_weights_that_differ: number;
    held_out_logit_difference: number; held_out_logit_difference_standard_error: number;
    mean_difference_of_a_weight?: number; mean_move_of_a_weight_in_the_first_run?: number; share_of_saved_values_that_differ?: number;
    share_that_look_different_to_the_16_bit_forward_pass?: number;
  } | null;
  writers: { name: string; replies: { text: string; ended: boolean }[] }[];
  questions: { text: string; english: string | null }[];
  new_tokens: number;
  missing_runs: string[];
}

const RUN = 'uv run --python .venv python learn/lab/dpo.py';
const { Cite, Sources } = makeReferences(pickReferences(['rafailov2023', 'bradley1952', 'christiano2017', 'ouyang2022', 'micikevicius2018', 'kingma2015']));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f1 = (v: number) => v.toFixed(1);
const f3 = (v: number) => v.toFixed(3);
const f4 = (v: number) => v.toFixed(4);
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const sci = (v: number) => (v === 0 ? '0' : Math.abs(v) >= 0.01 ? v.toFixed(3) : v.toExponential(1).replace('e-', ' × 10⁻').replace(/⁻(\d+)$/, (_, e: string) => `⁻${[...e].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('')}`));
/** Three decimals for ordinary values and two significant digits for small ones, so a run that moved little does not print as 0.000. */
const digits = (v: number) => (v === 0 ? '0' : Math.abs(v) >= 0.1 ? v.toFixed(3) : Math.abs(v) >= 1e-4 ? v.toPrecision(2) : sci(v)).replace(/-/g, '−');
const apart = (value: number, error: number) => Math.abs(value) > 2 * error;
const listing = (items: string[]) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`);
const isRerun = (r: Run) => r.name.endsWith('_again');
const arms = (d: DpoResult) => d.runs.filter(r => !isRerun(r)).sort((a, b) => a.learning_rate - b.learning_rate);
const baseline = (d: DpoResult) => d.runs.find(r => r.times_the_default_rate === 1 && !isRerun(r));
const rateName = (r: Run) => (r.times_the_default_rate === 1 ? 'the default rate' : `${n(r.times_the_default_rate)} times the default rate`) + (isRerun(r) ? ', run a second time' : '');
const TONES: RunLine<string>['tone'][] = ['ramp1', 'ramp2', 'ramp3', 'ramp4'];
const WRITERS = (d: DpoResult, name: string) => {
  const run = d.runs.find(r => r.name === name);
  return run ? `After the run at ${rateName(run)}` : 'The reference, before any run';
};

export default function Dpo() {
  const data = useResult<DpoResult>('dpo.json');
  return (
    <>
      <header className="head">
        <h1>Preference tuning with DPO</h1>
        <div className="head__meta">
          <span>Lesson <b>11 of 14</b></span>
          <span>Reads <b>trainer/train_dpo.py</b></span>
          <span>Needs <b>the released chat model and five training runs on this machine, one GPU</b></span>
        </div>
      </header>
      <p className="lede">
        Every loss so far had a right answer at each position: the token that came next, or a
        teacher’s distribution over tokens. The data of this lesson has neither. It holds two whole
        replies to the same question and says only which of the two is better. The lesson derives
        the loss that turns such a judgment into a training signal, reads the thirty lines that
        implement it, and then measures what the trainer’s default run changes. That last part turns
        out to be a lesson about rounding.
      </p>

      <h2 id="pairs">Pairs in place of labels</h2>
      <p>
        Some qualities of a reply are easier to compare than to write down. Which of two answers is
        more helpful, more careful, less evasive? A person can say so in seconds without being able
        to produce the ideal answer. Training on such comparisons was worked out for control
        tasks, where a reward learned from human judgments of pairs of short clips replaced a
        hand-written one<Cite id="christiano2017" />, and was then applied to large language
        models<Cite id="ouyang2022" />. The recipe has three stages: collect comparisons, fit a
        second network that gives every reply a score, the reward model, then tune the language
        model with reinforcement learning to write replies that score well. Lesson 12 reads the
        reinforcement learning. This lesson reads the method that skips it. Its paper puts the
        claim in one sentence: “we introduce a new parameterization of the reward model in RLHF that
        enables extraction of the corresponding optimal policy in closed form, allowing us to solve
        the standard RLHF problem with only a simple classification
        loss”<Cite id="rafailov2023" />.
      </p>
      {data ? (
        <p>
          The repository’s file <code>dataset/dpo.jsonl</code> holds {n(data.data.pairs_in_the_file)} pairs.
          Each is one question with two replies, one marked chosen and one marked rejected.
          {' '}{n(data.data.pairs_with_a_chinese_question)} of the questions are in Chinese and the
          rest in English. For this lesson {n(data.data.held_out)} pairs were held back from every
          run, and the other {n(data.data.training)} are the training file.
          {data.data.held_out_left_out_for_a_question_the_training_file_asks ? <> The file repeats questions: {n(data.data.held_out_left_out_for_a_question_the_training_file_asks)} of
            the held-back pairs ask, word for word, what a training pair asks, and are left out of the scoring.</> : null}
        </p>
      ) : <NeedsResult command={RUN} />}
      <Experiment<DpoResult>
        command={RUN}
        result="dpo.json"
        what={<>Short pairs from the held-back part. The number after each reply is the log-probability the released chat model gives to the whole reply after the question: the sum over the reply’s tokens, in nats. Closer to zero is more probable.</>}
      >
        {d => <div className="replies">{d.examples.map(e => <Pair key={e.question} example={e} />)}</div>}
      </Experiment>

      <h2 id="loss">From a judgment to a loss</h2>
      <p>
        The derivation has three steps, and each is short. The first is a model of the person who
        judged. Suppose every reply <Tex>{String.raw`y`}</Tex> to a question <Tex>{String.raw`x`}</Tex> has
        a hidden score <Tex>{String.raw`r(x, y)`}</Tex>, and the judge prefers one reply to another
        with a probability that depends on the difference of their scores. This is the
        Bradley-Terry model of paired comparisons<Cite id="bradley1952" />:
      </p>
      <Tex block>{String.raw`p(y_w \succ y_l \mid x) \;=\; \frac{e^{r(x, y_w)}}{e^{r(x, y_w)} + e^{r(x, y_l)}} \;=\; \sigma\big(r(x, y_w) - r(x, y_l)\big)`}</Tex>
      <p>
        Here <Tex>{String.raw`y_w`}</Tex> is the chosen reply, <Tex>{String.raw`y_l`}</Tex> the
        rejected one and <Tex>{String.raw`\sigma`}</Tex> the logistic function. The second step is
        the goal of the tuning. The model, called the policy <Tex>{String.raw`\pi_\theta`}</Tex> from
        here on, should write replies with a high score without moving far from where it started,
        the reference <Tex>{String.raw`\pi_{\text{ref}}`}</Tex>:
      </p>
      <Tex block>{String.raw`\max_{\pi_\theta}\; \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y)\big] \;-\; \beta\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)`}</Tex>
      <p>
        The paper calls <Tex>{String.raw`\beta`}</Tex> “a parameter controlling the deviation from
        the base reference policy”<Cite id="rafailov2023" />. This problem has a known solution: the
        best policy is the reference with every reply’s probability multiplied
        by <Tex>{String.raw`e^{r/\beta}`}</Tex> and renormalised. The third step reads that
        solution backwards. If the policy is the best one for some score, the score can be
        recovered from the policy:
      </p>
      <Tex block>{String.raw`\pi(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta} \quad\Longrightarrow\quad r(x, y) = \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)`}</Tex>
      <p>
        The normalising term <Tex>{String.raw`Z(x)`}</Tex> is a sum over every possible reply and
        cannot be computed. It depends only on the question, though, and the judge’s model uses
        only the difference of two scores for the same question, so it cancels. Substituting the
        score into the judge’s model and asking for the data to be probable gives the loss:
      </p>
      <Tex block>{String.raw`\mathcal{L}_{\text{DPO}} \;=\; -\,\mathbb{E}\Big[\log \sigma\big(\beta\, u\big)\Big], \qquad u \;=\; \underbrace{\log \frac{\pi_\theta(y_w \mid x)}{\pi_\theta(y_l \mid x)}}_{\text{the policy's gap}} \;-\; \underbrace{\log \frac{\pi_{\text{ref}}(y_w \mid x)}{\pi_{\text{ref}}(y_l \mid x)}}_{\text{the reference's gap}}`}</Tex>
      <p>
        No reward model is left, and nothing is sampled from the policy. The loss is a binary
        classification: for each pair, was the chosen reply judged better? Its one input
        is <Tex>{String.raw`u`}</Tex>, how far the gap between the two replies’ log-probabilities
        has moved from where the reference had it. The code is close to a transcription, down to
        the variable names of the paper’s appendix.
      </p>
      <Code
        source={trainerSource}
        file="trainer/train_dpo.py"
        show={[
          { from: 'def logits_to_log_probs(logits, labels):', lines: 7 },
          { from: 'def dpo_loss(ref_log_probs, policy_log_probs, mask, beta):', lines: 17 },
          { from: 'x = torch.cat([x_chosen, x_rejected], dim=0)', lines: 3 },
          { from: 'with autocast_ctx:', lines: 13 },
        ]}
        notes={[
          { at: 'log_probs_per_token = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)', text: 'From the log-probabilities of all 6,400 tokens at every position, keep the one of the token that actually comes next. The result has one number per position.' },
          { at: 'ref_log_probs = (ref_log_probs * mask).sum(dim=1)', text: 'The log-probability of a whole reply is the sum over its tokens. The mask is 1 on the assistant’s reply and 0 on the question and the padding. It is a sum and not a mean, as the derivation needs: the score is about the reply as a whole.' },
          { at: 'chosen_ref_log_probs = ref_log_probs[:batch_size // 2]', text: 'The first half of the batch holds the chosen replies and the second half the rejected ones, in the same order. The training loop below builds it that way.' },
          { at: 'pi_logratios = chosen_policy_log_probs - reject_policy_log_probs', text: 'The policy’s gap: how much more probable it finds the chosen reply than the rejected one, in nats.' },
          { at: 'logits = pi_logratios - ref_logratios', text: 'The quantity u of the formula. The name logits means the input of a sigmoid here and has nothing to do with scores over the vocabulary.' },
          { at: 'loss = -F.logsigmoid(beta * logits)', text: 'One number per pair. At u = 0 it is the logarithm of 2. It falls towards 0 as u grows and rises without limit as u goes negative.' },
          { at: 'x = torch.cat([x_chosen, x_rejected], dim=0)', text: 'Both replies of every pair go through the model in one batch. A batch size of 4 therefore means 8 sequences.' },
          { at: 'with autocast_ctx:', text: 'The 16-bit forward pass of lesson 7. In this trainer the loss is computed inside it too.' },
          { at: 'ref_outputs = ref_model(x)', text: 'The reference is a second copy of the starting weights that is never updated. It reads the same batch without gradients, so the method costs one extra forward pass per step.' },
          { at: 'dpo_loss_val = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=beta)', text: 'Everything the loss needs: two sets of per-token log-probabilities and the mask.' },
        ]}
      />
      <p>
        The gradient shows what the loss asks for. Writing <Tex>{String.raw`\Delta_\theta`}</Tex> for
        the policy’s gap, the only part of <Tex>{String.raw`u`}</Tex> that depends on the weights:
      </p>
      <Tex block>{String.raw`\nabla_\theta \mathcal{L} \;=\; -\,\beta\, \sigma(-\beta u)\, \nabla_\theta \Delta_\theta, \qquad \Delta_\theta = \log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x)`}</Tex>
      <p>
        Each pair pushes the chosen reply’s log-probability up and the rejected one’s down, with a
        weight <Tex>{String.raw`\sigma(-\beta u)`}</Tex> between 0 and 1. A pair whose gap has
        already moved the right way gets a small weight, and a pair that has moved the wrong way
        gets a large one. The paper stresses this: “the examples are weighed by how much higher the
        implicit reward model <Tex>{String.raw`\hat{r}_\theta`}</Tex> rates the dispreferred
        completions”, and without the weight the
        method “can cause the language model to degenerate”<Cite id="rafailov2023" />. Note what the
        loss does not ask. Only the gap enters it. Nothing says the chosen reply must become more
        probable in absolute terms.
      </p>
      {data ? (
        <Predict
          id="dpo-first-loss"
          question="The policy starts as an exact copy of the reference. What is the loss on the first batch?"
          answer={{
            kind: 'choice',
            options: ['0, because the two models agree on everything', 'About 0.693, whatever the batch holds', 'It depends on which pairs are in the batch'],
            correct: Math.abs(data.at_the_start.loss_in_32_bit - data.at_the_start.log_2) < 1e-4 ? 1 : 2,
          }}
        >
          <p>
            Measured on a batch of training pairs: {data.at_the_start.loss_in_32_bit.toFixed(6)}, and
            the natural logarithm of 2 is {data.at_the_start.log_2.toFixed(6)}. With the two models
            equal, <Tex>{String.raw`u = 0`}</Tex> for every pair
            and <Tex>{String.raw`-\log \sigma(0) = \log 2`}</Tex>. The loss says the model has no
            opinion yet about any pair beyond the reference’s. It is a free check of the whole
            pipeline too: any other first value means the two copies are not being fed the same
            thing. The trainer’s log does not show it, though. By default a line is printed every
            100 steps, so the first line of a log is step 100. Running
            with <code>--log_interval 1</code> prints the first step.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}

      <h2 id="before">What the reference already prefers</h2>
      <p>
        Subtracting the reference’s gap is easy to read past, and it does real work. The table
        scores the held-back pairs with the released chat model before any tuning. One detail of
        the rendering first. The chat template opens every reply with an empty thinking block. The
        trainer removes it from four pairs in five, picked at random, and in the fifth leaves it
        inside the graded reply of both sides. Every score in this lesson is taken on the rendering
        without the block.
      </p>
      <Experiment<DpoResult>
        command={RUN}
        result="dpo.json"
        what={<>The released chat model on the {data ? n(data.before.pairs) : ''} held-back pairs, each reply rendered through the chat template and cut at {data ? n(data.data.window) : ''} tokens as the trainer does. Log-probabilities are in nats, computed in 32 bits.</>}
      >
        {d => {
          const b = d.before;
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th></th><th>Chosen reply</th><th>Rejected reply</th><th>Pairs where the chosen reply is ahead</th></tr></thead>
                  <tbody>
                    <tr><td>Tokens, mean (median)</td><td>{f1(b.chosen_tokens_mean)} ({b.chosen_tokens_median})</td><td>{f1(b.rejected_tokens_mean)} ({b.rejected_tokens_median})</td><td>{pct(b.share_where_the_chosen_reply_is_longer)} are longer</td></tr>
                    <tr><td>Summed log-probability, mean</td><td>{f1(b.chosen_sum)}</td><td>{f1(b.rejected_sum)}</td><td>{pct(b.share_where_the_chosen_reply_has_the_higher_sum)}</td></tr>
                    <tr><td>Log-probability per token, mean</td><td>{f3(b.chosen_per_token)}</td><td>{f3(b.rejected_per_token)}</td><td>{pct(b.share_where_the_chosen_reply_is_higher_per_token)}</td></tr>
                  </tbody>
                </table>
              </div>
              <p>
                Among pairs whose replies differ in length, the shorter reply has the higher summed
                log-probability in {pct(b.share_where_the_shorter_reply_has_the_higher_sum)}. Every
                token costs something, so a sum over tokens mostly measures length. A loss that
                asked for the chosen reply’s sum to be higher than the rejected one’s would
                therefore count a shorter chosen reply as a preference the model already has.
                {(w => (w && w.mean_where_the_chosen_reply_is_longer > 2 * w.mean_where_it_is_shorter
                  ? <> Give each pair the weight of the gradient above, with the raw gap in place of <Tex>{String.raw`u`}</Tex>: a pair whose chosen reply is the shorter one would get {f3(w.mean_where_it_is_shorter)} on average and a pair whose chosen reply is the longer one {f3(w.mean_where_the_chosen_reply_is_longer)}, so {pct(w.share_of_all_weight_on_pairs_with_the_longer_chosen_reply)} of all the weight would sit on pairs whose chosen reply is longer. Such a loss would spend nearly all its gradient on pushing long replies above short ones.</>
                  : null))(b.weight_a_loss_on_the_raw_gap_would_give)}
                {' '}The loss here asks
                for something else: that the gap move from wherever the reference had it. Length is
                the same for the policy and the reference, and drops out.
                {' '}{pct(b.share_with_a_reply_cut_by_the_window, 1)} of these pairs have a reply cut
                by the window.
              </p>
              {d.identical_pair && (
                <p>
                  One more consequence can be checked directly. {n(d.data.pairs_whose_two_replies_are_identical)} pairs
                  of the file have the same text as chosen and as rejected reply. Their gap is zero
                  for any weights, so they cannot teach anything: on such a pair the gradient
                  is {sci(d.identical_pair.gradient)} long, against {f1(d.identical_pair.gradient_of_another_pair)} for
                  an ordinary pair.
                </p>
              )}
            </>
          );
        }}
      </Experiment>

      <h2 id="defaults">The trainer and its defaults</h2>
      <Code
        source={trainerSource}
        file="trainer/train_dpo.py"
        show={[
          { from: 'parser.add_argument("--epochs"', lines: 3 },
          { from: "parser.add_argument('--max_seq_len'", lines: 1 },
          { from: "parser.add_argument('--from_weight'", lines: 3 },
          { from: 'model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)', lines: 6 },
        ]}
        notes={[
          { at: 'parser.add_argument("--batch_size"', text: 'Four pairs make eight sequences, each of up to 1,024 tokens.' },
          { at: 'parser.add_argument("--learning_rate"', text: 'The help text reads: starting rate, at most 5e-8 recommended, to avoid forgetting. The fine-tuning of lesson 8 started at 1e-5.' },
          { at: "parser.add_argument('--from_weight'", text: 'The fine-tuned chat model. Both the policy and the reference are loaded from this file.' },
          { at: "parser.add_argument('--beta'", text: 'This value reaches the loss. The 0.1 in the signature of train_epoch is only a fallback that the call at the bottom of the file never uses.' },
          { at: 'ref_model, _ = init_model(lm_config, args.from_weight, device=args.device)', text: 'The same file is read a second time. The reference is a separate model in memory, not a view of the policy.' },
          { at: 'ref_model.requires_grad_(False)', text: 'Frozen. No optimizer is ever given its weights.' },
        ]}
      />
      {data ? (
        <>
          <p>
            For comparison, the paper’s own settings: “we use a β=0.1, batch size of 64 and the
            RMSprop optimizer with a learning rate of 1e-6 by default”<Cite id="rafailov2023" />.
            Its next sentence adds a warm-up: “We linearly warmup the learning rate from 0 to 1e-6
            over 150 steps.” This trainer has none, so its first update is made at the full rate,
            and the next section measures what that one update does.
            This trainer uses a β of {data.defaults.beta}, a batch of {data.defaults.batch_size} pairs
            and AdamW at {sci(data.defaults.learning_rate)}, which
            is {n(Math.round(1e-6 / data.defaults.learning_rate))} times lower than the paper’s rate.
            One epoch over the training file is {n(data.data.steps)} steps. The rate follows the
            cosine of lesson 7 down to a tenth of its start, so the learning rates of the whole run
            add up to {sci(data.grid.summed_learning_rates_of_the_default_run)}. Lesson 7 found that
            an Adam step moves a weight by about the learning rate when its gradients keep
            agreeing in sign<Cite id="kingma2015" />. That sum is therefore about how far a weight
            travels in the default run if every one of its steps points the same way. The sparse
            case the paper works out, a gradient that was zero until a single step, gives a step
            about three times as long. The median weight of the model
            is {f3(data.grid.median_size_of_a_weight)} in size.
          </p>
          <p>
            The gradient is worth a look before the run. On a first batch it
            is {f1(data.at_the_start.gradient_in_32_bit)} long, and the trainer clips
            at {data.at_the_start.clip}. {data.at_the_start.gradient_in_32_bit > 2 * data.at_the_start.clip
              ? <>The clip therefore shortens it about {n(Math.round(data.at_the_start.gradient_in_32_bit / data.at_the_start.clip))} times. A sum of log-probabilities over hundreds of tokens has a far longer gradient than the mean over tokens that the earlier trainers used. Adam divides each weight’s step by the typical size of its gradient, so a shrink that is about the same at every step changes little. The exception is a weight whose shrunken gradient falls under Adam’s ε, the small constant in that division. Its step is then shorter than the rate, and the next section counts such weights.</>
              : <>The clip does not act on this batch.</>}
          </p>
        </>
      ) : <NeedsResult command={RUN} />}

      <h2 id="rounding">Three kinds of rounding</h2>
      <p>
        A rate this low meets the limits of the numbers the model is stored in. There are three
        such limits in this trainer, and they act in different places: in the 32-bit weights the
        optimizer updates, in the 16-bit copy of them that the forward pass computes with, and in
        the 16-bit file that is saved. Mixed precision is the standard arrangement of the first
        two<Cite id="micikevicius2018" />. This run is small enough to show what each rounding
        does.
      </p>
      <h3>The weights the optimizer updates</h3>
      {data ? (
        <p>
          A 32-bit float has 24 binary digits. Around a weight
          of {f3(data.grid.median_size_of_a_weight)} its neighbouring values
          are {sci(data.grid.median_spacing_in_32_bit)} apart. An update smaller than half that
          spacing rounds back to the old value and is lost for good, since nothing remembers the
          remainder. A step of the full default rate is too small to
          move {pct(data.grid.share_a_step_of_the_default_rate_cannot_move, 2)} of the weights. Adam’s
          steps are usually smaller than the rate, though, because the gradients of successive
          batches disagree. A step of a tenth of the rate cannot
          move {pct(data.grid.share_a_step_of_a_tenth_of_it_cannot_move, 2)} of the weights, and a
          step of a hundredth cannot
          move {pct(data.grid.share_a_step_of_a_hundredth_of_it_cannot_move)}. So this rounding
          is not what stops a default step. It removes the small steps, the ones a noisy gradient
          produces.
        </p>
      ) : <NeedsResult command={RUN} />}
      <h3>The weights the forward pass sees</h3>
      <p>
        Inside <code>autocast</code> the weights are converted to bfloat16 for every matrix product.
        That type keeps 8 binary digits, so its neighbouring values are between 0.4% and 0.8% of a
        weight’s size apart. Updates of a few parts in a million should vanish in that rounding.
        The experiment makes the first steps of a default run again with the trainer’s own step.
        Its batches are the first lines of the training file in order, which are English pairs
        with long replies. A real run draws shuffled batches, so this is a re-enactment of such a
        run’s start and not a replay of the run measured further down.
        Around every update it computes three losses: of the batch before the update, which is
        what the trainer logs, of the same batch after it, and of one fixed held-back batch. Each
        is computed twice, as the trainer computes it and with every number in 32 bits.
      </p>
      <Experiment<DpoResult>
        command={RUN}
        result="dpo.json"
        what={<>The first {data ? data.first_steps.length : ''} steps from the released chat model: the trainer’s optimizer, rate, clipping and 16-bit forward pass, on batches of {data ? data.defaults.batch_size : ''} training pairs taken from the first lines of the training file. “Trainer” columns are computed as the trainer computes its loss, “32-bit” columns from the same weights with every number in 32 bits.</>}
      >
        {d => {
          const rows = d.first_steps, first = rows[0], last = rows[rows.length - 1], g = d.grid, log2 = d.at_the_start.log_2;
          const drift16 = Math.max(...rows.map(r => Math.abs(r.loss_the_trainer_would_log - log2)));
          const drift32 = Math.max(...rows.map(r => Math.abs(r.the_same_loss_in_32_bit - log2)));
          const held32 = Math.max(...rows.map(r => Math.abs(r.held_out_batch_in_32_bit - log2)));
          const held16 = Math.max(...rows.map(r => Math.abs(r.held_out_batch_as_the_trainer_computes_it - log2)));
          const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
          const after32 = mean(rows.map(r => r.same_batch_after_the_update_in_32_bit - r.the_same_loss_in_32_bit));
          const later32 = rows.length > 1 ? mean(rows.slice(1).map(r => r.same_batch_after_the_update_in_32_bit - r.the_same_loss_in_32_bit)) : after32;
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr><th rowSpan={2}>Step</th><th colSpan={2}>The batch, before its update</th><th colSpan={2}>The same batch, after</th><th colSpan={2}>A held-back batch, after</th><th colSpan={2}>Weights changed since the start</th></tr>
                    <tr><th>Trainer</th><th>32-bit</th><th>Trainer</th><th>32-bit</th><th>Trainer</th><th>32-bit</th><th>In 32 bits</th><th>As the forward pass sees them</th></tr>
                  </thead>
                  <tbody>
                    {rows.map(r => (
                      <tr key={r.step}>
                        <td>{r.step}</td><td>{f4(r.loss_the_trainer_would_log)}</td><td>{f4(r.the_same_loss_in_32_bit)}</td>
                        <td>{f4(r.same_batch_after_the_update_as_the_trainer_computes_it)}</td><td>{f4(r.same_batch_after_the_update_in_32_bit)}</td>
                        <td>{f4(r.held_out_batch_as_the_trainer_computes_it)}</td><td>{f4(r.held_out_batch_in_32_bit)}</td>
                        <td>{pct(r.share_of_weights_changed_so_far, 1)}</td><td>{pct(r.share_changed_as_the_16_bit_forward_pass_sees_them, 1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Read the 32-bit columns first, which are free of the forward pass’s rounding. One
                update at {sci(first.learning_rate)} takes the first batch’s loss
                from {f4(first.the_same_loss_in_32_bit)} to {f4(first.same_batch_after_the_update_in_32_bit)}.{' '}
                {Math.abs(first.same_batch_after_the_update_in_32_bit - first.the_same_loss_in_32_bit) > 20 * held32
                  ? <>For a rate that looks like nothing, that is a large effect, and lesson 7 explains it. Adam’s first step moves a weight by the learning rate against the sign of its gradient, whatever the gradient’s size, as long as the gradient is large beside Adam’s ε. To first order the loss then changes by minus the rate times the sum of the absolute values of the gradient. That sum is {n(Math.round(d.at_the_start.sum_of_absolute_values_of_the_gradient_in_32_bit))} here, which predicts a change of {signed(d.at_the_start.first_order_change_of_the_loss_at_the_first_update, 3)}. The observed change is {signed(first.same_batch_after_the_update_in_32_bit - first.the_same_loss_in_32_bit, 3)}. {pct(first.share_of_weights_changed_so_far, 1)} of the {n(g.weights)} weights move, each in the direction that helps this one batch, and the batch’s loss is built from sums over hundreds of token positions. {(e => (e ? <>The weights that stay are of two kinds. Some are large enough that a step of this size is under half their spacing. The others have a gradient so far under ε that their shortened step rounds away. The clip leaves {pct(e.after_clipping, 1)} of the gradient’s entries under ε, against {pct(e.before_clipping, 2)} before it{d.at_the_start.share_of_weights_the_first_update_moves_by_less_than_half_the_rate !== undefined ? <>, and {pct(d.at_the_start.share_of_weights_the_first_update_moves_by_less_than_half_the_rate, 1)} of the weights move by less than half the rate</> : null}. </> : null))(d.at_the_start.share_of_gradient_entries_under_adam_s_epsilon)}{rows.length > 1 && Math.abs(later32) < Math.abs(first.same_batch_after_the_update_in_32_bit - first.the_same_loss_in_32_bit) / 2 ? <>The {rows.length - 1} updates after it do less for their own batch, {signed(later32, 4)} on average. After its first step Adam takes each weight’s direction from a running average over the batches so far, so the move no longer follows the sign of the current batch’s gradient in every weight. </> : <>Over these steps an update changes the loss of its own batch by {signed(after32, 4)} on average. </>}The held-back batch, which the updates were not computed from, stays within {f4(held32)} of the logarithm of 2.</>
                  : <>Over these steps an update changes the loss of its own batch by {signed(after32, 4)} on average. The held-back batch stays within {f4(held32)} of the logarithm of 2.</>}
              </p>
              <p>
                Now the trainer’s columns. After its first update the trainer’s forward pass gives
                the same batch a loss
                of {first.same_batch_after_the_update_as_the_trainer_computes_it < 0.001 ? sci(first.same_batch_after_the_update_as_the_trainer_computes_it) : f4(first.same_batch_after_the_update_as_the_trainer_computes_it)}.
                {first.same_batch_after_the_update_as_the_trainer_computes_it < first.same_batch_after_the_update_in_32_bit / 2 ? <> To that forward pass, one update has all but solved the batch.</> : null}
                {' '}The last column says how. After one step of {sci(first.learning_rate)}, {pct(first.share_changed_as_the_16_bit_forward_pass_sees_them, 1)} of
                the weights look different to the forward pass, and a weight that looks different
                there has jumped by a whole bfloat16 step. Around the median weight that step
                is {sci(g.median_spacing_in_the_16_bit_forward_pass)}, {n(Math.round(g.median_spacing_in_the_16_bit_forward_pass / first.learning_rate))} times
                the update that caused it.
              </p>
              <p>
                The cause is where the run starts. The starting weights come from a 16-bit file of
                another type, float16, which keeps 11 binary digits, three more than bfloat16. One
                pattern of those three extra digits puts a weight exactly halfway between two
                bfloat16 values, and {pct(g.share_exactly_between_two_values_of_the_16_bit_forward_pass, 1)} of
                the starting weights are in that position. For such a weight the smallest push in
                one of the two directions changes which neighbour it rounds to. Half of the halfway
                weights would be {pct(g.share_exactly_between_two_values_of_the_16_bit_forward_pass / 2, 1)},
                and the first step changed {pct(first.share_changed_as_the_16_bit_forward_pass_sees_them, 1)}.
                The jumps are not random, either. The push each weight gets is the sign of its
                gradient on this batch, so every weight that jumps does so in the direction that
                lowers this batch’s loss.
              </p>
              <p>
                The loss in the training log is the first column: a fresh batch, before its update.
                It wanders up to {f4(drift16)} from the logarithm of 2 over these {last.step} steps,
                where the 32-bit value of the same batches stays within {f4(drift32)}, and the
                held-back batch wanders up to {f4(held16)} as the trainer computes
                it. {drift16 > 5 * drift32 ? <>What the log shows at this rate is mostly the jumping of halfway weights: small moves of the 32-bit weights, seen many times larger.</> : null}
              </p>
              <p>
                Does this hurt the training? The gradient is taken through the same rounded forward
                pass. At the start, where no weight has moved yet, the gradient as the trainer
                computes it and the gradient in 32 bits have a cosine
                of {f3(d.at_the_start.cosine_between_the_two_gradients)}. After that, the weight each
                pair gets comes from the <Tex>{String.raw`u`}</Tex> the trainer sees, which
                includes the jumps. On the fresh batches of these steps β times that u reaches
                {' '}{f3(Math.max(...rows.map(r => r.largest_beta_times_u_as_the_trainer_computes_it)))} in
                size, where the 32-bit value reaches {f3(Math.max(...rows.map(r => r.largest_beta_times_u_in_32_bit)))}.
                The weights the pairs received range
                from {f3(Math.min(...rows.flatMap(r => r.pair_weights_as_the_trainer_computes_them)))} to {f3(Math.max(...rows.flatMap(r => r.pair_weights_as_the_trainer_computes_them)))},
                and would all be close to 0.500 without the jumps. The jumps of these first steps
                are not what gets saved: the file is rounded from the 32-bit weights, where a
                halfway weight has by then moved by a few times the learning rate. Over a whole run
                the 32-bit weights travel further, and the section on the default run counts how
                many of them a 16-bit forward pass sees changed at the end.
              </p>
            </>
          );
        }}
      </Experiment>
      <h3>The file that is saved</h3>
      {data ? (
        <p>
          The saved file is float16 again. Around the median weight its values
          are {sci(data.grid.median_spacing_in_16_bit)} apart. A weight whose every step pointed the same
          way would move by about {sci(data.grid.summed_learning_rates_of_the_default_run)} over the
          whole default run, the sum of its learning rates. For {pct(data.grid.share_the_whole_run_cannot_move_in_the_16_bit_file, 2)} of
          the weights even that would be under half the spacing. For the rest a change in the file
          is possible, if the steps agree in direction often enough. The next section measures how
          many values did change.
        </p>
      ) : <NeedsResult command={RUN} />}

      <h2 id="default-run">The default run</h2>
      <Experiment<DpoResult>
        command={RUN}
        result="dpo.json"
        what={<>One epoch over the training pairs with every default of the trainer, scored on the {data ? n(data.data.held_out_pairs_scored) : ''} held-back pairs and on {data ? n(data.data.conversations_scored) : ''} conversations of the kind the model was fine-tuned on. The weights scored are the 32-bit ones the trainer keeps for resuming. All scoring is in 32 bits, with standard errors over pairs or conversations.</>}
      >
        {d => {
          const run = baseline(d), exact = run?.from_the_trainer_s_own_weights;
          if (!run || !exact) return <NeedsResult command={RUN} />;
          const h = exact.held_out_pairs, c = exact.conversations, logged = run.logged_loss;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <tbody>
                    <tr><th scope="row">Move of the gap, u, mean over held-back pairs</th><td>{signed(h.logit)} ± {f3(h.logit_standard_error)} nats</td></tr>
                    <tr><th scope="row">Pairs whose gap moved towards the chosen reply</th><td>{pct(h.share_of_pairs_with_a_positive_logit, 1)}</td></tr>
                    <tr><th scope="row">Change of the chosen reply’s log-probability</th><td>{signed(h.chosen_change)} ± {f3(h.chosen_change_standard_error)}</td></tr>
                    <tr><th scope="row">Change of the rejected reply’s log-probability</th><td>{signed(h.rejected_change)} ± {f3(h.rejected_change_standard_error)}</td></tr>
                    <tr><th scope="row">The loss on held-back pairs, in 32 bits</th><td>{f4(h.loss)} (the logarithm of 2 is {f4(d.at_the_start.log_2)})</td></tr>
                    <tr><th scope="row">The same move on {d.data.scored_sets ? 'a random sample of ' : ''}{n(d.data.training_pairs_scored)} training pairs</th><td>{signed(exact.training_pairs.logit)} ± {f3(exact.training_pairs.logit_standard_error)}</td></tr>
                    {c && <tr><th scope="row">Loss on fine-tuning conversations, change from the reference’s {f3(c.reference_loss)}</th><td>{signed(c.loss_change, 4)} ± {f4(c.loss_change_standard_error)}</td></tr>}
                    {c && <tr><th scope="row">Distance from the reference on those conversations, nats per token</th><td>{sci(c.distance_from_the_reference)}</td></tr>}
                    {run.mean_move_of_a_weight !== undefined && <tr><th scope="row">Mean move of a weight</th><td>{sci(run.mean_move_of_a_weight)}, which is {pct(run.mean_move_of_a_weight / run.summed_learning_rates, 1)} of the summed learning rates</td></tr>}
                    {run.share_of_weights_unchanged_in_32_bit !== undefined && <tr><th scope="row">32-bit weights exactly where they started</th><td>{pct(run.share_of_weights_unchanged_in_32_bit, 1)}</td></tr>}
                    {run.share_of_stored_values_unchanged !== undefined && <tr><th scope="row">Values of the saved 16-bit file equal to the starting file’s</th><td>{pct(run.share_of_stored_values_unchanged, 1)}</td></tr>}
                  </tbody>
                </table>
              </div>
              <p>
                {apart(h.logit, h.logit_standard_error)
                  ? <>The run did move the model {h.logit > 0 ? 'towards' : 'away from'} the chosen replies, by {f3(Math.abs(h.logit))} nats on a held-back pair. For scale, a move of {f1(1 / d.defaults.beta)} nats is what it takes for β times u to reach 1 and the loss to fall noticeably.</>
                  : <>On held-back pairs the move of the gap cannot be told from zero.</>}
                {c ? <> {apart(c.loss_change, c.loss_change_standard_error) ? `The loss on fine-tuning conversations ${c.loss_change > 0 ? 'rose' : 'fell'} by ${f4(Math.abs(c.loss_change))}, ${pct(Math.abs(c.loss_change) / c.reference_loss, 2)} of the reference’s loss.` : 'The loss on fine-tuning conversations did not change by an amount that can be told from zero.'}</> : null}
              </p>
              {(saved => (saved && apart(h.logit, h.logit_standard_error) && Math.abs(saved.logit) < 0.8 * Math.abs(h.logit) ? (
                <p>
                  The file the trainer saves holds less than that. Scored from the saved 16-bit
                  file, the move of the gap on the same pairs
                  is {signed(saved.logit)} ± {f3(saved.logit_standard_error)}, {pct(saved.logit / h.logit)} of
                  the move of the 32-bit weights.
                  {run.share_of_stored_values_unchanged !== undefined
                    ? <> {pct(run.share_of_stored_values_unchanged, 1)} of the file’s values are the starting file’s, because the run moved those weights by less than half the distance to the next 16-bit value.</>
                    : null}
                  {' '}Whoever loads the saved
                  file gets the smaller move, and the chart of the next section, which is drawn
                  from saved files, shows this run with it.
                </p>
              ) : null))(run.snapshots[run.snapshots.length - 1]?.held_out_pairs)}
              {logged && (
                <p>
                  The training log of this run has {logged.lines} lines. The loss in them
                  has a mean of {f3(logged.mean)}, a standard deviation of {f3(logged.standard_deviation)} and
                  ranges from {f3(logged.lowest)} to {f3(logged.highest)}. Each line is one batch
                  as the 16-bit forward pass saw it, of {d.defaults.batch_size} pairs{d.data.training % d.defaults.batch_size ? <> except the last, which has {d.data.training % d.defaults.batch_size}</> : null}.
                  A line prints the loss twice, because the extra loss of the MoE model is zero for
                  this one. Its learning rate has eight decimals and reads 0.00000000 near the end,
                  though the rate never goes below {sci(d.grid.lowest_rate_of_the_schedule)}, and
                  the column named <code>epoch_time</code> is the minutes left.
                  {run.held_out_batches && (() => {
                    const t = run.held_out_batches.as_the_trainer_computes_it, e = run.held_out_batches.in_32_bit;
                    return (
                      <> To see where that spread comes from, the final weights were scored on the held-back
                        pairs in {t.batches} batches of the same size, both ways. As the trainer computes it,
                        the batch losses have a standard deviation of {f3(t.standard_deviation)} and range
                        from {f3(t.lowest)} to {f3(t.highest)}. In 32 bits the standard deviation
                        is {f4(e.standard_deviation)}, from {f3(e.lowest)} to {f3(e.highest)}.
                        {t.standard_deviation > 1.5 * e.standard_deviation
                          ? <> Batches of four pairs differ from one another whatever the precision, and the 16-bit forward pass makes their spread {f1(t.standard_deviation / e.standard_deviation)} times wider.</>
                          : <> The two are of similar size, so the 16-bit forward pass adds little to the spread.</>}
                        {(m => (m
                          ? m.correlation > 0.9 && m.slope > 1.5
                            ? <> That extra width is not a scatter of the forward pass’s own. Pair by pair, over {n(m.pairs)} held-back pairs, the move of the gap as the trainer computes it has a correlation of {m.correlation.toFixed(2)} with the move in 32 bits and is {f1(m.slope)} times as large (the slope of one on the other; the means are {signed(m.mean_as_the_trainer_computes_it, 2)} and {signed(m.mean_in_32_bit, 2)}). The 16-bit forward pass shows the same moves, magnified. What it adds to the log is a function of the weights and not noise independent of them.</>
                            : <> Pair by pair, over {n(m.pairs)} held-back pairs, the move of the gap as the trainer computes it has a correlation of {m.correlation.toFixed(2)} with the move in 32 bits, and the slope of the first on the second is {f1(m.slope)}.</>
                          : null))(run.held_out_batches.moves_of_the_gap_by_pair)}
                        {(s => (s
                          ? <> The magnifier is the halfway weights again. By the end of the run a bfloat16 forward pass sees {pct(s.in_the_trainer_s_own_weights, 1)} of the trainer’s 32-bit weights changed from the start, and {pct(s.in_the_saved_file, 1)} of the saved file’s. So part of the jumping is kept for anyone who continues from the saved file with the same kind of forward pass.</>
                          : null))(run.share_the_16_bit_forward_pass_sees_changed)}
                      </>
                    );
                  })()}
                </p>
              )}
              {d.rerun && (
                <p>
                  The run was made twice. The trainer fixes its seed, so both runs started from the
                  same weights and, as far as the seed decides it, read the same pairs in the same
                  order. Their logged losses differ
                  by {f3(d.rerun.mean_difference_in_a_logged_loss)} on average and by up
                  to {f3(d.rerun.largest_difference_in_a_logged_loss)}, {pct(d.rerun.share_of_weights_that_differ, 1)} of
                  their final 32-bit weights differ, and the move of the gap on held-back pairs differs
                  by {signed(d.rerun.held_out_logit_difference, 4)} ± {f4(d.rerun.held_out_logit_difference_standard_error)}.
                  That is what two runs of the same command on this machine do not repeat.
                  {d.rerun.mean_difference_of_a_weight !== undefined && d.rerun.mean_move_of_a_weight_in_the_first_run
                    ? <> The scale matters. The two runs’ weights differ by {sci(d.rerun.mean_difference_of_a_weight)} on average, {pct(d.rerun.mean_difference_of_a_weight / d.rerun.mean_move_of_a_weight_in_the_first_run)} of the mean move of a weight in either run{d.rerun.share_of_saved_values_that_differ !== undefined ? <>, and {pct(d.rerun.share_of_saved_values_that_differ, 1)} of the values in their saved files differ</> : null}.{d.rerun.share_that_look_different_to_the_16_bit_forward_pass !== undefined ? <> {pct(d.rerun.share_that_look_different_to_the_16_bit_forward_pass, 2)} of the weights look different to the 16-bit forward pass, which is how weights this close can log losses {f3(d.rerun.mean_difference_in_a_logged_loss)} apart.</> : null}{(h => (h && apart(d.rerun.held_out_logit_difference, d.rerun.held_out_logit_difference_standard_error) ? <> The difference in the move of the gap is more than its standard error allows for zero, and it is {pct(Math.abs(d.rerun.held_out_logit_difference) / Math.abs(h.logit), 1)} of the move.</> : null))(exact.held_out_pairs)}</>
                    : null}
                  {' '}A fixed seed fixes the random numbers a run draws. It does not fix the order in
                  which a GPU adds up the terms of a sum, which some of its operations leave open. A
                  difference in the last digit of a weight would be enough here, since the halfway
                  weights can turn it into a difference the forward pass sees.
                  {(g => {
                    if (!g) return <> Whether that is what happened, and where the two runs first part, was not traced.</>;
                    const now = d.at_the_start.gradient_as_the_trainer_computes_it, before = g.size_in_the_previous_run_of_this_script;
                    const within = g.share_of_entries_that_differ > 0, between = before !== null && before !== now;
                    return (
                      <>
                        {' '}The lab script looks for the place at the very start. From the starting
                        weights and the first batch it computes the gradient through the
                        trainer’s 16-bit pass twice in one process.
                        {within
                          ? <> The two differ in {pct(g.share_of_entries_that_differ, 1)} of their entries, and the difference is {pct(g.length_of_the_difference_over_the_length_of_the_gradient, 1)} of the gradient’s length. Nothing in that computation is drawn at random, so the first gradient of a run is already not repeatable on this card.{g.the_loss_is_the_same_both_times !== undefined ? (g.the_loss_is_the_same_both_times ? <> The loss comes out the same both times, so the forward pass repeats and the backward pass does not.</> : <> The loss differs as well, so the forward pass does not repeat either.</>) : null}{g.in_32_bit ? (g.in_32_bit.share_of_entries_that_differ === 0 ? <> With every number in 32 bits the two gradients are equal, entry for entry: only the 16-bit pass fails to repeat.</> : <> With every number in 32 bits the two gradients differ too, in {pct(g.in_32_bit.share_of_entries_that_differ, 1)} of their entries, by {sci(g.in_32_bit.length_of_the_difference_over_the_length_of_the_gradient)} of the gradient’s length. So the order of some sum is open in either precision, and 16-bit numbers make the difference {Math.round(g.length_of_the_difference_over_the_length_of_the_gradient / g.in_32_bit.length_of_the_difference_over_the_length_of_the_gradient).toLocaleString('en')} times larger.</>) : null}</>
                          : <> The two are equal, entry for entry.</>}
                        {between
                          ? <> {within ? 'Between two runs of the script the same gradient differs as well' : 'Between two runs of the script they are not'}: its size was {before!.toFixed(3)} the last time the script ran and is {now.toFixed(3)} this time, from the same weights and the same batch. {within ? 'So' : 'So a process repeats itself, two processes do not, and'} two runs of the trainer can part at their first update.</>
                          : !within ? <> So this test does not find where the two runs part.</> : null}
                      </>
                    );
                  })(d.at_the_start.the_same_gradient_computed_again)}
                  {(g => {
                    const w = g?.with_attention_written_out;
                    if (!g || !w || g.share_of_entries_that_differ === 0) return <> Lesson 12’s trainers set the same seed, also compute in 16 bits, and do repeat to the last bit. Which step of this trainer’s backward pass leaves its order open, and why theirs does not, was not traced.</>;
                    return (
                      <>
                        {' '}The model’s code has two ways through attention. When it is given no
                        padding mask, as by this trainer, it calls PyTorch’s fused attention
                        function. When a mask holds padding, it writes the matrix products out
                        itself. The same test with the written-out path
                        {w.share_of_entries_that_differ === 0
                          ? <> gives two 16-bit gradients that are equal, entry for entry. So on this card it is the backward pass of the fused function, in 16 bits, that does not repeat. That fits the other lessons. Lesson 12’s trainers set the same seed and also compute in 16 bits, but they pad the prompts and the rollouts of a batch to one length and pass the mask, which sends them down the written-out path whenever anything in the batch is padded, and their runs repeat to the last bit. Lesson 9’s trainer passes no mask, and its second run was not its first. Why the fused function repeats in 32 bits and not in 16 was not traced.</>
                          : <> still gives two gradients that differ, in {pct(w.share_of_entries_that_differ, 1)} of their entries and by {pct(w.length_of_the_difference_over_the_length_of_the_gradient, 1)} of the gradient’s length. So the fused function is not the place, or not the only one. Lesson 12’s trainers set the same seed, also compute in 16 bits, and do repeat to the last bit. Which step of this trainer’s backward pass leaves its order open, and why theirs does not, was not traced.</>}
                      </>
                    );
                  })(d.at_the_start.the_same_gradient_computed_again)}
                </p>
              )}
            </>
          );
        }}
      </Experiment>

      <h2 id="rates">Turning the rate up</h2>
      <p>
        The help text gives the reason for the low rate: to avoid forgetting. That is a claim about
        a trade, and a trade can be measured from both sides. The runs below change one thing, the
        learning rate, by factors of ten. They are not defaults of this trainer. The gain is the
        move of the gap on held-back pairs. The cost is read on conversations of the kind lesson 8
        fine-tuned on: the loss on their labels, and the distance of the tuned model from the
        reference. That distance is the Kullback-Leibler divergence from the reference’s
        distribution over the next token to the tuned model’s, averaged over the graded tokens of
        a conversation. It is taken from the reference’s side. The KL term of the goal above is
        taken from the policy’s side and over whole replies, so the number here is a relative of
        that term and not the term itself. The four runs differ by orders of magnitude, so one
        scale cannot show them all: choosing a run under the chart scales it to that run.
      </p>
      {data && data.runs.length ? (
        <RunLines
          title="One epoch at four learning rates"
          measures={[
            { value: 'logit', label: 'move of the gap' },
            { value: 'positive', label: 'pairs moved the right way' },
            { value: 'cost', label: 'loss on conversations' },
            { value: 'distance', label: 'distance from the reference' },
          ]}
          format={digits}
          formatError={digits}
          scaleToTheChosenRun
          note="from the saved 16-bit files"
          axis={name => `${name}, from the saved 16-bit files`}
          runs={arms(data).map((r, i) => ({
            label: rateName(r),
            tone: TONES[Math.min(i, TONES.length - 1)],
            points: r.snapshots.map(s => ({
              step: s.step,
              values: {
                logit: { value: s.held_out_pairs.logit, error: s.held_out_pairs.logit_standard_error },
                positive: { value: s.held_out_pairs.share_of_pairs_with_a_positive_logit },
                cost: { value: s.conversations?.loss_change ?? 0, error: s.conversations?.loss_change_standard_error },
                distance: { value: s.conversations?.distance_from_the_reference ?? 0, error: s.conversations?.distance_from_the_reference_standard_error },
              },
            })),
          }))}
        />
      ) : <NeedsResult command={RUN} />}
      {data && (() => {
        const moved = arms(data).filter(r => r.from_the_trainer_s_own_weights && apart(r.from_the_trainer_s_own_weights.held_out_pairs.logit, r.from_the_trainer_s_own_weights.held_out_pairs.logit_standard_error));
        // The question is asked of the lowest raised rate that moved the gap: there the loss is being met. The highest rate is a different story, told below.
        const asked = moved.find(r => r.times_the_default_rate > 1) ?? moved[0];
        const mid = asked?.from_the_trainer_s_own_weights?.held_out_pairs;
        if (!asked || !mid) return null;
        const up = mid.chosen_change > 0, down = mid.rejected_change < 0;
        const correct = up && down ? 0 : !up && down ? 1 : up && !down ? 2 : -1;
        if (correct < 0) return null;
        const highest = moved[moved.length - 1], top = highest.from_the_trainer_s_own_weights!, log2 = data.at_the_start.log_2;
        const early = highest.snapshots[0];
        return (
          <Predict
            id="dpo-direction-at-a-raised-rate"
            question={`At ${rateName(asked)} the gap on held-back pairs moves by ${signed(mid.logit, 2)} nats. How do the two log-probabilities behind it move?`}
            answer={{ kind: 'choice', options: ['The chosen reply becomes more probable and the rejected one less', 'Both become less probable, the rejected one by more', 'Both become more probable, the chosen one by more'], correct }}
          >
            <p>
              On a held-back pair the chosen reply’s log-probability changed
              by {signed(mid.chosen_change, 2)} ± {mid.chosen_change_standard_error.toFixed(2)} nats and the
              rejected reply’s by {signed(mid.rejected_change, 2)} ± {mid.rejected_change_standard_error.toFixed(2)}.
              The loss sees only the difference of the two, and any pair of moves with the right
              difference lowers it. At this rate the loss on held-back pairs ends
              at {f3(mid.loss)}, under the {f3(log2)} it started from.
            </p>
            {highest !== asked && top.held_out_pairs.loss > log2 && top.held_out_pairs.chosen_change < 10 * mid.chosen_change && mid.chosen_change < 0 ? (
              <p>
                The run at {rateName(highest)} is not a larger version of this. Both replies fall
                by hundreds of nats there ({signed(top.held_out_pairs.chosen_change, 0)} and {signed(top.held_out_pairs.rejected_change, 0)}),
                about a nat for every token of a reply, and the loss on held-back pairs ends
                at {f3(top.held_out_pairs.loss)}, far above where it started.
                {top.conversations && top.conversations.loss_change > 0 ? <> The loss on ordinary conversations rose by {top.conversations.loss_change.toFixed(2)} nats per token as well.</> : null}
                {early && early.held_out_pairs.logit < 0 ? <> At step {n(early.step)} the gap on held-back pairs stood at {signed(early.held_out_pairs.logit, 1)} ± {f1(early.held_out_pairs.logit_standard_error)}, the wrong way: the model broke early and partly recovered as the rate decayed.</> : null}
                {' '}That is damage to the model as a whole, not a way of meeting the loss.
              </p>
            ) : null}
          </Predict>
        );
      })()}
      <Experiment<DpoResult>
        command={RUN}
        result="dpo.json"
        what={<>The end of each run, from the 32-bit weights the trainer keeps for resuming. Gains are on the {data ? n(data.data.held_out_pairs_scored) : ''} held-back pairs, with a random sample of {data ? n(data.data.training_pairs_scored) : ''} training pairs beside them, costs on {data ? n(data.data.conversations_scored) : ''} fine-tuning conversations cut at {data ? data.data.conversation_window : ''} tokens. Changes are per pair or per conversation against the reference, with standard errors.</>}
      >
        {d => {
          const rows = arms(d).filter(r => r.from_the_trainer_s_own_weights);
          if (!rows.length) return <NeedsResult command={RUN} />;
          const costly = rows.find(r => { const c = r.from_the_trainer_s_own_weights!.conversations; return c && c.loss_change > 2 * c.loss_change_standard_error; });
          const gaining = rows.find(r => { const h = r.from_the_trainer_s_own_weights!.held_out_pairs; return h.logit > 2 * h.logit_standard_error; });
          const sharp = rows.filter(r => Math.abs(r.from_the_trainer_s_own_weights!.held_out_pairs.logit) * d.defaults.beta >= 1);
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Learning rate</th><th>Move of the gap, held-back pairs</th><th>Moved the right way</th><th>Loss on held-back pairs</th><th>Move of the gap, training pairs</th><th>Chosen reply</th><th>Rejected reply</th><th>Loss on conversations</th><th>Distance from the reference</th><th>Mean move of a weight, share of summed rates</th></tr></thead>
                  <tbody>
                    {rows.map(r => {
                      const e = r.from_the_trainer_s_own_weights!, h = e.held_out_pairs, c = e.conversations;
                      return (
                        <tr key={r.name}>
                          <td>{sci(r.learning_rate)}{r.times_the_default_rate === 1 ? ', the default' : ''}</td>
                          <td>{signed(h.logit)} ± {f3(h.logit_standard_error)}</td><td>{pct(h.share_of_pairs_with_a_positive_logit, 1)}</td><td>{f3(h.loss)}</td>
                          <td>{signed(e.training_pairs.logit)} ± {f3(e.training_pairs.logit_standard_error)}</td>
                          <td>{signed(h.chosen_change, 2)} ± {h.chosen_change_standard_error.toFixed(2)}</td><td>{signed(h.rejected_change, 2)} ± {h.rejected_change_standard_error.toFixed(2)}</td>
                          <td>{c ? <>{signed(c.loss_change, 4)} ± {f4(c.loss_change_standard_error)}</> : '—'}</td><td>{c ? sci(c.distance_from_the_reference) : '—'}</td>
                          <td>{r.mean_move_of_a_weight !== undefined ? pct(r.mean_move_of_a_weight / r.summed_learning_rates, 1) : '—'}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p>
                {gaining
                  ? <>The lowest of these rates at which the gap on held-back pairs moves towards the chosen replies by more than two standard errors is {sci(gaining.learning_rate)}{gaining.times_the_default_rate === 1 ? ', the default' : `, ${n(gaining.times_the_default_rate)} times the default`}. </>
                  : <>At none of these rates does the gap on held-back pairs move towards the chosen replies by more than two standard errors. </>}
                {costly
                  ? <>The lowest at which the loss on fine-tuning conversations rises by more than two standard errors is {sci(costly.learning_rate)}{costly.times_the_default_rate === 1 ? ', the default' : `, ${n(costly.times_the_default_rate)} times the default`}.</>
                  : <>At none of them does the loss on fine-tuning conversations rise by more than two standard errors.</>}
              </p>
              {rows.length > 2 && rows.every(r => r.from_the_trainer_s_own_weights!.conversations) && (() => {
                const of = (r: Run) => r.from_the_trainer_s_own_weights!;
                const log2 = d.at_the_start.log_2;
                const best = rows.reduce((a, b) => (of(b).held_out_pairs.loss < of(a).held_out_pairs.loss ? b : a));
                const worse = rows.filter(r => of(r).held_out_pairs.loss > log2);
                const shares = rows.map(r => of(r).held_out_pairs.share_of_pairs_with_a_positive_logit);
                const flat = Math.max(...shares) - shares[0] < 0.03;
                return (
                  <p>
                    So both sides of the trade are there at every rate, and they grow at different
                    speeds. From the lowest rate to the highest the mean move of the gap
                    grows {f1(of(rows[rows.length - 1]).held_out_pairs.logit / of(rows[0]).held_out_pairs.logit)}-fold
                    and the rise of the loss on conversations {n(Math.round(of(rows[rows.length - 1]).conversations!.loss_change / of(rows[0]).conversations!.loss_change))}-fold.
                    {flat
                      ? <> The mean move also hides what happens to single pairs: the share of held-back pairs whose gap moved the right way is {listing(shares.map(s => pct(s, 1)))} from the lowest rate to the highest, and no rate lifts it above the default’s by as much as three points.</>
                      : null}
                    {' '}The fourth column is the loss the trainer minimises, on pairs it did not train
                    on. It starts at the logarithm of 2, {f3(log2)}, and is lowest
                    at {sci(best.learning_rate)}{best.times_the_default_rate === 1 ? ', the default' : `, ${n(best.times_the_default_rate)} times the default`}.
                    {worse.length
                      ? <> At {listing(worse.map(r => `${n(r.times_the_default_rate)} times the default`))} it is above {f3(log2)}: by the method’s own measure those runs left the model worse on new pairs than no training would have.{(() => {
                        // The training pairs scored are a random sample, alike the held-back pairs in language and length, so the two moves can be divided.
                        const sure = [rows[0], ...worse].every(r => apart(of(r).held_out_pairs.logit, of(r).held_out_pairs.logit_standard_error) && of(r).held_out_pairs.logit > 0);
                        const ratio = (r: Run) => of(r).training_pairs.logit / of(r).held_out_pairs.logit;
                        const moves = <> On a random sample of the pairs they trained on, their gaps moved further: {listing(worse.map(r => `${signed(of(r).training_pairs.logit, 1)} nats where the held-back pairs moved ${signed(of(r).held_out_pairs.logit, 1)}`))}.{(s => (s ? <> The two sets are alike: {pct(s.training_sample.share_with_a_chinese_question)} of the sample’s questions are Chinese and its chosen replies have {n(Math.round(s.training_sample.chosen_tokens_mean))} tokens on average, against {pct(s.held_out.share_with_a_chinese_question)} and {n(Math.round(s.held_out.chosen_tokens_mean))} for the held-back pairs.</> : null))(d.data.scored_sets)}</>;
                        if (!sure) return moves;
                        const memorised = worse.every(r => ratio(r) > 1.5 * ratio(rows[0]));
                        return <>{moves} That is {listing(worse.map(r => f1(ratio(r))))} times as far, against {f1(ratio(rows[0]))} times at the default.{memorised ? <> A high rate here mostly memorises its own pairs.</> : null}</>;
                      })()} On held-back pairs the ones pushed far the wrong way cost more than the ones pushed the right way gain, because the loss cannot go below zero on one side and grows without limit on the other.</>
                      : null}
                    {' '}One epoch and one seed were run at each rate.
                  </p>
                );
              })()}
              <p>
                Where does β act in these runs? While <Tex>{String.raw`\beta u`}</Tex> is small
                the loss is close to <Tex>{String.raw`\log 2 - \beta u / 2`}</Tex>, a straight line
                in <Tex>{String.raw`u`}</Tex>. There β only multiplies the gradient, and both the
                clipping and Adam’s division remove a constant factor. Measured in 32 bits on
                held-back pairs,
                {sharp.length
                  ? <> β times the mean move reaches 1 in the run{sharp.length > 1 ? 's' : ''} at {listing(sharp.map(r => sci(r.learning_rate)))}.</>
                  : <> β times the mean move of the gap reaches 1 in none of these runs.</>}
                {' '}The weight of a pair during training is computed from the u the trainer’s forward
                pass sees, though, and the table of the first steps showed β times that u
                reaching {f3(Math.max(...d.first_steps.map(r => r.largest_beta_times_u_as_the_trainer_computes_it)))} within {d.first_steps.length} steps
                at the default rate. So β is at work from the second step on, weighting pairs by
                a u that the jumps of the halfway weights have magnified.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="writes">What each one writes</h2>
      <Experiment<DpoResult>
        command={RUN}
        result="dpo.json"
        what={<>Each set of weights completes the same questions through the chat template, taking the most probable token at every step, for at most {data ? data.new_tokens : ''} tokens. One completion shows what a model can write and says nothing about how often it is right.</>}
      >
        {d => (
          <div className="replies">
            {d.questions.map((question, i) => (
              <div className="replies__group" key={question.text}>
                <h4>{question.text}{question.english && <> ({question.english})</>}</h4>
                {d.writers.filter(w => !w.name.endsWith('_again')).map(w => (
                  <p key={w.name}>
                    <span className="replies__cut">{WRITERS(d, w.name)}: </span>{w.replies[i].text.replace(/\n/g, ' ↵ ') || '(nothing)'}{!w.replies[i].ended && <span className="replies__cut"> (cut here)</span>}
                    {englishFor(w.replies[i].text) && <span className="unit__english">{englishFor(w.replies[i].text)}</span>}
                  </p>
                ))}
              </div>
            ))}
          </div>
        )}
      </Experiment>

      <Deeper title="The two jobs of β, and what the pairs cannot teach">
        <p>
          β appears twice in the derivation and does a different job each time. In the goal it is
          the price of moving away from the reference: a large β means a reply’s score must be much
          higher before the best policy shifts probability towards it. In the loss it multiplies the
          move of the gap inside the sigmoid: with a large β a small move already satisfies a pair,
          and the pair stops pulling. These are the same statement seen from two sides. Nothing in
          the derivation makes 1/β a target, though. With one fixed label per pair the loss keeps
          falling as the gap grows. 1/β is only the scale on which a pair’s weight fades: it is
          down to 0.27 once β times the move of the gap reaches 1.
        </p>
        <p>
          The method is offline. Its abstract counts that as an advantage, “eliminating the need for
          sampling from the LM during fine-tuning”<Cite id="rafailov2023" />, and it is one: no
          generation, no reward model, one extra forward pass. The other side of it is that the
          model is only ever shown the two replies someone else wrote. It never learns what is wrong
          with a reply of its own. The repository’s README makes the same point about what this
          stage can do: it is better suited to aligning a model with human values, “preference/safety”
          in its words, than to making the model solve problems it could not solve before. The trainers of lesson 12 sample replies from the
          model itself and score those.
        </p>
        <p>
          The pairs here are not this model’s own, either. In the paper’s outline the two replies
          to each question are sampled from the reference model and then labelled by people. The
          file used here was, in the README’s words, sampled from a public collection of pairs in
          English and Chinese. Both replies of a pair are usually long and
          fluent{data ? <> ({n(Math.round(data.before.chosen_tokens_mean))} and {n(Math.round(data.before.rejected_tokens_mean))} tokens on average in the table of held-back pairs; the examples at the top were picked for being short)</> : null},
          well beyond what a model of this size writes. The judgment a pair encodes is
          then about a difference the model may not be able to represent. That is a property of
          this data and not of the method. The paper has a remedy for pairs that were not sampled
          from the reference. When the model that wrote the pairs is not available, it first fits
          the reference “by maximizing likelihood of preferred completions”, a step that “helps
          mitigate the distribution shift between the true reference distribution which is
          unavailable” and the reference the loss uses<Cite id="rafailov2023" />. This trainer
          skips that step and takes the fine-tuned chat model as it is.
        </p>
      </Deeper>

      <h2 id="check">Check yourself</h2>
      <Check question="Why does the loss need a reference model at all? Why not just ask for the chosen reply to be more probable than the rejected one?">
        <p>
          Two reasons, one from the derivation and one from the data. The derivation’s goal includes
          a price for moving away from the starting model, and the reference is how that price
          enters: the score of a reply is the change of its log-probability, not the log-probability
          itself. And a raw comparison of two summed log-probabilities is mostly a comparison of
          lengths, as the table of this lesson shows. Subtracting the reference’s gap removes
          everything the starting model already thought about the pair, length included.
        </p>
      </Check>
      <Check question="The loss starts at the logarithm of 2, and the lines of the training log, the first of which is step 100, scatter widely around it. Does the scatter mean the run is unstable?">
        <p>
          Not by itself. A line of the log is one batch of four pairs, scored through the 16-bit
          forward pass, in which the halfway weights have jumped. Four pairs differ from the next
          four whatever the precision, and that forward pass shows the moves of their gaps larger
          than they are in the 32-bit weights, as the section on the default run measures. The
          reading that tells is the same weights scored in 32 bits on many held-back pairs. A loss near 0.693 there says the policy is still close to the
          reference on pairs it was not trained on, which is partly the point of the method.
        </p>
      </Check>
      <Check question="An update of 4e-8 is far below the half percent to which bfloat16 rounds a weight. Why does the forward pass notice it anyway?">
        <p>
          Because of where the weights start. They were loaded from a float16 file, and about one in
          eight float16 values lies exactly halfway between two bfloat16 values. For such a weight
          any push in one of the two directions changes which neighbour it rounds to, a jump far
          larger than the push. Away from the halfway points the forward pass does ignore the
          update, until enough updates add up in the 32-bit weight to cross a boundary.
        </p>
      </Check>
      <Check question="A pair has the same text as chosen and rejected reply. What does it contribute to training?">
        <p>
          Nothing. Its gap is zero for every setting of the weights, so its loss is the logarithm
          of 2 and its gradient is zero. It still takes two of the eight places in its batch.
        </p>
      </Check>
      <Check question="The loss rewards a larger gap between the two replies. Name a way to enlarge the gap that nobody wants.">
        <p>
          Making both replies less probable, the rejected one by more. The loss cannot tell this
          from raising the chosen reply. Nothing in it anchors the absolute level except the
          indirect pull of β, which stops a pair from pulling once its gap has moved by a few
          multiples of 1/β. Whether a run does this is a measurement, the one the table of rates
          makes in its columns for the chosen and the rejected reply.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <Sources
        groups={[
          {
            title: 'The method',
            items: [
              { id: 'rafailov2023', why: 'The paper this trainer implements. Section 4 is the derivation given above, and Appendix B has the reference code whose variable names the trainer keeps, with the settings quoted here.' },
              { id: 'bradley1952', why: 'The model of a judge who compares two items, each with a hidden strength. Everything in preference tuning rests on reading a comparison this way.' },
            ],
          },
          {
            title: 'What it replaces',
            items: [
              { id: 'christiano2017', why: 'Learning a reward from human comparisons of pairs and optimising it with reinforcement learning. The three-stage recipe starts here.' },
              { id: 'ouyang2022', why: 'The same recipe applied to a large language model: fine-tune on demonstrations, fit a reward model to rankings, optimise it with PPO under a penalty for leaving the fine-tuned model.' },
            ],
          },
          {
            title: 'The arithmetic underneath',
            items: [
              { id: 'micikevicius2018', why: 'Why a trainer keeps 32-bit weights beside a 16-bit forward pass: small updates would otherwise be lost. This lesson shows the two copies disagreeing.' },
              { id: 'kingma2015', why: 'Section 2.1 again: an Adam step is about the size of the learning rate, and a small multiple of it in the sparse case the paper works out, which is what makes the summed learning rates a measure of how far a weight can travel.' },
            ],
          },
        ]}
      />
    </>
  );
}
