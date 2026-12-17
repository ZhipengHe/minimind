import engineSource from '@repo/trainer/rollout_engine.py?raw';
import grpoSource from '@repo/trainer/train_grpo.py?raw';
import ppoSource from '@repo/trainer/train_ppo.py?raw';
import utilsSource from '@repo/trainer/trainer_utils.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { TrainingPath } from './OverviewFigures';
import { PRINTED, ScoredGroup, Writers, type Example, type Parts, type Sample } from './PolicyGradientsDemos';
import { AdvantageParts, CriticScores, GroupAndCritic, PpoModels, PpoPasses, RatioCurves, ReleasedAgainstTheStart, RewardAtTheStart, RewardReach, RewardRules, RolloutDrawing, RunsAgainstTheStart, SingleUpdates, StoredValuesEqual, TrainingStep, levelled, type CriticTest } from './PolicyGradientsFigures';
import { RunLines, type RunLine } from './RunLines';
import './pretraining.css';

interface Summary {
  prompts: number; completions: number; reward: number; reward_standard_error: number; parts: Parts; standard_deviation_of_each_part: Parts;
  variance_within_a_group: number; variance_between_prompts: number; share_of_groups_with_no_spread: number; median_spread_within_a_group: number;
  tokens_mean: number; tokens_median: number; share_ended: number; share_longer_than: Record<string, number>; share_with_thinking_opened: number;
  share_that_closed_its_thinking_among_opened: number | null; share_with_reward_model_score_at_a_limit: number;
}
interface Diff { difference: number; standard_error: number }
type Against = Record<'reward' | keyof Parts | 'tokens' | 'ended', Diff>;
interface Model {
  name: string; kind: 'released' | 'run'; scored?: Summary; samples?: Sample[]; against_the_start?: Against;
  trainer?: string; times_the_default_rates?: number; command?: string; seconds?: number; log?: Record<string, number[]>;
  log_ratio_at_the_first_pass?: { step: number[]; largest_log_ratio: number[]; mean_size_of_the_log_ratio: number[] } | null;
  logged_reward?: { first_quarter: number; first_quarter_standard_error: number; last_quarter: number; last_quarter_standard_error: number; steps_in_a_quarter: number };
  early_stops?: { limit: number; steps: number; steps_whose_logged_value_is_above_the_limit: number; steps_whose_logged_value_rules_a_stop_out: number };
  learning_rate?: number; summed_learning_rates?: number; mean_move_of_a_weight?: number; largest_move_of_a_weight?: number;
  share_of_weights_unchanged_in_32_bit?: number; share_of_stored_values_equal_to_the_starting_file?: number;
  critic?: { trained: CriticTest; before_training: CriticTest };
  scored_from_the_32_bit_weights?: Summary; the_32_bit_weights_against_the_start?: Against;
  the_32_bit_weights_as_the_forward_pass_sees_them?: { mean_move_of_a_weight: number; mean_move_as_the_forward_pass_sees_it: number; share_of_weights_the_forward_pass_sees_changed: number } | null;
  never_ends?: {
    token: number; bytes: string; decodes_by_itself_to_a_character: boolean; characters_that_one_more_byte_completes: number; three_of_them: string[];
    positions: number; positions_where_it_is_the_most_probable_token: number; probability_at_the_first_position: number; lowest_probability_at_the_later_positions: number;
    last_logged_step_with_a_completion_under_the_cap: number; logged_steps: number;
    the_starting_model_on_the_same_token_repeated?: { copies: number; at: { copy: number; log_probability: number }[]; mean_penalty_from_copy_50_on_for_a_policy_certain_of_the_token: number | null };
  };
}
type Shares = Record<'token embeddings' | 'normalisation gains' | 'all other weights', number>;
interface Origin {
  stored_values: Shares;
  share_of_stored_values_equal: ({ first: string; second: string } & Shares)[];
  moves_away_from_the_starting_file: { first: string; second: string; cosine_between_the_two_moves: number; mean_move_of_the_first: number; mean_move_of_the_second: number; mean_difference_between_the_two_files: number }[];
}
interface Ratio {
  largest_log_ratio: number; mean_size_of_the_log_ratio: number; lowest_ratio: number; highest_ratio: number;
  share_outside_the_clip: number; share_above_the_upper_limit: number; approximate_kl: number;
}
interface SecondPass {
  cosine_between_the_gradients: number; gradient_length: { grpo: number; cispo: number };
  share_of_tokens_whose_gradient_the_clip_removes: number; share_of_tokens_above_the_upper_limit: number;
}
interface GrpoStep {
  step: number; advantage_mean: number; advantage_standard_deviation: number; ratio_at_the_update: Ratio; logged_kl_to_the_reference: number;
  loss: { grpo: number; cispo: number }; gradient_length: { grpo: number; cispo: number }; cosine_between_the_gradients_of_the_two_losses: number;
  second_look_as_the_trainer_computes_it: Ratio; second_look_in_32_bit: Ratio; share_of_weights_changed_so_far: number;
  share_changed_as_the_16_bit_forward_pass_sees_them: number; two_losses_at_a_second_pass: { as_the_trainer_computes_it: SecondPass; in_32_bit: SecondPass };
}
interface PpoPass {
  pass: number; stopped_early: boolean; approximate_kl: number; approximate_kl_in_32_bit: number; share_outside_the_clip: number; share_outside_the_clip_in_32_bit: number;
  largest_log_ratio: number; kl_penalty_to_the_reference: number; policy_loss: number; value_loss: number; gradient_length: { actor: number; critic: number };
  mean_move_of_a_weight_in_learning_rates: number; share_of_weights_changed_as_the_16_bit_forward_pass_sees_them: number;
}
interface PpoStep {
  step: number; reward: number; rewards: number[]; tokens: number[]; value_of_a_token: { mean: number; standard_deviation: number };
  share_of_tokens_where_the_critic_s_part_is_the_larger: number;
  advantage_before_it_is_normalised: { tokens_from_the_end: string; tokens: number; mean_size_of_the_reward_s_part: number; mean_size_of_the_critic_s_part: number; mean_size: number }[];
  passes: PpoPass[]; as_the_trainer_logs_it: { approx_kl: number; clip_fraction: number; kl_ref: number; critic_loss: number };
}
interface Pair {
  first: string; second: string; what: string; first_minus_second?: Against;
  weights?: { values: number; that_differ_in_the_saved_16_bit_files: number; that_differ_in_32_bits: number } | null;
  logged_columns_that_differ?: string[] | null;
}
interface PolicyResult {
  defaults: {
    group: number; batch_size: number; prompt_window: number; longest_completion: number; beta: number; epsilon: number; epsilon_high: number;
    learning_rate: number; grad_clip: number; thinking_ratio: number; loss_type: string;
    ppo: {
      learning_rate: number; critic_learning_rate: number; clip_epsilon: number; kl_coef: number; gamma: number; lam: number; ppo_update_iters: number;
      early_stop_kl: number; batch_size: number; mini_batch_size: number; vf_coef: number; cliprange_value: number; grad_clip: number; prompt_window: number;
    };
  };
  prompts_in_the_file: number;
  prompts_met_in_fine_tuning?: {
    prompts: number; distinct_prompts: number; prompts_that_are_a_conversation_there_without_its_last_message: number; of_those_with_a_reply_of_the_assistant_as_that_last_message: number;
    scoring_prompts: number; scoring_prompts_that_are_a_conversation_there_without_its_last_message: number;
  } | null;
  split: { prompts_in_the_file: number; kept_for_scoring: number; training: number; batch_size: number; steps: number; steps_of_a_default_run: number; longest_completion: number; longest_completion_by_default: number } | null;
  start: Summary; examples: Example[];
  sampling: {
    temperature: number; top_p: number; top_k: number; repetition_penalty: number; tokens: number; mean_gap_between_the_sampling_and_the_stored_log_probability: number;
    median_gap: number; mean_tokens_left_to_sample_from: number; median_tokens_left_to_sample_from: number; share_of_positions_with_one_token_left: number;
    mean_probability_of_the_kept_tokens_before_filtering: number; share_of_sampled_tokens_outside_the_kept_set_when_recomputed_in_32_bit: number;
    mean_difference_of_the_stored_log_probability_from_32_bit: number; completions?: number;
  };
  origin_of_the_released_weights?: Origin | null;
  released_in_the_first_measurement: Record<string, { share_of_stored_values_equal_to_the_starting_file?: number; mean_move_of_a_stored_value?: number; reward_difference_by_prompt?: number; reward_difference_standard_error?: number }>;
  scored_in_the_first_measurement: Record<string, Summary>;
  advantage_standard_deviation_by_construction: number;
  start_scored_again: { scored: Summary; samples: Sample[]; against_the_first_measurement: Diff } | null;
  single_updates: { longest_completion: number; grpo: GrpoStep[]; ppo: PpoStep[] } | null;
  models: Model[];
  pairs: Pair[];
  missing_runs: string[];
}

const RUN = 'uv run --python .venv python learn/lab/policy_gradients.py';
const SAMPLED_AGAIN = 'the starting model sampled again';
const RELEASED = { grpo: 'the released GRPO weights', ppo: 'the released PPO weights' };
const { Cite, Sources } = makeReferences(pickReferences(['williams1992', 'sutton1999', 'schulman2015', 'schulman2016', 'schulman2017', 'ouyang2022', 'shao2024', 'minimax2025', 'cai2024', 'kingma2015']));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${v < 0 ? '−' : ''}${Math.abs(v * 100).toFixed(digits)}%`;
const f1 = (v: number) => v.toFixed(1);
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
const f4 = (v: number) => v.toFixed(4);
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const sci = (v: number) => (v === 0 ? '0' : Math.abs(v) >= 0.01 ? v.toFixed(3) : v.toExponential(1).replace('e-', ' × 10⁻').replace(/⁻(\d+)$/, (_, e: string) => `⁻${[...e].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('')}`));
const apart = (d: Diff) => Math.abs(d.difference) > 2 * d.standard_error;
const pm = (d: Diff, digits = 2) => `${signed(d.difference, digits)} ± ${d.standard_error.toFixed(digits)}`;
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const isGrpo = (m: Model) => m.trainer === 'train_grpo.py';
const label = (m: Model) => m.kind === 'released'
  ? (m.name === RELEASED.grpo ? 'Released GRPO weights' : 'Released PPO weights')
  : `${isGrpo(m) ? 'GRPO' : 'PPO'}${m.name.includes('clip_loss') ? ' with the clipped loss' : ''}, ${m.times_the_default_rates === 1 ? 'default rates' : `${m.times_the_default_rates} times the default rates`}${m.name.endsWith('_again') ? ', second run' : ''}`;
const runs = (d: PolicyResult) => d.models.filter(m => m.kind === 'run');
const find = (d: PolicyResult, name: string) => d.models.find(m => m.name === name);
const SAME_COMMAND = 'the same command twice';
const DRAWN = ['reward', 'avg_response_len', 'kl_ref'];
const sameWeights = (p: Pair) => !!p.weights && p.weights.that_differ_in_32_bits === 0 && p.weights.that_differ_in_the_saved_16_bit_files === 0;
/** The pair that shows this run to be an earlier run over again: the same weights at the end and the same lines in every column the charts draw. */
const repeats = (d: PolicyResult, m: Model) => d.pairs.find(p => p.first === m.name && sameWeights(p) && !!p.logged_columns_that_differ && !p.logged_columns_that_differ.some(c => DRAWN.includes(c)));
const short = (m: Model) => (m.name.includes('clip_loss') ? 'the GRPO run with the clipped loss' : `the second ${isGrpo(m) ? 'GRPO' : 'PPO'} run`);
const named = (m: Model) => `the ${isGrpo(m) ? 'GRPO' : 'PPO'} run${m.name.includes('clip_loss') ? ' with the clipped loss' : ''} at ${m.times_the_default_rates === 1 ? 'the default rates' : `${m.times_the_default_rates} times the default rates`}`;
const listed = (items: string[]) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`);
const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const numberWord = (v: number) => ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'][v] ?? String(v);
/** The terms of the reward in the order the code adds them, each with its rule in a few words. */
const PART_ROWS: [keyof Parts, string, string][] = [
  ['length', 'Length of the whole completion', '+0.5 for 20 to 800 characters, else −0.5'],
  ['thinking_length', 'Length of the thinking', '+1.0 for 20 to 300 characters, else −0.5'],
  ['one_closing_tag', 'Number of closing tags', '+0.25 for exactly one, −0.25 for more'],
  ['repetition', 'Repetition in the answer', '0 down to −0.5'],
  ['reward_model', 'Score of the reward model', '−3 to +3'],
];
const TONE = (m: Model): RunLine<string>['tone'] => (m.name.includes('clip_loss') ? 'contrast' : m.name.endsWith('_again') ? 'again' : m.times_the_default_rates === 1 ? 'ramp1' : 'ramp3');

/** The log of a run in bins of `width` steps: the mean of each column and, for the reward, its standard error over the steps of the bin. */
function binned(m: Model, width: number) {
  const log = m.log!;
  const points: RunLine<'reward' | 'length' | 'kl'>['points'] = [];
  for (let from = 0; from + width <= log.step.length; from += width) {
    const part = (key: string) => log[key].slice(from, from + width);
    const r = part('reward'), centre = mean(r);
    points.push({
      step: log.step[from + width - 1],
      values: {
        reward: { value: centre, error: Math.sqrt(r.reduce((a, b) => a + (b - centre) ** 2, 0) / (r.length - 1) / r.length) },
        length: { value: mean(part('avg_response_len')) },
        kl: { value: mean(part('kl_ref')) },
      },
    });
  }
  return points;
}

/** A run named in fewer words, for the rows of a chart. */
const runInShort = (m: Model) => `${isGrpo(m) ? 'GRPO' : 'PPO'}${m.name.includes('clip_loss') ? ', clipped loss' : ''}, ${m.times_the_default_rates === 1 ? 'default rates' : `${m.times_the_default_rates} times the rates`}`;

export default function PolicyGradients() {
  const data = useResult<PolicyResult>('policy_gradients.json');
  const updates = data?.single_updates ?? null;
  return (
    <>
      <header className="head">
        <h1>PPO, GRPO and CISPO</h1>
        <div className="head__meta">
          <span>Lesson <b>12 of 14</b></span>
          <span>Reads <b>trainer/train_grpo.py, trainer/train_ppo.py, trainer/rollout_engine.py</b></span>
          <span>Needs <b>the released chat model, a reward model and seven training runs, one GPU</b></span>
        </div>
      </header>
      <p className="lede">
        Lesson 11 tuned the model on two replies that someone else had written. In this lesson the
        model writes the replies itself, a second model gives each one a score, and that score is
        all the training has to go on. There is no right token at any position, and the score
        cannot be differentiated with respect to the weights, because a draw of random tokens sits
        between them. The lesson derives the gradient that gets around the draw, reads the two
        trainers built on it, and measures what their default commands do and do not change.
      </p>
      <TrainingPath lesson={12} />

      <h2 id="gradient">A gradient through a sample</h2>
      <p>
        Call the model the policy <Tex>{String.raw`\pi_\theta`}</Tex>, as lesson 11 did. For a
        prompt <Tex>{String.raw`x`}</Tex> it samples a completion <Tex>{String.raw`y`}</Tex>, and
        some rule gives the completion a reward <Tex>{String.raw`R(x, y)`}</Tex>. The goal is a
        high reward on average over what the model would write:
      </p>
      <Tex block>{String.raw`J(\theta) \;=\; \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big] \;=\; \sum_{y} \pi_\theta(y \mid x)\, R(x, y)`}</Tex>
      <p>
        The reward does not depend on the weights. Only the probabilities of the completions do.
        Differentiating the sum and using <Tex>{String.raw`\nabla \pi = \pi\, \nabla \log \pi`}</Tex> turns
        the result back into an average over samples:
      </p>
      <Tex block>{String.raw`\nabla_\theta J \;=\; \sum_{y} \pi_\theta(y \mid x)\, \nabla_\theta \log \pi_\theta(y \mid x)\, R(x, y) \;=\; \mathbb{E}_{y \sim \pi_\theta}\Big[R(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x)\Big]`}</Tex>
      <p>
        This is the REINFORCE estimator<Cite id="williams1992" />. Nothing in it asks for a
        derivative of the reward, so the reward can be any program: a regular expression, a count
        of characters, another neural network. The log-probability of a completion is the sum over
        its tokens, <Tex>{String.raw`\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})`}</Tex>,
        which is the quantity lesson 8 maximised for the labels of a conversation. So one step of
        this gradient is one step of fine-tuning in which the labels are the model’s own sample and
        the whole example carries a weight, its reward. A sample with a high reward is made more
        probable, a sample with a negative reward less.
      </p>
      <p>
        The estimator is correct on average and very noisy. One way to cut the noise costs nothing:
        subtract from the reward a number <Tex>{String.raw`b(x)`}</Tex> that does not depend on the
        sample<Cite id="williams1992" />. The expectation does not move, because
      </p>
      <Tex block>{String.raw`\mathbb{E}_{y \sim \pi_\theta}\big[b(x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] \;=\; b(x)\, \nabla_\theta \sum_y \pi_\theta(y \mid x) \;=\; b(x)\, \nabla_\theta 1 \;=\; 0`}</Tex>
      <p>
        and the variance can fall a great deal<Cite id="sutton1999" />.
        The number <Tex>{String.raw`b`}</Tex> is called the baseline and the
        difference <Tex>{String.raw`A = R - b`}</Tex> the advantage: how much better this sample did
        than what was expected for its prompt. With a baseline, a sample that did exactly as
        expected contributes nothing, and only the differences between samples teach. The two
        trainers of this lesson differ mainly in where they get the baseline. GRPO samples several
        completions for a prompt and uses their mean. PPO trains a second network to predict the
        reward.
      </p>
      <TrainingStep />
      <Predict
        id="pg-constant-reward"
        question="Every completion of a batch gets the same reward of +3, the highest the reward model can give. The baseline is the mean reward of the batch. What does the batch teach?"
        answer={{ kind: 'choice', options: ['To write more completions like these, strongly', 'Nothing: every advantage is zero', 'To write completions unlike these'], correct: 1 }}
      >
        <p>
          Nothing. The advantage is the reward minus the baseline, and here that is zero for every
          sample. Without a baseline the same batch would push all its samples up, and how hard
          would depend on the arbitrary zero point of the reward. A policy gradient with a baseline
          learns from differences between samples, never from the level.
        </p>
      </Predict>

      <h2 id="reward">The reward</h2>
      <p>
        Both trainers compute the reward with the same function. The prompts come
        from <code>dataset/rlaif.jsonl</code>{data ? <>, {n(data.prompts_in_the_file)} conversations whose last message is dropped</> : null},
        so the model answers the user’s question without being shown any reference answer. With a
        probability of {data ? data.defaults.thinking_ratio : 0.9} the prompt ends in an
        opened <code>&lt;think&gt;</code> tag, which asks for reasoning before the answer.
      </p>
      {data?.prompts_met_in_fine_tuning && (() => {
        const met = data.prompts_met_in_fine_tuning!;
        const there = met.prompts_that_are_a_conversation_there_without_its_last_message;
        const answered = met.of_those_with_a_reply_of_the_assistant_as_that_last_message;
        return (
          <p>
            The prompts are not new to the model. {there === met.prompts ? <>Every one of the {n(met.prompts)}</> : <>{n(there)} of the {n(met.prompts)}</>} is
            a conversation of lesson 8’s fine-tuning file, <code>dataset/sft_t2t_mini.jsonl</code>,
            with its last message left empty{answered === there ? null : <>, and in {n(answered)} of them that message is a reply of
            the assistant</>}. The trainers start from the released chat model. The README names
            a larger fine-tuning file as the one for reproducing that model and does not say whether
            this one is contained in it. If it is, the model was already trained to
            continue {answered === met.prompts ? 'each of these prompts' : 'those prompts'} with one
            particular reply. That reply is not in this file, and neither trainer reads it: from
            here on the only signal is the reward.
          </p>
        );
      })()}
      <Code
        source={grpoSource}
        file="trainer/train_grpo.py"
        show={[
          { from: 'answer = response', lines: 8 },
          { from: 'score = reward_model.get_score(messages, answer)', lines: 1 },
          { from: 'rewards += reward_model_scores', lines: 1 },
        ]}
        notes={[
          { at: 'rewards[response_idx] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5', text: 'A length rule in characters, not tokens. A completion of 20 to 800 characters gains half a point and any other loses half a point.' },
          { at: "if '</think>' in response:", text: 'The next three lines apply only when the completion closes its thinking. A completion that never closes it gets neither the bonus nor the penalty.' },
          { at: 'rewards[response_idx] += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5', text: 'The largest rule-based term: a full point for thinking of 20 to 300 characters, minus half a point for thinking that is shorter or longer.' },
          { at: 'answer = answer_content.strip()', text: 'Only the text after the closing tag goes to the reward model and to the repetition rule.' },
          { at: 'rewards[response_idx] -= rep_penalty(answer)', text: 'The repetition rule is a function of trainer/trainer_utils.py, shown in the next block. All three trainers that use a reward call it.' },
          { at: 'score = reward_model.get_score(messages, answer)', text: 'A second language model reads the conversation and the answer and returns one number, which the wrapper clips to between −3 and +3.' },
        ]}
      />
      <Code
        source={utilsSource}
        file="trainer/trainer_utils.py"
        show={[{ from: 'def rep_penalty(text, n=3, cap=0.5):', lines: 6 }]}
        notes={[
          { at: 'toks = re.findall(rf"[{cjk}]|[^\\W{cjk}]+|[^\\w\\s]", text.lower())', text: 'The rule’s words. Chinese is written without spaces, so each character of the ranges listed on the two lines above (Chinese, Japanese and Korean) is a word by itself. Every other run of letters and digits is one word, and so is every punctuation mark. Spaces and line breaks are not words.' },
          { at: 'return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams)) if grams else 0.0', text: 'The share of three-word sequences that repeat an earlier one, capped at 0.5 (with a cap of 0.5 the factor cap * 2 is 1). It is subtracted from the reward. What the rule cannot see is a run of letters or digits with no space in it, which is one word, and text with no words in it at all, such as a run of line breaks. Lesson 13 puts hand-written loops through the rule.' },
        ]}
      />
      <RewardRules terms={PART_ROWS.map(([, name, rule]) => ({ name, rule }))} />
      <p>
        The second model is InternLM2-1.8B-Reward, a 1.8 billion parameter model of the InternLM2
        family<Cite id="cai2024" /> that its authors trained to score replies. It is about thirty
        times the size of the model it judges. The README calls this arrangement RLAIF, reinforcement
        learning from AI feedback, in contrast to the human comparisons of lesson
        11<Cite id="ouyang2022" />. Before any training, it helps to know what this reward says
        about the starting model.
      </p>
      <Experiment<PolicyResult>
        command={`${RUN} before`}
        result="policy_gradients.json"
        what={<>The chat model the trainers start from, on {data ? data.start.prompts : ''} prompts held back from every run, {data ? data.defaults.group : ''} completions per prompt, sampled by the trainers’ own rollout code with completions of up to {data ? n(data.defaults.longest_completion) : ''} tokens. Each term of the reward is averaged over the {data ? n(data.start.completions) : ''} completions.</>}
      >
        {d => {
          const s = d.start;
          const widest = [...PART_ROWS].sort((a, b) => s.standard_deviation_of_each_part[b[0]] - s.standard_deviation_of_each_part[a[0]])[0];
          const between = s.variance_between_prompts, within = s.variance_within_a_group;
          return (
            <>
              <RewardAtTheStart terms={PART_ROWS.map(([key, name]) => ({ key, name }))} start={s} />
              <p>
                The term that varies most from one completion to the next
                is the {widest[1].toLowerCase()}, with a standard deviation
                of {f2(s.standard_deviation_of_each_part[widest[0]])} over all the completions. That
                figure mixes differences between prompts with differences inside a group, and the
                update follows only the second kind, so it shows which term moves the reward most
                and not yet which one the training listens to.
                {' '}{pct(s.share_with_reward_model_score_at_a_limit, 1)} of the reward model’s scores sit
                at one of its two limits, where a better or worse answer no longer changes the
                number.
              </p>
              <p>
                The rewards differ in two ways. The mean reward of a prompt’s completions varies
                from prompt to prompt with a variance of {f2(between)}: some questions are easy to
                answer acceptably and some are not. Within one prompt, the completions vary around
                their own mean with a variance of {f2(within)}. Only the second kind says anything
                about which completion was the better one.
                {between > within
                  ? <> The first kind is {f1(between / within)} times as large, and a baseline that knows the prompt removes it. That is the practical case for a baseline per prompt.</>
                  : <> Here the second kind is the larger one.</>}
              </p>
              <p>
                A completion is {n(Math.round(s.tokens_mean))} tokens long on average, with a median
                of {n(s.tokens_median)}. {pct(s.share_ended)} end by themselves, and the rest run into
                the limit. {pct(s.share_longer_than['512'])} are longer than 512 tokens, which
                matters below, where the runs of this lesson cap completions at 512 to fit the
                card.
                {s.share_that_closed_its_thinking_among_opened !== null && <> Of the completions whose prompt opened the thinking, {pct(s.share_that_closed_its_thinking_among_opened, 1)} closed it.</>}
              </p>
              <div className="replies">{d.examples.map(e => <ScoredGroup key={e.question} example={e} />)}</div>
            </>
          );
        }}
      </Experiment>

      <h2 id="rollout">Where the samples come from</h2>
      <p>
        The estimator has one condition that is easy to miss: the completions must be sampled from
        the policy whose gradient is being taken. Methods that respect it are called on-policy. A
        sample is used for an update and then thrown away, because after the update the policy is
        a different one. Both trainers get their samples from one small class.
      </p>
      <Code
        source={engineSource}
        file="trainer/rollout_engine.py"
        show={[
          { from: 'logits = unwrapped(input_ids, attention_mask=attention_mask, logits_to_keep=n_keep + 1).logits[:, :-1, :]', lines: 1 },
          { from: 'model = self.policy_model.module if isinstance(self.policy_model, DistributedDataParallel) else self.policy_model', lines: 24 },
        ]}
        notes={[
          { at: 'logits = unwrapped(input_ids, attention_mask=attention_mask, logits_to_keep=n_keep + 1).logits[:, :-1, :]', text: 'From compute_per_token_logps. One ordinary forward pass over the finished sequences, whose logits are turned into log-probabilities by a plain softmax, with no temperature and no filter.' },
          { at: 'output_ids = model.generate(', text: 'The model’s own generate method from lesson 6, sampling one token at a time.' },
          { at: 'input_ids=prompt_ids.repeat_interleave(num_generations, dim=0),', text: 'Each prompt is copied num_generations times, so a batch of 2 prompts with 6 generations is 12 sequences sampled side by side.' },
          { at: 'temperature=temperature,', text: 'Both trainers pass 0.8. The other settings are generate’s defaults: only the 50 most probable tokens, then only the most probable ones that add up to 0.85.' },
          { at: 'per_token_logps = compute_per_token_logps(self.policy_model, output_ids, completion_ids.size(1), attention_mask=full_mask)', text: 'After sampling, a second pass stores the log-probability of every sampled token. The trainers call these the old log-probabilities.' },
          { at: 'self.policy_model = model', text: 'This engine holds the very model object that the optimizer updates, so its samples always come from the current weights and this method changes nothing. The class below it in the file sends weights to a separate inference server and behaves differently.' },
        ]}
      />
      {data && <RolloutDrawing temperature={data.sampling.temperature} topK={data.sampling.top_k} topP={data.sampling.top_p} />}
      <p>
        Two things in these lines shape everything that follows. The first is that the tokens are
        not sampled from the distribution whose log-probabilities are stored. Sampling divides the
        logits by the temperature and then removes most of the vocabulary, as lesson 6 described.
        The stored numbers come from the unmodified distribution.
      </p>
      <Experiment<PolicyResult>
        command={`${RUN} before`}
        result="policy_gradients.json"
        what={<>{data?.sampling.completions ? <>The first {n(data.sampling.completions)} of the starting model’s {n(data.start.completions)} completions above</> : <>A first part of the same completions of the starting model</>}, token by token: the distribution each token was sampled from, rebuilt from the model’s logits with the sampler’s temperature and filters, against the plain distribution whose log-probability the engine stores. {data ? n(data.sampling.tokens) : ''} tokens.</>}
      >
        {d => {
          const s = d.sampling;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <tbody>
                    <tr><th scope="row">Sampler</th><td>temperature {s.temperature}, the {s.top_k} most probable tokens, then a cumulative probability of {s.top_p}</td></tr>
                    <tr><th scope="row">Tokens left to choose from at a position, mean (median)</th><td>{f1(s.mean_tokens_left_to_sample_from)} ({s.median_tokens_left_to_sample_from}) of 6,400</td></tr>
                    <tr><th scope="row">Positions where one token is left</th><td>{pct(s.share_of_positions_with_one_token_left, 1)}</td></tr>
                    <tr><th scope="row">Probability the plain distribution gives to the tokens that are left, mean</th><td>{pct(s.mean_probability_of_the_kept_tokens_before_filtering, 1)}</td></tr>
                    <tr><th scope="row">Log-probability of the sampled token: sampler’s minus stored, mean (median)</th><td>{signed(s.mean_gap_between_the_sampling_and_the_stored_log_probability)} ({signed(s.median_gap)}) nats</td></tr>
                  </tbody>
                </table>
              </div>
              <p>
                At {pct(s.share_of_positions_with_one_token_left)} of the positions the filters leave a
                single token, so nothing was chosen there, and the sampler finds its token
                {' '}{f2(Math.exp(s.mean_gap_between_the_sampling_and_the_stored_log_probability))} times
                as probable as the stored number says, as a geometric mean over the tokens. The derivation above assumed samples from
                the policy itself. What the trainers estimate is therefore not exactly the gradient
                of the expected reward. It is the same expression averaged over a sharpened version
                of the policy that never writes its less likely tokens. This is a common practical
                choice and the update still raises what scored well. But two properties this
                lesson leans on, that the gradient estimate is unbiased and that the penalty term
                of the next section estimates a KL divergence without bias, cannot hold exactly
                unless the temperature is 1 and nothing is filtered.
              </p>
            </>
          );
        }}
      </Experiment>
      <p>
        The second thing is in the last note. Because the engine samples from the live model, the
        old log-probabilities are computed from the same weights that the update is about to
        change. Keep that in mind for the ratio in the next section.
      </p>

      <h2 id="grpo">GRPO: the group is the baseline</h2>
      <p>
        Group Relative Policy Optimization comes from the DeepSeekMath paper, which states its
        idea in one sentence: “GRPO foregoes the critic model, instead estimating the baseline from
        group scores, significantly reducing training resources”<Cite id="shao2024" />. For each
        prompt the trainer samples a group of completions
        {data ? <> ({data.defaults.group} by default, for {data.defaults.batch_size} prompts at a time)</> : null}.
        The baseline of a completion is the mean reward of its group, and the difference is divided
        by the group’s standard deviation, as in the paper: “these rewards are normalized by
        subtracting the group average and dividing by the group standard
        deviation”<Cite id="shao2024" />. Every token of a completion gets the same advantage.
      </p>
      <Tex block>{String.raw`\hat{A}_i \;=\; \frac{R_i - \operatorname{mean}(R_1, \dots, R_G)}{\operatorname{std}(R_1, \dots, R_G) + 10^{-4}}`}</Tex>
      {data && <GroupAndCritic group={data.defaults.group} />}
      <Code
        source={grpoSource}
        file="trainer/train_grpo.py"
        show={[
          { from: 'grouped_rewards = rewards.view(-1, args.num_generations)  # [B, num_gen]', lines: 4 },
          { from: 'kl_div = ref_per_token_logps - per_token_logps', lines: 12 },
        ]}
        notes={[
          { at: 'advantages = (rewards - mean_r) / (std_r + 1e-4)  # [B*num_gen]', text: 'One number per completion. Within a group the advantages have mean 0 and, unless all rewards are nearly equal, standard deviation 1 (dividing by the size of the group, as unbiased=False asks), whatever the scale of the reward.' },
          { at: 'per_token_kl = torch.exp(kl_div) - kl_div - 1  # [B*num_gen, R]', text: 'The penalty for leaving the reference model, per token, in the form the paper gives. It is zero where the two models agree and positive everywhere else.' },
          { at: 'ratio = torch.exp(per_token_logps - old_per_token_logps)  # [B*num_gen, R]', text: 'How much more probable the current weights find each sampled token than the weights that sampled it.' },
          { at: 'if args.loss_type == "cispo":', text: 'The default. The file is named after GRPO, and the loss it uses unless told otherwise is the variant discussed below.' },
          { at: 'clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()', text: 'The ratio becomes a weight: capped from above and detached, so that no gradient flows through it.' },
          { at: 'per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - args.beta * per_token_kl)', text: 'The estimator of the first section with a weight in front: advantage times log-probability, minus the penalty.' },
          { at: 'per_token_loss = -(torch.min(per_token_loss1, per_token_loss2) - args.beta * per_token_kl)', text: 'The loss of the GRPO paper: the smaller of the ratio times the advantage and its clipped version.' },
          { at: 'policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1)).mean()', text: 'A mean over the tokens of each completion, then a mean over completions. A short completion counts as much as a long one, so each of its tokens counts for more.' },
        ]}
      />
      <p>
        The loss in the paper is PPO’s clipped objective with this advantage and a penalty for
        moving away from a frozen copy of the starting
        model, <Tex>{String.raw`\pi_{\text{ref}}`}</Tex>. Per token, with the
        ratio <Tex>{String.raw`r_t = \pi_\theta(y_t \mid \cdot) / \pi_{\theta_{\text{old}}}(y_t \mid \cdot)`}</Tex>:
      </p>
      <Tex block>{String.raw`\mathcal{L}_{\text{GRPO}} \;=\; -\,\min\!\Big(r_t\, \hat{A},\; \operatorname{clip}\big(r_t,\, 1 - \varepsilon,\, 1 + \varepsilon\big)\, \hat{A}\Big) \;+\; \beta \left(\frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1\right)`}</Tex>
      <p>
        The penalty term is the paper’s estimator of the KL divergence from the reference, “which
        is guaranteed to be positive”, and the paper adds it to the loss “instead of adding KL
        penalty in the reward”<Cite id="shao2024" />. Averaged over tokens sampled from the policy
        it equals the divergence exactly, which is the second property that the sampler of the
        last section weakens.
      </p>
      <h3>The ratio is 1</h3>
      <p>
        The ratio exists for reusing a sample. If the weights have moved since the completions were
        sampled, the ratio corrects for the mismatch, and the clip stops the correction once it
        gets large. This trainer samples, makes one update and samples again, like the paper: “The
        policy model only has a single update following each exploration
        stage”<Cite id="shao2024" />. At that one update the old log-probabilities and the new ones
        come from the same weights, so the ratio is 1 at every token. Since the gradient
        of <Tex>{String.raw`r_t`}</Tex> is <Tex>{String.raw`r_t \nabla \log \pi_\theta`}</Tex>, both
        branches of the code then give the same gradient at a token. It is the gradient of the token’s
        log-probability, weighted by the advantage less the pull of the penalty:
      </p>
      <Tex block>{String.raw`\nabla_\theta \mathcal{L} \;=\; -\left(\hat{A} \;-\; \beta \left(1 - \frac{\pi_{\text{ref}}}{\pi_\theta}\right)\right) \nabla_\theta \log \pi_\theta(y_t \mid \cdot)`}</Tex>
      {updates ? (
        <Experiment<PolicyResult>
          command={`${RUN} steps`}
          result="policy_gradients.json"
          what={<>{capital(numberWord(updates.grpo.length))} updates made with the GRPO trainer’s own lines, on completions of up to {n(updates.longest_completion)} tokens. They are not the first steps of the runs further down: the prompts are the first {updates.grpo.length * (data?.defaults.batch_size ?? 2)} held-back prompts, and all the rollouts are sampled from the starting weights before the first update, with the stored log-probabilities computed again from the current weights at each update, as a new rollout’s would be. At each update both losses are computed on the same rollout. After the update the same rollout is read once more, as a second pass over it would, which this trainer never makes.</>}
        >
          {d => {
            const g = d.single_updates!.grpo;
            const largest = Math.max(...g.map(s => s.ratio_at_the_update.largest_log_ratio));
            const cosine = Math.min(...g.map(s => s.cosine_between_the_gradients_of_the_two_losses));
            // One value per update. The six differ too much for their mean to describe them.
            const removed16 = g.map(s => s.two_losses_at_a_second_pass.as_the_trainer_computes_it.share_of_tokens_whose_gradient_the_clip_removes);
            const removed32 = g.map(s => s.two_losses_at_a_second_pass.in_32_bit.share_of_tokens_whose_gradient_the_clip_removes);
            const cosine16 = g.map(s => s.two_losses_at_a_second_pass.as_the_trainer_computes_it.cosine_between_the_gradients);
            const cosine32 = g.map(s => s.two_losses_at_a_second_pass.in_32_bit.cosine_between_the_gradients);
            const outside16 = g.map(s => s.second_look_as_the_trainer_computes_it.share_outside_the_clip);
            const median = (v: number[]) => (s => (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2))([...v].sort((a, b) => a - b));
            return (
              <>
                <SingleUpdates updates={g} epsilon={d.defaults.epsilon} />
                <p>
                  At the update the largest logarithm of a ratio over all tokens of these rollouts
                  is {sci(largest)}{largest === 0 ? ', so every ratio is exactly 1' : largest < 1e-3 ? ', so every ratio is 1 for every purpose' : ''}, and the
                  cosine between the gradients of the two losses is never below {cosine.toFixed(5)}.
                  {cosine > 0.999 ? <> With one update per rollout, choosing between the clipped loss and the default one chooses nothing.</> : <> The two losses already part a little at the single update, through the arithmetic of the 16-bit forward pass.</>}
                </p>
                <p>
                  The cells after the update show where they would part. After one update
                  at {sci(d.defaults.learning_rate)}, a second pass over the same rollout computed in
                  32 bits finds at most {pct(Math.max(...g.map(s => s.second_look_in_32_bit.share_outside_the_clip)), 1)} of
                  the tokens outside the clip range of 1 ± {d.defaults.epsilon}. The trainer’s own
                  16-bit forward pass finds between {pct(Math.min(...outside16), 1)} and {pct(Math.max(...outside16), 1)},
                  and the {numberWord(g.length)} updates are far from alike: the median is {pct(median(outside16), 1)}{outside16[0] === Math.max(...outside16) && g.length > 1 ? <>, and the first update, at {pct(outside16[0], 1)}, stands well above the other {g.length - 1}, which reach {pct(Math.max(...outside16.slice(1)), 1)} at most</> : null}.
                  {median(outside16) > 5 * mean(g.map(s => s.second_look_in_32_bit.share_outside_the_clip)) + 0.001
                    ? <> The difference is the rounding of lesson 11: weights loaded from a 16-bit file that sit halfway between two values of the forward pass’s number type jump by a whole step at the smallest push, and to that forward pass the model has moved much further than its weights have.</>
                    : null}
                  {' '}At such a second pass the clip would remove the gradient of
                  between {pct(Math.min(...removed16), 1)} and {pct(Math.max(...removed16), 1)} of the
                  tokens as the trainer computes it (at most {pct(Math.max(...removed32), 1)} in 32
                  bits). The cosine between the gradients of the two losses would then
                  be {listed(cosine16.map(f3))} at the {numberWord(g.length)} updates, and {listed(cosine32.map(f3))} in
                  32 bits. {capital(numberWord(g.length))} updates are too few for an average of such values to mean much. What
                  they show is that the two losses can part widely at a second pass
                  {Math.min(...cosine16) < 0.5 ? <>{' '}(a cosine of {f3(Math.min(...cosine16))} at update {g[cosine16.indexOf(Math.min(...cosine16))].step})</> : null} and
                  need not{removed16[0] === Math.max(...removed16) && cosine16[0] > 0.99 ? <>: at the first update the clip removes the gradient of {pct(removed16[0], 1)} of the tokens and the cosine is still {f3(cosine16[0])}</> : null}.
                </p>
              </>
            );
          }}
        </Experiment>
      ) : <NeedsResult command={`${RUN} steps`} />}
      <h3>CISPO: clip the weight, keep the gradient</h3>
      <p>
        The variant that the trainer uses by default comes from a setting where the ratio is not 1.
        The MiniMax-M1 paper describes training that “involved 16 rounds of off-policy updates per
        generation batch”, and reports what the clip did there: important tokens “were clipped out
        after the first on-policy update, preventing them from contributing to subsequent
        off-policy gradient updates”<Cite id="minimax2025" />. In the clipped loss a token whose
        ratio has left the range in the direction its advantage points gets a constant in place of
        the ratio, and a constant has no gradient. The paper’s remedy: “Rather than clipping the
        token updates as in PPO/GRPO, we instead clip the importance sampling
        weight”<Cite id="minimax2025" />.
      </p>
      <Tex block>{String.raw`\mathcal{L}_{\text{CISPO}} \;=\; -\,\operatorname{sg}\!\big(\hat{r}_t\big)\; \hat{A}\; \log \pi_\theta(y_t \mid \cdot), \qquad \hat{r}_t = \operatorname{clip}\big(r_t,\, 1 - \varepsilon_{\text{low}},\, 1 + \varepsilon_{\text{high}}\big)`}</Tex>
      {data && <RatioCurves epsilon={data.defaults.epsilon} cap={data.defaults.epsilon_high} />}
      <p>
        Here <Tex>{String.raw`\operatorname{sg}`}</Tex> means that no gradient passes through the
        weight. Every token keeps a gradient, and the clip only limits how much one token can
        count. The paper notes that “without weight clipping, J_CISPO reduces to the standard
        policy gradient objective”<Cite id="minimax2025" />, which is also what it reduces to when
        the ratio is 1. The code differs from the paper’s formula in four places. The first two have
        no effect at a ratio of 1, and the other two act at any ratio. It has no lower limit on the
        weight, and the paper’s own experiments imposed none either.
        {data ? <> It caps the ratio itself at {data.defaults.epsilon_high}, where the paper writes the cap as 1 plus a setting that it tuned and gives no value for.</> : <> It caps the ratio itself at a fixed value, where the paper writes the cap as 1 plus a setting that it tuned and gives no value for.</>}
        {' '}It averages over the tokens of each completion first, where the paper divides once by
        the number of tokens in the group’s completions, so a token of a short completion counts
        for more here. And it keeps the penalty towards the reference model,
        which the paper’s objective does not have.
      </p>
      <h3>What the log of this trainer says</h3>
      <p>
        Three columns of the GRPO log are easy to misread, and each follows from the lines above.
        {data ? (() => {
          const logged = runs(data).filter(m => isGrpo(m) && m.log?.adv_std).flatMap(m => m.log!.adv_std);
          return (
            <>
              {' '}“Adv Std” is {logged.length ? <>between {f4(Math.min(...logged))} and {f4(Math.max(...logged))} at every step of every run below</> : <>close to {f4(data.advantage_standard_deviation_by_construction)} at every step</>}:
              the advantages of each group are scaled to a standard deviation of 1 when the squares
              are divided by the group’s size, and the logged number is the standard deviation of
              the {data.defaults.group * data.defaults.batch_size} of them with the usual division by
              one less than their count, which
              gives {f4(data.advantage_standard_deviation_by_construction)}. The small constant
              added to a group’s spread before the division keeps the logged value just under that.
              A group whose completions all scored the same would have advantages of zero, and
              would pull the logged value down.
            </>
          );
        })() : null}
        {' '}“Actor Loss” with the default loss is minus the average over completions of the
        advantage times the completion’s mean log-probability per token, plus the penalty. The
        advantages of a group sum to zero, so the first part is a covariance with its sign reversed: it is negative when
        the completions that scored above their group’s mean were also the ones the model found
        more probable per token, and positive in the opposite case. It is not a quantity that
        training drives down. With the clipped loss and a ratio of 1 the first part is the mean
        advantage, which is zero, and the logged loss is the penalty alone, as the clipped loss
        in the last grid of the single updates shows. The README reads the loss as a measure of “how far the
        current policy has drifted from the sampling distribution”. With one update per rollout
        there is no such drift to measure.
        {' '}“KL_ref” in this log is the mean of the reference’s log-probability minus the policy’s,
        on tokens the policy sampled. Over tokens drawn from the policy’s own distribution, its
        average would be the divergence with its sign reversed. The rollout draws at a temperature
        of {data?.sampling.temperature ?? 0.8} from a cut-down vocabulary, so the logged number is a sample average that can take
        either sign. A value that grows more negative is a sign that the policy is moving away from
        the reference, and it is not a measure of how far. The PPO
        trainer logs the always-positive estimator under the same name.
      </p>

      <h2 id="ppo">PPO: a critic is the baseline</h2>
      <p>
        Proximal Policy Optimization<Cite id="schulman2017" /> is the older method and the one the
        first RLHF systems used<Cite id="ouyang2022" />. Its baseline is learned. A second network,
        the critic, reads the text so far and predicts the reward the finished completion will
        get, and a token’s advantage is built from how that prediction changes at the token and after it.
        One sample per prompt is then enough, since the critic stands in for the rest of the
        group.
      </p>
      <Code
        source={ppoSource}
        file="trainer/train_ppo.py"
        show={[
          { from: 'class CriticModel(MiniMindForCausalLM):', lines: 13 },
          { from: 'token_rewards = torch.zeros_like(old_resp_logp)', lines: 16 },
        ]}
        notes={[
          { at: 'self.value_head = nn.Linear(params.hidden_size, 1)', text: 'The critic is a whole second copy of the language model, loaded from the same file, with one new linear layer that turns the hidden state at each position into a single number.' },
          { at: 'values = self.value_head(hidden_states).squeeze(-1)', text: 'One predicted reward per token position. The new layer starts from random weights, so at the first step these predictions mean nothing.' },
          { at: 'token_rewards[torch.arange(B, device=args.device)[valid_resp], last_idx[valid_resp]] += rewards[valid_resp]  # 末尾加外部奖励', text: 'The whole reward of a completion is placed on its last token. Every other token has a reward of zero.' },
          { at: 'delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]', text: 'How much better things look after this token than the critic expected before it: reward received plus the next prediction, minus this prediction.' },
          { at: 'lastgaelam = delta + args.gamma * args.lam * lastgaelam', text: 'Generalized advantage estimation. Walking backwards, each token’s advantage is its own surprise plus a discounted share of all later ones.' },
          { at: 'returns = advantages + old_resp_values  # [B, R]', text: 'The target the critic is trained towards at each token.' },
          { at: 'advantages = (advantages - adv_mean) * torch.rsqrt(adv_var + 1e-8) * resp_policy_mask', text: 'Normalised over all the tokens of the batch, which by default is the tokens of two completions.' },
        ]}
      />
      {data && <PpoModels gamma={data.defaults.ppo.gamma} lam={data.defaults.ppo.lam} klCoef={data.defaults.ppo.kl_coef} />}
      <p>
        The backward loop is generalized advantage estimation<Cite id="schulman2016" />.
        Write <Tex>{String.raw`\rho_t`}</Tex> for the reward placed on token <Tex>{String.raw`t`}</Tex>,
        and count the critic’s prediction after the last token as 0.
        With <Tex>{String.raw`\delta_t = \rho_t + \gamma V_{t+1} - V_t`}</Tex> the advantage of
        token <Tex>{String.raw`t`}</Tex> is <Tex>{String.raw`\sum_{l \ge 0} (\gamma\lambda)^l\, \delta_{t+l}`}</Tex>,
        summed up to the last token.
        The parameter <Tex>{String.raw`\lambda`}</Tex> trades two sources of error: at 1, with
        a <Tex>{String.raw`\gamma`}</Tex> of 1 as here, the
        advantage is the final reward minus the critic’s prediction, which is noisy, and at 0 it is
        a single step’s surprise, which is only as good as the critic. In this trainer the reward
        arrives at the last token <Tex>{String.raw`T`}</Tex> and nowhere else, so the sum splits
        into a part that comes from the reward and a part made only of the critic’s own
        predictions:
      </p>
      <Tex block>{String.raw`A_t \;=\; \underbrace{(\gamma\lambda)^{\,T - t}\, R}_{\text{from the reward}} \;+\; \underbrace{\sum_{l \ge 0} (\gamma\lambda)^l \big(\gamma V_{t+l+1} - V_{t+l}\big)}_{\text{from the critic alone}}`}</Tex>
      {data ? (
        <>
        <p>
          The defaults are <Tex>{String.raw`\gamma`}</Tex> = {data.defaults.ppo.gamma} and <Tex>{String.raw`\lambda`}</Tex> = {data.defaults.ppo.lam}.
          The reward’s part therefore halves every {f1(Math.log(0.5) / Math.log(data.defaults.ppo.gamma * data.defaults.ppo.lam))} tokens
          going back from the end, and {Math.round(Math.log(0.01) / Math.log(data.defaults.ppo.gamma * data.defaults.ppo.lam))} tokens
          before the end it is down to 1% of the reward. A completion of the starting model
          is {n(Math.round(data.start.tokens_mean))} tokens long on average. For most of its tokens
          the advantage, before it is normalised, is what the critic says it is. The DeepSeekMath paper names the difficulty:
          “usually only the last token is assigned a reward score by the reward model, which may
          complicate the training of a value function that is accurate at each
          token”<Cite id="shao2024" />.
        </p>
        <RewardReach gamma={data.defaults.ppo.gamma} lam={data.defaults.ppo.lam} />
        </>
      ) : <NeedsResult command={RUN} />}
      {updates ? (
        <Experiment<PolicyResult>
          command={`${RUN} steps`}
          result="policy_gradients.json"
          what={<>The first {updates.ppo.length} steps of the PPO trainer, repeated with its own lines on completions of up to {n(updates.longest_completion)} tokens. Each token’s advantage, before it is normalised, is split into the part that comes from the reward and the part that comes from the critic’s predictions. Sizes are mean absolute values over the tokens of all {updates.ppo.length} steps.</>}
        >
          {d => {
            const p = d.single_updates!.ppo;
            const larger = mean(p.map(s => s.share_of_tokens_where_the_critic_s_part_is_the_larger));
            return (
              <>
                <AdvantageParts steps={p} />
                <p>
                  Over these steps the critic’s part is the larger of the two
                  at {pct(larger)} of a step’s tokens on average. Averaged over the steps as well, the critic’s values at this point have a mean
                  of {signed(mean(p.map(s => s.value_of_a_token.mean)), 2)} and a standard deviation
                  of {f2(mean(p.map(s => s.value_of_a_token.standard_deviation)))} across tokens,
                  from a layer that has had {p.length} steps of training. So at the start of a run
                  the advantage of most tokens is made of differences between untrained
                  predictions, and only the last stretch of a completion is told, through the
                  reward, whether the completion was any good. The README’s account of this trainer
                  says as much: “In the early stages of training, inaccurate Critic estimates affect
                  the Actor’s gradient direction”. Whether the critic becomes accurate is measured
                  with the runs below.
                </p>
              </>
            );
          }}
        </Experiment>
      ) : <NeedsResult command={`${RUN} steps`} />}
      <h3>Two passes, a clip and a stop</h3>
      <p>
        PPO’s second idea is to use a sample more than once. The plain estimator is only valid for
        the weights that drew the sample. Trust region methods showed that the same sample can
        justify a larger change as long as the new policy stays close to the old
        one<Cite id="schulman2015" />, and PPO enforces the closeness cheaply, by clipping the
        ratio so that a token cannot gain from moving the ratio further than a
        bound<Cite id="schulman2017" />:
      </p>
      <Tex block>{String.raw`\mathcal{L}_{\text{PPO}} \;=\; -\,\min\!\Big(r_t\, A_t,\; \operatorname{clip}\big(r_t,\, 1 - \varepsilon,\, 1 + \varepsilon\big)\, A_t\Big)`}</Tex>
      <Code
        source={ppoSource}
        file="trainer/train_ppo.py"
        show={[
          { from: 'for ppo_epoch in range(args.ppo_update_iters):', lines: 3 },
          { from: 'approx_kl = (0.5 * (log_ratio ** 2) * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)', lines: 1 },
          { from: 'if approx_kl_val > args.early_stop_kl:', lines: 2 },
          { from: 'policy_loss = ((torch.max(-advantages[inds] * ratio,', lines: 8 },
          { from: 'if stop_ppo:', lines: 6 },
          { from: 'if grad_accum_step % args.accumulation_steps == 0:', lines: 7 },
        ]}
        notes={[
          { at: 'for ppo_epoch in range(args.ppo_update_iters):', text: 'Two passes over the same rollout by default. With a batch of 2 and minibatches of 2, a pass is a single update, so a step makes two updates.' },
          { at: 'approx_kl = (0.5 * (log_ratio ** 2) * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)', text: 'A cheap estimate of how far the policy has moved from the one that sampled: half the mean squared logarithm of the ratio.' },
          { at: 'stop_ppo = True', text: 'If the estimate exceeds the limit, this pass gets a zero gradient (two notes down) and no further pass over this rollout is made. At the first pass the ratio is 1 and the estimate 0, so with the default of two passes only the second can exceed the limit, and there is no further pass left to skip.' },
          { at: '+ args.kl_coef * kl_ref_penalty)', text: 'The same penalty towards the frozen starting model as in GRPO, added to the loss. The method this trainer descends from adds it to the reward at every token instead.' },
          { at: 'value_loss = 0.5 * (torch.max((mb_resp_values - returns[inds]) ** 2,', text: 'The critic’s loss: the larger of two squared errors against the returns, the prediction’s own and that of the prediction held within a set distance of its old value. A move beyond that distance towards the return lowers the loss no further. Nothing holds the prediction itself back.' },
          { at: 'loss = (policy_loss + args.vf_coef * value_loss + aux_loss) * 0.0', text: 'On a stop the loss is multiplied by zero, so every gradient of this pass is zero. The comment says why it is not simply skipped: with several GPUs every process must still run its backward pass.' },
          { at: 'actor_optimizer.step()', text: 'The optimizers step all the same. AdamW moves a weight by its running average of past gradients, which a zero gradient shrinks a little and does not clear.' },
        ]}
      />
      <p>
        The last two notes describe something the stop does not do. A stopped pass has a zero
        gradient, and it still changes the weights, because Adam’s step is built from its memory of
        earlier gradients<Cite id="kingma2015" />. With two passes, then, the stop never saves a
        pass. All it can do is take the new gradient out of the second one. The experiment makes
        a few steps with the trainer’s lines and records each pass separately, which the trainer’s
        log does not: its line for a step is the average over the passes that ran. The first
        pass’s estimate is 0, so the <code>approx_kl</code> the log shows is half of the value
        the stop tested{data ? <>, and a second pass at the limit of {data.defaults.ppo.early_stop_kl} appears in the log as {data.defaults.ppo.early_stop_kl / data.defaults.ppo.ppo_update_iters}</> : null}.
        {data ? (() => {
          const stopped = runs(data).filter(m => m.early_stops && !repeats(data, m));
          if (!stopped.length) return null;
          return (
            <> In the runs further down, the logged value is above that half
              at {listed(stopped.map(m => `${m.early_stops!.steps - m.early_stops!.steps_whose_logged_value_rules_a_stop_out} of the ${m.early_stops!.steps} steps of ${named(m)}`))}.
              Compared with the limit itself, the same column would show {listed(stopped.map(m => String(m.early_stops!.steps_whose_logged_value_is_above_the_limit)))}.</>
          );
        })() : null}
      </p>
      {updates ? (
        <Experiment<PolicyResult>
          command={`${RUN} steps`}
          result="policy_gradients.json"
          what={<>{capital(numberWord(updates.ppo.length))} steps made with the PPO trainer’s lines, with every pass recorded by itself. As in the GRPO experiment, the prompts are the first held-back ones and not the runs’ training prompts, and the critic’s value layer starts from a random draw of this script’s own, so these are not the first steps of the runs further down. Values “as the trainer computes it” go through its 16-bit forward pass. Values “in 32 bits” come from the same weights with every number in 32 bits.</>}
        >
          {d => {
            const p = d.single_updates!.ppo, o = d.defaults.ppo;
            const passes = p.flatMap(s => s.passes.map(q => ({ ...q, step: s.step })));
            const stopped = passes.filter(q => q.stopped_early);
            const before = stopped.map(q => passes[passes.indexOf(q) - 1]).filter(q => q && !q.stopped_early);
            const stoppedMove = mean(stopped.map(q => q.mean_move_of_a_weight_in_learning_rates));
            const moveBefore = mean(before.map(q => q.mean_move_of_a_weight_in_learning_rates));
            // AdamW's default betas: the size of its second step, relative to the first, when the second gradient is zero.
            const secondStepWithoutGradient = (0.9 * 0.1 / (1 - 0.9 ** 2)) / Math.sqrt(0.999 * 0.001 / (1 - 0.999 ** 2));
            const stopAtSecondUpdate = stopped.length === 1 && passes.indexOf(stopped[0]) === 1;
            const first = p[0].passes;
            const stoppedFor32 = stopped.filter(q => q.approximate_kl_in_32_bit > o.early_stop_kl);
            return (
              <>
                <PpoPasses steps={p} limit={o.early_stop_kl} clip={o.clip_epsilon} />
                <p>
                  The limit for a stop is {o.early_stop_kl}.
                  {stopped.length
                    ? <> {stopped.length} of these {passes.length} passes exceeded it as the trainer computes the estimate, and {stoppedFor32.length} of them would have in 32 bits. On a stopped pass a weight still moved by {f2(stoppedMove)} learning rates on average{before.length ? <>, against {f2(moveBefore)} on the pass just before it, which had its gradient</> : null}.{stopAtSecondUpdate && before.length && Math.abs(secondStepWithoutGradient * moveBefore - stoppedMove) < 0.015 ? <> Adam’s formulas give that figure. At its second update, with a gradient of zero, the two running averages and their corrections make the step {f2(secondStepWithoutGradient)} times the first one, and {f2(secondStepWithoutGradient)} × {f2(moveBefore)} is {f2(secondStepWithoutGradient * moveBefore)}.</> : null} The stop removes the new gradient and keeps {before.length && stoppedMove > 0.5 * moveBefore ? 'most' : 'part'} of the step.</>
                    : <> None of these {passes.length} passes exceeded it, so the stop never acted here.</>}
                </p>
                {first.length > 1 && (
                  <p>
                    The second pass of the first step is the instructive one. Between the two
                    passes lies one update at a rate of {sci(o.learning_rate)}. In 32 bits the
                    estimated move is {sci(first[1].approximate_kl_in_32_bit)}, and through the
                    trainer’s forward pass it is {sci(first[1].approximate_kl)}.
                    {first[1].approximate_kl > 20 * first[1].approximate_kl_in_32_bit
                      ? <> The first pass’s update changed {pct(first[0].share_of_weights_changed_as_the_16_bit_forward_pass_sees_them, 1)} of the weights as the 16-bit forward pass sees them. {first[0].share_of_weights_changed_as_the_16_bit_forward_pass_sees_them > 0.01 ? <>This is the halfway rounding of lesson 11 again. One update pushes every weight by about the learning rate in the direction that suits this rollout, and each weight that sat on a rounding boundary of the 16-bit forward pass jumps a whole step in that direction. To the forward pass the policy has moved a long way on exactly these tokens. {first[1].stopped_early ? 'The stop that follows answers to the policy as the 16-bit forward pass computes it. That policy, the one the trainer samples from and updates, has moved, while the 32-bit weights behind it have barely changed.' : ''}</> : null}
                        {(() => {
                          const later = p.slice(1).filter(s => s.passes.length > 1);
                          if (!later.length) return null;
                          const kl = Math.max(...later.map(s => s.passes[1].approximate_kl)), changed = mean(later.map(s => s.passes[0].share_of_weights_changed_as_the_16_bit_forward_pass_sees_them));
                          return kl < first[1].approximate_kl / 10
                            ? <> At the later steps a first pass changes {pct(changed, 1)} of the weights in that view, and the estimate at the second pass does not exceed {sci(kl)}.</>
                            : <> At the later steps a first pass changes {pct(changed, 1)} of the weights in that view, and the estimate at the second pass still reaches {sci(kl)}.</>;
                        })()}
                      </>
                      : null}
                  </p>
                )}
              </>
            );
          }}
        </Experiment>
      ) : <NeedsResult command={`${RUN} steps`} />}

      <h2 id="runs">What the runs change</h2>
      {data?.split ? (
        <>
          <p>
            A default run of either trainer is one pass over
            the {n(data.split.prompts_in_the_file)} prompts, {n(data.split.steps_of_a_default_run)} steps
            of {data.split.batch_size} prompts, with completions of up
            to {n(data.split.longest_completion_by_default)} tokens. On the course’s GPU that is days of
            sampling, so the runs here are cut down in two ways, and both are departures from the
            defaults. They read {n(data.split.training)} prompts, which is {n(data.split.steps)} steps,
            and they cap a completion at {n(data.split.longest_completion)} tokens. The
            {' '}{data.split.kept_for_scoring} prompts used for scoring are in none of the runs{data.prompts_met_in_fine_tuning
              ? <>, which is all that “held back” means on this page: {data.prompts_met_in_fine_tuning.scoring_prompts_that_are_a_conversation_there_without_its_last_message === data.prompts_met_in_fine_tuning.scoring_prompts ? 'all of them' : `${data.prompts_met_in_fine_tuning.scoring_prompts_that_are_a_conversation_there_without_its_last_message} of them`} were
                in the fine-tuning file like the rest</>
              : null}. Both
            trainers fix their seed, so both read the same prompts in the same order.
          </p>
          <p>
            A run of {n(data.split.steps)} steps at the default rate
            of {sci(data.defaults.learning_rate)} is {n(Math.round(data.split.steps_of_a_default_run / data.split.steps))} times
            shorter than the real thing, and lesson 11 showed how little such rates move a weight.
            Each trainer is therefore also run at 50 times its default rates. Over {n(data.split.steps)} steps
            that adds up to about the same total of learning rates as the {n(data.split.steps_of_a_default_run)} steps
            of a default run, which is a scale for how far a weight can travel. It does not make the two
            equivalent: the short run sees {n(data.split.training)} prompts and the long one all of
            them. The weights the repository’s author released come from full runs, and the next
            section looks at them and at how far they can stand in for a full default run from
            this starting model.
          </p>
          <p>
            Each run at 50 times the rates is made twice. The trainers call <code>setup_seed(42)</code>,
            which seeds Python, NumPy and PyTorch and asks cuDNN for its deterministic routines, and
            no option changes the number. A fixed seed is not a promise on a graphics card, so the
            second run tests whether one command gives one result here.
          </p>
        </>
      ) : <NeedsResult command={`${RUN} prepare`} />}
      {data && data.pairs.some(p => p.what === SAME_COMMAND && p.weights) && (() => {
        const same = data.pairs.filter(p => p.what === SAME_COMMAND && p.weights);
        const first = same[0].weights!;
        const all = same.every(sameWeights);
        return (
          <Predict
            id="pg-same-command-twice"
            question={`The ${same[0].first.includes('grpo') ? 'GRPO' : 'PPO'} command at 50 times the rates is run a second time on the same card. Of the ${n(first.values)} values each run’s weights hold at the end (the embedding table is stored twice, as the output layer too), how many differ between the two runs in 32 bits?`}
            answer={{ kind: 'choice', options: ['None', 'A small share, from rounding on the card', 'Most of them'], correct: first.that_differ_in_32_bits === 0 ? 0 : first.that_differ_in_32_bits < first.values / 2 ? 1 : 2 }}
          >
            <p>
              {same.map(p => <span key={p.first}>{p.first.includes('grpo') ? 'GRPO' : 'PPO'}: {n(p.weights!.that_differ_in_32_bits)} of {n(p.weights!.values)} differ in 32 bits, and {n(p.weights!.that_differ_in_the_saved_16_bit_files)} in the 16-bit files the runs saved. </span>)}
              {all
                ? <>The second run is the first one over again{same.every(p => p.logged_columns_that_differ?.length === 0) ? ': the same samples, the same rewards, the same log line for line' : ''}. That is an observation about one card, one driver and one build of PyTorch, whose notes on reproducibility do not promise it across them. Nor does the same call make every trainer repeatable: in lessons 9 and 11 a second run of one command did not come out identical to its first, and lesson 11 finds a 16-bit backward pass that does not repeat on this card. It also means the repeat says nothing about how a run with another seed would have come out.</>
                : <>Two runs of one command do not end on the same weights here, so the gap between them is a yardstick for every other gap below.</>}
            </p>
          </Predict>
        );
      })()}
      {data && runs(data).some(m => m.times_the_default_rates === 1 && m.against_the_start) && (() => {
        const quiet = runs(data).filter(m => m.times_the_default_rates === 1 && m.against_the_start);
        const standing = quiet.filter(m => apart(m.against_the_start!.reward));
        const moved = standing.length > 0;
        const precise = quiet.filter(m => m.the_32_bit_weights_against_the_start);
        return (
          <Predict
            id="pg-default-steps"
            question={`Each trainer runs at its default rates for ${data.split ? n(data.split.steps) : 200} steps. On the held-back prompts, does the reward of the saved model differ from the starting model’s by more than two standard errors?`}
            answer={{ kind: 'choice', options: ['Yes, for at least one of the two trainers', 'No, for neither'], correct: moved ? 0 : 1 }}
          >
            <p>
              {quiet.map(m => <span key={m.name}>{label(m)}: {pm(m.against_the_start!.reward)}. </span>)}
              {moved
                ? <>{listed(standing.map(m => (isGrpo(m) ? 'GRPO' : 'PPO')))}’s difference is more than two standard errors{standing.every(m => Math.abs(m.against_the_start!.reward.difference) < 4 * m.against_the_start!.reward.standard_error) ? '. It is not many more, and with one seed and two trainers tried it is a sign more than a measurement' : ''}.</>
                : 'Neither difference stands out from its standard error. The first two hundred steps at the default rates are, for the saved file, close to not having trained.'}
              {quiet[0].mean_move_of_a_weight !== undefined && <> In the {isGrpo(quiet[0]) ? 'GRPO' : 'PPO'} run a weight moved by {sci(quiet[0].mean_move_of_a_weight)} on average, and {pct(quiet[0].share_of_stored_values_equal_to_the_starting_file ?? 0, 1)} of the values in the 16-bit file it saved are the starting file’s values.</>}
            </p>
            {precise.length > 0 && (
              <p>
                The saved file is not the whole run, though. The same held-back prompts, scored
                from the 32-bit weights each trainer held when it stopped, before the save rounds
                them to 16 bits: {precise.map(m => `${isGrpo(m) ? 'GRPO' : 'PPO'} ${pm(m.the_32_bit_weights_against_the_start!.reward)}`).join(', ')}.
                {(() => {
                  const differs = precise.filter(m => apart(m.the_32_bit_weights_against_the_start!.reward) && Math.abs(m.the_32_bit_weights_against_the_start!.reward.difference) > 1.5 * Math.abs(m.against_the_start!.reward.difference));
                  const rest = precise.filter(m => !differs.includes(m));
                  const trainers = (ms: Model[]) => listed(ms.map(m => (isGrpo(m) ? 'GRPO' : 'PPO')));
                  return differs.length
                    ? <> The two scorings of the {trainers(differs)} run{differs.length > 1 ? 's' : ''} differ by more than their errors, so the file the trainer writes for use and the weights it held are not the same policy{rest.length ? <>, while those of the {trainers(rest)} run{rest.length > 1 ? 's' : ''} agree</> : null}. A weight that moved by a few millionths mostly rounds back to its starting value in the file. This is the rounding on saving that lesson 11 measured.</>
                    : <> The two scorings agree within their standard errors.</>;
                })()}
              </p>
            )}
            {precise.some(m => m.the_32_bit_weights_as_the_forward_pass_sees_them) && (
              <p>
                The second scoring needs as much care as the first. It runs the trainers’ own
                forward pass, which rounds the 32-bit weights to its 16-bit number type as it reads
                them.
                {precise.filter(m => m.the_32_bit_weights_as_the_forward_pass_sees_them).map(m => {
                  const seen = m.the_32_bit_weights_as_the_forward_pass_sees_them!;
                  return <span key={m.name}> In the {isGrpo(m) ? 'GRPO' : 'PPO'} run a weight moved by {sci(seen.mean_move_of_a_weight)} on average. As that forward pass sees the weights, {pct(seen.share_of_weights_the_forward_pass_sees_changed, 1)} of them changed, by {sci(seen.mean_move_as_the_forward_pass_sees_it)} on average over all of them, {f1(seen.mean_move_as_the_forward_pass_sees_it / seen.mean_move_of_a_weight)} times the real move.</span>;
                })}
                {' '}This is the halfway rounding of the PPO passes above: weights loaded from a
                16-bit file sit on the rounding boundaries of that number type, and a small push
                moves many of them a whole step. So these differences are what the trainers’ forward
                pass makes of the 32-bit weights, which is also the policy each trainer sampled from
                while it ran. Nothing here scores the 32-bit weights through a 32-bit forward pass,
                so whether a difference would survive one is not known. A short run at these rates
                leaves three policies: the saved file, the weights in memory as the trainers’ pass
                reads them, and the weights in memory in full precision. This page can speak for
                the first two.
              </p>
            )}
          </Predict>
        );
      })()}
      {data && runs(data).some(m => m.log) ? (
        <>
          {[true, false].map(grpo => {
            const group = runs(data).filter(m => m.log && isGrpo(m) === grpo && !repeats(data, m));
            if (!group.length) return null;
            return (
              <RunLines
                key={String(grpo)}
                title={grpo ? 'The GRPO runs, from their training logs' : 'The PPO runs, from their training logs'}
                measures={[
                  { value: 'reward', label: 'logged reward' },
                  { value: 'length', label: 'tokens per completion' },
                  { value: 'kl', label: 'the log’s KL_ref column' },
                ]}
                format={v => v.toFixed(Math.abs(v) >= 10 ? 0 : 3).replace('-', '−')}
                note="mean over 25 steps"
                end="over its last 25 steps"
                axis={name => `${name}, mean over 25 steps`}
                runs={group.map(m => ({ label: label(m), tone: TONE(m), points: binned(m, 25) }))}
              />
            );
          })}
          <p>
            The logged reward is the mean over the completions of one step: {data.defaults.group * data.defaults.batch_size} for
            GRPO and {data.defaults.ppo.batch_size} for PPO, on prompts that change every step. Each
            point above averages 25 steps, and the number after a run’s name is the last point
            with its standard error. Read these lines for their trend only. They are sampled at a
            cap of {data.split ? n(data.split.longest_completion) : 512} tokens from prompts the run
            is training on.
            {(() => {
              const spiked = runs(data).filter(m => m.log?.kl_ref && !isGrpo(m) && !repeats(data, m) && m.log.kl_ref[0] > 10 * Math.max(...m.log.kl_ref.slice(10, 20)));
              return spiked.length ? <> In the KL view the first point of {spiked.length === 1 ? 'a PPO line' : 'the PPO lines'} stands far above the rest, because of the first step alone: its logged value is {spiked.map(m => `${n(Math.round(m.log!.kl_ref[0]))} at ${m.times_the_default_rates === 1 ? 'the default rates' : `${m.times_the_default_rates} times the rates`}`).join(' and ')}. That is the second pass over the first rollout{data.single_updates ? ', the pass that the experiment on PPO’s passes singles out' : ''}.</> : null;
            })()}
            {(() => {
              const left = runs(data).filter(m => m.log && repeats(data, m));
              return left.length ? <> {capital(listed(left.map(short)))} {left.length === 1 ? 'is' : 'are'} not drawn: at every step {left.length === 1 ? 'it' : 'each'} logged the reward, the length and the KL of the run it repeats.</> : null;
            })()}
          </p>
        </>
      ) : data ? <NeedsResult command={RUN} /> : null}
      <Experiment<PolicyResult>
        command={RUN}
        result="policy_gradients.json"
        what={<>Every finished run, scored like the starting model: the {data ? data.start.prompts : ''} held-back prompts, {data ? data.defaults.group : ''} completions each, completions of up to {data ? n(data.defaults.longest_completion) : ''} tokens, from the 16-bit file the run saved. Each number is the change against the starting model, averaged per prompt, with the standard error over prompts.</>}
        hold
      >
        {d => {
          const scored = runs(d).filter(m => m.against_the_start);
          if (!scored.length) return <NeedsResult command={`${RUN} score`} />;
          const twice = d.released_in_the_first_measurement[SAMPLED_AGAIN];
          const shown = scored.filter(m => !repeats(d, m));
          const copies = scored.flatMap(m => { const p = repeats(d, m); return p ? [{ m, p }] : []; });
          const same = d.pairs.filter(p => p.what === SAME_COMMAND);
          const oneSeed = same.length > 0 && same.every(sameWeights);
          const fast = shown.filter(m => m.times_the_default_rates !== 1 && !m.name.endsWith('_again'));
          const gained = fast.filter(m => apart(m.against_the_start!.reward) && m.against_the_start!.reward.difference > 0);
          const lost = fast.filter(m => apart(m.against_the_start!.reward) && m.against_the_start!.reward.difference < 0);
          const clip =d.pairs.find(p => p.what === 'the clipped loss against the default loss');
          const versus = d.pairs.find(p => p.what === 'one trainer against the other');
          return (
            <>
              <RunsAgainstTheStart
                runs={[...shown].sort((a, b) => Number(isGrpo(b)) - Number(isGrpo(a)) || (a.times_the_default_rates ?? 0) - (b.times_the_default_rates ?? 0)).map(m => ({
                  name: runInShort(m),
                  tone: m.times_the_default_rates === 1 ? 'ramp1' : 'ramp3',
                  against: m.against_the_start!,
                  move: m.mean_move_of_a_weight,
                  summedRates: m.summed_learning_rates,
                  // a command run again did the same work, so its time is the shorter of the times it took
                  seconds: Math.min(...[m, ...copies.filter(c => c.p.second === m.name).map(c => c.m)].flatMap(x => (x.seconds === undefined ? [] : [x.seconds]))),
                }))}
              />
              {copies.length > 0 && (
                <p>
                  {capital(listed(copies.map(c => short(c.m))))} {copies.length === 1 ? 'has' : 'have'} no
                  row: {copies.length === 1 ? 'it' : 'each'} ended on the weights of the run it repeats, so its row
                  would be that run’s row.
                  {copies.every(c => c.p.first_minus_second && Object.values(c.p.first_minus_second).every(v => v.difference === 0))
                    ? <> Scored all the same, {copies.length === 1 ? 'it' : 'each'} gave that run’s numbers exactly.</>
                    : <>{copies.filter(c => c.p.first_minus_second && c.p.first_minus_second.reward.difference !== 0).map(c => <span key={c.m.name}> Scored all the same, {short(c.m)} came out {pm(c.p.first_minus_second!.reward)} from the run it repeats, so the scoring is not repeatable to the last digit.</span>)}</>}
                  {' '}The time shown for a command that was run again is the shorter of the times it took. The PPO runs
                  shared the processor with another measurement while they ran, so their times are upper limits.
                </p>
              )}
              <p>
                How large does a difference have to be before it means anything?
                {twice?.reward_difference_by_prompt !== undefined && <> Sampling the starting model a second time with another seed changes its reward by {signed(twice.reward_difference_by_prompt, 2)} ± {f2(twice.reward_difference_standard_error ?? 0)}.</>}
                {' '}Every row carries its own standard error over prompts.
                {oneSeed
                  ? <> What is missing is the spread between runs that differ only in their seed. Repeating a command does not supply it, because the second run is the first one over again, so how far another seed would move a row is not measured on this page.</>
                  : same.filter(p => p.first_minus_second).map(p => <span key={p.first}> Two runs of the same {p.first.includes('grpo') ? 'GRPO' : 'PPO'} command at 50 times the rates differ by {pm(p.first_minus_second!.reward)}.</span>)}
              </p>
              <p>
                {gained.length
                  ? <>At 50 times the default rates, {gained.map(m => (isGrpo(m) ? 'GRPO' : 'PPO') + (m.name.includes('clip_loss') ? ' with the clipped loss' : '')).join(' and ')} raised the reward on held-back prompts by more than two standard errors.</>
                  : <>At 50 times the default rates, none of the runs raised the reward on held-back prompts by more than two standard errors.</>}
                {[...gained.filter(m => m.never_ends), ...lost].map(m => {
                  const a = m.against_the_start!;
                  const rules = a.length.difference + a.thinking_length.difference + a.one_closing_tag.difference + a.repetition.difference;
                  const up = a.reward.difference > 0;
                  return (
                    <span key={m.name}>
                      {' '}{up
                        ? <>{isGrpo(m) ? 'GRPO' : 'PPO'}{m.name.includes('clip_loss') ? ' with the clipped loss' : ''}’s gain of {f2(a.reward.difference)} is not an improvement.</>
                        : <>{isGrpo(m) ? 'GRPO' : 'PPO'}{m.name.includes('clip_loss') ? ' with the clipped loss' : ''} lowered it, by {f2(Math.abs(a.reward.difference))}: {signed(a.reward_model.difference, 2)} in the reward model’s score and {signed(rules, 2)} in the four rules together.</>}
                      {m.never_ends && m.scored ? (() => {
                        const e = m.never_ends, after = (m.log?.step ?? []).map((s, i) => ({ s, i })).filter(x => x.s > e.last_logged_step_with_a_completion_under_the_cap).map(x => x.i);
                        const all = e.positions_where_it_is_the_most_probable_token === e.positions;
                        const share = (p: number) => (p > 0.9999 ? 'more than 99.99%' : pct(p, 2));
                        const moving = m.log?.clipfrac && m.log?.approx_kl ? m.log.step.filter((_, i) => m.log!.clipfrac[i] > 0 || m.log!.approx_kl[i] > 0) : [];
                        const lastMoving = moving.length ? moving[moving.length - 1] : null;
                        // The logged reward just after the completions stopped ending, and after the last step with a measured move.
                        const rewardOver = (from: number, to: number) => (m.log?.reward ?? []).filter((_, i) => m.log!.step[i] > from && m.log!.step[i] <= to);
                        const early = rewardOver(e.last_logged_step_with_a_completion_under_the_cap, e.last_logged_step_with_a_completion_under_the_cap + 20);
                        const late = lastMoving !== null ? rewardOver(lastMoving, e.logged_steps) : [];
                        const klLate = lastMoving !== null && m.log?.kl_ref ? m.log.kl_ref.filter((_, i) => m.log!.step[i] > lastMoving) : [];
                        return (
                          <>
                            {' '}This model no longer writes text. Every one of its {n(m.scored.completions)} completions
                            runs to the limit of {n(d.defaults.longest_completion)} tokens. After the first scoring
                            prompt its saved weights give token {n(e.token)} a probability
                            of {share(e.probability_at_the_first_position)}{all ? (share(e.lowest_probability_at_the_later_positions) === share(e.probability_at_the_first_position) ? <>, and no less at each of the next {e.positions - 1} positions with that token appended</> : <>, and at each of the next {e.positions - 1} positions, with that token appended, {share(e.lowest_probability_at_the_later_positions)}</>) : null}.
                            {!e.decodes_by_itself_to_a_character && e.characters_that_one_more_byte_completes > 0
                              ? <> The token is the bytes <code>{e.bytes}</code>, the start of {e.characters_that_one_more_byte_completes} characters that need one more byte, <span lang="zh">{e.three_of_them[0]}</span> among them. By itself it has no printed form, which is lesson 1’s byte-level vocabulary showing through.</>
                              : e.bytes === '0a'
                                ? <> The token is a line break.</>
                                : null}
                            {e.bytes === '0a' && up && d.start.parts
                              ? <> The length rule strips blank space, counts no characters and gives {signed(m.scored.parts.length, 2)}. The rules on thinking find no closing tag, and the
                                repetition rule finds no words in line breaks. The reward model is handed the line breaks as the answer, and its score of them
                                averages {signed(m.scored.parts.reward_model, 2)} on these prompts. The answers the starting model writes get {signed(d.start.parts.reward_model, 2)} from
                                the reward model on average. So the gain is {signed(a.reward_model.difference, 2)} in the reward model’s score and {signed(rules, 2)} in the four rules together:
                                this reward model rates a completion of nothing but line breaks above the answers of the starting model, and a run can raise the reward by ceasing to answer.</>
                              : null}
                            {' '}The log gives the order of events. Step {e.last_logged_step_with_a_completion_under_the_cap} is the last
                            with a completion shorter than the training cap{d.split ? <> of {n(d.split.longest_completion)} tokens</> : null}.
                            {lastMoving !== null && lastMoving > e.last_logged_step_with_a_completion_under_the_cap && lastMoving < e.logged_steps
                              ? <> Step {lastMoving} is the last at which the logged approx_kl or clip fraction is above zero, and in the {e.logged_steps - lastMoving} steps that were left both print as 0.0000.
                                {early.length > 0 && late.length > 0 && <> The logged reward averages {signed(mean(early), 2)} over the {early.length} steps after step {e.last_logged_step_with_a_completion_under_the_cap} and {signed(mean(late), 2)} over the {late.length} steps after step {lastMoving}.{mean(late) > mean(early) + 0.5 ? <> So the completions stopped ending first, at rewards far below those of the state the run ended in, and the logged reward rose as the run settled into that state: the reward paid for the last part of the collapse. The completions of the training steps were not stored, so the log is all that is known of what they held in between.</> : null}</>}</>
                              : after.length > 0 && m.log?.clipfrac && m.log?.approx_kl
                                ? <> In the {after.length} steps after it the logged clip fraction is at most {f3(Math.max(...after.map(i => m.log!.clipfrac[i])))} and the logged approx_kl at most {sci(Math.max(...after.map(i => m.log!.approx_kl[i])))}.</>
                                : null}
                            {' '}{lastMoving !== null && late.length > 0 ? <>After step {lastMoving}</> : <>In those steps</>} the run did not leave this state, and two
                            things held it there. Every term of the actor’s loss, the penalty towards the
                            reference included, reaches the weights through the gradient of the
                            log-probability of the sampled tokens, and for a token with a probability of
                            99.99% that gradient is nearly zero. The samples no longer differ either, so
                            there is nothing for a reward to choose between.
                            {e.the_starting_model_on_the_same_token_repeated && e.the_starting_model_on_the_same_token_repeated.at.length > 1 ? (r => {
                              const lowest = r.at.reduce((x, y) => (y.log_probability < x.log_probability ? y : x)), lastCopy = r.at[r.at.length - 1];
                              const penalty = r.mean_penalty_from_copy_50_on_for_a_policy_certain_of_the_token;
                              return lastCopy.log_probability > lowest.log_probability / 4
                                ? <> And over most of a completion the penalty that should pull the policy back is small, because the reference model goes along with the repetition once it has begun. In a 32-bit pass over the first scoring prompt followed by copies of the token, the starting model’s log-probability of the token is lowest at copy {lowest.copy}, {signed(lowest.log_probability, 1)}, and at copy {lastCopy.copy} it is {signed(lastCopy.log_probability, 2)}{penalty !== null ? <>, which makes the penalty about {penalty < 0.005 ? f3(penalty) : f2(penalty)} per token from the 50th copy on</> : null}. A model that has read the same token a hundred times expects it again.{klLate.length > 0 ? <> The first copies are charged far more, and the log’s KL_ref column, which is this penalty averaged over the tokens of a step, stands at {f3(mean(klLate))} over the steps after step {lastMoving}. The loss multiplies it by {d.defaults.ppo.kl_coef}, and the first reason applies to it in full: a token to which the policy gives 99.99% passes almost no gradient, however unlikely the reference finds it.</> : null}</>
                                : null;
                            })(e.the_starting_model_on_the_same_token_repeated) : null}
                            {' '}Whether a longer run would have stayed there is not shown. Adam divides by
                            a memory of past gradients, and once the memory of the large early ones has
                            faded it enlarges small gradients again.
                          </>
                        );
                      })() : apart(a.tokens) && a.tokens.difference > 0 && apart(a.ended) && a.ended.difference < 0
                        ? <> Its completions are {n(Math.round(a.tokens.difference))} tokens longer on average and {f1(Math.abs(a.ended.difference) * 100)} points fewer of them end by themselves. A reply that runs on to the cap is outside the length rule, and these replies repeat themselves as well: the length term changed by {signed(a.length.difference, 2)} and the repetition term by {signed(a.repetition.difference, 2)}.</>
                        : null}
                    </span>
                  );
                })}
                {' '}The other measures say where a change comes from. The runs trained with completions
                capped at {d.split ? n(d.split.longest_completion) : 512} tokens, so a model can gain
                reward here just by ending sooner: a shorter completion is more often inside the
                length rule and its thinking more often inside the thinking rule. A gain that
                appears in the rule-based terms together with fewer tokens is of that kind. A
                gain in the reward model’s score is that model’s judgment of the answers
                themselves{gained.some(m => m.never_ends) ? ', and the run that stopped answering shows how far that judgment can stand from a reader’s' : ''}.
              </p>
              {clip && sameWeights(clip) && (
                <p>
                  The run with the clipped loss ended on the weights of the run with the default
                  loss: all {n(clip.weights!.values)} values are equal in 32 bits.
                  {clip.logged_columns_that_differ?.length
                    ? <> Of the columns the two logs share, only {clip.logged_columns_that_differ.join(', ') === 'actor_loss' ? 'the loss' : clip.logged_columns_that_differ.join(', ')} differs.</>
                    : null}
                  {' '}With one update per rollout the ratio is 1 and the two losses give the same
                  gradient{d.single_updates ? ', as the single updates showed' : ''}, and
                  over {d.split ? n(d.split.steps) : 200} steps they gave the same run. In this
                  trainer <code>--loss_type</code> changes the number the log prints. It changes the
                  weights only when the ratio leaves 1: when a rollout is used for a second update,
                  or when the completions come from the file’s other rollout engine, an inference
                  server whose weights are refreshed only every few steps.
                </p>
              )}
              {clip && !sameWeights(clip) && clip.first_minus_second && (
                <p>
                  The run with the clipped loss differs from the run with the default loss
                  by {pm(clip.first_minus_second.reward)}.
                  {same.some(p => p.first_minus_second) && Math.abs(clip.first_minus_second.reward.difference) <= Math.max(...same.filter(p => p.first_minus_second).map(p => Math.abs(p.first_minus_second!.reward.difference)), 2 * clip.first_minus_second.reward.standard_error)
                    ? <> That is within what two runs of one command differ by, as the single updates predicted: with one update per rollout the two losses give the same gradient.</>
                    : <> That is more than two runs of one command differ by.</>}
                </p>
              )}
              {versus?.first_minus_second && (
                <p>
                  GRPO minus PPO, each at 50 times its rates: {pm(versus.first_minus_second.reward)}.
                  The comparison holds the prompts, their order and the number of steps equal, and
                  nothing else. A GRPO step samples and scores {d.defaults.group * d.defaults.batch_size} completions
                  and makes one update. A PPO step samples and scores {d.defaults.ppo.batch_size} and
                  makes {d.defaults.ppo.ppo_update_iters}.
                  {oneSeed
                    ? <> It is also one seed for each trainer. The standard error is over prompts, and what another seed would change is not in it.</>
                    : <> With one pair of runs per trainer, a gap smaller than the gaps between repeated runs above ranks nothing.</>}
                  {(() => {
                    const fallen = find(d, versus.second), released = find(d, RELEASED.ppo)?.against_the_start;
                    return fallen?.never_ends && released && apart(released.reward) && released.reward.difference > 0
                      ? <> One side of this gap is a run that collapsed at 50 times its rates, which is no verdict on the method. The released PPO weights of the next section, which the repository’s author trained, stand {f2(released.reward.difference)} above the starting model on the same prompts, though that section finds they did not start from it.</>
                      : null;
                  })()}
                </p>
              )}
            </>
          );
        }}
      </Experiment>
      {data && runs(data).some(m => m.critic) && (
        <Experiment<PolicyResult>
          command={RUN}
          result="policy_gradients.json"
          what={<>The critic of each PPO run, tested on the completions its actor wrote for the held-back prompts. At five points of every completion the critic’s value is compared with the reward the completion went on to get. The score is the share of the reward’s variance that the value explains: 0 is what a constant equal to the mean reward scores, and below 0 is worse than that constant. The second row of each grid gives the same score after the critic’s values are shifted, at each point, so that their mean is the mean reward of this test.</>}
        >
          {d => {
            const tested = runs(d).filter(m => m.critic && !repeats(d, m));
            const best = Math.max(...tested.flatMap(m => m.critic!.trained.at.map(a => a.share_of_the_reward_s_variance_explained)));
            const top = tested.find(m => m.critic!.trained.at.some(a => a.share_of_the_reward_s_variance_explained === best))!;
            const topAt = top.critic!.trained.at.find(a => a.share_of_the_reward_s_variance_explained === best)!;
            // the spread of the prompts' true means: the spread of their sample means less the part that six samples per prompt add
            const byPrompt = top.scored ? (top.scored.variance_between_prompts - top.scored.variance_within_a_group / (d.defaults.group - 1)) / (top.scored.variance_between_prompts + top.scored.variance_within_a_group) : null;
            return (
              <>
                <CriticScores critics={tested.map(m => ({ name: `the critic of ${named(m)}`, trained: m.critic!.trained, before: m.critic!.before_training }))} />
                <p>
                  {best > 0.05
                    ? <>The critic of {named(top)} explains {pct(best)} of the reward’s variance at its best position, {topAt.where}, and {pct(top.critic!.trained.at[0].share_of_the_reward_s_variance_explained)} at {top.critic!.trained.at[0].where}. {best < 0.3 ? 'That is some knowledge of which completions will score well, and far from the accurate value function the method assumes.' : ''}{byPrompt !== null ? <> A yardstick for that number: a critic that knew each prompt’s expected reward and nothing about the completion would explain about {pct(byPrompt)} on the same completions, going by how the rewards split between and within prompts.{byPrompt > best ? ' After these steps the critic knows less about a completion’s reward than its prompt alone tells.' : ''}</> : null}</>
                    : <>None of these critics predicts the reward of a held-back completion better than a constant would{best > 0 ? ', beyond a few percent' : ''}. After {d.split ? n(d.split.steps) : 200} steps the baseline that PPO relies on carries no information about the completion in front of it.</>}
                  {' '}Much of the reward’s variance lies between prompts, as the split of the
                  starting model’s variance showed, so a critic that knew only the prompt could already score well
                  above zero. GRPO gets that part of the baseline for free from its group.
                  {tested.filter(m => m.never_ends).map(m => (
                    <span key={m.name}> The grid of {named(m)} asks less of its critic. Its actor writes the same token at every position for every prompt, so the only thing left for its critic to predict is how the reward model’s score of that one non-answer changes with the prompt.</span>
                  ))}
                </p>
                {d.split && d.split.longest_completion < d.defaults.longest_completion && (
                  <p>
                    The second row of each grid is there because this test is not quite the
                    critic’s training. The test lets a completion run
                    to {n(d.defaults.longest_completion)} tokens, and the runs capped it
                    at {n(d.split.longest_completion)}. A longer completion can earn a different
                    reward, and a critic whose values sit at the level of its training rewards is
                    then wrong by a constant, which the score counts in full.
                    {tested.map(m => {
                      const t = m.critic!.trained, gaps = t.at.map(a => a.mean_value - t.mean_reward), shifted = t.at.map(a => levelled(t, a));
                      return (
                        <span key={m.name}> For {named(m)} the critic’s mean value is {signed(Math.min(...gaps), 2)} to {signed(Math.max(...gaps), 2)} away from the test’s mean reward of {signed(t.mean_reward, 2)}{m.logged_reward ? <>, where the run’s log averaged {signed(m.logged_reward.last_quarter, 2)} over its last {m.logged_reward.steps_in_a_quarter} steps</> : null}. With that level taken out the score is {pct(Math.min(...shifted))} to {pct(Math.max(...shifted))}.
                          {m.never_ends && m.scored && m.scored.variance_within_a_group === 0 && Math.max(...shifted) < 0.1
                            ? <> Here the level is the whole of the negative first row, and nothing is left when it is taken out: how the reward model’s score of the line breaks changes with the prompt is all this critic had to learn, and its values, taken as predictions, explain almost none of it.{m.logged_reward && Math.max(...t.at.map(a => a.mean_value)) < m.logged_reward.last_quarter ? <> Its level is below the rewards of its own training as well, so the longer completions of the test are not the whole of the gap.</> : null}</>
                            : m.never_ends && m.scored && m.scored.parts.length <= -0.499 ? <> Here the level is the whole story of the negative first row. The collapsed actor writes its one token to the cap, and every completion of the test is then longer than the length rule allows, which at the training cap it was not.</> : null}</span>
                      );
                    })}
                  </p>
                )}
              </>
            );
          }}
        </Experiment>
      )}

      <h2 id="released">The released weights</h2>
      <p>
        The repository’s author published the weights of full runs of both trainers,
        as <code>grpo_768.pth</code> and <code>ppo_actor_768.pth</code>. They are the only evidence
        on this page of where a complete run arrives, and the README makes two claims about
        them: that under PPO the reward improves slowly, and that under GRPO the “reward shows a
        more stable upward trend, reaching around 4”. The highest reward the function can give
        is 4.75.
      </p>
      <Experiment<PolicyResult>
        command={RUN}
        result="policy_gradients.json"
        what={<>The released weights of both trainers against this lesson’s starting model, the released chat model <code>full_sft_768.pth</code>, scored on the same {data ? data.start.prompts : ''} prompts with {data ? data.defaults.group : ''} completions each of up to {data ? n(data.defaults.longest_completion) : ''} tokens. Differences are averaged per prompt, with the standard error over prompts.{data?.origin_of_the_released_weights ? <> The grid under it compares the files themselves, value by value, and says how the chart may be read.</> : null}</>}
      >
        {d => {
          const released = d.models.filter(m => m.kind === 'released' && m.against_the_start);
          if (!released.length) return <NeedsResult command={`${RUN} score`} />;
          const base = d.start_scored_again?.scored ?? d.start;
          const origin = d.origin_of_the_released_weights;
          return (
            <>
              <ReleasedAgainstTheStart weights={released.map(m => ({ name: label(m), reward: m.scored!.reward, against: m.against_the_start! }))} startingReward={base.reward} />
              <p>
                The starting model’s reward on these prompts is {signed(base.reward, 2)}.
                {released.map(m => {
                  const a = m.against_the_start!;
                  return <span key={m.name}> The {m.name === RELEASED.grpo ? 'GRPO' : 'PPO'} weights reach {signed(m.scored!.reward, 2)}, {apart(a.reward) ? `${a.reward.difference > 0 ? 'higher' : 'lower'} by ${f2(Math.abs(a.reward.difference))}, which is ${f1(Math.abs(a.reward.difference) / a.reward.standard_error)} standard errors` : 'which cannot be told from the starting model’s'}.</span>;
                })}
                {(() => {
                  const g = released.find(m => m.name === RELEASED.grpo);
                  if (!g) return null;
                  return g.scored!.reward >= 3.5
                    ? <> The README’s figure of around 4 for GRPO is matched when the weights are scored again on these prompts.</>
                    : <> The README’s figure of around 4 for GRPO is a value from the training log of the run. On these prompts, sampled the same way, the released weights score {signed(g.scored!.reward, 2)}.</>;
                })()}
                {' '}The prompts were held back from this page’s runs, not from the released ones. A
                run of the README’s command reads the whole file once, so if these weights came from
                that command, each scoring prompt was a training prompt for one of its steps.
              </p>
              <p>
                {released.map(m => {
                  const a = m.against_the_start!;
                  const rules = a.length.difference + a.thinking_length.difference + a.one_closing_tag.difference + a.repetition.difference;
                  return <span key={m.name}>Of the {m.name === RELEASED.grpo ? 'GRPO' : 'PPO'} weights’ difference of {signed(a.reward.difference, 2)} from the starting model, {signed(a.reward_model.difference, 2)} is the reward model’s score and {signed(rules, 2)} the four rules together, with completions that are {Math.abs(Math.round(a.tokens.difference))} tokens {a.tokens.difference < 0 ? 'shorter' : 'longer'} on average. </span>;
                })}
              </p>
              {origin && (() => {
                const GROUPS = ['token embeddings', 'normalisation gains', 'all other weights'] as const;
                const START = 'the chat model the trainers start from', OWN = 'this lesson';
                const pair = (a: string, b: string) => origin.share_of_stored_values_equal.find(p => (p.first === a && p.second === b) || (p.first === b && p.second === a));
                const released = pair(RELEASED.grpo, RELEASED.ppo), grpoStart = pair(RELEASED.grpo, START), ppoStart = pair(RELEASED.ppo, START);
                const own = origin.share_of_stored_values_equal.filter(p => p.first.startsWith(OWN));
                const ownPair = own.find(p => p.second.startsWith(OWN)), ownStart = own.filter(p => p.second === START);
                const releasedMove = origin.moves_away_from_the_starting_file.find(m => m.first === RELEASED.grpo), ownMove = origin.moves_away_from_the_starting_file.find(m => m.first.startsWith(OWN));
                if (!released || !grpoStart || !ppoStart || !ownPair || ownStart.length < 2 || !releasedMove || !ownMove) return null;
                const sharedTable = released['token embeddings'] > 0.999 && grpoStart['token embeddings'] < 0.5 && ownPair['token embeddings'] < 0.5;
                const sameDirection = releasedMove.cosine_between_the_two_moves > 0.5 && Math.abs(ownMove.cosine_between_the_two_moves) < 0.1;
                return (
                  <>
                    <StoredValuesEqual groups={GROUPS} counts={origin.stored_values} pairs={origin.share_of_stored_values_equal} />
                    <p>
                      The chart of the released weights invites a reading that the files do not allow: that its two
                      rows show what each trainer did to the starting model. Both trainers start by
                      default from a file named <code>full_sft_768.pth</code>, and the README’s
                      commands pass nothing else. Whether the released file of that name is what
                      the released runs started from can be asked of the files, because a run
                      changes some of the values a 16-bit file stores and leaves others, and two
                      runs change different ones. This lesson’s own GRPO and PPO runs at 50 times
                      the rates, whose learning rates sum to about a default run’s, show how that
                      looks for runs known to start from this file. They
                      keep {pct(ownStart[0]['token embeddings'], 1)} and {pct(ownStart[1]['token embeddings'], 1)} of
                      the embedding table’s stored values, and agree with each other
                      on {pct(ownPair['token embeddings'], 1)}.
                    </p>
                    <p>
                      The two released files agree with each other
                      on {released['token embeddings'] === 1 ? 'every value' : pct(released['token embeddings'], 1)} of
                      the embedding table, and with this lesson’s starting model
                      on {pct(grpoStart['token embeddings'], 1)}.
                      {sharedTable
                        ? <> Two separate runs that each changed most of a table do not arrive at the same table. The simplest account is that the released files share an ancestor in which the embedding table already held these values, that the ancestor is not this file, and that whatever was trained after it left the table’s stored 16-bit values where they were, which this lesson’s runs of these trainers did not.</>
                        : null}
                      {' '}Outside the embedding table and the normalisation gains, the difference between
                      the released GRPO weights and the starting model has a cosine
                      of {f2(releasedMove.cosine_between_the_two_moves)} with the difference between
                      the released PPO weights and the starting model. For this lesson’s two runs
                      the same cosine is {f2(ownMove.cosine_between_the_two_moves)}.
                      {sameDirection
                        ? <> Runs that part from a common start move away from it in unrelated directions. The two released files lie in nearly the same direction from this file, and are closer to each other (a mean difference of {sci(releasedMove.mean_difference_between_the_two_files)} per weight) than either is to it ({sci(releasedMove.mean_move_of_the_first)} and {sci(releasedMove.mean_move_of_the_second)}).</>
                        : null}
                    </p>
                    {sharedTable && (
                      <p>
                        So the differences in the chart of the released weights
                        ({released && listed(d.models.filter(m => m.kind === 'released' && m.against_the_start).map(m => signed(m.against_the_start!.reward.difference, 2)))}) are
                        differences between two released models and this lesson’s starting model.
                        They are not a measurement of what GRPO or PPO changed, because on this
                        account the model those runs changed is not among the released files. What it was, and
                        whether the README’s command run from the released chat model would arrive
                        anywhere near these weights, the files cannot say. This lesson’s own
                        evidence on that is the runs above.
                      </p>
                    )}
                  </>
                );
              })()}
            </>
          );
        }}
      </Experiment>

      <h2 id="writes">What each one writes</h2>
      <Experiment<PolicyResult>
        command={RUN}
        result="policy_gradients.json"
        what={<>The first completion each set of weights sampled for the first two held-back prompts, with its reward. These are single samples at a temperature of 0.8, not chosen for being good or bad. Long texts are cut for display.</>}
      >
        {d => {
          if (!d.start_scored_again) return <NeedsResult command={`${RUN} score`} />;
          const writers = [{ label: 'The starting model', samples: d.start_scored_again.samples }, ...PRINTED.map(name => find(d, name)).filter((m): m is Model => !!m?.samples).map(m => ({ label: label(m), samples: m.samples! }))];
          const collapsed = PRINTED.map(name => find(d, name)).filter((m): m is Model => !!m?.never_ends);
          return (
            <>
              <Writers writers={writers} />
              {collapsed.length > 0 && (
                <p>
                  {collapsed.some(m => !m.never_ends!.decodes_by_itself_to_a_character) && <>The mark � is what a decoder prints for bytes that do not make a character. </>}What
                  {' '}{listed(collapsed.map(named))} wrote is the one token of the collapse described
                  above{collapsed.every(m => m.never_ends!.bytes === '0a') ? ', a line break' : ''}, once for every position up to the limit.
                </p>
              )}
            </>
          );
        }}
      </Experiment>

      <Deeper title="What dividing by the group’s spread does">
        <p>
          The advantage in GRPO is divided by the standard deviation of its group. That makes the
          update independent of the scale of the reward: multiply every reward by ten and, in a
          group whose spread is far above the 0.0001 added to it, nothing changes. It also makes
          every such group count the same. A group whose six completions scored
          between −1.3 and −1.1 produces advantages of the same size as a group that ranged from −3
          to +3, although in the first group the differences may be nothing but the noise of the
          reward model. The README describes the problem of “Degenerate Groups” the other way
          round: when the rewards of a group are almost identical, “the learning signal for this
          group will be close to 0”. That holds only when the spread is far below the constant of
          0.0001 in the denominator. Above it, the division restores a small spread to full size.
          {data ? <> Among the {data.start.prompts} groups scored here, {pct(data.start.share_of_groups_with_no_spread)} had no spread at all, and the median spread within a group was {f2(data.start.median_spread_within_a_group)}.</> : null}
        </p>
        <p>
          The paper that introduced the method samples 64 completions per question and updates on
          1,024 at a time<Cite id="shao2024" />. With a group of
          {data ? <> {data.defaults.group}</> : ' 6'} the mean and the spread are themselves rough
          estimates. The completion being judged is part of its own baseline. With the log-probability
          summed over a completion, as in the first section, that shrinks the
          expected gradient by one part in the group’s size and does not turn it. The division by a
          spread estimated from so few numbers is a different matter: it weights each prompt by a
          noisy quantity, and the direction of the average update is no longer exactly that of the
          gradient.
        </p>
        <p>
          The mean over the tokens of a completion turns it as well. It divides each completion’s
          gradient by its own length, so unless all completions are equally long the average is not
          the gradient of the expected reward, and a baseline no longer drops out of it exactly.
        </p>
      </Deeper>

      <h2 id="check">Check yourself</h2>
      <Check question="The reward comes from a neural network. Why not differentiate it and train on its gradient directly?">
        <p>
          Because the path from the weights to the reward passes through a draw of discrete tokens
          and then through text. The reward model reads characters that were decoded from sampled
          token ids, and some terms of the reward are counts and regular expressions. None of that
          has a derivative with respect to the policy’s weights. The policy gradient needs only the
          reward’s value and the gradient of the log-probability of what was sampled.
        </p>
      </Check>
      <Check question="The GRPO log shows nearly the same “Adv Std”, about 1.044, at every step of every run. Is the trainer stuck?">
        <p>
          No. The advantages are scaled to a standard deviation of 1 within each group whose rewards
          differ by much more than 0.0001, so the logged value is fixed by the number of
          completions in a step. It would drop only at a step where the completions of a group all
          scored nearly the same. The columns that move with training are the reward and the length
          of the completions.
        </p>
      </Check>
      <Check question="With this rollout engine the ratio is 1 at every update of the GRPO trainer. When would the choice between the clipped loss and CISPO start to matter?">
        <p>
          As soon as a sample is used after the weights that drew it have changed: with several
          updates per rollout, as in PPO’s two passes or the sixteen rounds of the MiniMax setup, or
          with an inference server whose weights are refreshed only every few steps, as the other
          engine in the file does. Then some ratios leave the clip range. The clipped loss gives
          no gradient to the tokens whose ratio left in the direction their advantage points, and
          CISPO keeps every token, with a weight that is capped from above.
        </p>
      </Check>
      <Check question="PPO’s early stop multiplies the loss by zero. Why do the weights still change on that pass?">
        <p>
          Multiplying the loss by zero makes every gradient of that pass zero, and the code still calls the optimizer. AdamW’s step
          is its running average of past gradients divided by the square root of the running average
          of their squares. A zero gradient lowers the first average by a tenth and hardly touches
          the second, so most of the step remains. AdamW’s weight decay is applied as well. To skip
          the update, the call to the optimizer would have to be skipped.
        </p>
      </Check>
      <Check question="The reward sits on the last token and λ is 0.95. A token is 200 positions before the end of its completion. What decides its advantage?">
        <p>
          The critic. The reward reaches that token multiplied by 0.95 to the power of 200, which is
          about 0.00004. Everything else in its advantage is a discounted sum of differences between
          the critic’s consecutive predictions. Normalising then subtracts the mean advantage of the
          batch. The rewards are in that mean, but it shifts every token alike and does not tell one
          completion from another. If the critic is uninformative, so is the advantage, and the
          direction the token is pushed in says nothing about how its own completion scored.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <Sources
        groups={[
          {
            title: 'The gradient',
            items: [
              { id: 'williams1992', why: 'The estimator of the first section and the observation that a baseline leaves its expectation unchanged. The name REINFORCE comes from this paper.' },
              { id: 'sutton1999', why: 'The policy gradient theorem with a learned value function in the role of the baseline, which is the starting point of every actor and critic method.' },
            ],
          },
          {
            title: 'Trust regions and PPO',
            items: [
              { id: 'schulman2015', why: 'Why a sample can justify more than one small step if the new policy stays close to the old one, measured by a KL divergence. PPO’s clip and the stop on an estimated KL are cheap stand-ins for its constraint.' },
              { id: 'schulman2016', why: 'Generalized advantage estimation: the backward loop of the PPO trainer and the meaning of λ.' },
              { id: 'schulman2017', why: 'The clipped objective, several passes over one batch of samples, and the shared loss for policy and value function.' },
            ],
          },
          {
            title: 'For language models',
            items: [
              { id: 'ouyang2022', why: 'PPO on a language model with a learned reward and a penalty for leaving the fine-tuned model: the recipe both trainers of this lesson descend from.' },
              { id: 'shao2024', why: 'Section 4.1 introduces GRPO: the group baseline, the penalty in the loss and its estimator, and the single update per round of sampling. The GRPO quotations are from there, from section 4.2 and from the introduction.' },
              { id: 'minimax2025', why: 'Section 3.1 introduces CISPO and explains what the clip discards when a sample is reused many times. It is a technical report and the only source for the method.' },
              { id: 'cai2024', why: 'The model family of the reward model used here.' },
            ],
          },
          {
            title: 'The optimizer',
            items: [
              { id: 'kingma2015', why: 'Section 2 again: an Adam step is about the size of the learning rate and is built from running averages, which explains the step that is still taken on a stopped pass.' },
            ],
          },
        ]}
      />
    </>
  );
}
