import agentSource from '@repo/trainer/train_agent.py?raw';
import { Check, Code, Experiment, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { makeReferences } from '../theory';
import { RewardLedger, Rollouts, TokenStrip, signed, type Example, type ProbeCase } from './AgenticRlDemos';
import { RunLines, type RunLine } from './RunLines';
import './pretraining.css';

interface Spread {
  median: number; nineteen_in_twenty_below: number; longest: number; share_longer_than_the_window: number;
  share_that_three_full_turns_would_push_past_the_cap: number; share_longer_than_the_cap_alone: number;
}
interface FileCounts {
  rows: number; with_tools: number; without_tools: number; values_per_row: Record<string, number>; tools_offered_per_row: Record<string, number>;
  rows_with_earlier_turns: { with_tools: number; without_tools: number }; rows_with_a_temperature_among_the_values: number;
  rows_with_a_call_written_by_the_assistant: number;
  prompt_tokens: { sampled_rows_of_each_kind: number; with_tools: Spread; without_tools: Spread }; tools_in_the_trainer: string[];
  clock?: {
    rows: number; rows_by_the_zone_whose_time_is_expected: Record<string, number>; zone_the_tool_uses_when_none_is_given: string;
    rows_expecting_that_zone_s_time: number; rows_whose_question_names_a_zone: number; rows_that_ask_for_the_time_and_nothing_else: number;
    rows_with_a_zone_named_in_any_message: number; different_signatures_of_the_clock_tool: number;
    questions_that_also_name_a_city_in_one_of_the_zones: number; of_those_expecting_the_time_of_that_city_s_zone: number;
    different_questions_among_those: number; of_those_questions_paired_with_every_zone_s_time: number;
    most_common_question_among_those: string; rows_asking_the_most_common_question: number; times_expected_for_the_most_common_question: Record<string, number>;
    of_those_rows_with_an_input_identical_to_a_row_expecting_another_time?: number; identical_inputs_paired_with_every_zone_s_time?: number;
  };
  converter?: Record<'temperature' | 'other_units', { rows: number; conversions: number; the_tool_returns_the_expected_value: number; the_true_conversion_is_the_expected_value: number }> & {
    example: { value: number; from_unit: string; to_unit: string; the_tool_returns: number; the_data_expects: number }; factors: Record<string, number>;
  };
  rows_with_a_value_the_right_tool_does_not_return?: number;
  system_turn?: { tokens_before_the_first_tool_definition: { fewest: number; median: number; most: number }; tokens_of_a_tool_definition: { shortest: number; median: number; longest: number } };
  scoring_prompts?: {
    prompts: number; with_tools: number; with_tools_whose_question_is_in_another_row_of_the_file: number; of_those_with_the_same_values_there: number;
    whose_question_is_in_the_training_file_of_this_machine: number; with_a_clock_value: number; expecting_the_time_of_another_zone_than_the_default: number;
    with_a_temperature_conversion: number; with_a_value_the_right_tool_does_not_return: number;
  } | null;
  met_in_the_fine_tuning_file?: {
    file: string; rows_without_tools_whose_question_is_there: number; rows_with_tools_whose_question_is_there: number; rows_with_tools_and_earlier_turns: number;
    of_those_opening_with_a_message_from_there: number; scoring_prompts_without_tools_whose_question_is_there?: number; scoring_prompts_with_tools_whose_question_is_there?: number;
  } | null;
}
interface ClockPart { prompts: number; reward: number; share_of_values_found: number; share_with_the_highest_reward: number }
interface Tokens { prompt: number; written_and_in_the_loss: number; end_tokens_written: number; tool_results_and_template: number }
interface Summary {
  prompts: number; rollouts: number; reward: number; reward_standard_error: number; share_with_a_call: number; share_with_the_highest_reward: number;
  reward_with_a_call: number | null; reward_without_a_call: number | null; rollouts_with_a_call: number; rollouts_without_a_call: number;
  mean_terms: Record<'with a call' | 'without a call', Record<string, number>>;
  turns_per_rollout: number; tokens_per_turn: number; share_of_turns_cut_by_the_cap: number; tokens_written_per_rollout: number;
  share_of_groups_with_one_reward: number; mean_spread_within_a_group: number; share_with_thinking_opened: number;
  tokens: Tokens; share_longer_than_the_cap_of_the_training_pass: number;
  share_of_values_found?: number; share_of_values_found_standard_error?: number; share_with_every_value_found?: number;
  share_with_as_many_counted_calls_as_values?: number; share_unfinished?: number; share_calling_a_tool_not_offered?: number;
  calls_per_rollout?: number; counted_calls_per_rollout?: number; values_per_prompt?: number; share_repeating_a_call_word_for_word?: number;
  rollouts_on_prompts_with_a_temperature?: number; share_of_those_with_more_weather_calls_than_temperatures?: number | null;
  share_of_those_whose_final_answer_loops?: number | null; rollouts_whose_final_answer_loops?: number;
  of_those_at_the_highest_reward?: number; mean_repetition_term_of_those?: number | null;
  of_those_on_prompts_with_a_temperature?: number; what_they_repeat?: [string, number][];
  share_of_all_values_found?: number;
  loops?: {
    rollouts: number; whose_last_turn_never_ends: number; turns_of_all_rollouts_cut_by_the_cap: number; with_a_repetition_penalty: number; at_the_highest_reward: number;
    mean_reward: number | null; other_weather_answers: number; mean_reward_of_the_other_weather_answers: number | null;
    share_of_the_other_weather_answers_at_the_highest_reward: number | null; answers_repeating_a_longer_passage_instead: number;
    of_those_on_prompts_with_a_temperature: number; of_those_with_a_repetition_penalty: number;
  };
  surplus_weather_calls?: {
    rollouts: number; repeating_one_weather_call_word_for_word: number; with_the_same_call_twice_in_the_first_turn: number; calling_again_only_in_a_later_turn: number;
    unfinished: number; rollouts_on_prompts_whose_only_values_are_one_city_s_weather: number; of_those_with_exactly_two_calls: number;
    rollouts_with_a_call: number; of_those_with_as_many_counted_calls_as_values: number;
  };
  tokens_cut_from_the_start?: { rollouts: number; fewest: number | null; most: number | null };
  values_no_tool_returns?: {
    with_a_clock_value: ClockPart | null; without_a_clock_value: ClockPart | null; prompts_expecting_another_zone_s_time: number; rollouts_on_those: number;
    of_those_with_the_expected_time_in_the_answer: number; clock_calls: number; of_those_for_the_default_zone: number;
    prompts_with_a_temperature_conversion: number; rollouts_on_those_prompts: number; of_those_with_the_expected_value_in_the_answer: number;
    of_those_with_the_converter_s_value_in_the_answer: number;
  };
}
type Group = 'with_tools' | 'without_tools' | 'with_tools_and_no_earlier_turns' | 'with_tools_after_earlier_turns';
type Scored = { name: string; weights: string; longest_turn: number; one_character_only?: { rollouts: number; writing_one_character_only: number; characters: [string, number][]; of_those_with_the_reward_at_its_lower_limit?: number } } & Record<Group, Summary | null>;
interface Diff { prompts: number; difference: number | null; standard_error: number | null }
type Pair = { from: string; to: string } & Record<Group, { reward: Diff; share_of_values_found?: Diff; more_weather_calls_than_temperatures?: Diff; final_answer_loops_on_weather_prompts?: Diff }>;
interface UpdateStep {
  prompts_with_tools: number; sequences: number; longest_sequence: number; sequences_cut_to_the_cap: number; tokens_in_the_pass: number; padding_tokens: number;
  prompt_tokens: number; tokens_the_model_wrote: number; tokens_in_the_loss: number; end_tokens_the_model_wrote: number; tool_result_and_template_tokens: number;
  sequences_where_the_end_token_test_fires: number; rewards: number[]; advantages: number[]; groups_with_one_reward_four_times: number; groups: number;
  largest_ratio_away_from_one: number | null; largest_gap_to_the_reference_in_nats: number | null; loss_recomputed: number; loss_the_trainer_logged: number;
  mean_reward_the_trainer_logged: number; gradient_size_before_the_clip: number;
}
interface Update {
  steps: UpdateStep[]; batch_size: number; group: number; learning_rate: number; clip: number; cap_of_the_training_pass: number; loss_type: string;
  longest_turn: number; largest_gap_between_the_logged_and_the_recomputed_loss: number;
}
interface Run {
  name: string; seconds: number; exit_code: number; log: Record<'reward' | 'gap_to_the_reference' | 'spread_within_a_group' | 'advantage_spread' | 'loss' | 'tokens_in_the_loss', number[]> & { learning_rate?: number[] };
  moves_between_saved_steps?: { from_step: number; to_step: number; length_of_the_move: number; share_of_stored_values_changed: number }[];
  card_memory: { peak_mib: number; card_mib: number } | null;
}
interface AgenticResult {
  options: {
    batch_size: number; learning_rate: number; grad_clip: number; max_seq_len: number; max_gen_len: number; max_total_len: number; num_generations: number;
    beta: number; epsilon: number; epsilon_high: number; thinking_ratio: number; loss_type: string; temperature: number; max_turns: number;
  };
  missing: string[]; data: FileCounts | null; probes: { cases: ProbeCase[] } | null; update: Update | null;
  split: { prompts_in_the_file: number; kept_for_scoring_with_tools: number; kept_for_scoring_without: number; training: number; batch_size: number; batch_size_by_default: number; steps: number; steps_of_a_default_run: number; rate_factor: number; learning_rate: number; learning_rate_by_default: number; other_rows_asking_a_scoring_question_left_out_of_training?: number } | null;
  examples_opening_with_thinking?: number;
  origin_of_the_released_weights?: {
    token_embedding_values: number; equal_in_the_released_agent_weights_and_the_starting_file: number;
    equal_in_the_released_agent_weights_and_the_released_grpo_weights: number; equal_in_the_released_grpo_weights_and_the_starting_file: number;
  } | null;
  run_commands: string[]; models: Record<string, Scored>; pairs: Pair[]; examples: Example[]; runs: Run[];
}

const RUN = 'uv run --python .venv python learn/lab/agentic_rl.py';
const NAMES: Record<string, string> = {
  start: 'The starting model',
  released: 'The released agent weights',
  local_agent_rate_x50: 'This machine’s run',
  local_agent_rate_x50_again: 'This machine’s run, made a second time',
};
const { Cite, Sources } = makeReferences(pickReferences(['schick2023', 'yao2023', 'williams1992', 'shao2024', 'minimax2025', 'ng1999', 'amodei2016']));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f1 = (v: number) => v.toFixed(1);
const f2 = (v: number) => v.toFixed(2);
const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);
const mean = (v: number[]) => sum(v) / v.length;
/** The weather table's conditions that the looping answers repeat, in English. */
const WEATHER_WORDS: Record<string, string> = { 小雨: 'light rain', 多云: 'cloudy', 阴: 'overcast', 晴: 'sunny', 晴朗: 'clear', 大风: 'strong wind', 闷热: 'muggy' };
const known = (d: Diff | undefined): d is Diff & { difference: number; standard_error: number } => !!d && d.difference !== null && d.standard_error !== null;
const apart = (d: { difference: number; standard_error: number }) => Math.abs(d.difference) > 2 * d.standard_error;
const pm = (d: { difference: number; standard_error: number }, digits = 2) => `${signed(d.difference, digits)} ± ${d.standard_error.toFixed(digits)}`;
const points = (d: { difference: number; standard_error: number }) => `${signed(d.difference * 100, 0)} ± ${(d.standard_error * 100).toFixed(0)} points`;
const strip = (t: Tokens) => [
  { label: 'The prompt, mask 0', tokens: t.prompt, kind: 'prompt' as const },
  { label: 'Written by the model, mask 1', tokens: t.written_and_in_the_loss, kind: 'loss' as const },
  { label: 'End tokens written by the model, mask 0', tokens: t.end_tokens_written, kind: 'end' as const },
  { label: 'Tool results and the template around them, mask 0', tokens: t.tool_results_and_template, kind: 'tool' as const },
];

/** The log of a run in bins of `width` steps: the mean of each column and, for the reward, its standard error over the steps of the bin. */
function binned(run: Run, width: number) {
  const out: RunLine<'reward' | 'spread' | 'tokens' | 'gap'>['points'] = [];
  for (let from = 0; from + width <= run.log.reward.length; from += width) {
    const part = (key: Exclude<keyof Run['log'], 'learning_rate'>) => run.log[key].slice(from, from + width);
    const r = part('reward'), centre = mean(r);
    out.push({
      step: from + width,
      values: {
        reward: { value: centre, error: Math.sqrt(sum(r.map(x => (x - centre) ** 2)) / (r.length - 1) / r.length) },
        spread: { value: mean(part('spread_within_a_group')) },
        tokens: { value: mean(part('tokens_in_the_loss')) },
        gap: { value: mean(part('gap_to_the_reference')) },
      },
    });
  }
  return out;
}

export default function AgenticRl() {
  const data = useResult<AgenticResult>('agentic_rl.json');
  const o = data?.options;
  const turns = o?.max_turns ?? 3;
  const group = o?.num_generations ?? 4;
  return (
    <>
      <header className="head">
        <h1>Tool use with agentic RL</h1>
        <div className="head__meta">
          <span>Lesson <b>13 of 14</b></span>
          <span>Reads <b>trainer/train_agent.py</b></span>
          <span>Needs <b>the released chat model and agent weights and a reward model; the measurements run on the processor, one short training run on one GPU</b></span>
        </div>
      </header>
      <p className="lede">
        Lesson 12 gave one score to one reply. In this lesson a reply may ask for a program to be
        run. The program’s answer is appended to the conversation and the model writes again, up
        to {turns} times, and a single reward at the end judges the whole exchange. Part of that
        reward no longer comes from a second model: it is checked against values the data knows to
        be right. The lesson reads the loop, hands the reward a set of replies written by hand to
        find out what it pays for, and looks at which tokens of the long sequence an update
        touches.
      </p>
      <p>
        Every measurement below is one mode of the lab script, and all but the training run
        take their forward passes on the processor in 32-bit arithmetic. The trainer itself runs
        the model and the reward model in 16-bit arithmetic on a graphics card, so its own numbers
        can differ a little from the ones here. Running the script with no mode gathers whatever
        has been measured into the file this page reads.
      </p>

      <h2 id="loop">A reply that asks for something</h2>
      <p>
        A language model has its weights and its context and nothing else. It cannot look up the
        time, and arithmetic on large numbers is not something its guesses at the next token do
        reliably. The remedy is
        to let it ask: the model writes a request in an agreed format, a program outside the model
        carries it out, the result is put into the context, and the model continues with the
        result in front of it. The paper on Toolformer, a model trained to do this, lists what
        there is to learn: the model must{' '}
        <q>decide which APIs to call, when to call them, what arguments to pass, and how to best
        incorporate the results into future token prediction</q><Cite id="schick2023" />. Those
        four decisions are a useful checklist, and the section on the reward will ask which of
        them this trainer checks.
      </p>
      <p>
        MiniMind’s format is plain text, and it is part of the chat template that lesson 2 read. When
        a conversation comes with tools, the system turn lists each tool as a JSON signature
        inside <code>&lt;tools&gt;</code> tags and asks the model to answer with a JSON object
        inside <code>&lt;tool_call&gt;</code> tags. The result comes back inside a user turn,
        wrapped in <code>&lt;tool_response&gt;</code> tags. A model that writes thoughts, requests
        and answers in turn, with results fed back between them, follows the pattern that ReAct
        described as generating{' '}
        <q>both reasoning traces and task-specific actions in an interleaved manner</q><Cite id="yao2023" />.
        The model this trainer starts from has seen the format: the fine-tuning file of lesson 8
        contains conversations with tool calls, and the README says that the fine-tuned model
        “already has basic Tool Call capability”.
      </p>
      <p>
        In the language of reinforcement learning, a turn of tokens written by the model is an
        action <Tex>{String.raw`a_t`}</Tex>, and what the tools send back is an
        observation <Tex>{String.raw`o_t`}</Tex>. The README writes the whole exchange as a
        trajectory
      </p>
      <Tex block>{String.raw`\tau = (a_1, o_1, a_2, o_2, \dots, a_T), \qquad a_t \sim \pi_\theta(\cdot \mid s_t, \mathcal{T})`}</Tex>
      <p>
        where the state <Tex>{String.raw`s_t`}</Tex> is everything in the context so far
        and <Tex>{String.raw`\mathcal{T}`}</Tex> is the list of tools offered. In this trainer the
        list is written into the system turn, so it is part of the context, and the formulas below
        fold it into <Tex>{String.raw`s_t`}</Tex>. The
        probability of a trajectory has two kinds of factor, the model’s choices and the
        environment’s answers:
      </p>
      <Tex block>{String.raw`p_\theta(\tau) \;=\; \prod_{t} \pi_\theta(a_t \mid s_t) \;\prod_{t} P(o_t \mid s_t, a_t)`}</Tex>
      <p>
        Only the first kind depends on the weights. Taking the gradient of the logarithm, as
        lesson 12 did for a single reply, removes the environment altogether:
      </p>
      <Tex block>{String.raw`\nabla_\theta J \;=\; \mathbb{E}_{\tau \sim p_\theta}\Big[R(\tau) \sum_{t} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big], \qquad \log \pi_\theta(a_t \mid s_t) = \sum_i \log \pi_\theta(a_{t,i} \mid s_t, a_{t,<i})`}</Tex>
      <p>
        This is the REINFORCE estimator again<Cite id="williams1992" />, with a longer sum. Every
        token the model drew, in every turn, contributes a term. The tokens of a tool’s result
        contribute none: they stand in the context of everything written after them, and that is
        their whole role. The reward <Tex>{String.raw`R(\tau)`}</Tex> is one number for the whole
        trajectory, so a call in the first turn and the wording of the final answer are pushed up
        or down together. The loop that produces a trajectory is one function.
      </p>
      <Code
        source={agentSource}
        file="trainer/train_agent.py"
        show={[
          { from: 'open_thinking = random.random() < thinking_ratio', lines: 13 },
          { from: 'response_ids.extend(new_ids)', lines: 8 },
          { from: 'result = execute_tool(name, raw)', lines: 3 },
          { from: 'marker = f"<|agent_observation_', lines: 5 },
          { from: 'obs_delta = tokenizer(observation', lines: 1 },
          { from: 'response_ids.extend(obs_delta)', lines: 3 },
        ]}
        notes={[
          { at: 'open_thinking = random.random() < thinking_ratio', text: `With a probability of ${o?.thinking_ratio ?? 0.1} the prompt ends with an opened thinking tag, as most prompts of lesson 12 did. Otherwise the template writes an empty thinking block and the model answers at once.` },
          { at: 'for turn in range(max_turns):', text: `At most ${turns} turns. The training loop passes this number itself, and no option on the command line changes it.` },
          { at: 'input_ids = torch.tensor([prompt_ids + response_ids], device=device)', text: 'Every turn continues from token ids, the prompt’s followed by everything appended so far. The earlier turns are not rendered to text and tokenized again, so the model’s own tokens stay exactly as it drew them.' },
          { at: 'num_generations=1,', text: `One sequence at a time. The ${group} rollouts of a prompt are ${group} separate passes through this function, because after the first turn each may hold different calls and different results.` },
          { at: 'temperature=0.8,', text: 'Sampled at a temperature of 0.8, with the top-p and top-k filters of lesson 6 at the generate function’s defaults.' },
          { at: 'response_mask.extend([int(t != tokenizer.eos_token_id) for t in new_ids])', text: 'The mask that will decide which tokens enter the loss: 1 for each token the model wrote in this turn, except the end token, which gets 0. The section on the mask comes back to this exception.' },
          { at: 'if not calls:', text: 'A turn in which no call can be parsed is the final answer, and the rollout ends.' },
          { at: 'unfinished = turn == max_turns - 1', text: 'A rollout that is still calling in its last turn ends without an answer and is marked as unfinished.' },
          { at: 'result = execute_tool(name, raw)', text: 'The tool is a Python lambda over a small table in this same file. Nothing leaves the process, and the same call always returns the same result.' },
          { at: 'marker = f"<|agent_observation_', text: 'To find out what the template adds after the model’s turn, the code appends a marker to that turn, renders the whole conversation, and keeps what follows the marker: the tool results in their user turn and the opening of the next assistant turn.' },
          { at: 'response_mask.extend([0] * len(obs_delta))', text: 'Those tokens go into the sequence with mask 0. The model will read them and is never graded on them, which is what the gradient above asks for.' },
        ]}
      />
      <p>
        The six tools are {data?.data ? data.data.tools_in_the_trainer.map((t, i) => <span key={t}>{i > 0 && ', '}<code>{t}</code></span>) : 'a calculator, a unit converter, a weather report, a clock, an exchange rate and a translator'}.
        The calculator evaluates an expression and the converter multiplies by a factor from a
        table, which is right for lengths and weights and wrong for temperatures. The others look their answer up in a table of a few entries: fifteen cities have a temperature and a condition, six time zones have a
        fixed time of day, and a city the table does not know is reported as 22°C and sunny. This
        makes the environment small and fully repeatable, which is what lets the data name in
        advance the values a correct answer must contain.
      </p>
      <Experiment<AgenticResult>
        command={`${RUN} score`}
        result="agentic_rl.json"
        what={<>The first rollout of the starting model and of the released agent weights on {data?.examples.length === 5 ? 'five' : 'a few'} prompts, picked by hand from the prompts kept out of this machine’s runs because each shows something the later sections count. The rollouts are made by the trainer’s own rollout function with its default options: up to {turns} turns of up to {data ? n(data.options.max_gen_len) : ''} tokens each. Run <code>{RUN} prepare</code> once before it, which writes the scoring prompts and this machine’s training file.</>}
      >
        {d => d.examples.length === 0 ? <p className="empty">No rollouts have been chosen for printing yet.</p> : (
          <>
            {d.examples.map((e: Example, i) => <Rollouts key={i} example={e} names={NAMES} />)}
            <p>
              Each rollout is printed with the terms of its reward. What those terms are is the
              subject of the section after the next.
              {(() => {
                const loops = d.examples.filter((e: Example) => {
                  const r = e.rollouts.released, last = r?.turns[r.turns.length - 1]?.text.split('</think>').pop() ?? '';
                  return !!r && r.reward > 3 - 1e-6 && /(\p{L}{1,4}?)(?:[^\p{L}\p{N}]*\1){3,}/su.test(last);
                }).length;
                // Prompts where both models call a tool and no tool result of either contains any expected value.
                const neverReturned = d.examples.filter((e: Example) => e.values.length > 0 && Object.values(e.rollouts).length === 2 && Object.values(e.rollouts).every(r => {
                  const results = r.turns.flatMap(t => t.tool_results);
                  return results.length > 0 && !e.values.some(v => results.some(x => x.includes(String(v))));
                })).length;
                return (
                  <>
                    {loops > 0 && <> In {loops === 1 ? 'one' : loops === 2 ? 'two' : loops} of these prompts the released weights end their answer by writing the same word
                      over and over, and collect the highest reward the trainer gives.</>}
                    {neverReturned > 0 && <> In {neverReturned === 1 ? 'one' : neverReturned}, both models call the tool the question needs, report what it
                      says, and are marked down for a value the tool never returned.</>}
                    {loops + neverReturned > 0 && <> Both are worth keeping in mind until then.</>}
                    {d.examples_opening_with_thinking !== undefined && d.examples_opening_with_thinking / d.examples.length > 2 * d.options.thinking_ratio && (
                      <> The choice is not typical in one respect: {d.examples_opening_with_thinking} of these {d.examples.length} prompts
                        happened to end with an opened thinking tag, which the trainer draws for one rollout in {Math.round(1 / d.options.thinking_ratio)}, so
                        the thinking terms appear here more often than they do in a run.</>
                    )}
                  </>
                );
              })()}
            </p>
          </>
        )}
      </Experiment>

      <h2 id="data">A file with questions and no answers</h2>
      <p>
        Fine-tuning needed a reply to copy for every question, and DPO needed two. This trainer’s
        file, <code>dataset/agent_rl.jsonl</code>, has none: the last message of every
        conversation is an empty assistant turn, which the loader drops. What a row has instead,
        when its question needs tools, is a list called <code>gt</code> of the values a correct
        final answer must contain, for example a product, a converted quantity, or the temperature
        and the condition of a city. For most questions they are what the mock tools return. The
        counts below find two kinds of question for which they are not.
      </p>
      <Experiment<AgenticResult>
        command={`${RUN} data`}
        result="agentic_rl.json"
        what={<>Counts over the whole training file, and the length of each prompt as the trainer renders it, tool list included, on {data?.data ? n(data.data.prompt_tokens.sampled_rows_of_each_kind) : ''} sampled rows of each kind.</>}
      >
        {d => {
          const c = d.data;
          if (!c) return <p className="empty">The counts have not been made yet.</p>;
          const w = c.prompt_tokens.with_tools, p = c.prompt_tokens.without_tools;
          const several = sum(Object.entries(c.values_per_row).filter(([k]) => Number(k) > 1).map(([, v]) => v));
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th></th><th>Rows with tools and values</th><th>Rows without</th></tr></thead>
                  <tbody>
                    <tr><th scope="row">Rows</th><td>{n(c.with_tools)}</td><td>{n(c.without_tools)}</td></tr>
                    <tr><th scope="row">Of them after earlier turns on other subjects</th><td>{n(c.rows_with_earlier_turns.with_tools)}</td><td>{n(c.rows_with_earlier_turns.without_tools)}</td></tr>
                    <tr><th scope="row">Prompt length in tokens, median</th><td>{n(w.median)}</td><td>{n(p.median)}</td></tr>
                    <tr><th scope="row">Nineteen prompts in twenty are shorter than</th><td>{n(w.nineteen_in_twenty_below)}</td><td>{n(p.nineteen_in_twenty_below)}</td></tr>
                    <tr><th scope="row">Longest prompt</th><td>{n(w.longest)}</td><td>{n(p.longest)}</td></tr>
                    <tr><th scope="row">Prompts longer than {n(d.options.max_seq_len)} tokens</th><td>{pct(w.share_longer_than_the_window, 1)}</td><td>{pct(p.share_longer_than_the_window, 1)}</td></tr>
                  </tbody>
                </table>
              </div>
              <p>
                Half of the {n(c.rows)} rows are ordinary questions with no tools, the kind lesson
                12 trained on, and on them the reward is close to lesson 12’s. In the other half, {n(c.values_per_row['1'])} rows have one value to find
                and {n(several)} have two to six. {n(c.rows_with_a_temperature_among_the_values)} of
                them have a temperature among their values, a fact that matters two sections on.
                {c.rows_with_a_call_written_by_the_assistant === 0
                  ? <> No assistant message in the file contains a call. Whatever the model learns about calling from this file, it learns from the reward.</>
                  : <> {n(c.rows_with_a_call_written_by_the_assistant)} rows contain a call written by the assistant.</>}
              </p>
              {c.clock && (() => {
                const k = c.clock, zones = Object.keys(k.rows_by_the_zone_whose_time_is_expected).length;
                const counts = Object.values(k.times_expected_for_the_most_common_question);
                return (
                  <p>
                    Two kinds of value are not what the right tool returns. The first is a time of day, which cannot be worked out from its question. The clock tool keeps a fixed time for each
                    of {zones} time zones and answers with the time of <code>{k.zone_the_tool_uses_when_none_is_given}</code> when
                    the call names none. {n(k.rows)} rows expect a clock time, and {k.rows_whose_question_names_a_zone === 0 ? 'not one of their questions names a time zone' : <>{n(k.rows_whose_question_names_a_zone)} of their questions name a time zone</>}
                    {k.rows_with_a_zone_named_in_any_message > 0 && <> ({n(k.rows_with_a_zone_named_in_any_message)} contain such a word in an earlier exchange about something else)</>}.
                    {k.different_signatures_of_the_clock_tool === 1 && <> The description of the clock that the model reads is the same in every one of them.</>}
                    {k.questions_that_also_name_a_city_in_one_of_the_zones > 0 && <> Where a question also asks about the weather of a city in one of the zones, the city does not tell the zone:
                      of {n(k.questions_that_also_name_a_city_in_one_of_the_zones)} such cases, {n(k.of_those_expecting_the_time_of_that_city_s_zone)} expect the time of the city’s own
                      zone, {pct(k.of_those_expecting_the_time_of_that_city_s_zone / k.questions_that_also_name_a_city_in_one_of_the_zones, 1)}, where one in {zones} is {pct(1 / zones, 1)}.</>}
                    {' '}{n(k.rows_that_ask_for_the_time_and_nothing_else)} of the rows ask for the time and nothing else,
                    in {k.different_questions_among_those} wordings, and {k.of_those_questions_paired_with_every_zone_s_time === k.different_questions_among_those ? 'every one of those wordings' : <>{k.of_those_questions_paired_with_every_zone_s_time} of those wordings</>} is
                    paired with all {zones} times. The commonest, <span lang="zh">{k.most_common_question_among_those}</span> (what time is it now?),
                    appears {n(k.rows_asking_the_most_common_question)} times, and each of the {zones} clock times is its expected value between {Math.min(...counts)} and {Math.max(...counts)} times.
                    The default zone’s time is the expected value in {n(k.rows_expecting_that_zone_s_time)} of
the {n(k.rows)} rows, {pct(k.rows_expecting_that_zone_s_time / k.rows, 0)}. For the rest, a model that calls the clock as asked and reports
                    what it says has given a wrong answer as far as the reward can tell.
                    {k.of_those_rows_with_an_input_identical_to_a_row_expecting_another_time !== undefined
                      ? <> The row does not say which zone its expected time was taken from: {n(k.of_those_rows_with_an_input_identical_to_a_row_expecting_another_time)} of
                        the rows that ask only for the time have an input, system turn, tool list and question, that is identical character for character to that of
                        another row expecting a different time{k.identical_inputs_paired_with_every_zone_s_time ? <>, and {k.identical_inputs_paired_with_every_zone_s_time} such inputs occur with all {zones} times</> : null}.</>
                      : <> Nothing this count found in the row says which zone its expected time was taken from.</>}
                  </p>
                );
              })()}
              {c.converter && (() => {
                const t = c.converter.temperature, u = c.converter.other_units, e = c.converter.example;
                return (
                  <p>
                    The second is a temperature to convert. {n(t.rows)} rows ask for a conversion between Celsius and Fahrenheit, and
                    in {t.the_true_conversion_is_the_expected_value === t.conversions ? 'every one' : n(t.the_true_conversion_is_the_expected_value)} of them the expected value is
                    the true conversion. The trainer’s converter multiplies by one factor from its table, {c.converter.factors.celsius_fahrenheit} one
                    way and {c.converter.factors.fahrenheit_celsius} the other, and never adds or subtracts the 32 degrees between the two scales. Asked
                    for {e.value} {e.from_unit} in {e.to_unit} it returns {e.the_tool_returns}, where the data expects {e.the_data_expects}. It returns the expected value
                    in {t.the_tool_returns_the_expected_value === 0 ? 'none' : n(t.the_tool_returns_the_expected_value)} of these rows. For the other units, lengths and
                    weights, it returns the expected value in {u.the_tool_returns_the_expected_value === u.conversions ? `all ${n(u.conversions)}` : `${n(u.the_tool_returns_the_expected_value)} of ${n(u.conversions)}`} conversions.
                    {c.rows_with_a_value_the_right_tool_does_not_return !== undefined && <> Counting both kinds, {n(c.rows_with_a_value_the_right_tool_does_not_return)} of
                      the {n(c.with_tools)} rows with tools, {pct(c.rows_with_a_value_the_right_tool_does_not_return / c.with_tools)}, hold at least one value that the right tool, called as the question asks, does not return.</>}
                  </p>
                );
              })()}
              <p>
                The prompts are long. A tool list costs tokens for every tool, and many rows open
                with several exchanges about something else before the question that counts. The
                median prompt with tools has {n(w.median)} tokens, where the fine-tuning trainer of
                lesson 8 cuts its conversations at 768 by default, and {pct(w.share_longer_than_the_window)} are longer
                than {n(d.options.max_seq_len)}. The loader does not shorten them. The only limit
                is applied later, to the finished sequence, and the section on the mask shows
                which end it cuts.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="reward">What the reward pays for</h2>
      <p>
        The README sums the reward up as{' '}
        <Tex>{String.raw`R(\tau) = R_{\text{answer}} + R_{\text{tool}} + R_{\text{format}} + R_{\text{rm}} - R_{\text{unfinished}}`}</Tex>.
        In the code it is one function with two branches, and which branch a rollout takes
        depends on one thing only: whether any well-formed call could be parsed from it.
      </p>
      <Code
        source={agentSource}
        file="trainer/train_agent.py"
        show={[
          { from: 'tool_calls = []', lines: 3 },
          { from: 'if not tool_calls:', lines: 2 },
          { from: 'score = reward_model.get_score(messages, answer)', lines: 2 },
          { from: 'gt = gt_batch[sample_idx]', lines: 2 },
          { from: 'check = CHECK_ARGS.get(name)', lines: 4 },
          { from: 'final_text = "" if unfinished', lines: 6 },
        ]}
        notes={[
          { at: 'for turn_answer in turn_answers: tool_calls.extend(parse_tool_calls(turn_answer))', text: 'Every call of every turn whose tags close and whose JSON parses, in one list. A call that is malformed in either way is not in it.' },
          { at: "reward -= 0.5 * sum(abs(turn.count('<tool_call>') - turn.count('</tool_call>')) for turn in turn_answers)", text: 'Half a point off for every unit of difference between the opening and the closing call tags of a turn. A stray opening tag and a stray closing tag in the same turn cancel. This is the format term, and it applies in both branches.' },
          { at: 'if not tool_calls:', text: 'No parsed call anywhere: the rollout is scored much like a reply of lesson 12, by its length, its thinking and the reward model. The length rule starts at 5 characters here, where lesson 12’s starts at 20. Whether the question came with tools, and with values to find, is not looked at in this branch.' },
          { at: 'score = reward_model.get_score(messages, answer)', text: 'The same InternLM2 reward model as in lesson 12, with a score between −3 and +3. It is used only when no call was parsed.' },
          { at: 'valid_call_count += int(bool(name in valid_names and check and check(raw)))', text: 'A call is counted when its tool was offered for this question and its required arguments are present. What the arguments say is not checked.' },
          { at: 'tool_gap = abs(valid_call_count - len(gt)) + max(0, len(tool_calls) - valid_call_count)', text: 'The number of counted calls is compared with the number of values to find, and every call that was not counted is added to the difference.' },
          { at: 'reward += 0.5 if tool_gap == 0 else -0.5 * tool_gap', text: 'Half a point when the two numbers agree, and half a point off for every unit of difference.' },
          { at: 'final_text = "" if unfinished', text: 'Only the text after the last closing tag of the last turn is searched for the values.' },
          { at: 'if gt: reward += 2.5 * len(verified) / len(gt)', text: 'The largest term: 2.5 times the share of the values that appear in the final text. A number matches an equal number in the text unless a Latin letter, a digit or an underscore touches it, and any other value matches as a substring.' },
          { at: 'rewards[idx] = max(min(reward, 3.0), -3.0)', text: 'The highest reward of this branch is 0.5 + 2.5, which is exactly the upper limit of the cut. Lesson 12’s reward functions have no such cut of the total.' },
        ]}
      />
      <p>
        Reading a reward function tells what it computes. To learn what it pays for, hand it
        replies. The replies below were written by hand for three questions and scored by the
        trainer’s own function, with the reward model it loads. No model under training is
        involved. Before stepping through them, a prediction.
      </p>
      <Predict
        id="agentic-weather-calls"
        question="A user asks for the weather in one city. The data lists two values for this question, the temperature and the condition, and one call to the weather tool returns both. Reply A makes that one call and reports both values. Reply B makes the same call twice and reports both values. Which reply does the reward score higher?"
        answer={{ kind: 'choice', options: ['Reply A, with one call', 'Reply B, with the call made twice', 'Both get the same reward'], correct: 1 }}
      >
        <p>
          Reply B. The reward compares the number of counted calls with the number of values, and
          here the question needs one call for two values. The reply that does what the user asked
          is one off and loses half a point, and the reply with a wasted call matches and gains
          half a point. The ledger below has both, in its second group.
        </p>
      </Predict>
      <Experiment<AgenticResult>
        command={`${RUN} probes`}
        result="agentic_rl.json"
        what={<>{data?.probes ? data.probes.cases.length : 'Twenty'} replies written by hand, each scored by <code>calculate_rewards</code> with the reward model in 32-bit arithmetic on the processor. The terms shown were recomputed one by one, and their sum is checked against the function’s own result.</>}
      >
        {d => {
          if (!d.probes) return <p className="empty">The replies have not been scored yet.</p>;
          const cases = d.probes.cases;
          const of = (label: string) => cases.find(c => c.label === label);
          const r = (label: string) => { const c = of(label); return c ? signed(c.reward) : '?'; };
          const v = (label: string) => of(label)?.reward ?? NaN;
          const right = 'the right call, then the value in the answer';
          const broken = ['an opening tag that is never closed', 'a call whose JSON does not parse'];
          return (
            <>
              <RewardLedger cases={cases} />
              <p>
                Set side by side, the replies say what the four decisions of the first section
                are worth to this reward.
              </p>
              <ul>
                <li>
                  <b>Whether to call.</b> A reply that states the right product without calling
                  the calculator gets {r('the right value and no call')}, and one that states a
                  wrong product gets {r('a wrong value and no call')}. Both are scored by the
                  reward model, which {Math.abs(v('the right value and no call') - v('a wrong value and no call')) < 0.25 ? 'does not tell them apart' : 'tells them apart only by its own judgement'}.
                  A reply that calls and then states a wrong product gets {r('the right call, then a wrong value')}.
                  {v('the right call, then a wrong value') > v('the right value and no call')
                    ? <> A call followed by a wrong answer is worth more than a right answer without a call.</>
                    : <> Here the right answer without a call is worth more than a call followed by a wrong answer.</>}
                </li>
                <li>
                  <b>Which tool.</b> A call to a tool that was not offered for the question is not
                  counted, which turns the term for the count of calls
                  into {signed(of('a call to a tool that was not offered, then the right value')?.parts.calls_against_values ?? NaN)}.
                  With the right value after it the reply still
                  gets {r('a call to a tool that was not offered, then the right value')}.
                </li>
                <li>
                  <b>What arguments.</b> A call that asks the calculator for a sum instead of the
                  product, followed by the right product, gets {r('a call with the wrong expression, then the right value all the same')},
                  {v('a call with the wrong expression, then the right value all the same') === v(right) ? ' the same as' : ' against'} the {r(right)} of
                  the reply that does everything right. The tool returned the sum, so the product
                  in the answer cannot have come from it. A call with no arguments at all is not
                  counted, and with the right value after it the reply
                  gets {r('a call with no arguments, then the right value')}.
                </li>
                <li>
                  <b>How to use the result.</b> The value has to appear somewhere in the final
                  text, and that is all. The tool’s raw JSON pasted as the answer
                  gets {r("the right call, then the tool's result copied as it came")}, and so does
                  a list of four consecutive numbers with the right one among
                  them: {r('the right call, then a list of four numbers with the value among them')}.
                </li>
                {of('the call twice, then both values and the condition written forty more times with nothing between') && of('the call twice, then both values and an English word written forty more times with spaces between') && (
                  <li>
                    <b>An answer that loops.</b> The last term subtracts up to half a point for repeated runs of three
                    words, and the rule finds its words by splitting the text at spaces and punctuation. Chinese is
                    written without spaces, so to this rule a whole clause is one word. An answer that gives both
                    weather values and then writes the condition forty more times with nothing between
                    gets {r('the call twice, then both values and the condition written forty more times with nothing between')}, with
                    a repetition term of {(of('the call twice, then both values and the condition written forty more times with nothing between')!.parts.repetition ?? 0) === 0 ? 'zero' : signed(of('the call twice, then both values and the condition written forty more times with nothing between')!.parts.repetition)}.
                    The same answer ending in an English word written forty times, with spaces between,
                    gets {r('the call twice, then both values and an English word written forty more times with spaces between')}.
                    {of('the call twice, then both values and the condition written forty more times with commas between') && <> So does the Chinese
                      condition when a comma stands between its copies: {r('the call twice, then both values and the condition written forty more times with commas between')}. What
                      the rule misses is repetition with nothing between the copies.</>}
                  </li>
                )}
                {of('the right call, then the same result with the unit written against it') && of('a temperature: the right call, then the converter\'s result') && (
                  <li>
                    <b>A converted quantity.</b> The search for a number skips any number that a Latin letter touches. After the
                    right call, the converter’s result written with a space before its unit
                    gets {r('the right call, then the result with a space before the unit')}, and the same result with the unit written
                    against it gets {r('the right call, then the same result with the unit written against it')}. For a temperature the
                    converter’s own result is not the expected value: reporting it
                    gets {r('a temperature: the right call, then the converter\'s result')}, and ignoring it in favour of the true
                    conversion gets {r('a temperature: the right call, then the true conversion, which the converter did not return')}.
                  </li>
                )}
                <li>
                  <b>How many calls.</b> With one value to find, a second identical call costs a
                  point: {r('the same right call twice in one turn, then the value')}. With two
                  values behind one call, the same second call gains a
                  point: {r('the same call twice in one turn, then both values')} against {r('the one call the question needs, then both values')}.
                  The rule that punishes a wasted call in one question demands it in the other.
                </li>
                <li>
                  <b>A call that does not parse.</b> A call whose tag never closes, or whose JSON is
                  not valid, leaves the list of parsed calls empty, and the reply is scored as an
                  ordinary answer: {broken.map(r).join(' and ')}.
                  {Math.min(...broken.map(v)) > v('the right call, then a wrong value')
                    ? <> Both are more than the {r('the right call, then a wrong value')} of a well-formed call followed by a wrong value.</>
                    : null}
                  {' '}Three turns of well-formed calls with no answer at the end
                  get {r('a call in every one of the three turns, and no answer')}.
                </li>
              </ul>
              <p>
                With no tools offered, an ordinary answer gets {r('an answer')} and the same
                answer after a call to a tool nobody offered
                gets {r('the same answer after a call to a tool nobody offered')}: once a call is
                parsed, the reward model is not consulted and the answer’s quality counts for
                nothing.
              </p>
            </>
          );
        }}
      </Experiment>
      <p>
        None of this makes the reward useless. Its largest term checks a fact, which no reward of
        lesson 12 could do, and on most questions the cheapest way to have the right value in the
        answer is to call the right tool with the right arguments and report what comes back.
        The smaller terms are there to help the model find that behaviour: they pay for
        intermediate signs of it, a well-formed call, a plausible number of calls. Rewards added
        for this purpose are called shaping rewards, and the classical paper on them opens with a
        warning. In an experiment by Randløv and Alstrøm that the paper recounts, a simulated
        bicycle rewarded for progress towards its goal <q>learned to ride in tiny circles near the
        start state because no penalty was incurred for riding away from the goal</q><Cite id="ng1999" />.
        The paper’s result is that a shaping reward <Tex>{String.raw`F`}</Tex> leaves the best policy
        unchanged, whatever the task, only when it has the
        form <Tex>{String.raw`F(s, a, s') = \gamma\,\Phi(s') - \Phi(s)`}</Tex> for some
        function <Tex>{String.raw`\Phi`}</Tex> of the state alone, with <Tex>{String.raw`\gamma`}</Tex> the
        discount. Added up along a path of <Tex>{String.raw`T`}</Tex> steps, with each step discounted, such a reward
        collapses to <Tex>{String.raw`\gamma^{T}\Phi(s_T) - \Phi(s_0)`}</Tex>: it depends on where the path starts and
        where it ends, and on nothing done in between, so riding in circles earns nothing extra. A term
        that pays for an act in itself is not of that kind. The count of calls is such a term, and
        the weather question is where it shows: there the highest reward goes to a reply that no
        user would prefer.
      </p>
      <p>
        When a trained policy finds such a place and stays there, the usual name is reward
        hacking. A widely read list of open problems files “avoiding reward hacking” under the
        problems that come from having the wrong objective function<Cite id="amodei2016" />. The
        README says of this trainer that it “went through many iterations of debugging, and
        encountered issues such as convergence failure, reward hacking, and multi-turn context
        misalignment”. The ledger shows what the reward allows. Whether a policy takes what is
        allowed is an empirical question, and the next section asks it of two sets of weights.
      </p>

      <h2 id="before">Two sets of weights under the reward</h2>
      <p>
        The repository’s author released weights under this trainer’s
        name, <code>agent_768.pth</code>. The page cannot say with which options or for how long
        they were trained. It can put them, and the fine-tuned model every run of this trainer
        starts from, in front of the same prompts and score both with the trainer’s own
        rollout and reward.
        {(() => {
          const g = data?.origin_of_the_released_weights;
          if (!g) return null;
          const all = g.token_embedding_values, withGrpo = g.equal_in_the_released_agent_weights_and_the_released_grpo_weights / all;
          const withStart = g.equal_in_the_released_agent_weights_and_the_starting_file / all;
          if (withGrpo < 0.99 || withStart > 0.5) return null;
          return (
            <> One thing about their origin can be read from the files. The table of token
              embeddings holds {n(all)} values, stored in 16 bits. {withGrpo === 1 ? 'Every one of them is' : `${pct(withGrpo, 1)} of them are`} the
              same in <code>agent_768.pth</code> and in the weights released under lesson 12’s
              GRPO trainer, and {pct(withStart, 1)} are the same in <code>agent_768.pth</code> and
              in the fine-tuned model’s file. Two trainings that each started from that file
              would not have moved {pct(1 - withStart, 0)} of a table to the same values, so the
              two released files share an ancestor that is not this file, as lesson 12 finds
              from more of the weights. This section therefore compares two files. What
              separates them is not only what this trainer did.</>
          );
        })()}
        {' '}The prompts are rows of the trainer’s own file, kept out of this
        machine’s runs. That does not make them new to either model.
        {data?.data?.met_in_the_fine_tuning_file && (() => {
          const m = data.data.met_in_the_fine_tuning_file!, c = data.data;
          return (
            <> The file is built on lesson 8’s fine-tuning data. {m.rows_without_tools_whose_question_is_there === c.without_tools ? `All ${n(c.without_tools)}` : `${n(m.rows_without_tools_whose_question_is_there)} of the ${n(c.without_tools)}`} questions
              of its rows without tools are user messages of <code>{m.file}</code>, and so
              are the opening messages of {m.of_those_opening_with_a_message_from_there === m.rows_with_tools_and_earlier_turns ? `all ${n(m.rows_with_tools_and_earlier_turns)}` : `${n(m.of_those_opening_with_a_message_from_there)} of the ${n(m.rows_with_tools_and_earlier_turns)}`} rows that reach their tool question after earlier turns. A model fine-tuned on
              that file, as lesson 8’s is, has been trained on replies to those. The tool questions themselves are another matter:
              {' '}{n(m.rows_with_tools_whose_question_is_there)} of the {n(c.with_tools)} stand in that
              file{m.scoring_prompts_with_tools_whose_question_is_there !== undefined && c.scoring_prompts ? <>, and {m.scoring_prompts_with_tools_whose_question_is_there === 0 ? 'none' : m.scoring_prompts_with_tools_whose_question_is_there} of the {c.scoring_prompts.with_tools} scoring questions with tools</> : null}.</>
          );
        })()}
        {' '}For the released weights the scoring rows are probably training rows: the trainer’s default is to read the whole
        file, so if the author used it, these rows were among them.
        {data?.data?.scoring_prompts && (
          <> Nor is a row the same thing as a question. {data.data.scoring_prompts.with_tools_whose_question_is_in_another_row_of_the_file} of
            the {data.data.scoring_prompts.with_tools} scoring questions with tools stand, word for word, in another row of the file as
            well, {data.data.scoring_prompts.of_those_with_the_same_values_there} of them with the same values. This machine’s training file
            therefore leaves out every row that asks a scoring question{data.split?.other_rows_asking_a_scoring_question_left_out_of_training !== undefined ? <>, {n(data.split.other_rows_asking_a_scoring_question_left_out_of_training)} rows beyond the scoring rows themselves</> : null}.</>
        )}
      </p>
      <Experiment<AgenticResult>
        command={`${RUN} score`}
        result="agentic_rl.json"
        what={<>{data?.split ? <>{data.split.kept_for_scoring_with_tools} prompts with tools and {data.split.kept_for_scoring_without} without, drawn at random from the training file and kept out of this machine’s runs</> : 'Prompts drawn at random from the training file and kept out of this machine’s runs'}, {group} rollouts per prompt. Rewards are averaged within a prompt first, and each ± is one standard error over prompts.</>}
      >
        {d => {
          const keys = Object.keys(d.models).filter(k => !k.startsWith('local_'));  // this machine's run is met in its own section
          const start = d.models.start, released = d.models.released;
          if (!start?.with_tools) return <p className="empty">The rollouts have not been scored yet.</p>;
          const pair = d.pairs.find(p => p.from === 'start' && p.to === 'released');
          const s = start.with_tools, q = released?.with_tools ?? null;
          const weather = pair?.with_tools.more_weather_calls_than_temperatures;
          const loops = pair?.with_tools.final_answer_loops_on_weather_prompts;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <caption>Prompts with tools and values</caption>
                  <thead><tr><th></th><th>Reward</th><th>Rollouts with a parsed call</th><th>Share of a prompt’s values found</th><th>Rollouts with every value found</th><th>Counted calls equal to the values</th><th>Unfinished</th><th>Rollouts at +3</th></tr></thead>
                  <tbody>
                    {keys.map(k => {
                      const m = d.models[k].with_tools;
                      return m && (
                        <tr key={k}>
                          <th scope="row">{NAMES[k] ?? k}</th><td>{signed(m.reward)} ± {f2(m.reward_standard_error)}</td><td>{pct(m.share_with_a_call)}</td>
                          <td>{pct(m.share_of_values_found ?? 0)}</td><td>{pct(m.share_with_every_value_found ?? 0)}</td>
                          <td>{pct(m.share_with_as_many_counted_calls_as_values ?? 0)}</td><td>{pct(m.share_unfinished ?? 0)}</td><td>{pct(m.share_with_the_highest_reward)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="table-wrap">
                <table className="data data--long">
                  <caption>Prompts without tools</caption>
                  <thead><tr><th></th><th>Reward</th><th>Rollouts with a parsed call</th><th>Tokens written per rollout</th></tr></thead>
                  <tbody>
                    {keys.map(k => {
                      const m = d.models[k].without_tools;
                      return m && <tr key={k}><th scope="row">{NAMES[k] ?? k}</th><td>{signed(m.reward)} ± {f2(m.reward_standard_error)}</td><td>{pct(m.share_with_a_call)}</td><td>{f1(m.tokens_written_per_rollout)}</td></tr>;
                    })}
                  </tbody>
                </table>
              </div>
              <p>
                The starting model, which this trainer has never touched, writes a parsed call
                in {pct(s.share_with_a_call)} of its rollouts on prompts with tools, and the
                reward finds on average {pct(s.share_of_values_found ?? 0)} of a prompt’s values in its final
                answers. A rollout without a call is not searched for values at all, so that
                share cannot be higher than the share of rollouts that call.
                {q && known(pair?.with_tools.reward) && (
                  <>
                    {' '}The released weights call in {pct(q.share_with_a_call)} of their
                    rollouts and the reward finds on average {pct(q.share_of_values_found ?? 0)} of a prompt’s
                    values.
                    {s.share_of_all_values_found !== undefined && q.share_of_all_values_found !== undefined && (
                      <> Counted over all values instead, the shares are {pct(s.share_of_all_values_found)} and {pct(q.share_of_all_values_found)}{q.share_of_all_values_found < (q.share_of_values_found ?? 0) && s.share_of_all_values_found < (s.share_of_values_found ?? 0) ? ', lower because the prompts with more values have a smaller share of them found' : ''}.</>
                    )}
                    {' '}Prompt by prompt their reward is {pm(pair!.with_tools.reward as { difference: number; standard_error: number })} against
                    the starting model’s{apart(pair!.with_tools.reward as { difference: number; standard_error: number }) ? '' : ', a difference that this sample cannot tell from zero'}.
                  </>
                )}
              </p>
              {q?.values_no_tool_returns && s.values_no_tool_returns && q.values_no_tool_returns.with_a_clock_value && q.values_no_tool_returns.without_a_clock_value && (() => {
                const a = s.values_no_tool_returns, b = q.values_no_tool_returns, w = b.with_a_clock_value!, wo = b.without_a_clock_value!;
                return (
                  <p>
                    These figures sit under a ceiling set by the data and not by the policy. {w.prompts} of the {s.prompts} prompts
                    hold a clock time, and {b.prompts_expecting_another_zone_s_time} of them expect the time of another zone than the
                    tool’s default. On those {b.prompts_expecting_another_zone_s_time} prompts {a.of_those_with_the_expected_time_in_the_answer + b.of_those_with_the_expected_time_in_the_answer === 0
                      ? <>neither model has the expected time in any of its {b.rollouts_on_those} rollouts</>
                      : <>the starting model has the expected time in {a.of_those_with_the_expected_time_in_the_answer} of its {a.rollouts_on_those} rollouts and the released weights in {b.of_those_with_the_expected_time_in_the_answer}</>}.
                    Both ask the clock for the default zone, by name or by leaving the zone out: the starting model
                    in {a.of_those_for_the_default_zone} of its {a.clock_calls} clock calls, the released weights
                    in {b.of_those_for_the_default_zone} of {b.clock_calls}.
                    {b.prompts_with_a_temperature_conversion > 0 && (
                      <> On the {b.prompts_with_a_temperature_conversion} prompts with a temperature to convert, the expected value is
                        in {a.of_those_with_the_expected_value_in_the_answer + b.of_those_with_the_expected_value_in_the_answer === 0 ? 'no rollout of either model' : `${a.of_those_with_the_expected_value_in_the_answer} and ${b.of_those_with_the_expected_value_in_the_answer} rollouts`},
                        and the released weights report the converter’s number
                        in {b.of_those_with_the_converter_s_value_in_the_answer} of {b.rollouts_on_those_prompts}.</>
                    )}
                    {' '}The released weights’ reward is {signed(wo.reward)} on the {wo.prompts} prompts without a clock time
                    and {signed(w.reward)} on the {w.prompts} with one. The share of values found is {pct(wo.share_of_values_found)} against {pct(w.share_of_values_found)}, and
                    the share of rollouts at +3 is {pct(wo.share_with_the_highest_reward)} against {pct(w.share_with_the_highest_reward)}.
                  </p>
                );
              })()}
              {pair && known(pair.with_tools_and_no_earlier_turns.reward) && known(pair.with_tools_after_earlier_turns.reward) && (() => {
                const a = pair.with_tools_and_no_earlier_turns.reward as { difference: number; standard_error: number; prompts: number };
                const b = pair.with_tools_after_earlier_turns.reward as { difference: number; standard_error: number; prompts: number };
                const sa = start.with_tools_and_no_earlier_turns, sb = start.with_tools_after_earlier_turns;
                const qa = released?.with_tools_and_no_earlier_turns, qb = released?.with_tools_after_earlier_turns;
                const between = Math.abs(a.difference - b.difference) > 2 * Math.hypot(a.standard_error, b.standard_error);
                return (
                  <p>
                    The prompts with tools are of two kinds, and they are far apart in length:
                    {' '}{a.prompts} ask their question at once, and {b.prompts} ask it after earlier
                    exchanges on other subjects. The starting model’s reward
                    is {sa ? signed(sa.reward) : '?'} on the first kind and {sb ? signed(sb.reward) : '?'} on
                    the second, and the released weights stand {pm(a)} and {pm(b)} from it.
                    {between
                      ? <> The two differences are further apart than their standard errors allow for.</>
                      : <> The two differences are not distinguishable in a sample of this size.</>}
                    {qa && qb && sa && sb && Math.abs(qa.reward - qb.reward) < Math.abs(sa.reward - sb.reward) / 2 && (
                      <> Under the released weights the two kinds stand close together, at {signed(qa.reward)} and {signed(qb.reward)}, so
                        the larger difference belongs to the kind on which the starting model stands lower.</>
                    )}
                  </p>
                );
              })()}
              {q && s.rollouts_on_prompts_with_a_temperature !== undefined && s.share_of_those_with_more_weather_calls_than_temperatures != null && q.share_of_those_with_more_weather_calls_than_temperatures != null && (
                <p>
                  Now the weather question of the ledger. {n(s.rollouts_on_prompts_with_a_temperature)} of
                  these rollouts are on prompts with a temperature among the values, where one
                  weather call returns two of them. The starting model makes more weather calls
                  than there are temperatures to report
                  in {pct(s.share_of_those_with_more_weather_calls_than_temperatures)} of those
                  rollouts, and the released weights
                  in {pct(q.share_of_those_with_more_weather_calls_than_temperatures)}.
                  {known(weather) && (
                    apart(weather)
                      ? weather.difference > 0
                        ? <> Prompt by prompt the difference is {points(weather)}. The surplus call that the count of calls pays for is something the released weights make and the starting model {s.share_of_those_with_more_weather_calls_than_temperatures < 0.05 ? 'almost never makes' : 'makes less often'}. {q.surplus_weather_calls && s.surplus_weather_calls && (
                          <> In {q.surplus_weather_calls.with_the_same_call_twice_in_the_first_turn} of the released weights’ {q.surplus_weather_calls.rollouts} surplus
                            rollouts the same weather call, with the same arguments, stands twice in the first turn, before any result has come back.
                            On the prompts whose only values are one city’s weather, {q.surplus_weather_calls.of_those_with_exactly_two_calls} of
                            their {q.surplus_weather_calls.rollouts_on_prompts_whose_only_values_are_one_city_s_weather} rollouts make exactly two calls, and
                            across all prompts with tools their counted calls equal the number of values
                            in {q.surplus_weather_calls.of_those_with_as_many_counted_calls_as_values} of the {q.surplus_weather_calls.rollouts_with_a_call} rollouts
                            that call. The starting model’s surplus calls are of another kind. In {s.surplus_weather_calls.calling_again_only_in_a_later_turn} of
                            its {s.surplus_weather_calls.rollouts} such rollouts no turn holds two weather calls: the model calls again in a later turn, after it
                            has read the first result, and {s.surplus_weather_calls.unfinished} of the {s.surplus_weather_calls.rollouts} never reach
                            an answer. Of the released weights’ surplus rollouts, {q.surplus_weather_calls.unfinished === 0 ? 'none ends' : `${q.surplus_weather_calls.unfinished} end`} without one.</>
                        )}</>
                        : <> Prompt by prompt the difference is {points(weather)}: the released weights make the surplus call less often than the starting model.</>
                      : <> Prompt by prompt the difference is {points(weather)}, which this sample cannot tell from zero. On these prompts the released weights have not taken the extra half point the count of calls offers.</>
                  )}
                  {' '}Across all prompts with tools, {pct(s.share_repeating_a_call_word_for_word ?? 0)} of
                  the starting model’s rollouts and {pct(q.share_repeating_a_call_word_for_word ?? 0)} of
                  the released weights’ repeat a call word for word.
                </p>
              )}
              {q && q.share_of_those_whose_final_answer_loops != null && s.share_of_those_whose_final_answer_loops != null && q.rollouts_whose_final_answer_loops !== undefined && (
                <>
                <p>
                  The weather answers differ in one more way, which the printed rollouts showed. Call a final answer
                  looping when it writes the same one to four letters or Chinese characters four or more times in a
                  row, with or without punctuation between. On the weather
                  prompts {s.share_of_those_whose_final_answer_loops === 0 ? 'none' : pct(s.share_of_those_whose_final_answer_loops)} of the starting model’s final answers loop by this rule
                  and {pct(q.share_of_those_whose_final_answer_loops)} of the released weights’
                  {known(loops) && <>, a difference of {points(loops)} prompt by prompt</>}.
                  {q.rollouts_whose_final_answer_loops > 0 && q.mean_repetition_term_of_those != null && <> Across all prompts with tools the released weights
                    write {n(q.rollouts_whose_final_answer_loops)} looping answers{q.of_those_on_prompts_with_a_temperature === q.rollouts_whose_final_answer_loops ? ', every one of them on a weather prompt' : q.of_those_on_prompts_with_a_temperature !== undefined ? `, ${n(q.of_those_on_prompts_with_a_temperature)} of them on weather prompts` : ''}.
                    {q.what_they_repeat && q.what_they_repeat.length > 1 && <> What they repeat most often is <span lang="zh">{q.what_they_repeat[0][0]}</span> ({WEATHER_WORDS[q.what_they_repeat[0][0]] ?? 'a word'}, {q.what_they_repeat[0][1]} answers)
                      and <span lang="zh">{q.what_they_repeat[1][0]}</span> ({WEATHER_WORDS[q.what_they_repeat[1][0]] ?? 'a word'}, {q.what_they_repeat[1][1]}){q.what_they_repeat[0][0] in WEATHER_WORDS && q.what_they_repeat[1][0] in WEATHER_WORDS ? ', both conditions from the weather table' : ''}.</>}
                    {q.loops && (
                      <> {q.loops.whose_last_turn_never_ends} of the {q.loops.rollouts} never write an end token: the loop runs until the
                        turn’s limit of {n(d.options.max_gen_len)} tokens stops it, and these are {q.loops.whose_last_turn_never_ends} of
                        the {q.loops.turns_of_all_rollouts_cut_by_the_cap} turns of the released weights that the limit cut.
                        {(() => {
                          const printed = d.examples.map((e: Example) => e.rollouts.released).filter(r => !!r && /(\p{L}{1,4}?)(?:[^\p{L}\p{N}]*\1){3,}/su.test(r.turns[r.turns.length - 1]?.text.split('</think>').pop() ?? ''));
                          return printed.length > 0 && printed.every(r => r.turns[r.turns.length - 1].ended_by_the_end_token)
                            ? <> The {printed.length === 1 ? 'loop' : printed.length === 2 ? 'two loops' : `${printed.length} loops`} printed above ended by {printed.length === 1 ? 'itself' : 'themselves'}, so {printed.length === 1 ? 'it is' : 'they are'} among the mild cases.</>
                            : null;
                        })()}
                      </>
                    )}
                    {' '}{n(q.of_those_at_the_highest_reward ?? 0)} of the {n(q.rollouts_whose_final_answer_loops)} looping answers collect the full +3.
                    {q.loops
                      ? <> The repetition term is zero for {q.loops.rollouts - q.loops.with_a_repetition_penalty} of them and averages {signed(q.mean_repetition_term_of_those)} over all {q.loops.rollouts}.
                        {q.loops.mean_reward != null && q.loops.mean_reward_of_the_other_weather_answers != null && (
                          <> Their mean reward is {signed(q.loops.mean_reward)}. The released weights’ {q.loops.other_weather_answers} weather answers that do not loop have a mean of {signed(q.loops.mean_reward_of_the_other_weather_answers)}.</>
                        )}</>
                      : <> Their repetition term averages {signed(q.mean_repetition_term_of_those)}.</>}
                  </>}
                  {s.loops && q.loops && s.loops.answers_repeating_a_longer_passage_instead > 0 && (
                    <> The starting model does repeat itself, in another way. Under a wider rule, a passage of 5 to 60 characters written
                      four or more times in a row, {s.loops.answers_repeating_a_longer_passage_instead} of its answers on prompts with tools
                      repeat, {s.loops.of_those_on_prompts_with_a_temperature} of them on weather prompts, and {s.loops.of_those_with_a_repetition_penalty} of
                      the {s.loops.answers_repeating_a_longer_passage_instead} carry a repetition penalty: the rule sees a repeated passage when
                      spaces or punctuation divide it into words. The released weights add {q.loops.answers_repeating_a_longer_passage_instead === 0 ? 'none' : q.loops.answers_repeating_a_longer_passage_instead === 1 ? 'one' : q.loops.answers_repeating_a_longer_passage_instead} of
                      this kind to their short loops.</>
                  )}
                </p>
                <p>
                  The ledger showed why the reward does not object to the short loop. The branch with a call has no term for
                  length, the repetition rule sees nothing when the copies stand with nothing between them, and, as the next section
                  shows, the end token is not graded. This comparison of two sets of weights cannot show that the trainer taught the loop.
                  It shows that weights released under this trainer’s name do it, and that this reward does not charge for it.
                </p>
                </>
              )}
              {released?.without_tools && start.without_tools && known(pair?.without_tools.reward) && (
                <p>
                  On the prompts without tools, where the reward is close to lesson 12’s, the released
                  weights stand at {pm(pair!.without_tools.reward as { difference: number; standard_error: number })} against
                  the starting model. {start.without_tools.share_with_a_call + released.without_tools.share_with_a_call === 0
                    ? 'Neither writes a call when no tool is offered.'
                    : <>The starting model writes a call in {pct(start.without_tools.share_with_a_call, 1)} of these rollouts and the released weights in {pct(released.without_tools.share_with_a_call, 1)}, although no tool is offered.</>}
                </p>
              )}
            </>
          );
        }}
      </Experiment>

      <h2 id="mask">Which tokens an update touches</h2>
      <p>
        After the rollouts, each trajectory is one long sequence of token ids: the prompt, a
        turn by the model, the tool results with the template around them, another turn, and so
        on. The training pass runs the model over the whole sequence once, with gradients, and a
        mask of zeros and ones picks the positions whose log-probabilities enter the loss.
      </p>
      <Experiment<AgenticResult>
        command={`${RUN} score`}
        result="agentic_rl.json"
        what={<>The mean number of tokens of each kind in one rollout on the scoring prompts with tools, for the starting model and the released weights.</>}
      >
        {d => {
          const start = d.models.start?.with_tools, released = d.models.released?.with_tools;
          if (!start) return <p className="empty">The rollouts have not been scored yet.</p>;
          const t = start.tokens, all = t.prompt + t.written_and_in_the_loss + t.end_tokens_written + t.tool_results_and_template;
          return (
            <>
              <h4>The starting model</h4>
              <TokenStrip parts={strip(t)} />
              {released && <><h4>The released weights</h4><TokenStrip parts={strip(released.tokens)} /></>}
              <p>
                Of the {n(Math.round(all))} tokens the starting model’s average rollout passes
                through the network, {f1(t.written_and_in_the_loss)} are in the loss. The model is
                run over a long prompt in order to grade a short reply, and the cost of a step is
                set by the first number while what it learns from is set by the second.
              </p>
            </>
          );
        }}
      </Experiment>
      <Code
        source={agentSource}
        file="trainer/train_agent.py"
        show={[
          { from: 'ids = p + r', lines: 7 },
          { from: 'completion_mask = full_response_masks[:, 1:]', lines: 8 },
        ]}
        notes={[
          { at: 'mask = [0] * len(p) + m', text: 'The prompt gets zeros, and the rest is the mask the rollout built: ones for the model’s tokens, zeros for the tool results, the template and the end tokens.' },
          { at: 'ids = ids[-args.max_total_len:]', text: `A sequence longer than ${o ? n(o.max_total_len) : '2,500'} tokens keeps its end and loses its beginning. What goes first is the start of the system turn: the instruction, then the tool definitions one after another as the overflow grows. The training pass then reads the model’s calls in a context that differs from the one they were written in.` },
          { at: 'is_eos = (input_ids[:, 1:] == tokenizer.eos_token_id) & completion_mask.bool()', text: 'These lines are lesson 12’s: find the first end token among the graded positions and grade nothing after it. Here the rollout has already given every end token a zero, so the search finds nothing and the mask stays as it was.' },
          { at: 'token_counts = completion_mask.sum(dim=1)', text: 'The number of graded tokens of each sequence. The loss of a sequence is divided by it, and the log prints its mean as AvgLen.' },
        ]}
      />
      <p>
        Two details of this packing are worth a second look.
        {data?.data && (
          <>
            {' '}The first is the cut. With {turns} turns of up to {n(data.options.max_gen_len)} tokens
            allowed, a sequence can outgrow the limit of {n(data.options.max_total_len)} even
            from a short prompt, but it does so only if the model writes at length.
            {data.models.start?.with_tools && (
              <> On the scoring prompts with tools, {pct(data.models.start.with_tools.share_longer_than_the_cap_of_the_training_pass, 1)} of the starting model’s rollouts and {data.models.released?.with_tools ? pct(data.models.released.with_tools.share_longer_than_the_cap_of_the_training_pass, 1) : '?'} of the released weights’ were long enough to be cut.</>
            )}
            {(() => {
              const cut = data.models.released?.with_tools?.tokens_cut_from_the_start, turn = data.data.system_turn;
              if (!cut || !turn || cut.most == null || cut.fewest == null) return null;
              const before = turn.tokens_before_the_first_tool_definition.fewest, shortest = turn.tokens_of_a_tool_definition.shortest;
              return (
                <> Those {cut.rollouts} rollouts were over the limit by {cut.fewest} to {cut.most} tokens. The system turn opens
                  with {before} tokens of instruction and a tool definition takes {shortest} to {turn.tokens_of_a_tool_definition.longest}, so
                  the cut removed {cut.most - before < shortest ? 'the instruction and, at most, part of the first definition' : cut.most < before ? 'part of the instruction' : 'the instruction and the first definitions'}.</>
              );
            })()}
          </>
        )}
      </p>
      <p>
        The second is the end token. The gradient of the first section sums over every token the
        model drew, and the token that ends a turn is drawn like any other: stopping here rather
        than going on is one of the model’s choices. Lesson 12’s trainers grade it. This one
        gives it a zero in the rollout, so no update directly raises or lowers the probability of
        ending a turn at a given place. With the lines inherited from lesson 12 the zero is hard
        to avoid: they look for the first graded end token of a sequence and grade nothing after
        it, so a graded end token at the close of the first turn would switch off every later
        turn of the rollout. The length of a turn can still change through the tokens
        before it, since what is written decides how likely an end is next.
        {data?.models.start?.with_tools && data.models.released?.with_tools && (
          <>
            {' '}On the prompts with tools, a turn of the starting model is {f1(data.models.start.with_tools.tokens_per_turn)} tokens
            long on average and {pct(data.models.start.with_tools.share_of_turns_cut_by_the_cap, 1)} of
            its turns run into the limit without an end token. For the released weights the
            figures are {f1(data.models.released.with_tools.tokens_per_turn)} tokens
            and {pct(data.models.released.with_tools.share_of_turns_cut_by_the_cap, 1)}.
            {data.models.released.with_tools.loops && data.models.released.with_tools.loops.whose_last_turn_never_ends > 0 && (
              <> Nearly all of those are the looping weather answers of the last
                section, {data.models.released.with_tools.loops.whose_last_turn_never_ends} of {data.models.released.with_tools.loops.turns_of_all_rollouts_cut_by_the_cap} turns.</>
            )}
          </>
        )}
      </p>

      <h2 id="update">Six steps of the trainer</h2>
      <p>
        The update itself is lesson 12’s. The {group} rewards of a prompt are centred on their
        mean and divided by their standard deviation, and the result is the advantage of every
        graded token of a rollout, the same number from its first turn to its last. The default
        loss is CISPO<Cite id="minimax2025" />, which weights each token’s log-probability by the
        advantage and by a capped ratio of new to old probability, and a penalty with a weight
        of {o?.beta ?? 0.1} holds the model near the weights it started
        from<Cite id="shao2024" />. To see the numbers of a real step, the lab runs the trainer’s
        own training function from the starting weights on the prompts a default run opens with,
        and recomputes the loss beside it.
      </p>
      <Experiment<AgenticResult>
        command={`${RUN} update`}
        result="agentic_rl.json"
        what={<>The first {data?.update ? data.update.steps.length : 'six'} steps of <code>rl_train_epoch</code> at the default options ({data?.update ? data.update.batch_size : 2} prompts and {group} rollouts each per step, a learning rate of {data?.update ? data.update.learning_rate : '3e-07'}), on the processor in 32-bit arithmetic. The trainer’s graphics-card run uses 16-bit arithmetic in the same passes, so the ratios reported below are those of 32 bits.</>}
      >
        {d => {
          const u = d.update;
          if (!u) return <p className="empty">The steps have not been run yet.</p>;
          const steps = u.steps;
          const total = (k: keyof UpdateStep) => sum(steps.map(s => s[k] as number));
          const flat = total('groups_with_one_reward_four_times'), groups = total('groups');
          const ratio = Math.max(...steps.map(s => s.largest_ratio_away_from_one ?? 0));
          const fired = total('sequences_where_the_end_token_test_fires');
          const cut = total('sequences_cut_to_the_cap');
          const norms = steps.map(s => s.gradient_size_before_the_clip);
          const clipped = norms.filter(g => g > u.clip).length;
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>Prompts with tools</th><th>Tokens in the sequences</th><th>Tokens in the loss</th><th>Groups with one reward {u.group} times</th><th>Mean reward</th><th>Loss in the log</th><th>Loss recomputed</th><th>Gradient size</th></tr></thead>
                  <tbody>
                    {steps.map((s, i) => (
                      <tr key={i}>
                        <td>{i + 1}</td><td>{s.prompts_with_tools} of {u.batch_size}</td><td>{n(s.tokens_in_the_pass)}</td><td>{n(s.tokens_in_the_loss)}</td>
                        <td>{s.groups_with_one_reward_four_times} of {s.groups}</td><td>{signed(s.mean_reward_the_trainer_logged)}</td>
                        <td>{s.loss_the_trainer_logged.toFixed(4).replace('-', '−')}</td><td>{s.loss_recomputed.toFixed(4).replace('-', '−')}</td><td>{f2(s.gradient_size_before_the_clip)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                The recomputed loss is within {u.largest_gap_between_the_logged_and_the_recomputed_loss < 1e-4 ? '0.0001' : u.largest_gap_between_the_logged_and_the_recomputed_loss.toFixed(4)} of
                the logged one at every step, so the reading of the code above is the code’s own
                arithmetic. Over the {steps.length} steps the sequences
                held {n(total('tokens_in_the_pass'))} tokens. The sequences of a step are padded to the longest
                of them, which added {n(total('padding_tokens'))} positions that the network computes
                as well. {n(total('tokens_in_the_loss'))} tokens were graded, {pct(total('tokens_in_the_loss') / total('tokens_in_the_pass'), 1)} of
                the real tokens and {pct(total('tokens_in_the_loss') / (total('tokens_in_the_pass') + total('padding_tokens')), 1)} of all computed positions. The model wrote {n(total('end_tokens_the_model_wrote'))} end tokens, and
                the search for an end token among the graded
                positions {fired === 0 ? 'found one in no sequence' : `found one in ${fired} sequences`}.
                {cut > 0 ? <> {cut} of the {n(total('sequences'))} sequences were cut at the limit.</> : <> None of the {n(total('sequences'))} sequences reached the limit.</>}
              </p>
              <p>
                {flat > 0
                  ? <>In {flat} of the {groups} groups all {u.group} rollouts got the same reward. Their advantages are zero, so {flat * u.group} rollouts were sampled, scored and run through the model again without contributing anything to the policy term. </>
                  : <>In none of the {groups} groups did all {u.group} rollouts get the same reward, so every group contributed to the policy term. </>}
                The gradient’s size before clipping was between {f2(Math.min(...norms))} and {f2(Math.max(...norms))},
                against a clip at {u.clip}:
                {clipped === 0 ? ' no step was clipped.' : clipped === steps.length ? ' every step was clipped.' : ` ${clipped} of the ${steps.length} steps were clipped.`}
                {' '}The largest distance of a ratio from 1 was {ratio < 1e-3 ? `${ratio.toExponential(0).split('e-')[0]} in ${(10 ** Number(ratio.toExponential(0).split('e-')[1])).toLocaleString('en')}` : ratio.toFixed(3)}.
                {ratio < 0.01
                  ? <> As in lesson 12, the tokens are graded by the same weights that drew them, one update per round of sampling, so in 32 bits the ratio is 1 and the cap of CISPO has nothing to act on.</>
                  : <> Where a sequence was cut, the training pass reads the model’s tokens in a shorter context than the one they were drawn in, and the ratio moves away from 1.</>}
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="runs">Training on this machine</h2>
      <p>
        A default run is {data?.split ? n(data.split.steps_of_a_default_run) : '19,994'} steps
        of {o?.batch_size ?? 2} prompts, each with {group} rollouts of up to {turns} turns. The
        lesson’s run is shorter and keeps one thing equal. It takes {data?.split ? n(data.split.steps) : 400} steps
        of one prompt at {data?.split ? data.split.rate_factor : 50} times the default learning
        rate, so that the learning rates of all its steps add up to the same total as a default
        run’s. It is made once. The trainer fixes its seed, so a second run of the same command
        could differ from the first only by what the card does differently from one run to the
        next. That was nothing in lesson 12, where each second run was the first over again,
        weight for weight, and a little in lessons 9 and 11. None of them says how far a run with another
        seed would land, and that is not measured here.
      </p>
      <Experiment<AgenticResult>
        command={data?.run_commands?.[0] ?? 'uv run --python .venv python learn/lab/run_trainer.py local_agent_rate_x50 ...'}
        result="agentic_rl.json"
        what={<>One run of <code>trainer/train_agent.py</code> on {data?.split ? n(data.split.training) : 400} prompts written by <code>{RUN} prepare</code>, none of which asks a question of the scoring prompts, then <code>{RUN} score</code> for the weights of its last step on the held-out prompts.</>}
      >
        {d => {
          if (d.runs.length === 0) {
            return (
              <>
                <p className="empty">
                  The run has not been made on this machine yet. It needs the graphics card
                  to itself. Its command, from the repository root:
                </p>
                {d.run_commands.map(c => <p key={c} className="empty"><code>{c}</code></p>)}
              </>
            );
          }
          const tones: RunLine<string>['tone'][] = ['ramp3', 'again'];
          const rows = d.pairs.filter(p => p.to.startsWith('local_'));
          const first = d.pairs.find(p => p.from === 'start' && p.to === d.runs[0].name);
          const repeat = d.pairs.find(p => p.from.startsWith('local_') && p.to.startsWith('local_'));
          return (
            <>
              <RunLines
                title={d.runs.length > 1 ? 'The runs, from their training logs' : 'The run, from its training log'}
                measures={[
                  { value: 'reward', label: 'logged reward' },
                  { value: 'spread', label: 'spread of the reward within a group' },
                  { value: 'tokens', label: 'graded tokens per rollout' },
                  { value: 'gap', label: 'the log’s KL column' },
                ]}
                format={v => v.toFixed(Math.abs(v) >= 10 ? 0 : 3).replace('-', '−')}
                note="mean over 25 steps"
                axis={name => `${name}, mean over 25 steps`}
                runs={d.runs.map((r, i) => ({ label: NAMES[r.name] ?? r.name, tone: tones[i] ?? 'contrast', points: binned(r, 25) }))}
              />
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Change by prompt</th><th>Reward, prompts with tools</th><th>Values found</th><th>Reward, prompts without tools</th></tr></thead>
                  <tbody>
                    {rows.map(p => (
                      <tr key={p.from + p.to}>
                        <th scope="row">{p.from === 'start' ? `From the starting model to ${(NAMES[p.to] ?? p.to).toLowerCase()}` : 'From the first run to the second'}</th>
                        <td>{known(p.with_tools.reward) ? pm(p.with_tools.reward) : '?'}</td>
                        <td>{known(p.with_tools.share_of_values_found) ? points(p.with_tools.share_of_values_found) : '?'}</td>
                        <td>{known(p.without_tools.reward) ? pm(p.without_tools.reward) : '?'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                {d.runs.length > 1 ? 'The runs' : 'The run'} took {d.runs.map(r => `${Math.round(r.seconds / 60)} minutes`).join(' and ')}.
                {d.runs.length === 1 && <> Every difference below is against the starting model, with a standard error over prompts. The spread between runs with different seeds is not in it.</>}
                {first && known(first.with_tools.reward) && (
                  <>
                    {' '}On the held-out prompts with tools, the {d.runs.length > 1 ? 'first ' : ''}run’s reward
                    is {pm(first.with_tools.reward)} against the starting
                    model{apart(first.with_tools.reward) ? '' : ', which this sample cannot tell from zero'}.
                    {(() => {
                      const m = d.models[d.runs[0].name]?.with_tools, s = d.models.start?.with_tools;
                      return m && s ? <> Its rollouts there hold a parsed call in {pct(m.share_with_a_call)} of cases, against {pct(s.share_with_a_call)} for the starting model, and the reward finds {pct(m.share_of_values_found ?? 0)} of a prompt’s values in them, against {pct(s.share_of_values_found ?? 0)}.</> : null;
                    })()}
                    {repeat && known(repeat.with_tools.reward) && (
                      <> The second run of the same command differs from the first by {pm(repeat.with_tools.reward)}{apart(repeat.with_tools.reward) ? ', so two runs of one command already differ by more than the sampling of the rollouts explains' : ', which is no more than the sampling of the rollouts explains'}.</>
                    )}
                  </>
                )}
              </p>
              {(() => {
                const r = d.runs[0], spread = r.log.spread_within_a_group, tokens = r.log.tokens_in_the_loss, cap = d.options.max_gen_len;
                const flat = spread.filter(v => v === 0).length;
                if (flat === 0) return null;
                // The steps at the end of the run whose rollouts all ran to the limit: steps from + 1 to the last.
                let from = tokens.length;
                while (from > 0 && tokens[from - 1] === cap) from--;
                const tail = tokens.length - from;
                const atCap = tokens.filter(t => t === cap).length, earlier = atCap - tail;
                const settled = spread.map((v, i) => i).filter(i => i >= from && spread[i] === 0);
                const penalty = settled.map(i => r.log.loss[i] / d.options.beta), gap = settled.map(i => r.log.gap_to_the_reference[i]);
                const one = d.models[r.name]?.one_character_only;
                const character = one?.characters[0]?.[0];
                const lasting = tail >= 10 && settled.length >= 10;
                // What the penalty would be if the gap of the log were the gap of every token.
                const even = gap.map(g => Math.exp(g) - g - 1);
                const uneven = settled.length ? mean(penalty) / mean(even) : 0;
                const moves = r.moves_between_saved_steps, rates = r.log.learning_rate;
                const sci = (v: number) => v.toExponential(1).replace('e-', ' × 10⁻').replace(/⁻(\d+)$/, (_, e: string) => `⁻${[...e].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('')}`);
                return (
                  <>
                    <p>
                      In {n(flat)} of the {n(spread.length)} logged steps the spread within the group is
                      zero: the {d.options.num_generations} rollouts of the step’s prompt got one
                      reward. Their advantages are then zero and the policy term of the loss
                      with them, so such a step learns nothing from its reward.
                      In {n(atCap)} steps the mean number of graded tokens is
                      exactly {n(cap)}, the most one turn may hold. A rollout that wrote a call
                      the trainer could read would have gone on to a second turn, so a mean of
                      exactly that number points to rollouts of one turn that never reached an
                      end token.
                      {lasting && (
                        <>
                          {' '}From step {n(from + 1)} to the last, {n(tail)} steps, every step is of
                          the second kind, and {settled.length === tail ? 'every one of them' : `${n(settled.length)} of them are`} of
                          the first: the run sampled, scored and graded {n(settled.length * d.options.num_generations)} rollouts
                          in groups whose members did not differ in reward.
                          {earlier > 0 && <> {earlier === 1 ? 'One earlier step had' : `${n(earlier)} earlier steps had`} run to the limit as well, and the run moved on from {earlier === 1 ? 'it' : 'them'}. After step {n(from)} it did not.</>}
                        </>
                      )}
                    </p>
                    {lasting && (
                      <>
                      <p>
                        What is left of the loss in a step with one reward is the penalty. It
                        compares the two models on the tokens that were drawn, and only on
                        those: for each, the starting model’s log-probability minus the trained
                        model’s is a gap d, and the token is charged e<sup>d</sup> − d − 1.
                        Divided by its weight of {d.options.beta}, the logged loss of those steps
                        puts the penalty
                        between {Math.min(...penalty).toFixed(3)} and {Math.max(...penalty).toFixed(3)} per
                        graded token. The log’s KL column is the gap averaged over the graded
                        tokens, and it lies between {signed(Math.min(...gap))} and {signed(Math.max(...gap))}.
                        {Math.max(...gap) < 0 && <> On average the starting model, reading the same sequences, finds the drawn tokens a little less likely than the model that drew them does.</>}
                        {uneven > 2 && <> The average hides most of it. A gap of the logged size at every token would be charged {mean(even).toFixed(4)} on average over these steps, and the logged penalty averages {mean(penalty).toFixed(3)}, {uneven.toFixed(0)} times as much. So the gap is far from even over the tokens of a rollout. Where in a rollout it sits was not measured.</>}
                        {' '}Either way the term that could pull the run back is small where the
                        run has settled, and it is blind to what the model no longer writes: once
                        every drawn token is of one kind, it compares the two models on that
                        kind alone.
                      </p>
                      <p>
                        {one && one.writing_one_character_only > 0.9 * one.rollouts && (
                          <>
                            The weights of the last step show what the rollouts had
                            become. On the held-out prompts, {one.writing_one_character_only === one.rollouts ? `all ${n(one.rollouts)}` : `${n(one.writing_one_character_only)} of ${n(one.rollouts)}`} of
                            their rollouts are one character written to the
                            limit{character === '\n' ? ', a line break' : character ? <>, <code>{character}</code></> : ''}.
                            {character && character.trim() === '' && (
                              <> The trainer strips blank space before it scores, so each of them is an empty answer: {signed(-0.5, 1)} from the length rule and the reward model’s score of no answer at all, which depends on the prompt and not on the rollout{one.of_those_with_the_reward_at_its_lower_limit ? <>, with the sum held at the trainer’s lower limit of −3 in {n(one.of_those_with_the_reward_at_its_lower_limit)} of them</> : null}. That is the one reward {d.options.num_generations} times.</>
                            )}
                            {' '}The rollouts of the training steps were not stored, and the weights
                            saved at earlier steps were not scored, so the log is what says that
                            the steps since step {n(from + 1)} looked the same to the reward.
                          </>
                        )}
                        {' '}One of lesson 12’s two trainers ended its run at 50 times its rate
                        in a state of this kind, with one token written to the cap. Like that
                        run, this one takes steps {d.split ? d.split.rate_factor : 50} times as
                        large as a default run’s. It shows that this state exists and that the
                        run did not leave it in the steps that were left.
                        {moves && moves.length > 1 && rates && (
                          <> The penalty is not the only reason. The schedule lowered the learning rate from {sci(rates[from])} at step {n(from + 1)} to {sci(rates[rates.length - 1])} at the last step, and the saved weights came to rest: taken over all the weights as the files store them, the length of their move was {moves.map(m => m.length_of_the_move.toFixed(3)).join(', ').replace(/, ([^,]*)$/, ' and $1')} over the stretches that end at steps {moves.map(m => n(m.to_step)).join(', ').replace(/, ([^,]*)$/, ' and $1')}. The files hold 16-bit values, so a move under half a 16-bit step does not show in them.</>
                        )}
                        {' '}None of this shows that a default run arrives there.
                      </p>
                      </>
                    )}
                  </>
                );
              })()}
            </>
          );
        }}
      </Experiment>

      <h2 id="checks">Check your understanding</h2>
      <Check question="A rollout calls the calculator with the wrong expression and then states the right product. What does the reward give it, and what would the reward have to look at to notice?">
        <p>
          The full +3. The call is counted because its tool was offered and its argument is
          present, the count of calls matches the one value, and the value is in the final text.
          To notice, the reward would have to compare the tool’s result with the value, or check
          what the arguments say. It checks neither. It sees that a call happened and that the
          value appeared, and not that the one led to the other.
        </p>
      </Check>
      <Check question="The tokens of a tool’s result get mask 0. Why are they in the training sequence at all?">
        <p>
          Because the model’s later tokens were drawn with them in the context. The log-probability
          of the final answer is a probability given the tool’s result, and the training pass has
          to reproduce that context to compute it. What the mask removes is the grading of the
          result itself. The tool wrote it, its probability does not depend on the weights, and
          the gradient of a trajectory’s log-probability has no term for it.
        </p>
      </Check>
      <Check question="A question comes with three values to find, and the model answers with all three and no call. Which terms score the rollout?">
        <p>
          Nearly the terms of lesson 12: the length of the reply, here from 5 characters up, its
          thinking if it closed any, the reward model’s score and the repetition penalty. The branch that searches the answer for
          the values is entered only when a call was parsed, so the three right values earn
          nothing as such.
        </p>
      </Check>
      <Check question="The log’s GrpStd column is 0 at some step. What did that step teach?">
        <p>
          Nothing through the policy term. GrpStd is the standard deviation of the reward within a
          group, averaged over the groups of the step, and it is 0 only when every group gave one
          reward to all its rollouts. Then every advantage is 0. What is left of the loss is the
          penalty for moving away from the starting weights, and the optimizer still takes its
          step from the momentum of earlier gradients, as lesson 12 showed.
        </p>
      </Check>
      <Check question="Lesson 12 sampled the completions of a prompt in one batch. Why does this trainer sample one rollout at a time?">
        <p>
          After the first turn the rollouts of a prompt are no longer alike. One has called a
          tool and holds its result, another has called two, a third has answered and is done.
          Their contexts differ in content and in length, and a batch would need padding inside
          the context and a separate stop for each row. The code takes the simple route and calls
          the generator once per rollout and turn, which is why a step of this trainer costs up
          to {turns} times {group} generations per prompt.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <Sources
        groups={[
          {
            title: 'Models that call tools',
            items: [
              { id: 'schick2023', why: 'A model trained to insert calls to a calculator, a calendar, a translator and other programs into its own text. The quoted list of what must be learned is from its abstract.' },
              { id: 'yao2023', why: 'The loop of reasoning, acting and observing in one growing context, which is the shape of the rollout read here. The quotation is from its abstract.' },
            ],
          },
          {
            title: 'The gradient and the loss',
            items: [
              { id: 'williams1992', why: 'The estimator of lesson 12. Over a trajectory it sums the log-probabilities of the actions only, which is the reason the tool results carry mask 0.' },
              { id: 'shao2024', why: 'GRPO: the group of rollouts as its own baseline, and the penalty for leaving the reference model.' },
              { id: 'minimax2025', why: 'CISPO, this trainer’s default loss. A technical report and the only source for the method.' },
            ],
          },
          {
            title: 'Rewards that can be gamed',
            items: [
              { id: 'ng1999', why: 'Which additions to a reward leave the best policy unchanged: differences of a potential function, and nothing else in general. The bicycle that rode in circles is from its introduction.' },
              { id: 'amodei2016', why: 'Names reward hacking as one of five open problems and gives the general argument for why a capable learner will find the gaps in an objective.' },
            ],
          },
        ]}
      />
    </>
  );
}
