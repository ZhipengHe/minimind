import evalSource from '@repo/eval_llm.py?raw';
import convertSource from '@repo/scripts/convert_model.py?raw';
import serverSource from '@repo/scripts/serve_openai_api.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { ScoredQuestion, Shown, Wire, englishFor, type ScoredExample } from './ServingDemos';
import './pretraining.css';

interface Acc { share: number; standard_error: number; questions: number; right: number }
interface Variant {
  weights: string; wrapper: string; seconds: number; text_read: string; text_scored: string; accuracy: Acc; accuracy_per_character: Acc;
  share_of_picks_by_position: number[]; share_of_picks_that_are_a_shortest_choice: number; share_of_picks_that_are_a_longest_choice: number;
  share_of_picks_per_character_that_are_a_shortest_choice: number; share_of_picks_per_character_that_are_a_longest_choice: number;
}
interface Harness {
  version: string; command: string; accuracy: number; standard_error: number; accuracy_per_character: number; right: number; questions: number;
  questions_with_the_same_strings_as_this_scorer: number; largest_difference_in_a_score: number; mean_difference_in_a_score: number;
  questions_where_the_top_two_scores_are_equal: number; questions_where_the_pick_differs: number; of_those_the_harness_right: number; of_those_the_scorer_right: number;
  largest_gap_between_the_top_two_where_the_pick_differs: number;
}
interface PairRow {
  first?: string; second?: string; questions: number; both_right: number; only_the_first_right: number; only_the_second_right: number; neither_right: number;
  difference: number; standard_error_as_a_pair: number; standard_error_as_two_separate_tests: number; chance_of_a_split_this_uneven: number;
}
interface Ceval {
  subjects: number; questions: number; accuracy_reported: number | null; standard_error_reported: number | null; accuracy: Acc;
  share_of_picks_by_letter: number[]; share_of_answers_by_letter: number[]; example: { text_read: string; text_scored: string[] };
  questions_where_the_top_two_scores_are_equal?: number;
  scored_again_in_32_bit?: { accuracy: Acc; questions_where_the_pick_differs_from_the_harness: number; questions_where_the_top_two_scores_are_equal: number };
}
interface Ties { questions_where_the_top_two_scores_are_equal: number; right_if_every_tie_went_against_the_key: number; right_if_every_tie_went_to_the_key: number }
interface Cell {
  test: 'arc' | 'ceval'; model: 'minimind-3' | 'minimind-3-exam'; readme_percent: number; questions?: number; readme_right?: number;
  with_the_template?: number; without_the_template?: number;
  with_the_template_per_character?: number; without_the_template_per_character?: number;
  with_the_template_ties?: Ties; without_the_template_ties?: Ties;
  first_weights_with_the_template?: number; first_weights_without_the_template?: number;
  first_weights_with_the_template_ties?: Ties; first_weights_without_the_template_ties?: Ties;
}
interface Thinking {
  token_cap: number; new_tokens: number;
  as_a_stream: { reasoning_characters: number; content_characters: number; reasoning: string; content: string };
  in_one_piece: { keys_of_the_message: string[]; reasoning_characters: number; content_characters: number; content: string };
}
interface Refusal { status: number; body: string }
interface ServingResult {
  readme: { rows: Record<'minimind-3' | 'minimind-3-exam', Record<string, number>>; standard_errors: Record<string, number>; average_gain_claimed_for_the_adapter: number };
  missing: string[];
  arc_easy?: {
    questions: number; questions_by_number_of_choices: Record<string, number>; share_right_by_guessing: number;
    share_right_by_always_taking_the_longest_choice: number; share_right_by_always_taking_the_shortest_choice: number;
    share_of_answers_by_position: number[]; share_of_questions_where_the_position_holds_a_shortest_choice: number[]; mean_characters_of_a_choice: number;
    share_of_questions_with_more_than_one_shortest_choice: number; share_a_blind_pick_is_a_shortest_choice: number; share_a_blind_pick_is_a_longest_choice: number;
    share_of_answers_that_are_a_shortest_choice: number; share_of_answers_that_are_a_longest_choice: number;
    variants: Record<string, Variant>; pairs: PairRow[]; examples?: ScoredExample[];
    scores_by_tokens_in_the_candidate?: { from: number; to: number | null; candidates: number; mean_sum: number; mean_per_token: number }[];
  };
  harness_arc_easy?: Harness;
  harness_arc_easy_without_the_template?: Harness;
  harness_arc_easy_with_the_exam_adapter?: Harness;
  readme_cells?: Cell[];
  ceval?: { released?: Ceval; with_the_exam_adapter?: Ceval; pair?: PairRow; pair_scored_again_in_32_bit?: PairRow };
  history?: {
    readme_rows: Record<'minimind-3' | 'minimind-3-exam', { figure_searched_for: number; commit: string; date: string; commits_that_touch_the_figure: number }>;
    published_folder: string; a_folder_is_published_under_the_adapter_row_s_name?: boolean;
    revisions: { revision: string; date: string; weight_file_sha256: string | null; weight_file_changed: boolean }[];
    first_weights_against_today_s: { tensors: number; same_names_and_shapes: boolean; tensors_equal_bit_for_bit: number; other_files: number; other_files_with_the_same_text: number };
  };
  convert?: {
    tensors_in_the_weight_file: number; tensors_the_library_s_class_expects: number; same_names_and_shapes: boolean; class_written_in_the_config: string;
    files: Record<string, number>; weight_file_megabytes: number;
    against_the_repository_s_class: { texts: number; positions: number; largest_logit_difference: number; largest_logit: number; positions_with_the_same_top_token: number };
    against_the_published_folder?: { tensors: number; tensors_equal_bit_for_bit: number; other_files: number; other_files_with_the_same_text: number };
    merged_adapter: {
      matrices_changed: number; matrices: number; values_in_those_matrices: number; values_changed_in_the_16_bit_file: number; adapter_megabytes: number;
      largest_logit_difference_between_merged_and_kept_beside: number; largest_logit_difference_the_adapter_makes: number;
    };
  };
  sample?: {
    temperature: number; top_p: number; seeds: number[]; longest_answer_in_tokens: number; longest_answer_in_the_script: number;
    prompts: { prompt: string; sampled: string[]; without_sampling: string; different_answers: number; tokens_shared_at_the_start: { mean: number; largest: number } }[];
  };
  serve?: {
    address_in_the_script: { host: string; port: number }; address_used_here: string; values_stored_as: string; threads: number;
    processor_in_use_before_the_timings_percent: number; processor_in_use_after_the_timings_percent: number;
    in_one_piece: { status: number; keys: string[]; keys_of_the_message: string[]; finish_reason: string; content: string; seconds: number; new_tokens: number; prompt_tokens: number; tokens_a_second: number; question: string; token_cap: number; has_a_usage_count: boolean };
    as_a_stream: {
      status: number; content_type: string; events: number; first_lines: string[]; last_lines: string[]; keys_of_an_event: string[]; ends_with_a_done_line: boolean;
      seconds_to_the_first_event: number; seconds: number; new_tokens: number; tokens_a_second: number; same_text_as_in_one_piece: boolean; characters: number;
    };
    defaults: { temperature: number; top_p: number; max_tokens: number; stream: boolean };
    positions_the_model_was_built_for: number;
    thinking: Thinking[];
    tool: {
      question: string; tool: string;
      stream: { events_with_a_tool_call: unknown[]; content: string; finish_reason: string };
      in_one_piece: { message: { content: string; tool_calls?: { function: { name: string; arguments: string } }[] }; finish_reason: string };
    };
    client_library: {
      in_one_piece: { worked: boolean; same_text?: boolean; error?: string };
      as_a_stream: { worked: boolean; chunks?: number; same_text?: boolean; a_chunk_has_an_id?: boolean; error?: string };
      listing_models: { worked: boolean; error?: string };
    };
    refusals: {
      no_model_field: Refusal; negative_temperature: Refusal; no_messages_in_one_piece: Refusal; no_messages_as_a_stream: Refusal;
      a_message_without_content: Refusal; a_role_the_template_does_not_know: Refusal; any_model_name: string;
    };
    client_leaves: { question: string; token_cap: number; events_read: number; seconds_until_the_client_left: number; seconds_the_model_kept_running_after: number; new_tokens: number; default_token_cap: number };
    clients_at_once: { clients: number; seconds: number; new_tokens: number; tokens_a_second_each: number; tokens_a_second_in_total: number }[];
    tokens_a_second_on_this_processor: { '16_bit': number; '32_bit': number };
    seconds_to_score_a_question?: { questions: number; '16_bit': number; '32_bit': number };
  };
}

const RUN = 'uv run --python .venv python learn/lab/serving.py';
const { Cite, Sources } = makeReferences(pickReferences(['brown2020', 'clark2018', 'huang2023', 'biderman2024', 'sclar2024', 'zheng2024', 'mcnemar1947', 'dietterich1998']));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
const points = (v: number, digits = 1) => (v * 100).toFixed(digits);
const f1 = (v: number) => v.toFixed(1);
const f2 = (v: number) => v.toFixed(2);
const signedPoints = (v: number) => `${v < 0 ? '−' : '+'}${Math.abs(v * 100).toFixed(1)}`;
const chance = (v: number) => (v < 0.001 ? 'under 0.1%' : pct(v, v < 0.1 ? 1 : 0));
const mb = (bytes: number) => (bytes / 1e6).toFixed(1);
const apart = (value: number, error: number) => Math.abs(value) > 2 * error;
const WRAPPERS: Record<string, string> = {
  chat_template: 'The chat template, as the harness applies it',
  assistant_header_only: 'The chat template without the empty thinking block',
  plain: 'No template: the question, then the choice after a space',
  exam_adapter: 'The chat template, with the exam adapter merged in',
  plain_after_the_start_token: 'No template, with the start token in front',
  pretrained_plain: 'No template, the model before fine-tuning',
  pretrained_plain_after_the_start_token: 'No template, with the start token, the model before fine-tuning',
};
const LETTERS = ['A', 'B', 'C', 'D'];

/** A two-by-two table of two sets of answers to the same questions, and the test on the questions where they differ. */
function Paired({ pair, first, second }: { pair: PairRow; first: string; second: string }) {
  return (
    <>
      <div className="table-wrap">
        <table className="data data--long">
          <thead><tr><th></th><th>{second}: right</th><th>{second}: wrong</th></tr></thead>
          <tbody>
            <tr><td>{first}: right</td><td>{n(pair.both_right)}</td><td>{n(pair.only_the_first_right)}</td></tr>
            <tr><td>{first}: wrong</td><td>{n(pair.only_the_second_right)}</td><td>{n(pair.neither_right)}</td></tr>
          </tbody>
        </table>
      </div>
      <p>
        The difference is {signedPoints(pair.difference)} points. Its standard error is {points(pair.standard_error_as_a_pair)} points
        when the two are treated as a pair on the same questions, and {points(pair.standard_error_as_two_separate_tests)} points
        by the rule for two separate tests. Exactly one of the two is right
        on {n(pair.only_the_first_right + pair.only_the_second_right)} questions, split {n(pair.only_the_first_right)} to {n(pair.only_the_second_right)}.
        If each of those questions were a fair coin, a split at least this uneven would turn up {chance(pair.chance_of_a_split_this_uneven)} of the time.
      </p>
    </>
  );
}

export default function Serving() {
  const data = useResult<ServingResult>('serving.json');
  const arc = data?.arc_easy, base = arc?.variants.chat_template;
  return (
    <>
      <header className="head">
        <h1>Evaluation and serving</h1>
        <div className="head__meta">
          <span>Lesson <b>14 of 14</b></span>
          <span>Reads <b>eval_llm.py, scripts/serve_openai_api.py, scripts/convert_model.py</b></span>
          <span>Needs <b>the released chat model; everything here runs on the CPU</b></span>
        </div>
      </header>
      <p className="lede">
        Thirteen lessons built and trained the model. This one changes nothing in it. It asks the two
        questions that come after training: how good is the model, and how does another program
        talk to it. The repository answers the first with a script that prints eight replies and
        with a table of benchmark scores in its README, and the second with a converter and a
        small web server. The lesson reads all of them, runs one row of the table again, and
        measures how far a benchmark score moves when nothing about the model changes.
      </p>

      <h2 id="by-eye">Eight prompts and a random seed</h2>
      <p>
        The script the README tells you to run first is <code>eval_llm.py</code>. It loads a weight
        file, asks whether to use its eight built-in prompts or to read yours from the keyboard,
        and prints the model’s reply to each one as it is generated. Most of the sample replies quoted
        in the README came out of this loop. Its tool-call examples come from a second
        script, <code>eval_toolcall.py</code>.
      </p>
      <Code
        source={evalSource}
        file="eval_llm.py"
        show={[
          { from: 'return model.half().eval().to(args.device), tokenizer', lines: 1 },
          { from: 'prompts = [', lines: 10 },
          { from: 'for prompt in prompt_iter:', lines: 11 },
          { from: 'generated_ids = model.generate(', lines: 6 },
        ]}
        notes={[
          { at: 'return model.half().eval().to(args.device), tokenizer', text: 'The weights are cast to 16-bit values whatever the device is, which halves the memory they take. The section on the server measures what the cast does to the speed on a processor.' },
          { at: 'setup_seed(random.randint(0, 31415926))', text: 'A new seed for every prompt, drawn from Python’s own generator. Its first draw is unseeded, and setup_seed then seeds that generator too, so every later seed follows from the first. Two launches of the script do not print the same replies, and nothing records the seed that produced a reply.' },
          { at: "if 'pretrain' in args.weight:", text: 'A pretrained model has never seen the chat template, so it gets the bare prompt after the start token and continues it as a document. Every other weight file gets the prompt wrapped as a user turn.' },
          { at: 'top_p=args.top_p, temperature=args.temperature, repetition_penalty=1', text: 'Sampling, with the temperature and nucleus threshold from the command line. Lesson 6 took this call apart. The cap on new tokens defaults to 8,192, so a reply normally ends when the model writes its end token.' },
        ]}
      />
      <p>
        Reading replies is the oldest evaluation there is, and it finds failures that no number
        chosen in advance has a name for. What reading cannot do is settle a
        small difference, because one launch of this script is one draw from each prompt’s
        distribution of replies.
      </p>
      <Experiment<ServingResult>
        command={`${RUN} sample`}
        result="serving.json"
        what={<>The script’s eight prompts through the released chat model with the script’s own sampling settings, four fixed seeds for each prompt, and once more with sampling switched off. Replies are cut at {data?.sample ? data.sample.longest_answer_in_tokens : ''} tokens. After the command, run <code>{RUN}</code> to write the result file.</>}
      >
        {d => {
          const s = d.sample;
          if (!s) return <NeedsResult command={`${RUN} sample`} />;
          const all = s.prompts.every(p => p.different_answers === s.seeds.length);
          const shared = s.prompts.reduce((a, p) => a + p.tokens_shared_at_the_start.mean, 0) / s.prompts.length;
          const first = s.prompts[0];
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Prompt</th><th>Different replies out of {s.seeds.length}</th><th>Tokens two replies share at the start, mean</th><th>Most</th></tr></thead>
                  <tbody>
                    {s.prompts.map(p => (
                      <tr key={p.prompt}><td><Shown text={p.prompt} /></td><td>{p.different_answers}</td><td>{f1(p.tokens_shared_at_the_start.mean)}</td><td>{p.tokens_shared_at_the_start.largest}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                {all ? <>No two of the {s.seeds.length} replies to any prompt are the same.</> : <>Some seeds gave the same reply to a prompt.</>} Two
                replies to the same prompt agree on their first {f1(shared)} tokens on average and then go their own way.
                At a temperature of {s.temperature} and a nucleus of {s.top_p}, the reply you read is one of many the model could have given.
              </p>
              <div className="replies">
                <div className="replies__group">
                  <h4><Shown text={first.prompt} /></h4>
                  {first.sampled.map((text, i) => (
                    <p key={i}><span className="replies__cut">Seed {s.seeds[i]}: </span><Shown text={text} /></p>
                  ))}
                  <p><span className="replies__cut">Without sampling: </span><Shown text={first.without_sampling} /></p>
                </div>
              </div>
            </>
          );
        }}
      </Experiment>

      <h2 id="benchmark">A test with an answer key</h2>
      <p>
        A benchmark replaces the reader with an answer key. The seven the README reports are all
        multiple-choice tests, and the first surprise is that the model never writes an answer.
        Take a question from ARC, a set of 7,787 multiple-choice science questions written for
        school exams<Cite id="clark2018" />. Its Easy part has four candidate answers for nearly every
        question. For each candidate, the scorer appends the candidate’s text to the question and
        asks the model one thing: how probable is this continuation? The candidate with the highest
        probability counts as the model’s answer. With a question <Tex>{String.raw`q`}</Tex> and a
        candidate <Tex>{String.raw`c`}</Tex> of <Tex>{String.raw`T`}</Tex> tokens,
      </p>
      <Tex block>{String.raw`\text{score}(c) = \log p(c \mid q) = \sum_{t=1}^{T} \log p\big(c_t \mid q,\, c_1, \dots, c_{t-1}\big), \qquad \text{pick} = \arg\max_{c}\ \text{score}(c).`}</Tex>
      <p>
        This is the same sum of log-probabilities that lesson 11 computed for a chosen and a
        rejected reply. It takes one forward pass per candidate and no sampling, so the result has
        no seed. Comparing the likelihood of each completion is how GPT-3 was scored on tasks of
        this kind<Cite id="brown2020" />, and it is what the harness the README uses
        does<Cite id="biderman2024" />.
      </p>
      {arc?.examples ? <ScoredQuestion examples={arc.examples} /> : <NeedsResult command={`${RUN} score`} />}
      <p>
        The figure shows the first questions of the test with the released chat model’s score for
        each candidate. A score is a sum of negative numbers, one for each token, so it is always
        below zero and a candidate with more tokens starts at a disadvantage. The switch under the
        figure divides each sum by the candidate’s length in characters, the second rule the
        harness reports. A later section measures what each rule does over the whole test.
      </p>
      <p>
        The share of questions answered right is the accuracy. Two numbers are needed to read it.
        The first is what guessing scores: with four candidates, one in four. The second is how far
        the accuracy would move if the test had been a different sample of questions of the same
        kind. For an accuracy <Tex>{String.raw`p`}</Tex> on <Tex>{String.raw`n`}</Tex> questions, that
        standard error is
      </p>
      <Tex block>{String.raw`\text{SE}(p) = \sqrt{\frac{p\,(1-p)}{n}}.`}</Tex>
      {arc && (
        <p>
          ARC-Easy’s test split has {n(arc.questions)} questions. At an accuracy of 30% the formula
          gives {points(Math.sqrt(0.3 * 0.7 / arc.questions))} points, the value the README’s own
          table of standard errors lists for this test ({data.readme.standard_errors.arc}). A
          measured accuracy within two of these of {pct(arc.share_right_by_guessing)} cannot be
          told from guessing.
        </p>
      )}

      <h2 id="harness">One row of the table, run again</h2>
      <p>
        The README’s table was made with a public evaluation harness, and it gives the command. The
        harness needs the model in the layout of the transformers library, which a later section
        produces, and it downloads each test by name.
      </p>
      {data?.harness_arc_easy && <pre className="wire" tabIndex={0}>{data.harness_arc_easy.command.replace(/ --/g, ' \\\n  --')}</pre>}
      <p>
        Two of its options decide what the model reads. <code>--apply_chat_template</code> wraps
        each question as a user turn and opens the assistant’s turn, so the candidate is scored as
        the start of a reply. And <code>dtype=auto</code> takes the number type from the model’s
        configuration file, which says 16-bit, so on a processor every score is computed in 16-bit
        arithmetic.
      </p>
      <Experiment<ServingResult>
        command={`${RUN} score`}
        result="serving.json"
        what={<>ARC-Easy for the released chat model: the README’s figure, the harness run on this machine with the README’s command, and this lesson’s own scorer, which builds the same strings and computes in 32 bits. Run <code>{RUN} harness</code> to print the harness commands, and <code>{RUN}</code> at the end to write the result file.</>}
      >
        {d => {
          const h = d.harness_arc_easy, a = d.arc_easy, mine = a?.variants.chat_template, readme = d.readme.rows['minimind-3'].arc / 100;
          if (!h || !a || !mine) return <NeedsResult command={`${RUN} score`} />;
          const readmeRight = Math.round(readme * h.questions);
          const folder = d.convert?.against_the_published_folder;
          const identical = folder && folder.tensors_equal_bit_for_bit === folder.tensors && folder.other_files_with_the_same_text === folder.other_files;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th></th><th>Accuracy</th><th>Standard error</th><th>Right, of {n(h.questions)}</th></tr></thead>
                  <tbody>
                    <tr><td>The README’s table</td><td>{pct(readme, 2)}</td><td>{d.readme.standard_errors.arc} points</td><td>{n(readmeRight)}</td></tr>
                    <tr><td>The harness here, version {h.version}</td><td>{pct(h.accuracy, 2)}</td><td>{points(h.standard_error)} points</td><td>{n(h.right)}</td></tr>
                    <tr><td>This lesson’s scorer, 32-bit</td><td>{pct(mine.accuracy.share, 2)}</td><td>{points(mine.accuracy.standard_error)} points</td><td>{n(mine.accuracy.right)}</td></tr>
                  </tbody>
                </table>
              </div>
              <p>
                The scorer and the harness agree. They built the same two strings
                for {h.questions_with_the_same_strings_as_this_scorer === h.questions ? <>every one of the {n(h.questions)} questions</> : <>{n(h.questions_with_the_same_strings_as_this_scorer)} of the {n(h.questions)} questions</>},
                their scores differ by {h.mean_difference_in_a_score.toFixed(3)} on average and by {f2(h.largest_difference_in_a_score)} at
                most, and they pick a different candidate in {h.questions_where_the_pick_differs} questions.
                In those, the two best candidates are no more than {f2(h.largest_gap_between_the_top_two_where_the_pick_differs)} apart
                in 32 bits{h.largest_gap_between_the_top_two_where_the_pick_differs <= h.largest_difference_in_a_score && <>, less than the largest difference between the two sets of scores</>}.
                In {h.questions_where_the_top_two_scores_are_equal} questions the harness’s two best scores are exactly equal in 16 bits, and the first one listed wins.
              </p>
              <p>
                {h.right !== readmeRight
                  ? <>The README’s figure is another matter. {d.readme.rows['minimind-3'].arc}% of {n(h.questions)} questions is {n(readmeRight)} right answers, and the harness here counts {n(h.right)}. Nothing in this procedure is sampled, so the same weights, the same questions and the same setup give the same count every time. A different count means that something in the setup differed.</>
                  : <>The harness here counts exactly the number of right answers the README’s figure implies.</>}
                {h.right !== readmeRight && identical && <> The weights published today are not what differed: the folder converted here from the released weight file is equal, bit for bit, to the folder the author publishes today under the name in the README’s table, in all {folder.tensors} tensors, and the tokenizer and template files have the same text.</>}
                {h.right !== readmeRight && <> The next two sections measure what a setup can change. After them the lesson comes back to the README’s rows.</>}
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="wrapper">The wrapper is part of the number</h2>
      <p>
        Between the question in the dataset and the tokens the model reads stands a piece of text
        that somebody chose. The harness’s task file turns a question
        into <code>Question: … Answer:</code>. The chat template then wraps that in a user turn and
        opens the assistant’s turn, and the template in this repository adds an empty thinking
        block before the reply begins. None of this is the model, and all of it is in the score.
        Changes of formatting that keep the meaning of a prompt have been shown to move the
        accuracy of far larger models by many points<Cite id="sclar2024" />.
      </p>
      {base && (
        <>
          <p>This is what the model reads for the first question of the test, and the first candidate it scores:</p>
          <pre className="wire" tabIndex={0}>{base.text_read}<i>{base.text_scored}</i></pre>
        </>
      )}
      <Experiment<ServingResult>
        command={`${RUN} score`}
        result="serving.json"
        what={<>The same {arc ? n(arc.questions) : ''} questions and the same scorer, with the question wrapped in four ways for the released chat model, and in the two plain ways for the model before fine-tuning. The last two columns compare a row of the released model with the first row, question by question.</>}
      >
        {d => {
          const a = d.arc_easy;
          if (!a || !a.variants.chat_template) return <NeedsResult command={`${RUN} score`} />;
          const order = ['chat_template', 'assistant_header_only', 'plain', 'plain_after_the_start_token', 'pretrained_plain', 'pretrained_plain_after_the_start_token'].filter(k => a.variants[k]);
          const pairOf = (k: string) => a.pairs.find(p => p.first === 'chat_template' && p.second === k);
          const between = (first: string, second: string) => a.pairs.find(p => p.first === first && p.second === second);
          const wrappers = ['assistant_header_only', 'plain', 'plain_after_the_start_token'].map(pairOf).filter((p): p is PairRow => !!p);
          const widest = wrappers.reduce<PairRow | null>((m, p) => (!m || Math.abs(p.difference) > Math.abs(m.difference) ? p : m), null);
          const token = between('plain', 'plain_after_the_start_token'), left = pairOf('plain_after_the_start_token'), whole = pairOf('plain');
          const tokenBefore = between('pretrained_plain', 'pretrained_plain_after_the_start_token');
          const tuned = between('pretrained_plain_after_the_start_token', 'plain_after_the_start_token');
          const tunedWithout = between('pretrained_plain', 'plain');
          const before = a.variants.pretrained_plain, beforeWithToken = a.variants.pretrained_plain_after_the_start_token;
          const nearGuessing = (v: Variant) => Math.abs(v.accuracy.share - a.share_right_by_guessing) <= 2 * v.accuracy.standard_error;
          const bare = d.harness_arc_easy_without_the_template, plain = a.variants.plain;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>What the model reads</th><th>Accuracy</th><th>± standard error</th><th>Against the first row, points</th><th>± as a pair</th></tr></thead>
                  <tbody>
                    {order.map(k => {
                      const v = a.variants[k], p = pairOf(k);
                      return (
                        <tr key={k}>
                          <td>{WRAPPERS[k]}</td><td>{pct(v.accuracy.share)}</td><td>{points(v.accuracy.standard_error)}</td>
                          <td>{p ? signedPoints(p.difference) : ''}</td><td>{p ? points(p.standard_error_as_a_pair) : ''}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              {widest && (
                <p>
                  Guessing scores {pct(a.share_right_by_guessing)}. {apart(widest.difference, widest.standard_error_as_a_pair)
                    ? <>The wrapper alone moves the released model’s accuracy by {points(Math.abs(widest.difference))} points, more than twice the standard error of that difference. A score quoted without its wrapper cannot be compared with a score made under another.</>
                    : <>For this model and this test, none of the wrappers moves the accuracy by more than twice the standard error of the difference. The largest move is {points(Math.abs(widest.difference))} points.</>}
                </p>
              )}
              {bare && plain && (
                <p>
                  The third row is what the harness does when <code>--apply_chat_template</code> is left off its command. Run that way on this
                  machine, the harness itself counts {n(bare.right)} right answers, {pct(bare.accuracy, 2)}, where this
                  lesson’s scorer counts {n(plain.accuracy.right)}.
                </p>
              )}
              {token && left && whole && (
                <p>
                  The fourth row differs from the third by one token. Every sequence the model was pretrained on began with the
                  start token, <code>&lt;|im_start|&gt;</code>, and the chat template opens with it. The plain wrapper leaves it out, and so
                  does the harness when its template option is off. With that one token in front of the plain question the released model’s
                  accuracy changes by {signedPoints(token.difference)} points, ± {points(token.standard_error_as_a_pair)} as a pair, and stands {points(Math.abs(left.difference))} points {left.difference < 0 ? 'below' : 'above'} the
                  template’s row, ± {points(left.standard_error_as_a_pair)}.
                  {apart(whole.difference, whole.standard_error_as_a_pair) && apart(token.difference, token.standard_error_as_a_pair) && (
                    !apart(left.difference, left.standard_error_as_a_pair)
                      ? <> What separates the template from the plain wrapper on this test is that token. The rest of the template, with its turn markers and its empty thinking block, cannot be told from no effect.</>
                      : <> The token accounts for {points(Math.abs(token.difference))} of the {points(Math.abs(whole.difference))} points between the plain wrapper and the template, and the rest of the template for the remainder.</>
                  )}
                </p>
              )}
              {tuned && tokenBefore && before && beforeWithToken && (
                <p>
                  The last two rows are the model before fine-tuning. It never saw a chat template, so it is read without one.
                  Without the start token it scores {pct(before.accuracy.share)}, {nearGuessing(before) ? 'within' : 'more than'} twice its standard error {nearGuessing(before) ? 'of' : 'from'} guessing.
                  With the token it scores {pct(beforeWithToken.accuracy.share)}, a change of {signedPoints(tokenBefore.difference)} points ± {points(tokenBefore.standard_error_as_a_pair)} as a pair{nearGuessing(before) && !nearGuessing(beforeWithToken) ? ': a reader who left the token out would have concluded that pretraining taught nothing this test can see' : ''}.
                  With the token in both, the fine-tuned model scores {points(Math.abs(tuned.difference))} points {tuned.difference > 0 ? 'above' : 'below'} the pretrained one, ± {points(tuned.standard_error_as_a_pair)} as a pair{tunedWithout ? <> ({signedPoints(tunedWithout.difference)} ± {points(tunedWithout.standard_error_as_a_pair)} without it)</> : null}.
                  {apart(tuned.difference, tuned.standard_error_as_a_pair)
                    ? <> Fine-tuning on conversations changed how the model ranks these candidates by more than chance explains.</>
                    : <> On this test, fine-tuning on conversations left the ranking of candidates where pretraining put it, to within the noise.</>}
                </p>
              )}
            </>
          );
        }}
      </Experiment>

      <h2 id="length">Short answers score higher</h2>
      <p>
        The score of a candidate is a sum with one negative term for each token. A candidate of
        twelve tokens has to be much more probable per token than a candidate of three to end with
        the higher sum. A model that knows nothing about the question still has a preference, and
        it is for brevity.
      </p>
      {arc && base ? (
        <Predict
          id="serving-shortest"
          question={<>Count a candidate as shortest when no other candidate of its question has fewer characters. The answer key’s candidate is a shortest one in {pct(arc.share_of_answers_that_are_a_shortest_choice, 0)} of the {n(arc.questions)} questions. In what share of the questions does the released chat model’s highest sum fall on a shortest candidate?</>}
          answer={{ kind: 'number', value: Number(points(base.share_of_picks_that_are_a_shortest_choice)), tolerance: 5, unit: '%' }}
        >
          <p>
            {pct(base.share_of_picks_that_are_a_shortest_choice)}. The model picks a longest candidate
            in {pct(base.share_of_picks_that_are_a_longest_choice)} of the questions, and the key does
            in {pct(arc.share_of_answers_that_are_a_longest_choice)}.
          </p>
        </Predict>
      ) : <NeedsResult command={`${RUN} score`} />}
      <p>
        There are two standard repairs. One divides the sum by the candidate’s length, which is the
        harness’s second accuracy column and the switch in the figure above. The other divides the
        candidate’s probability after the question by its probability after a neutral context,
        so that a candidate is credited only for what the question adds. GPT-3’s evaluation used
        the per-token version for most tasks and the second one for a few, ARC among
        them<Cite id="brown2020" />.
      </p>
      <Experiment<ServingResult>
        command={`${RUN} score`}
        result="serving.json"
        what={<>The released chat model under the harness’s wrapper, ranked by the plain sum and by the sum per character, next to two rules that never look at the question.</>}
      >
        {d => {
          const a = d.arc_easy, v = a?.variants.chat_template;
          if (!a || !v) return <NeedsResult command={`${RUN} score`} />;
          const change = v.accuracy_per_character.share - v.accuracy.share;
          const flipped = v.share_of_picks_per_character_that_are_a_shortest_choice < a.share_of_answers_that_are_a_shortest_choice && v.share_of_picks_per_character_that_are_a_longest_choice > a.share_of_answers_that_are_a_longest_choice;
          const first = a.share_of_questions_where_the_position_holds_a_shortest_choice;
          const byTokens = a.scores_by_tokens_in_the_candidate, shortGroup = byTokens?.[0], longGroup = byTokens?.[byTokens.length - 1];
          const minus = (v: number) => f1(v).replace('-', '−');
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Rule</th><th>Accuracy</th><th>Picks a shortest candidate</th><th>Picks a longest candidate</th></tr></thead>
                  <tbody>
                    <tr><td>The highest sum</td><td>{pct(v.accuracy.share)}</td><td>{pct(v.share_of_picks_that_are_a_shortest_choice)}</td><td>{pct(v.share_of_picks_that_are_a_longest_choice)}</td></tr>
                    <tr><td>The highest sum per character</td><td>{pct(v.accuracy_per_character.share)}</td><td>{pct(v.share_of_picks_per_character_that_are_a_shortest_choice)}</td><td>{pct(v.share_of_picks_per_character_that_are_a_longest_choice)}</td></tr>
                    <tr><td>Always the shortest candidate, the first of them if several tie</td><td>{pct(a.share_right_by_always_taking_the_shortest_choice)}</td><td>100%</td><td></td></tr>
                    <tr><td>Always the longest candidate, the first of them if several tie</td><td>{pct(a.share_right_by_always_taking_the_longest_choice)}</td><td></td><td>100%</td></tr>
                    <tr><td>A pick made blind</td><td>{pct(a.share_right_by_guessing)}</td><td>{pct(a.share_a_blind_pick_is_a_shortest_choice)}</td><td>{pct(a.share_a_blind_pick_is_a_longest_choice)}</td></tr>
                    <tr><td>The answer key</td><td>100%</td><td>{pct(a.share_of_answers_that_are_a_shortest_choice)}</td><td>{pct(a.share_of_answers_that_are_a_longest_choice)}</td></tr>
                  </tbody>
                </table>
              </div>
              <p>
                {flipped
                  ? <>Dividing by the length does not remove the preference. It reverses it: the per-character rule picks a shortest candidate less often than the key does and a longest one more often.{shortGroup && longGroup && shortGroup.mean_per_token < longGroup.mean_per_token && <> The stored scores show where that comes from. The {n(shortGroup.candidates)} candidates of one token have a log-probability of {minus(shortGroup.mean_per_token)} on average, and the {n(longGroup.candidates)} candidates of {longGroup.from} tokens or more have {minus(longGroup.mean_sum)}, which is {minus(longGroup.mean_per_token)} per token. A longer candidate costs more in total and less per token, so the sum favours the short candidates and the sum divided by the length favours the long ones.</>}</>
                  : <>Dividing by the length brings the picks closer to the key’s.</>} The
                accuracy changes by {signedPoints(change)} points between the two rules
                on the same scores. Neither rule is the right one. They are two different tests made from one set of forward passes, and a table has to say which it reports.
              </p>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Position of the candidate</th><th>First</th><th>Second</th><th>Third</th><th>Fourth</th></tr></thead>
                  <tbody>
                    <tr><td>The answer key</td>{a.share_of_answers_by_position.map((s, i) => <td key={i}>{pct(s)}</td>)}</tr>
                    <tr><td>The model’s pick, highest sum</td>{v.share_of_picks_by_position.map((s, i) => <td key={i}>{pct(s)}</td>)}</tr>
                    <tr><td>Questions in which this position holds a shortest candidate</td>{first.map((s, i) => <td key={i}>{pct(s)}</td>)}</tr>
                  </tbody>
                </table>
              </div>
              <p>
                The model’s picks are not spread evenly over the four positions, although it never sees a position:
                each candidate is scored alone, after the question, with no list of options and no letter. What differs
                between positions has to be in the candidates themselves, and the last row shows the largest part of it. The writers of
                these exam questions tended to list the options from short to long, so the first position holds a shortest
                candidate in {pct(first[0], 0)} of the questions. A preference for short answers shows up as a preference for the first option.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="paired">Two models on the same questions</h2>
      <p>
        Most uses of a benchmark are comparisons: is this model better than that one? The README
        gives a rule for its table. The standard error of a difference between two models is
        about <Tex>{String.raw`\sqrt{2}`}</Tex> times the standard error of one, so gaps of a few
        points do not separate two models. That rule is for two models tested on two separate
        samples of questions. Here both models answer the same questions, and that changes the
        arithmetic. Most questions are answered alike by both, right or wrong, and tell you nothing
        about the difference. All the information is in the questions where exactly one of the two
        is right.
      </p>
      <p>
        Write <Tex>{String.raw`b`}</Tex> for the number of questions only the first model gets right
        and <Tex>{String.raw`c`}</Tex> for the number only the second does. The difference in
        accuracy is <Tex>{String.raw`(c - b)/n`}</Tex>. If the two models were equally good, each
        of the <Tex>{String.raw`b + c`}</Tex> questions that only one of them gets right would be a fair coin, and the test asks
        how often fair coins split as unevenly as these did. This is McNemar’s test for two
        proportions measured on the same subjects<Cite id="mcnemar1947" />, and it is the test
        recommended for comparing two classifiers on one test set<Cite id="dietterich1998" />.
      </p>
      <p>
        The README offers a comparison to try it on. Its third row, <code>minimind-3-exam</code>,
        is the released chat model with a small adapter merged in. According to the README, the
        adapter was trained on multiple-choice questions sampled from the test parts of two exam
        benchmarks, C-Eval and the English MMLU, to teach the format of such questions and not
        their answers. The adapter file is published, so both models can be put through the same
        questions.
      </p>
      <Experiment<ServingResult>
        command={`${RUN} score`}
        result="serving.json"
        what={<>ARC-Easy with this lesson’s scorer under the harness’s wrapper: the released chat model, and the same model with the released exam adapter merged in by the repository’s converter.</>}
      >
        {d => {
          const a = d.arc_easy, pair = a?.pairs.find(p => p.first === 'chat_template' && p.second === 'exam_adapter');
          if (!a || !pair) return <NeedsResult command={`${RUN} score`} />;
          return (
            <>
              <Paired pair={pair} first="Released" second="With the adapter" />
              <p>
                {apart(pair.difference, pair.standard_error_as_a_pair)
                  ? <>On this test the adapter changes the outcome, {pair.difference > 0 ? 'for the better' : 'for the worse'}.</>
                  : <>On this test the adapter’s effect cannot be told from no effect at all. It is not that the adapter changes nothing: exactly one of the two models is right on {n(pair.only_the_first_right + pair.only_the_second_right)} questions. The changes go both ways in equal measure.</>}
              </p>
            </>
          );
        }}
      </Experiment>
      <p>
        ARC-Easy scores whole answers. C-Eval, one of the two benchmarks the adapter’s training
        questions came from, has a different format. It is a Chinese exam benchmark of multiple-choice
        questions at four levels of difficulty across 52 subjects<Cite id="huang2023" />. Its
        prompt lists the four options under the letters A to D and the candidates the model is
        scored on are the four letters, one token each. Length cannot matter in this format. What
        can matter is a preference for a letter: large models have been shown to favour particular
        option letters whatever the options say<Cite id="zheng2024" />.
      </p>
      <Experiment<ServingResult>
        command={`${RUN} harness`}
        result="serving.json"
        what={<>C-Eval’s validation split through the harness with the README’s command, for the released chat model and for the model with the exam adapter merged in. The command prints the harness lines to run; <code>{RUN}</code> then reads their per-question records.</>}
      >
        {d => {
          const c = d.ceval, a = c?.released, b = c?.with_the_exam_adapter;
          if (!c || !a) return <NeedsResult command={`${RUN} harness`} />;
          const top = (x: Ceval) => x.share_of_picks_by_letter.indexOf(Math.max(...x.share_of_picks_by_letter));
          return (
            <>
              <pre className="wire" tabIndex={0}>{a.example.text_read}<i>{a.example.text_scored.join(' | ')}</i></pre>
              {englishFor(a.example.text_read) && <p className="unit__english">{englishFor(a.example.text_read)}</p>}
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th></th><th>Accuracy</th><th>± standard error</th>{LETTERS.map(l => <th key={l}>Picks {l}</th>)}</tr></thead>
                  <tbody>
                    <tr><td>Released</td><td>{pct(a.accuracy.share)}</td><td>{points(a.accuracy.standard_error)}</td>{a.share_of_picks_by_letter.map((s, i) => <td key={i}>{pct(s, 0)}</td>)}</tr>
                    {b && <tr><td>With the adapter</td><td>{pct(b.accuracy.share)}</td><td>{points(b.accuracy.standard_error)}</td>{b.share_of_picks_by_letter.map((s, i) => <td key={i}>{pct(s, 0)}</td>)}</tr>}
                    <tr><td>The answer key</td><td></td><td></td>{a.share_of_answers_by_letter.map((s, i) => <td key={i}>{pct(s, 0)}</td>)}</tr>
                  </tbody>
                </table>
              </div>
              <p>
                Above is the text the model reads for the first question, with the four candidates it is scored on.
                The accuracy the table gives pools all {n(a.questions)} questions of the {a.subjects} subjects.
                The released model’s most frequent pick is {LETTERS[top(a)]}, in {pct(a.share_of_picks_by_letter[top(a)], 0)} of the questions,
                where the key has that letter in {pct(a.share_of_answers_by_letter[top(a)], 0)}.
                {b && <> With the adapter the most frequent pick is {LETTERS[top(b)]}, in {pct(b.share_of_picks_by_letter[top(b)], 0)}.</>}
              </p>
              <p>
                Guessing among four letters scores 25%. The released model’s {pct(a.accuracy.share)} is {f1(Math.abs(a.accuracy.share - 0.25) / a.accuracy.standard_error)} of its standard errors from that,
                {Math.abs(a.accuracy.share - 0.25) <= 2 * a.accuracy.standard_error
                  ? <> so on this test it cannot be told from a model that ignores the question.</>
                  : <> so it does better than a model that ignores the question.</>}
                {b && <> With the adapter the accuracy is {f1((b.accuracy.share - 0.25) / b.accuracy.standard_error)} standard errors {b.accuracy.share > 0.25 ? 'above' : 'below'} 25%.</>}
                {b && Math.abs(a.accuracy.share - 0.25) <= 2 * a.accuracy.standard_error && b.accuracy.share - 0.25 > 2 * b.accuracy.standard_error && <> What the adapter does here is move the model from guessing to something better than guessing.</>}
              </p>
              {c.pair && <Paired pair={c.pair} first="Released" second="With the adapter" />}
              {c.pair && (
                <p>
                  {apart(c.pair.difference, c.pair.standard_error_as_a_pair)
                    ? <>On this test the adapter does change the outcome: the gain is larger than twice its standard error.</>
                    : <>On this test the gain is within twice its standard error of zero.</>}
                  {' '}Here the two standard errors are nearly equal, because exactly one of the two models is right on {pct((c.pair.only_the_first_right + c.pair.only_the_second_right) / c.pair.questions, 0)} of
                  the questions. If the right answers of the two were unrelated, both would be right
                  on about {n(Math.round((c.pair.both_right + c.pair.only_the_first_right) * (c.pair.both_right + c.pair.only_the_second_right) / c.pair.questions))} questions,
                  and they are on {n(c.pair.both_right)}. A model that answers mostly by its preference for a letter, and a copy of it with a different preference, behave on this test almost like two unrelated models.
                </p>
              )}
              {b && c.pair && b.questions_where_the_top_two_scores_are_equal !== undefined && b.scored_again_in_32_bit && a.scored_again_in_32_bit && c.pair_scored_again_in_32_bit && (
                <p>
                  One caution about these counts. The README’s command stores the model’s numbers in 16 bits, and with four one-token candidates the
                  two best scores come out exactly equal in {n(b.questions_where_the_top_two_scores_are_equal)} of the adapter’s questions
                  and {n(a.questions_where_the_top_two_scores_are_equal ?? 0)} of the released model’s. The harness then takes whichever tied letter comes first.
                  Scoring the harness’s own prompts again in 32 bits with <code>{RUN} letters</code> leaves {n(a.scored_again_in_32_bit.questions_where_the_top_two_scores_are_equal + b.scored_again_in_32_bit.questions_where_the_top_two_scores_are_equal)} ties,
                  changes {n(b.scored_again_in_32_bit.questions_where_the_pick_differs_from_the_harness)} of the adapter’s picks and {n(a.scored_again_in_32_bit.questions_where_the_pick_differs_from_the_harness)} of the released model’s,
                  and counts {n(a.scored_again_in_32_bit.accuracy.right)} and {n(b.scored_again_in_32_bit.accuracy.right)} right answers.
                  The pair is then split {n(c.pair_scored_again_in_32_bit.only_the_first_right)} to {n(c.pair_scored_again_in_32_bit.only_the_second_right)}, a
                  difference of {signedPoints(c.pair_scored_again_in_32_bit.difference)} points ± {points(c.pair_scored_again_in_32_bit.standard_error_as_a_pair)}.
                  {apart(c.pair.difference, c.pair.standard_error_as_a_pair) === apart(c.pair_scored_again_in_32_bit.difference, c.pair_scored_again_in_32_bit.standard_error_as_a_pair)
                    ? <> The conclusion does not depend on how the ties fall.</>
                    : <> The conclusion changes with the number type, so this test cannot settle the question.</>}
                </p>
              )}
            </>
          );
        }}
      </Experiment>

      <Deeper title="Where the two standard errors come from">
        <p>
          Give each question a value of 1 if the model answers it right and 0 if not. The accuracy
          is the mean of these values, <Tex>{String.raw`\hat p = \tfrac{1}{n}\sum_i x_i`}</Tex>. If the
          questions are a random sample of the questions that could have been asked, each
          <Tex>{String.raw`\,x_i`}</Tex> has variance <Tex>{String.raw`p(1-p)`}</Tex> and the mean of
          <Tex>{String.raw`\,n`}</Tex> of them has variance <Tex>{String.raw`p(1-p)/n`}</Tex>, whose square
          root is the formula above. The randomness in this number is the choice of questions. It
          says nothing about seeds, since scoring by likelihood has none.
        </p>
        <p>
          For two models on the same questions, look at the difference on each
          question, <Tex>{String.raw`d_i = y_i - x_i`}</Tex>. It is <Tex>{String.raw`+1`}</Tex> on
          the <Tex>{String.raw`c`}</Tex> questions only the second model gets
          right, <Tex>{String.raw`-1`}</Tex> on the <Tex>{String.raw`b`}</Tex> questions only the first
          does, and 0 elsewhere. Its mean is the difference in accuracy, and its variance gives
        </p>
        <Tex block>{String.raw`\text{SE}(\hat p_2 - \hat p_1) = \frac{1}{n}\sqrt{\,b + c - \frac{(c-b)^2}{n}\,}.`}</Tex>
        <p>
          Compare this with the rule for separate
          tests, <Tex>{String.raw`\sqrt{p_1(1-p_1)/n + p_2(1-p_2)/n}`}</Tex>. The paired value depends
          almost only on <Tex>{String.raw`b + c`}</Tex>, the number of questions that exactly one
          of the two models gets right. Two models that are mostly right on the same questions, such
          as a model and a lightly tuned copy of it, have a small <Tex>{String.raw`b + c`}</Tex> and
          a paired standard error well below the rule’s. Two models whose right answers are
          unrelated have a large <Tex>{String.raw`b + c`}</Tex>, and the two formulas give nearly the same value. The
          experiments above print both.
        </p>
        <p>
          McNemar’s test uses the same two counts. Under the hypothesis that the models are
          equally good, <Tex>{String.raw`c`}</Tex> is a draw from a binomial distribution
          with <Tex>{String.raw`b + c`}</Tex> trials and probability one half. The exact version, used
          here, adds up the probabilities of all splits at least as uneven as the one observed. The
          version in McNemar’s paper compares <Tex>{String.raw`(b - c)^2/(b + c)`}</Tex> with a
          chi-squared distribution with one degree of freedom, which is the same test for large
          counts<Cite id="mcnemar1947" />.
        </p>
      </Deeper>

      <h2 id="readme">The README’s rows, counted</h2>
      <p>
        Now back to the table this part of the lesson started from. A percentage on a fixed test
        is a count of questions in disguise, and for a procedure with no sampling the count is the
        thing to compare, with the caution of the last section: scores held in 16 bits can tie
        exactly, and the order of the candidates then decides. The README’s two rows hold seven
        figures each, and this lesson ran two of the seven tests. Each cell below turns one of
        those four figures back into the number of right answers it implies, next to what the
        harness counted on this machine, with the README’s command as printed and with its
        template option left off. For the released model’s row the weights are the published
        ones. For the adapter’s row they are the released adapter merged into those weights by
        the repository’s converter on this machine{data?.history?.a_folder_is_published_under_the_adapter_row_s_name === false ? ', because the author publishes no folder under that row’s name' : ''}.
      </p>
      <Experiment<ServingResult>
        command={`${RUN} harness`}
        result="serving.json"
        what={<>Twelve runs of the harness on two tests: the released chat model, the model with the exam adapter merged in, and the first weight file the author published, each with and without <code>--apply_chat_template</code>. The command prints the twelve lines to run. Run <code>{RUN} history</code> before them, because it fetches the first weight file.</>}
      >
        {d => {
          const cells = (d.readme_cells ?? []).filter(c => c.questions !== undefined && c.readme_right !== undefined);
          if (cells.length === 0) return <NeedsResult command={`${RUN} harness`} />;
          const name = (c: Cell) => `${c.test === 'arc' ? 'ARC-Easy' : 'C-Eval'}, ${c.model === 'minimind-3' ? 'released' : 'with the adapter'}`;
          const off = (c: Cell, v?: number) => (v === undefined ? '' : v === c.readme_right ? `${n(v)}, the same` : `${n(v)}, ${v > c.readme_right! ? '+' : '−'}${Math.abs(v - c.readme_right!)}`);
          const exact = cells.filter(c => c.with_the_template === c.readme_right || c.without_the_template === c.readme_right);
          const RUNS = [['with_the_template', 'with the option'], ['without_the_template', 'without the option']] as const;
          // Runs whose count differs from the README's, but only by how exact ties at the top were broken.
          const insideTies = cells.flatMap(c => RUNS.flatMap(([k, words]) => {
            const t = c[`${k}_ties`], v = c[k];
            return t && v !== undefined && v !== c.readme_right && t.right_if_every_tie_went_against_the_key <= c.readme_right! && c.readme_right! <= t.right_if_every_tie_went_to_the_key ? [{ c, t, v, words }] : [];
          }));
          const h = d.history, changes = h?.revisions.filter(r => r.weight_file_sha256 && r.weight_file_changed) ?? [];
          const base = cells.filter(c => c.model === 'minimind-3' && c.first_weights_with_the_template !== undefined);
          const FIRST_RUNS = [['first_weights_with_the_template', 'with the option'], ['first_weights_without_the_template', 'without the option']] as const;
          const firstNotes = base.map(c => {
            const runs = FIRST_RUNS.map(([k, words]) => ({ words, count: c[k] ?? NaN, ties: c[`${k}_ties`] }));
            const nearest = [...runs].sort((x, y) => Math.abs(x.count - c.readme_right!) - Math.abs(y.count - c.readme_right!))[0];
            return { c, hit: runs.find(r => r.count === c.readme_right), nearest };
          });
          const firstHits = firstNotes.filter(x => x.hit);
          const day = (iso: string) => new Date(`${iso}T00:00:00Z`).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
          const gain = (test: Cell['test'], key: 'readme_right' | 'with_the_template' | 'without_the_template') => {
            const a = cells.find(c => c.test === test && c.model === 'minimind-3')?.[key], b = cells.find(c => c.test === test && c.model === 'minimind-3-exam')?.[key];
            return a === undefined || b === undefined ? null : b - a;
          };
          const show = (v: number | null) => (v === null ? 'not run' : `${v < 0 ? '−' : '+'}${Math.abs(v)}`);
          const arc = cells.filter(c => c.test === 'arc' && c.with_the_template_per_character !== undefined && c.without_the_template_per_character !== undefined);
          const perCharacterHits = cells.filter(c => c.test === 'arc' && (c.with_the_template_per_character === c.readme_right || c.without_the_template_per_character === c.readme_right));
          const lettersAgree = cells.filter(c => c.test === 'ceval').every(c => c.with_the_template_per_character === c.with_the_template && c.without_the_template_per_character === c.without_the_template);
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long data--heads">
                  <thead><tr><th>Row of the README</th><th>Questions</th><th>The README’s figure</th><th>Right answers it implies</th><th>Counted here, with the option</th><th>Counted here, without it</th></tr></thead>
                  <tbody>
                    {cells.map(c => (
                      <tr key={c.test + c.model}><td>{name(c)}</td><td>{n(c.questions!)}</td><td>{c.readme_percent}%</td><td>{n(c.readme_right!)}</td><td>{off(c, c.with_the_template)}</td><td>{off(c, c.without_the_template)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                {exact.length === 0
                  ? <>None of the four README figures tested here is reproduced to the question by either command.</>
                  : <>{exact.length === cells.length ? 'All' : exact.length} of the {cells.length} README figures tested here {exact.length === 1 ? 'is' : 'are'} reproduced to the question: {exact.map(name).join('; ')}.</>}
                {insideTies.map(({ c, t, v, words }) => (
                  <span key={name(c) + words}> In the {c.test === 'arc' ? 'ARC-Easy' : 'C-Eval'} run of the {c.model === 'minimind-3' ? 'released model' : 'model with the adapter'}, made {words}, the two best scores are exactly equal
                    in {n(t.questions_where_the_top_two_scores_are_equal)} questions. The {n(v)} in the table takes the first of the tied candidates each time. Counted with every tie against the key the run
                    has {n(t.right_if_every_tie_went_against_the_key)} right answers, and with every tie for it {n(t.right_if_every_tie_went_to_the_key)}. The
                    README’s {n(c.readme_right!)} lies in between, so this cell agrees with the README as far as a 16-bit run can tell.</span>
                ))}
                {' '}The harness version used here is {d.harness_arc_easy?.version}. The README does not give the one behind its table, and this lesson has not tested whether another version counts differently.
              </p>
              {h && changes.length > 1 && (
                <>
                  <p>
                    The rows for the released model are the ones left over, and the history of the files gives one more thing to test.
                    The README’s row for the released model entered the repository on {day(h.readme_rows['minimind-3'].date)}, and the row for the
                    adapter on {day(h.readme_rows['minimind-3-exam'].date)}. The folder the author publishes
                    as <code>{h.published_folder}</code> has held {changes.length === 2 ? 'two' : changes.length} weight files: one uploaded
                    on {day(changes[0].date)} and its replacement on {day(changes[changes.length - 1].date)}{changes[changes.length - 1].date > h.readme_rows['minimind-3'].date && changes[changes.length - 1].date < h.readme_rows['minimind-3-exam'].date ? ', between the two rows' : ''}.
                    {' '}{h.first_weights_against_today_s.tensors_equal_bit_for_bit === 0 ? 'None' : n(h.first_weights_against_today_s.tensors_equal_bit_for_bit)} of
                    the {h.first_weights_against_today_s.tensors} tensors {h.first_weights_against_today_s.tensors_equal_bit_for_bit === 1 ? 'is' : 'are'} the same in the two files{h.first_weights_against_today_s.other_files_with_the_same_text === h.first_weights_against_today_s.other_files ? ', while the tokenizer, the template and the configuration did not change' : ''}.
                    The command <code>{RUN} history</code> reads both histories and fetches the first weight file. The harness can then be run on it.
                  </p>
                  {base.length > 0 && (
                    <>
                      <div className="table-wrap">
                        <table className="data data--long data--heads">
                          <thead><tr><th>Released model’s row</th><th>Right answers the README implies</th><th>First weight file, with the option</th><th>First weight file, without it</th><th>Today’s weight file, with the option</th></tr></thead>
                          <tbody>
                            {base.map(c => (
                              <tr key={c.test}><td>{c.test === 'arc' ? 'ARC-Easy' : 'C-Eval'}</td><td>{n(c.readme_right!)}</td><td>{off(c, c.first_weights_with_the_template)}</td><td>{off(c, c.first_weights_without_the_template)}</td><td>{off(c, c.with_the_template)}</td></tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <p>
                        {firstNotes.map(({ c, hit, nearest }) => (
                          <span key={c.test}>
                            {hit
                              ? <>On {c.test === 'arc' ? 'ARC-Easy' : 'C-Eval'}, the first weight file run {hit.words} gives the README’s count to the question, {n(c.readme_right!)}. </>
                              : <>On {c.test === 'arc' ? 'ARC-Easy' : 'C-Eval'}, the nearer of its two runs, the one {nearest.words}, gives {n(nearest.count)} against the README’s {n(c.readme_right!)}{nearest.ties ? <>, and its ties allow only {n(nearest.ties.right_if_every_tie_went_against_the_key)} to {n(nearest.ties.right_if_every_tie_went_to_the_key)}</> : null}. </>}
                          </span>
                        ))}
                        {firstHits.length === firstNotes.length
                          ? <>The released model’s row was measured on a weight file that is no longer the published one.</>
                          : firstHits.length > 0
                            ? <>An exact match on {firstHits.length === 1 ? 'one test' : `${firstHits.length} tests`} of {firstNotes.length === 2 ? 'two' : firstNotes.length} is a hint and not an explanation. It fits a row measured on the first weight file{new Set(firstHits.map(x => x.hit!.words)).size === 1 ? `, ${firstHits[0].hit!.words}` : ''}, but the other figure does not follow from that setup on this machine, and the counts in this table lie close enough together for one of them to land on a README figure by chance.</>
                            : <>The first weight file does not give the README’s counts either. The released model’s row stays unexplained.</>}
                      </p>
                    </>
                  )}
                </>
              )}
              <div className="table-wrap">
                <table className="data data--long data--heads">
                  <thead><tr><th>Questions the adapter gains</th><th>By the README’s two rows</th><th>Counted here, both runs with the option</th><th>Counted here, both runs without it</th></tr></thead>
                  <tbody>
                    {(['arc', 'ceval'] as const).map(t => (
                      <tr key={t}><td>{t === 'arc' ? 'ARC-Easy' : 'C-Eval'}</td><td>{show(gain(t, 'readme_right'))}</td><td>{show(gain(t, 'with_the_template'))}</td><td>{show(gain(t, 'without_the_template'))}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {arc.length === 2 && (
                <p>
                  The harness prints a second figure for every run: the accuracy when each candidate’s sum is divided by its
                  length in characters, the rule of the section on length. On ARC-Easy that rule
                  counts {arc.map(c => `${n(c.with_the_template_per_character!)} with the option and ${n(c.without_the_template_per_character!)} without it for the ${c.model === 'minimind-3' ? 'released model' : 'model with the adapter'}`).join(', and ')}.
                  {' '}{perCharacterHits.length === 0 ? 'None of those equals a figure of the README either.' : `Of those, ${perCharacterHits.map(name).join(' and ')} ${perCharacterHits.length === 1 ? 'equals its' : 'equal their'} README figure.`}
                  {lettersAgree && <> On C-Eval the candidates are single letters, and the two rules count the same.</>}
                </p>
              )}
              <p>
                The second table is the comparison the README’s third row exists to make, and it is where the setup matters most.
                A gain is only the adapter’s when both of its rows were made the same way: if one row of a pair had the option
                and the other did not, their difference measures the option as well as the adapter. The lesson can say what each
                command gives on this machine and which of the README’s figures that comes nearest to. It cannot say how the
                README’s rows were made.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="convert">The same weights in another layout</h2>
      <p>
        The harness, and every other program outside this repository, knows nothing of the
        class <code>MiniMindForCausalLM</code>. What such programs know is the transformers library
        and the model classes that ship with it. The converter’s default path therefore does not
        export this repository’s class. It builds the library’s own class for Qwen3, a published
        model family, and loads MiniMind’s weights into it.
      </p>
      <Code
        source={convertSource}
        file="scripts/convert_model.py"
        show={[
          { from: 'def convert_torch2transformers(torch_path, transformers_path, dtype=torch.float16):', lines: 23 },
          { from: 'qwen_model.load_state_dict(state_dict, strict=True)', lines: 3 },
          { from: 'def convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path, lora_rank=16):', lines: 7 },
        ]}
        notes={[
          { at: 'common_config = {', text: 'Eleven numbers describe the architecture: sizes, counts of layers and heads, the constant of the normalisation and the base of the rotary position code. They are copied from MiniMind’s configuration into Qwen3’s.' },
          { at: 'qwen_model.load_state_dict(state_dict, strict=True)', text: 'The whole conversion. Strict loading fails if any tensor is missing, extra or of the wrong shape, so its success means that MiniMind names and shapes every parameter exactly as the library’s Qwen3 class does. The model built in lessons 3 to 5 is that architecture.' },
          { at: 'qwen_model = qwen_model.to(dtype)  # 转换模型权重精度', text: 'The comment reads “convert the precision of the model’s weights”. The folder is written with 16-bit values, which is where the harness’s 16-bit arithmetic came from.' },
          { at: 'merge_lora(lm_model, lora_path, merged_torch_path)', text: 'An adapter from lesson 9 is two small matrices beside a large one. Merging multiplies them, adds the product to the large matrix and saves a weight file with no adapter in it, which the function above can then convert.' },
        ]}
      />
      <Experiment<ServingResult>
        command={`${RUN} convert`}
        result="serving.json"
        what={<>The repository’s converter, run on the released chat model and on the same model with the exam adapter merged in, and the folder it writes compared with the model it came from.</>}
      >
        {d => {
          const c = d.convert;
          if (!c) return <NeedsResult command={`${RUN} convert`} />;
          const r = c.against_the_repository_s_class, m = c.merged_adapter, folder = c.against_the_published_folder;
          const saved = c.weight_file_megabytes - c.files['model.safetensors'] / 1e6;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <tbody>
                    <tr><td>Tensors in the weight file, and tensors the library’s class expects</td><td>{c.tensors_in_the_weight_file} and {c.tensors_the_library_s_class_expects}, {c.same_names_and_shapes ? 'with the same names and shapes' : 'which do not all match'}</td></tr>
                    <tr><td>Class named in the written configuration</td><td>{c.class_written_in_the_config}</td></tr>
                    <tr><td>Size of the weight file, and of the weights in the folder</td><td>{f1(c.weight_file_megabytes)} MB and {mb(c.files['model.safetensors'])} MB</td></tr>
                    <tr><td>Largest difference in a logit between the two classes, over {r.positions} positions of {r.texts} prompts</td><td>{r.largest_logit_difference.toFixed(5)}, where the largest logit is {f1(r.largest_logit)}</td></tr>
                    <tr><td>Positions where both classes rank the same token first</td><td>{r.positions_with_the_same_top_token} of {r.positions}</td></tr>
                    {folder && <tr><td>Tensors equal, bit for bit, to the folder the author publishes</td><td>{folder.tensors_equal_bit_for_bit} of {folder.tensors}</td></tr>}
                  </tbody>
                </table>
              </div>
              <p>
                The two classes compute the same function: with the same weights, their outputs agree to the last digits of
                32-bit arithmetic. The folder’s weights are {f1(saved)} MB smaller than the weight file. Lesson 3 found that the
                output layer and the embedding table are one matrix; the weight file stores it under both names, and the folder
                stores it once. At 6,400 rows of 768 values of two bytes, that matrix is {(6400 * 768 * 2 / 1e6).toFixed(1)} MB.
              </p>
              <p>
                Merging the exam adapter changed {m.matrices_changed} of the model’s {m.matrices} weight matrices,
                and {pct(m.values_changed_in_the_16_bit_file / m.values_in_those_matrices)} of the stored values in them.
                The adapter file is {f1(m.adapter_megabytes)} MB. The merged model’s logits are
                within {m.largest_logit_difference_between_merged_and_kept_beside.toFixed(3)} of the model with the adapter kept beside
                its weights, a difference that comes from rounding the merged matrices to 16 bits. The adapter itself moves a logit
                by as much as {f1(m.largest_logit_difference_the_adapter_makes)}.
              </p>
            </>
          );
        }}
      </Experiment>
      <p>
        The file has a second converter, <code>convert_torch2transformers_minimind</code>, which
        keeps this repository’s class. A folder written that way can only be loaded by running the
        Python file stored with it, which is what the option <code>trust_remote_code</code> permits,
        and that converter also turns off the library’s safer weight format. The default path needs
        neither: its configuration names a class the library already has, and the comparison
        above loaded the folder with the library alone.
      </p>

      <h2 id="server">A server in one file</h2>
      <p>
        Programs talk to language models over HTTP, and nearly all of them speak one dialect:
        a <code>POST</code> to <code>/v1/chat/completions</code> with a list of messages, answered
        with a JSON object that holds the reply. <code>scripts/serve_openai_api.py</code> implements
        that one route in {serverSource.trimEnd().split(/\r?\n/).length} lines, enough for client programs written for the large hosted models
        to talk to MiniMind.
      </p>
      <Code
        source={serverSource}
        file="scripts/serve_openai_api.py"
        show={[
          { from: 'return model.half().eval().to(device), tokenizer', lines: 1 },
          { from: 'class ChatRequest(BaseModel):', lines: 10 },
          { from: 'class CustomStreamer(TextStreamer):', lines: 10 },
          { from: 'new_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools or None, open_thinking=open_thinking)', lines: 24 },
          { from: 'return StreamingResponse(', lines: 11 },
          { from: 'uvicorn.run(app, host="0.0.0.0", port=8998)', lines: 1 },
        ]}
        notes={[
          { at: 'model: str', text: 'The request must name a model, because clients always send one. The server never reads the field: there is one model, loaded at start.' },
          { at: 'max_tokens: int = 8192', text: 'A request that does not set a cap gets 8,192 new tokens. The model usually ends its reply long before that. The section on what the server leaves out shows when this default costs something.' },
          { at: 'stream: bool = True', text: 'Streaming is the default here. In the API this server imitates, it is off unless asked for.' },
          { at: 'self.queue.put(text)', text: 'The library’s streamer receives token ids from the generation loop and decodes them. It holds text back until it forms whole words or characters, then calls this method. This subclass puts each piece on a queue instead of printing it.' },
          { at: 'Thread(target=_generate).start()', text: 'Generation runs in its own thread so that the function can hand pieces to the client while the model is still working. Nothing keeps a handle to the thread, and nothing can stop it.' },
          { at: '(f"data: {chunk}\\n\\n" for chunk in generate_stream_response(', text: 'The wire format of a stream: each piece is one line that starts with “data: ”, followed by an empty line. This is the browser standard called server-sent events, declared by the media type at the end of the same call.' },
          { at: 'uvicorn.run(app, host="0.0.0.0", port=8998)', text: 'The address 0.0.0.0 means every network interface of the machine. The server has no key and no login, so as written it answers anyone who can reach port 8998.' },
        ]}
      />
      <p>
        A request without streaming is the simple path: render the messages through the chat
        template, generate, decode, return one object. A streamed request does the same work but
        hands back each piece of text as soon as it exists. Both paths end in the
        same <code>model.generate</code> of lesson 6.
      </p>
      <Experiment<ServingResult>
        command={`${RUN} serve`}
        result="serving.json"
        what={<>The server started inside the lab script, bound to {data?.serve ? data.serve.address_used_here : '127.0.0.1'} so that only this machine can reach it, on the processor, with the script’s own loading code. One question is asked without sampling, first in one piece and then as a stream, with a cap of {data?.serve ? data.serve.in_one_piece.token_cap : ''} new tokens.</>}
      >
        {d => {
          const s = d.serve;
          if (!s) return <NeedsResult command={`${RUN} serve`} />;
          const one = s.in_one_piece, st = s.as_a_stream, lib = s.client_library;
          const cut = one.new_tokens >= one.token_cap;
          return (
            <>
              <div className="replies">
                <div className="replies__group">
                  <h4><Shown text={one.question} /></h4>
                  <p><span className="replies__cut">In one piece, {one.new_tokens} tokens, finish reason “{one.finish_reason}”: </span><Shown text={one.content} /></p>
                </div>
              </div>
              <p>The first lines of the same reply as a stream, and its last two:</p>
              <Wire lines={[...st.first_lines.filter(l => l), '…', ...st.last_lines]} />
              <div className="table-wrap">
                <table className="data data--long">
                  <tbody>
                    <tr><td>Fields of the reply in one piece</td><td>{one.keys.join(', ')}</td></tr>
                    <tr><td>Fields of a streamed event</td><td>{st.keys_of_an_event.join(', ')}</td></tr>
                    <tr><td>Events in the stream, for {st.new_tokens} tokens</td><td>{st.events}</td></tr>
                    <tr><td>The streamed text is the text in one piece</td><td>{st.same_text_as_in_one_piece ? 'yes' : 'no'}</td></tr>
                    <tr><td>Time to the first event, and to the last</td><td>{st.seconds_to_the_first_event.toFixed(2)} s and {st.seconds.toFixed(2)} s</td></tr>
                    <tr><td>The stream ends with a line <code>data: [DONE]</code></td><td>{st.ends_with_a_done_line ? 'yes' : 'no'}</td></tr>
                    <tr><td>The reply counts its tokens in a <code>usage</code> field</td><td>{one.has_a_usage_count ? 'yes' : 'no'}</td></tr>
                    <tr><td>The standard client library reads the reply in one piece</td><td>{lib.in_one_piece.worked ? (lib.in_one_piece.same_text ? 'yes, same text' : 'yes, different text') : `no: ${lib.in_one_piece.error}`}</td></tr>
                    <tr><td>The standard client library reads the stream</td><td>{lib.as_a_stream.worked ? `yes, ${lib.as_a_stream.chunks} chunks${lib.as_a_stream.same_text ? ', same text' : ''}${lib.as_a_stream.a_chunk_has_an_id ? '' : ', none with an id'}` : `no: ${lib.as_a_stream.error}`}</td></tr>
                    <tr><td>The standard client library lists the server’s models</td><td>{lib.listing_models.worked ? 'yes' : 'no, the route does not exist'}</td></tr>
                  </tbody>
                </table>
              </div>
              <p>
                Streaming does not make the reply arrive sooner. It makes the first words arrive sooner:
                after {st.seconds_to_the_first_event.toFixed(2)} s in place of {one.seconds.toFixed(2)} s for the whole reply.
                {cut && one.finish_reason === 'stop' && <> The reply was cut by the cap of {one.token_cap} tokens in the middle of a sentence, and the server still reports the finish reason “stop”. The code has two reasons, “stop” and “tool_calls”, and no way to say that a reply ran out of room.</>}
                {' '}The server sends less than the API it imitates: {st.keys_of_an_event.length === 1 ? 'an event carries only its piece of text, with no id' : 'an event carries few fields'}, there is no closing line and no token count.
                {lib.in_one_piece.worked && lib.as_a_stream.worked && <> The client library tolerates all of that, which is why this small file is enough for the client library tested here.</>}
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="fields">Sorting a stream into fields</h2>
      <p>
        The model writes one flat string. Lessons 8 and 13 saw what is inside it: a thought
        between <code>&lt;think&gt;</code> tags, a tool call between <code>&lt;tool_call&gt;</code> tags,
        and the answer itself. A client expects those in three separate fields. For a reply in one
        piece that is a regular expression over the finished text. For a stream it has to be done
        on text that is still arriving, and the difficulty is that a tag can arrive split across
        two pieces.
      </p>
      <Code
        source={serverSource}
        file="scripts/serve_openai_api.py"
        show={[
          { from: 'def parse_response(text):', lines: 10 },
          { from: 'thinking_ended = not bool(open_thinking)', lines: 1 },
          { from: "marker = '<tool_call>' if thinking_ended else '</think>'", lines: 20 },
          { from: 'yield json.dumps({"choices": [{"delta": {}, "finish_reason": "tool_calls" if tool_count else "stop"}]}, ensure_ascii=False)', lines: 1 },
        ]}
        notes={[
          { at: "elif '</think>' in text:", text: 'When thinking is switched on, the chat template itself writes the opening tag at the end of the prompt, so the reply holds only the closing tag. This branch covers that case. If the closing tag never comes, neither branch matches and the whole reply stays in the content.' },
          { at: 'thinking_ended = not bool(open_thinking)', text: 'The streaming path starts from what was asked for. With thinking switched on, everything is a thought until the closing tag is seen.' },
          { at: "marker = '<tool_call>' if thinking_ended else '</think>'", text: 'One tag is watched for at a time: the end of the thought while thinking, the start of a tool call after it.' },
          { at: 'keep = next((n for n in range(len(marker) - 1, 0, -1)', text: 'If the text so far ends with the first few characters of the tag, those characters are held back and not sent, since the next piece may complete the tag. Everything before them is safe to send.' },
        ]}
      />
      <Experiment<ServingResult>
        command={`${RUN} serve`}
        result="serving.json"
        what={<>The same question with thinking switched on, at two caps on new tokens, each asked as a stream and in one piece. Then a question that needs a tool, with one tool offered.</>}
      >
        {d => {
          const s = d.serve;
          if (!s) return <NeedsResult command={`${RUN} serve`} />;
          const tool = s.tool.in_one_piece.message.tool_calls?.[0];
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long data--heads">
                  <thead><tr><th>Cap on new tokens</th><th>Tokens written</th><th>Stream: characters of reasoning</th><th>Stream: characters of content</th><th>One piece: characters of reasoning</th><th>One piece: characters of content</th></tr></thead>
                  <tbody>
                    {s.thinking.map(t => (
                      <tr key={t.token_cap}>
                        <td>{n(t.token_cap)}</td><td>{n(t.new_tokens)}</td><td>{n(t.as_a_stream.reasoning_characters)}</td><td>{n(t.as_a_stream.content_characters)}</td>
                        <td>{n(t.in_one_piece.reasoning_characters)}</td><td>{n(t.in_one_piece.content_characters)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {s.thinking.some(t => t.as_a_stream.reasoning_characters > 0 && t.in_one_piece.reasoning_characters === 0) && (
                <p>
                  The two paths disagree about a thought that does not finish. Where the cap cut the reply before the closing tag,
                  the stream labelled every character as reasoning and the reply in one piece labelled the same characters as content.
                  The stream knows that thinking was asked for; the regular expression only knows what it finds in the text.
                </p>
              )}
              <div className="replies">
                <div className="replies__group">
                  <h4>Reasoning as streamed, at a cap of {s.thinking[0].token_cap} tokens</h4>
                  <p><Shown text={s.thinking[0].as_a_stream.reasoning} /></p>
                </div>
                <div className="replies__group">
                  <h4><Shown text={s.tool.question} /> One tool offered: {s.tool.tool}</h4>
                  <p>
                    <span className="replies__cut">In one piece, finish reason “{s.tool.in_one_piece.finish_reason}”: </span>
                    {tool ? <>{tool.function.name} with the arguments <Shown text={tool.function.arguments} /></> : <Shown text={s.tool.in_one_piece.message.content} />}
                  </p>
                  <p>
                    <span className="replies__cut">As a stream, finish reason “{s.tool.stream.finish_reason}”: </span>
                    {s.tool.stream.events_with_a_tool_call.length} event{s.tool.stream.events_with_a_tool_call.length === 1 ? '' : 's'} with a tool call{s.tool.stream.content ? <>, and the text {s.tool.stream.content}</> : ', and no text'}
                  </p>
                </div>
              </div>
              <p>
                The server does not run the tool. It reports that the model asked for one and stops. Running it, and sending
                the result back as a message with the role <code>tool</code> in a second request, is the client’s job. The loop that
                lesson 13’s trainer ran inside one process is here split between two programs.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="limits">What the server leaves out</h2>
      <p>
        The file is short because it is written for one trusting user on one machine. Each thing
        a public service needs and this file lacks can be measured from the outside.
      </p>
      {data?.serve ? (
        <Predict
          id="serving-disconnect"
          question={<>A client asks for a long text with a cap of {data.serve.client_leaves.token_cap} new tokens, reads the first event of the stream, and closes the connection. How many tokens does the model generate for this request?</>}
          answer={{ kind: 'choice', options: ['One or two: generation stops when the connection closes', `About half of the ${data.serve.client_leaves.token_cap}`, `All ${data.serve.client_leaves.token_cap}, as if the client were still there`], correct: data.serve.client_leaves.new_tokens >= data.serve.client_leaves.token_cap ? 2 : data.serve.client_leaves.new_tokens <= 3 ? 0 : 1 }}
        >
          <p>
            {n(data.serve.client_leaves.new_tokens)} tokens. The client left
            after {data.serve.client_leaves.seconds_until_the_client_left.toFixed(2)} s and the model kept running
            for another {f1(data.serve.client_leaves.seconds_the_model_kept_running_after)} s. The web framework stops
            reading the queue when the connection closes, but the thread that fills the queue was started with no way to
            stop it. With the default cap of {n(data.serve.client_leaves.default_token_cap)} tokens, a reply that does not
            reach its end token keeps a processor busy for that long with nobody listening.
          </p>
        </Predict>
      ) : <NeedsResult command={`${RUN} serve`} />}
      <Experiment<ServingResult>
        command={`${RUN} serve`}
        result="serving.json"
        what={<>Several clients asking at the same moment, requests the server should refuse, and the speed of generation with 16-bit and with 32-bit values. All on the processor with {data?.serve ? data.serve.threads : ''} threads. Speeds depend on what else the machine is doing; the processor was {data?.serve ? data.serve.processor_in_use_before_the_timings_percent.toFixed(0) : ''}% busy before these timings.</>}
      >
        {d => {
          const s = d.serve;
          if (!s) return <NeedsResult command={`${RUN} serve`} />;
          const alone = s.clients_at_once[0], most = s.clients_at_once[s.clients_at_once.length - 1], r = s.refusals;
          const speed = s.tokens_a_second_on_this_processor, forward = s.seconds_to_score_a_question;
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Clients at once</th><th>Tokens a second, each client</th><th>Tokens a second, all together</th><th>Seconds until all are answered</th></tr></thead>
                  <tbody>
                    {s.clients_at_once.map(c => <tr key={c.clients}><td>{c.clients}</td><td>{f1(c.tokens_a_second_each)}</td><td>{f1(c.tokens_a_second_in_total)}</td><td>{f2(c.seconds)}</td></tr>)}
                  </tbody>
                </table>
              </div>
              <p>
                Each request runs its own generation loop in its own thread, on the one copy of the model.
                With {most.clients} clients each one gets {f1(most.tokens_a_second_each)} tokens a second where a lone client
                gets {f1(alone.tokens_a_second_each)}. Nothing queues the requests and nothing batches them: the loops only compete
                for the same processor cores. Servers built for load put the waiting requests into one batch, so that a single
                forward pass advances all of them by a token.
              </p>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Request</th><th>HTTP status</th></tr></thead>
                  <tbody>
                    <tr><td>No <code>model</code> field</td><td>{r.no_model_field.status}</td></tr>
                    <tr><td>A model name the server has never heard of</td><td>200, answered as “{r.any_model_name}”</td></tr>
                    <tr><td>A temperature of −1</td><td>{r.negative_temperature.status}</td></tr>
                    <tr><td>A user message with no content</td><td>{r.a_message_without_content.status}</td></tr>
                    <tr><td>A role the chat template does not know</td><td>{r.a_role_the_template_does_not_know.status}</td></tr>
                    <tr><td>An empty list of messages, in one piece</td><td>{r.no_messages_in_one_piece.status}</td></tr>
                    <tr><td>An empty list of messages, as a stream</td><td>{r.no_messages_as_a_stream.status}</td></tr>
                  </tbody>
                </table>
              </div>
              <p>
                The request class checks types and the sign of the temperature, and the web framework turns a failed check into
                status 422. Nothing checks the messages themselves.
                {r.a_message_without_content.status === 200 && <> A message with no content is rendered as an empty turn and answered.</>}
                {r.no_messages_in_one_piece.status >= 500 && r.no_messages_as_a_stream.status === 200 && <> An empty list makes the library fail when it looks for the first message, before the template is rendered. In one piece that becomes status {r.no_messages_in_one_piece.status}. As a stream the status is 200, because the headers were sent before that code ran, and the error arrives as the stream’s only event.</>}
              </p>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th></th><th>16-bit values</th><th>32-bit values</th></tr></thead>
                  <tbody>
                    <tr><td>Generating one reply, tokens a second</td><td>{f1(speed['16_bit'])}</td><td>{f1(speed['32_bit'])}</td></tr>
                    {forward && <tr><td>Scoring one ARC-Easy question, all candidates in a batch, milliseconds</td><td>{(forward['16_bit'] * 1000).toFixed(0)}</td><td>{(forward['32_bit'] * 1000).toFixed(0)}</td></tr>}
                  </tbody>
                </table>
              </div>
              <p>
                Both scripts cast the weights to 16 bits on any device, and the harness does the same when its command says <code>dtype=auto</code>.
                {forward && (forward['16_bit'] > 1.5 * forward['32_bit']
                  ? <> Scoring whole sequences is {f1(forward['16_bit'] / forward['32_bit'])} times slower in 16 bits here, which is most of the time the harness takes on a processor.</>
                  : <> For scoring whole sequences the two take about the same time on this machine.</>)}
                {Math.abs(speed['16_bit'] - speed['32_bit']) < 0.15 * speed['32_bit']
                  ? <> For generating one token at a time the two are close as well.</>
                  : <> Generation runs at {f1(speed['16_bit'])} tokens a second in 16 bits and {f1(speed['32_bit'])} in 32.</>}
                {' '}The cast halves the memory the weights take on a processor as it does on a graphics card. What it does to the time is in the table.
              </p>
            </>
          );
        }}
      </Experiment>
      <p>
        The address is the last item. As written the script listens on every network interface
        with no key, so on a shared network it is an open door to the machine’s processor. This
        lesson bound it to the local address. A server that faces a network needs a key check in
        front of the route, a cap on <code>max_tokens</code> it enforces itself, a limit on
        requests in flight, and a way to stop work nobody is waiting for. None of that would teach
        anything about language models, and the file is better for leaving it out. It shows the
        whole path from a list of messages to tokens on a wire in a form short enough to read.
      </p>

      <h2 id="end">Where the course ends</h2>
      <p>
        The first lesson took one sentence through a tokenizer by hand. This one sent a question
        over HTTP to a model whose every stage has been read, run and measured in between: the
        data, the architecture, four ways of training it and three ways of steering it afterwards.
        The model is small enough that each of those stages fits in a single file and a single
        afternoon of computing. The habits the lessons practised do not depend on that size. Read
        the code before trusting its description. Predict before measuring. Compare against the
        thing that does nothing. Put a standard error next to every difference. And when a number
        in a table cannot be reproduced, say so, and measure what can be measured.
      </p>

      <h2 id="check">Check yourself</h2>
      <Check question="A multiple-choice benchmark is scored without the model writing anything. What is computed instead, and why does that make the score repeatable?">
        <p>
          For each candidate answer, the log-probability the model gives to the candidate’s tokens
          after the question, summed over the tokens. The candidate with the highest sum is the
          pick. Nothing is sampled, so there is no seed: the same weights, the same text and the
          same arithmetic give the same score every time. What can still change it is the text
          around the question and the number type of the arithmetic.
        </p>
      </Check>
      <Check question="Two models score 35.4% and 36.0% on the same 2,376 questions. What do you need to know before saying the second is better?">
        <p>
          How the questions that only one of them gets right are split. A difference of 0.6 points
          is 14 questions. If there are 22 such questions, split 4 to 18, that is strong evidence:
          a fair coin gives a split that uneven about 4 times in 1,000. If there are 600, split
          293 to 307, it is what two equally good models
          produce. The two accuracies alone cannot tell these cases apart, and neither can the
          rule of multiplying a single model’s standard error by the square root of two.
        </p>
      </Check>
      <Check question="Why does ranking candidates by their summed log-probability favour short answers, and what does dividing by the length do?">
        <p>
          Every token contributes a negative term, so a longer candidate needs a higher
          probability per token to reach the same sum. Dividing by the length removes that
          advantage and gives one to long candidates in its place, because a long candidate
          averages its improbable tokens together with many easy ones. The two rules are
          different tests on the same forward passes.
        </p>
      </Check>
      <Check question="The converter loads MiniMind’s weights into the library’s Qwen3 class with strict loading. What does it mean that this succeeds?">
        <p>
          That every parameter of MiniMind has the name and shape the Qwen3 class expects, with
          none missing and none left over. The architecture this course built layer by layer is
          the architecture of a published model family at a smaller size, which is why the
          transformers library, and the benchmark harness built on it, can run this model
          with no code from this repository.
        </p>
      </Check>
      <Check question="A streamed reply is cut off by the client after its first event. Why does the server keep computing?">
        <p>
          Generation runs in a separate thread that writes into a queue, and the response reads
          from the queue. Closing the connection stops the reading. Nothing tells the thread, which
          has no stop signal to check, so it runs until the model writes its end token or the cap
          on new tokens is reached.
        </p>
      </Check>

      <Sources
        groups={[
          {
            title: 'The tests and how they are scored',
            items: [
              { id: 'brown2020', why: 'Section 2.4 describes scoring multiple-choice tasks by comparing the likelihood of each completion, per token for most tasks and divided by an unconditional probability for a few, ARC among them.' },
              { id: 'clark2018', why: 'The ARC question set. Its Easy part is the test this lesson scores.' },
              { id: 'huang2023', why: 'The C-Eval benchmark: multiple-choice questions at four levels of difficulty across 52 subjects.' },
              { id: 'biderman2024', why: 'The evaluation harness the README uses, described by its authors, with the reasons a benchmark number is hard to reproduce.' },
            ],
          },
          {
            title: 'What moves a score besides the model',
            items: [
              { id: 'sclar2024', why: 'Measures how much accuracy moves under changes of prompt formatting that keep the meaning.' },
              { id: 'zheng2024', why: 'Shows that language models favour particular option letters in multiple-choice prompts, and traces it to the letter tokens.' },
            ],
          },
          {
            title: 'Comparing two models',
            items: [
              { id: 'mcnemar1947', why: 'The test for a difference between two proportions measured on the same subjects, built on the cases where the two disagree.' },
              { id: 'dietterich1998', why: 'Compares statistical tests for deciding whether one classifier is better than another, and recommends McNemar’s test when each can be run only once.' },
            ],
          },
        ]}
      />
    </>
  );
}
