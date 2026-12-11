import trainerSource from '@repo/trainer/train_full_sft.py?raw';
import utilsSource from '@repo/trainer/trainer_utils.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { FineTuningRun, englishFor, type DepthCell, type Reply, type TuningSnapshot, type TwoForms, type TwoFormsSide } from './FineTuningDemos';
import './pretraining.css';

interface Budget { steps: number; updates: number; sum_of_learning_rates: number }
interface OrderCheck { snapshot: number; logged_steps: number; from_step: number; to_step: number; correlation_with_the_log: number; correlation_one_batch_later: number }
interface FineTuningResult {
  run: {
    command: string; finished: boolean; last_logged_step: number; conversations: number; steps: number; batch_size: number;
    accumulation_steps: number; learning_rate: number; window: number; seed: number; vocabulary: number; starts_from: string; snapshots: number[];
    interruptions: { last_step_in_the_log: number; continued_from_the_save_at_step: number; cause: string }[];
    logged_twice: { step: number; loss_before_the_stop: number; loss_after_the_restart: number }[];
    pretraining: { learning_rate: number; batch_size: number; accumulation_steps: number; window: number };
  };
  log: { steps: number[]; loss: number[] };
  late_conversations: { from_step: number; to_step: number; conversations: number; with_an_empty_thinking_block: number; tokens_by_kind: Record<string, number> };
  pretraining_texts: { texts_per_group: number; middle_used_at_step: number; steps_of_pretraining: number };
  order_check: OrderCheck | null;
  order_check_after_the_restarts?: OrderCheck | null;
  // The edge is the last position of the pretraining window. Pretraining put ordinary text before it and nothing after it.
  position?: {
    edge: number; pretraining_window: number; share_of_conversations_longer_than_the_pretraining_window: number;
    graded_tokens_before_the_edge: number; graded_tokens_from_the_edge_on: number;
    tokens_by_kind_before_the_edge: Record<string, number>; tokens_by_kind_from_the_edge_on: Record<string, number>; tokens_by_part: Record<string, number>;
    costly_places?: number[];  // where reply text costs the pretrained model more than an even guess: it expects a text to end there
  };
  kinds: string[];
  overlap: {
    conversations_searched: number; characters_compared: number; question_found_in_the_pretraining_file: number; control_pieces_of_the_pretraining_file: number; control_pieces_found: number;
    found_questions_under_this_many_characters?: number; found_questions_that_are_that_short?: number; found_questions_followed_by_the_same_answer?: number;
  };
  budget: { pretraining: Budget; fine_tuning: Budget };
  sixteen_bit: { median_spacing: number; median_size_of_a_weight: number; share_where_one_learning_rate_is_under_half_the_spacing: number };
  data_shape: {
    conversations: number; empty_thinking_block: number; written_reasoning: number; system_turn: number; tools: number; more_than_one_exchange: number; mean_tokens: number; cut_at_the_window: number;
    written_reasoning_in_some_turn?: number; a_second_question_from_the_user?: number; one_question_answered_through_a_tool_call?: number; longer_than_the_pretraining_window?: number;
  };
  system_prompt_share: number;
  empty_think_kept_share: number;
  snapshots: TuningSnapshot[];
  released: {
    graded_loss: number; graded_loss_standard_error: number; loss_by_kind: Record<string, number | null>; pretraining_text_loss: number;
    reply_in_two_forms: TwoForms;
    replies: Record<'chat template' | 'question alone', Reply>[];
  };
  questions: { text: string; english: string | null }[];
  new_tokens: number;
}

const RUN = 'uv run --python .venv python learn/lab/fine_tuning.py';
const TRAIN = 'uv run --python .venv python learn/lab/run_trainer.py local_sft --keep 500,1000,2000,4000,8000,16000,32000 -- train_full_sft.py --epochs 1 --save_weight local_sft --from_weight local_pretrain --save_interval 500';
const { Cite, Sources } = makeReferences(pickReferences([
  'radford2018', 'howard2018', 'devlin2019', 'kingma2015', 'kirkpatrick2017', 'wei2022',
]));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number | null | undefined) => (v === null || v === undefined ? '—' : v.toFixed(2));
const f3 = (v: number) => v.toFixed(3);
const f1 = (v: number) => v.toFixed(1);
// A value that rounds to zero is printed without a sign.
const signed = (v: number, digits = 3) => { const t = Math.abs(v).toFixed(digits); return Number(t) === 0 ? t : `${v < 0 ? '−' : '+'}${t}`; };
const sci = (v: number) => v.toExponential(1);
const REPLY = 'reply text', REASONING = 'written reasoning', END = 'end marker', BREAK = 'line break after the end marker', THINK = 'thinking tags', TOOL = 'tool call tags';
const OTHERS = 'not graded: text of the other turns', MARKERS = 'not graded: turn markers and role names';
const ASKED = 'what the user asked', DECLARED = 'tool declarations in a system turn', RESULTS = 'tool results';
const OPENING = 'opening thinking tag', CLOSING = 'closing thinking tag', AFTER_TAG = 'line breaks after a thinking tag';
const ordinal = (v: number) => `${n(v)}${v % 100 >= 11 && v % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][v % 10] ?? 'th'}`;
// The held-back conversations are used late in the run. A snapshot taken after that has trained on them, and no claim about new conversations may rest on it.
const unseen = (d: FineTuningResult) => d.snapshots.filter(s => !s.has_seen_the_late_conversations);
const within = (value: number, error: number) => Math.abs(value) <= 2 * error;
// The last place, counted from 1, at which the pretrained model expects a text to end.
const pastCostly = (p: { edge: number; costly_places?: number[] }) => (p.costly_places?.length ? Math.max(...p.costly_places) + 1 : p.edge);
const listing = (items: string[]) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`);

export default function FineTuning() {
  const data = useResult<FineTuningResult>('fine_tuning.json');
  const run = data?.run;
  const pre = run?.pretraining;
  return (
    <>
      <header className="head">
        <h1>Supervised fine-tuning</h1>
        <div className="head__meta">
          <span>Lesson <b>8 of 14</b></span>
          <span>Reads <b>trainer/train_full_sft.py</b></span>
          <span>Needs <b>the pretraining run of lesson 7 and a fine-tuning run on this machine, several hours on one GPU</b></span>
        </div>
      </header>
      <p className="lede">
        Lesson 7 ended with a model that continues text. This lesson reads the trainer that turns it into
        one that answers a question and stops, and it has little to read: the loop is the same loop. What
        changed is the data, four numbers on the command line, and where the weights begin. The run was
        made on this machine, from the weights lesson 7 trained, and the lesson measures what it changed
        in the model and what that cost.
      </p>

      <h2 id="same-loop">The same loop, started somewhere else</h2>
      <p>
        Training a language model on unlabelled text and then training it further on the task is the
        two-stage recipe of the first GPT paper, which called the second stage “supervised
        fine-tuning”<Cite id="radford2018" />. There the second stage taught the model to output a label,
        through an output layer added for the task. Here the second stage keeps the loss of the first, the
        next token, and changes only the text. In this repository it is a copy of the first trainer. Compared line by line, <code>train_full_sft.py</code> differs
        from <code>train_pretrain.py</code> in the class that prepares the data, in the names it logs and
        saves under, and in six defaults:
      </p>
      <Code
        source={trainerSource}
        file="trainer/train_full_sft.py"
        show={[
          { from: 'parser.add_argument("--batch_size"', lines: 2 },
          { from: 'parser.add_argument("--accumulation_steps"', lines: 1 },
          { from: "parser.add_argument('--max_seq_len'", lines: 1 },
          { from: 'parser.add_argument("--data_path"', lines: 2 },
          { from: 'model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)', lines: 2 },
          { from: 'optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)', lines: 1 },
        ]}
        notes={[
          { at: 'parser.add_argument("--batch_size"', text: 'Half of pretraining’s 32. The window below is more than twice as long, so a batch holds about as many token positions as before.' },
          { at: 'parser.add_argument("--learning_rate"', text: 'Fifty times lower than pretraining’s 5e-4. The schedule is the same half cosine from lesson 7, ending at a tenth of this.' },
          { at: 'parser.add_argument("--accumulation_steps"', text: 'Pretraining gathered eight batches per update. Here every batch is an update, so a step and an update are the same thing in this lesson.' },
          { at: "parser.add_argument('--max_seq_len'", text: 'Room for a system prompt, several exchanges and written reasoning. What does not fit is cut off, and with it the end of the last reply.' },
          { at: 'parser.add_argument("--data_path"', text: 'Conversations with roles, where pretraining read plain text. Lesson 2 read how SFTDataset renders one through the chat template and grades only the assistant’s turns.' },
          { at: "parser.add_argument('--from_weight'", text: 'The one line that makes this fine-tuning: the name of a saved model to start from. With none, the same script trains on conversations from random weights.' },
          { at: 'model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)', text: 'Builds the model, then copies the saved 16-bit weights into its 32-bit parameters. Nothing else is carried over from pretraining.' },
          { at: 'optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)', text: 'A new optimizer. Adam’s running averages from the pretraining run sit in that run’s resume file and are not loaded, so they start again from zero.' },
        ]}
      />
      <Code
        source={utilsSource}
        file="trainer/trainer_utils.py"
        show={[{ from: "if from_weight!= 'none':", lines: 5 }]}
        notes={[
          { at: "weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'", text: 'The stages of this repository are chained by file name. Pretraining wrote out/pretrain_768.pth, and this is where fine-tuning looks for it.' },
          { at: 'model.load_state_dict(weights, strict=False)', text: 'strict=False means a name that is missing from the file, or one the model does not have, is skipped without a word. A file from a different architecture can load “successfully” and leave part of the model at its random start. Shapes that disagree still raise an error.' },
        ]}
      />
      {run && pre && data ? (
        <div className="table-wrap">
          <table className="data">
            <thead><tr><th>Default</th><th>Pretraining</th><th>Fine-tuning</th></tr></thead>
            <tbody>
              <tr><td>Texts per batch</td><td>{pre.batch_size}</td><td>{run.batch_size}</td></tr>
              <tr><td>Window, in tokens</td><td>{pre.window}</td><td>{run.window}</td></tr>
              <tr><td>Token positions per batch</td><td>{n(pre.batch_size * pre.window)}</td><td>{n(run.batch_size * run.window)}</td></tr>
              <tr><td>Batches per update</td><td>{pre.accumulation_steps}</td><td>{run.accumulation_steps}</td></tr>
              <tr><td>Starting learning rate</td><td>{pre.learning_rate}</td><td>{run.learning_rate}</td></tr>
              <tr><td>Updates in one epoch of the small data file</td><td>{n(data.budget.pretraining.updates)}</td><td>{n(data.budget.fine_tuning.updates)}</td></tr>
            </tbody>
          </table>
        </div>
      ) : <NeedsResult command={RUN} />}
      <p>
        A cautious second stage is early advice about fine-tuning. The paper that made fine-tuning of
        language models work for text classification warned, where it introduces unfreezing the layers
        one at a time, that “overly aggressive fine-tuning will cause catastrophic
        forgetting”<Cite id="howard2018" />. BERT was pretrained
        “with learning rate of 1e-4” and fine-tuned at one of “5e-5, 3e-5, 2e-5”, keeping
        “most model hyperparameters” as in pre-training “with the exception of the batch size, learning
        rate, and number of training epochs”<Cite id="devlin2019" />. This repository changes two of
        those three, the batch size and the learning rate, and lowers the rate by far more than BERT
        did. The number of epochs has the same default in both of its trainers. What changes beside
        the two is the window and the number of batches per update.
      </p>
      <p>
        How much smaller does that make the change to the model? Lesson 7 found that the first update of
        a run moves every weight by the learning rate, whatever the size of its gradient, and reasoned
        that a later update moves a weight by about that much when its gradients keep agreeing in sign
        and by less when they do not. The Adam paper gives the same rule of thumb: the steps “are
        approximately bounded by the stepsize setting”<Cite id="kingma2015" />. The larger figure the paper gives, with
        the constants this trainer uses, is about three times the learning rate, and the paper ties it
        to a gradient that “has been zero at all timesteps except at the current
        timestep”. So the learning rates of a run, added up over its updates, give a scale for how far
        one weight can travel in that run: about what a weight would cover if its gradient never changed
        sign. The weight decay of lesson 7 moves weights as well, each in proportion to its own size,
        which for weights as small as these is a far smaller move.
      </p>
      {data && run && pre ? (
        <Predict
          id="tuning-budget"
          question={<>The fine-tuning rate is {Math.round(pre.learning_rate / run.learning_rate)} times lower than the pretraining rate. In one epoch each on this machine, how much lower is that scale, the learning rates added up?</>}
          answer={{
            kind: 'choice',
            options: [`About ${Math.round(pre.learning_rate / run.learning_rate)} times lower, like the rate`, 'Between 10 and 30 times lower', 'Less than 10 times lower'],
            correct: (ratio => (ratio > 30 ? 0 : ratio > 10 ? 1 : 2))(data.budget.pretraining.sum_of_learning_rates / data.budget.fine_tuning.sum_of_learning_rates),
          }}
        >
          <p>
            {(data.budget.pretraining.sum_of_learning_rates / data.budget.fine_tuning.sum_of_learning_rates).toFixed(1)} times
            lower. Pretraining made {n(data.budget.pretraining.updates)} updates, one for
            every {pre.accumulation_steps} batches, and its learning rates add up
            to {f2(data.budget.pretraining.sum_of_learning_rates)}. Fine-tuning updates at every batch,
            {' '}{n(data.budget.fine_tuning.updates)} times, and its rates add up
            to {f2(data.budget.fine_tuning.sum_of_learning_rates)}. The median weight of the pretrained model
            is {data.sixteen_bit.median_size_of_a_weight.toFixed(3)} in size, so the two sums
            are {Math.round(data.budget.pretraining.sum_of_learning_rates / data.sixteen_bit.median_size_of_a_weight)} and {Math.round(data.budget.fine_tuning.sum_of_learning_rates / data.sixteen_bit.median_size_of_a_weight)} times
            that. The low rate makes each step small. It does not by itself keep the model near where it
            started. How far the weights really went is measured further down.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <p>The run of this lesson used one epoch, so that every conversation is seen once. The command was</p>
      <pre className="command"><code>{TRAIN}</code></pre>

      <h2 id="data">What the data adds</h2>
      <p>
        Lesson 2 read how one conversation becomes one training example: the chat template writes a
        start marker, a role name and an end marker around every turn, and the labels grade only the
        assistant’s turns. What matters here is how the conversations differ from what the pretrained
        model has already read. The pretraining file is plain text, mostly a question followed directly by
        its answer, with no roles and no markers between them. The fine-tuning file has the roles, and
        some conversations carry more.
      </p>
      <Experiment<FineTuningResult>
        command={RUN}
        result="fine_tuning.json"
        what={<>A random sample of {data ? n(data.data_shape.conversations) : ''} of the {run ? n(run.conversations) : ''} conversations in <code>sft_t2t_mini.jsonl</code>, rendered through the chat template and counted. Then a search of the whole pretraining file for the opening of the first question of {data ? n(data.overlap.conversations_searched) : ''} conversations, with a control: the same search for pieces cut from the pretraining file itself.</>}
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data data--text">
                <thead><tr><th>Conversations in the sample that</th><th>Share</th></tr></thead>
                <tbody>
                  <tr><td>are longer than the window of {d.run.window} tokens and are cut</td><td>{pct(d.data_shape.cut_at_the_window, 1)}</td></tr>
                  {d.data_shape.longer_than_the_pretraining_window !== undefined && (
                    <tr><td>are longer than the {d.run.pretraining.window} tokens that pretraining read</td><td>{pct(d.data_shape.longer_than_the_pretraining_window, 1)}</td></tr>
                  )}
                  {d.data_shape.a_second_question_from_the_user !== undefined && d.data_shape.one_question_answered_through_a_tool_call !== undefined ? (
                    <>
                      <tr><td>have a second question from the user</td><td>{pct(d.data_shape.a_second_question_from_the_user, 1)}</td></tr>
                      <tr><td>have one question that is answered through a tool call, which takes two assistant turns</td><td>{pct(d.data_shape.one_question_answered_through_a_tool_call, 1)}</td></tr>
                    </>
                  ) : <tr><td>have more than three turns</td><td>{pct(d.data_shape.more_than_one_exchange, 1)}</td></tr>}
                  {d.data_shape.system_turn === d.data_shape.tools
                    ? <tr><td>open with a system turn, which in every one of them declares tools the assistant may call</td><td>{pct(d.data_shape.system_turn, 1)}</td></tr>
                    : (
                      <>
                        <tr><td>open with a system turn of their own</td><td>{pct(d.data_shape.system_turn, 1)}</td></tr>
                        <tr><td>declare tools the assistant may call</td><td>{pct(d.data_shape.tools, 1)}</td></tr>
                      </>
                    )}
                  <tr><td>render with an empty thinking block before at least one reply</td><td>{pct(d.data_shape.empty_thinking_block, 1)}</td></tr>
                  {d.data_shape.written_reasoning_in_some_turn !== undefined
                    ? <tr><td>have written reasoning inside the thinking tags of at least one reply</td><td>{pct(d.data_shape.written_reasoning_in_some_turn, 1)}</td></tr>
                    : <tr><td>have written reasoning inside the thinking tags of every reply</td><td>{pct(d.data_shape.written_reasoning, 1)}</td></tr>}
                </tbody>
              </table>
            </div>
            <p>
              On top of this the dataset class adds one of ten stock system prompts
              to {pct(d.system_prompt_share)} of the conversations without tools, and keeps the empty
              thinking block in only {pct(d.empty_think_kept_share)} of the conversations that have one,
              both at random each time a conversation is drawn. The experiments below fix both choices,
              so that every set of weights is scored on the same tokens. A conversation in the sample
              is {Math.round(d.data_shape.mean_tokens)} tokens long on average.
            </p>
            <div className="table-wrap">
              <table className="data data--text">
                <thead><tr><th>Searched for in the pretraining file</th><th>Found</th></tr></thead>
                <tbody>
                  <tr><td>The first {d.overlap.characters_compared} characters of a conversation’s first question</td><td>{n(d.overlap.question_found_in_the_pretraining_file)} of {n(d.overlap.conversations_searched)}</td></tr>
                  <tr><td>Control: {d.overlap.characters_compared} characters cut from the middle of a pretraining text</td><td>{n(d.overlap.control_pieces_found)} of {n(d.overlap.control_pieces_of_the_pretraining_file)}</td></tr>
                </tbody>
              </table>
            </div>
            <p>
              {d.overlap.control_pieces_found === d.overlap.control_pieces_of_the_pretraining_file
                ? <>The control finds every one of its pieces, so the search works. </>
                : <>The control finds {n(d.overlap.control_pieces_found)} of its {n(d.overlap.control_pieces_of_the_pretraining_file)} pieces, so the search misses some text that is there. </>}
              {pct(d.overlap.question_found_in_the_pretraining_file / d.overlap.conversations_searched)} of
              the questions searched for are in the pretraining file word for word.
              {d.overlap.found_questions_that_are_that_short !== undefined && d.overlap.found_questions_followed_by_the_same_answer !== undefined && (
                <> That is not the share of conversations the model has already read. {n(d.overlap.found_questions_that_are_that_short)} of
                  the {n(d.overlap.question_found_in_the_pretraining_file)} are whole questions of
                  fewer than {d.overlap.found_questions_under_this_many_characters} characters, the kind
                  of stock instruction that many texts share, and
                  in {n(d.overlap.found_questions_followed_by_the_same_answer)} of
                  the {n(d.overlap.question_found_in_the_pretraining_file)} the pretraining text goes on
                  with the opening of the answer the conversation gives.</>
              )}
              {' '}The search compares exact characters, so a question that was reworded counts as absent
              and the true overlap can only be higher.
            </p>
          </>
        )}
      </Experiment>

      <h2 id="before">Before the first step</h2>
      <p>
        The pretrained model has seen the end marker, because every pretraining text closes with one. It
        has never seen a role name after a start marker, a turn that ends in the middle of a text, or a
        thinking tag. Before reading how training changes that, look at what it costs. The measure is
        lesson 2’s loss on conversations, split by what the graded token is.
      </p>
      {data?.position && pre && run && (
        <p>
          There is one more thing it has never seen, and the table of defaults holds it: a text longer
          than {pre.window} tokens. The pretraining dataset cut every text to fit that window and
          closed it with an end marker, so a long text had its end marker at
          the {ordinal(data.position.edge + 1)} token, and no token of any text stood later than that.
          Fine-tuning reads {run.window}. {pct(data.position.share_of_conversations_longer_than_the_pretraining_window)} of
          the conversations scored below are longer than {pre.window} tokens,
          and {pct(data.position.graded_tokens_from_the_edge_on / (data.position.graded_tokens_before_the_edge + data.position.graded_tokens_from_the_edge_on), 1)} of
          their graded tokens stand at the {ordinal(data.position.edge + 1)} token or later. Lesson 4
          measured what the released weights do at the end of their window. The second table below
          measures it for the weights this run starts from.
        </p>
      )}
      {data ? (
        <Predict
          id="tuning-worst-kind"
          question="Before any fine-tuning, on which of these does the pretrained model have the highest loss per token?"
          answer={{
            kind: 'choice',
            options: ['The text of the reply', 'The end marker that closes the reply', 'The thinking tags'],
            correct: (s => [s[REPLY] ?? 0, s[END] ?? 0, s[THINK] ?? 0].indexOf(Math.max(s[REPLY] ?? 0, s[END] ?? 0, s[THINK] ?? 0)))(data.snapshots[0].loss_by_kind),
          }}
        >
          <p>
            The reply text costs {f2(data.snapshots[0].loss_by_kind[REPLY])} nats per token, the end
            marker {f2(data.snapshots[0].loss_by_kind[END])} and the thinking
            tags {f2(data.snapshots[0].loss_by_kind[THINK])}. For scale, a token the model thought had one
            chance in {n(data.run.vocabulary)}, an even guess over the vocabulary, costs {Math.log(data.run.vocabulary).toFixed(2)}.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<FineTuningResult>
        command={RUN}
        result="fine_tuning.json"
        what={<>The weights fine-tuning starts from, scored on {data ? n(data.late_conversations.conversations) : ''} conversations that the run used between steps {data ? n(data.late_conversations.from_step) : ''} and {data ? n(data.late_conversations.to_step) : ''}, rendered with no added system prompt and with the empty thinking block removed. The loss is the average over all tokens of a kind. Reply text includes the body of a tool call, and written reasoning is what stands between a pair of thinking tags. The last two rows are tokens the trainer never grades.{data?.position ? <> The second table takes the reply text alone and gives its loss by the place of the token in its conversation, around the {ordinal(data.position.edge + 1)} token, the last place a pretraining text reached.</> : null} The completions under the tables take the most probable token at every step, for at most {data?.new_tokens ?? ''} tokens.</>}
      >
        {d => {
          const zero = d.snapshots[0];
          const counts = d.late_conversations.tokens_by_kind;
          const graded = d.kinds.filter(k => !k.startsWith('not graded')).reduce((sum, k) => sum + (counts[k] ?? 0), 0);
          return (
            <>
              <div className="table-wrap">
                <table className="data data--text">
                  <thead><tr><th>Kind of token</th><th>Tokens</th><th>Share of the graded tokens</th><th>Loss before fine-tuning</th></tr></thead>
                  <tbody>
                    {d.kinds.map(kind => (
                      <tr key={kind}>
                        <td>{kind}</td><td>{n(counts[kind] ?? 0)}</td>
                        <td>{kind.startsWith('not graded') ? '—' : pct((counts[kind] ?? 0) / graded, 1)}</td>
                        <td>{f2(zero.loss_by_kind[kind])}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Averaged per conversation, the graded loss before fine-tuning
                is {f2(zero.graded_loss)}. {pct(((counts[REPLY] ?? 0) + (counts[REASONING] ?? 0)) / graded, 1)} of the graded tokens are
                reply text or written reasoning, so that number is almost entirely about content, and the
                markers that make a reply a turn are a small share of it. A loss curve will say little about
                them. They have to be read separately, which is what the split is for.
              </p>
              {d.position && zero.reply_text_by_position && zero.graded_loss_per_token_before_the_edge !== undefined && zero.graded_loss_per_token_from_the_edge_on !== undefined && (() => {
                const at = d.position.edge + 1;
                const around = zero.reply_text_by_position.filter(p => p.loss !== null);
                const highest = around.reduce((a, b) => ((b.loss ?? 0) > (a.loss ?? 0) ? b : a));
                const far = around.filter(p => Math.abs(p.position - d.position!.edge) > 2);
                const even = Math.log(d.run.vocabulary);
                const above = around.filter(p => (p.loss ?? 0) > even);
                return (
                  <>
                    <div className="table-wrap">
                      <table className="data">
                        <thead><tr><th>Place of a reply-text token in its conversation</th>{around.map(p => <th key={p.position}>{n(p.position + 1)}</th>)}</tr></thead>
                        <tbody>
                          <tr><td>Reply-text tokens there</td>{around.map(p => <td key={p.position}>{n(p.tokens)}</td>)}</tr>
                          <tr><td>Loss before fine-tuning</td>{around.map(p => <td key={p.position}>{f2(p.loss)}</td>)}</tr>
                        </tbody>
                      </table>
                    </div>
                    <p>
                      The kinds in the first table hide where a token stands. Reply text costs
                      between {f2(Math.min(...far.map(p => p.loss ?? 0)))} and {f2(Math.max(...far.map(p => p.loss ?? 0)))} at
                      the places away from the {ordinal(at)} token,
                      and {f2(highest.loss)} at the {ordinal(highest.position + 1)}.
                      {(highest.loss ?? 0) > even ? <> That is above the {even.toFixed(2)} of an even guess over the vocabulary{above.length > 1 ? <>, and so is the loss at {above.length === 2 ? 'one place' : `${above.length - 1} places`} beside it</> : null}: the model is not unsure there, it is confident of something else. Every long pretraining text ended at the {ordinal(at)} token, and the pretrained model has learned to expect an end marker there whatever the text says.{above.some(p => p.position > d.position!.edge) ? <> No pretraining text had a token to predict after that place, and the first places after it cost as much.</> : null}</> : null}
                      {' '}Per token, the graded loss before fine-tuning
                      is {f3(zero.graded_loss_per_token_before_the_edge)} before
                      the {ordinal(at)} token and {f3(zero.graded_loss_per_token_from_the_edge_on)} from it
                      on.
                      {zero.graded_loss_per_token_from_the_edge_on > zero.graded_loss_per_token_before_the_edge ? <> The later places cost more: nothing the model was trained on reached them.{zero.reply_in_two_forms.parts_of_the_difference?.at_the_costly_distance_from_the_reply_s_start_marker ? <> They may also hold the same habit a second time. In conversations of one question and one answer, the section on the run finds the same spike as many tokens after the start marker that opens the assistant’s turn as after the first, and the template writes a start marker for every turn. Whether later markers do the same was not measured.</> : null}</> : null}
                      {' '}So part of what fine-tuning has to do has nothing to do with conversations. The
                      section on the run keeps the two sides apart where it matters.
                    </p>
                  </>
                );
              })()}
              <div className="replies">
                {d.questions.map((question, i) => (
                  <div className="replies__group" key={question.text}>
                    <h4>{question.text}{question.english && <> ({question.english})</>}</h4>
                    {(['chat template', 'question alone'] as const).map(form => (
                      <p key={form}>
                        <span className="replies__cut">{form === 'chat template' ? 'Through the chat template' : 'The question alone'}{zero.replies[i][form].ended ? `, ended after ${zero.replies[i][form].tokens} tokens` : `, no end in ${d.new_tokens} tokens`}: </span>
                        {zero.replies[i][form].text.replace(/\n/g, ' ↵ ') || '(nothing)'}
                        {englishFor(zero.replies[i][form].text) && <span className="unit__english">{englishFor(zero.replies[i][form].text)}</span>}
                      </p>
                    ))}
                  </div>
                ))}
              </div>
              <p>
                Given the question alone, {zero.replies.filter(r => r['question alone'].ended).length} of
                the {d.questions.length} completions end within {d.new_tokens} tokens. Through the chat
                template {zero.replies.filter(r => r['chat template'].ended).length} do. Asked the way a
                pretraining text begins, the pretrained model names both capitals and stops. Asked
                through the template, it names neither. Each completion is the single
                most probable continuation of one question, so the four show that the template costs
                this model something and not how much. The next section measures it
                on {n(zero.reply_in_two_forms.conversations)} replies.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="run">The run</h2>
      {data && run ? (
        <FineTuningRun view={{ log: data.log, snapshots: data.snapshots, questions: data.questions, steps: run.steps }} />
      ) : <NeedsResult command={RUN} />}
      <Experiment<FineTuningResult>
        command={RUN}
        result="fine_tuning.json"
        what={<>Every saved snapshot on the same held-back conversations. Step 0 is the pretrained model. A snapshot taken after step {data ? n(data.late_conversations.to_step) : ''} has trained on these conversations once and is marked.</>}
      >
        {d => {
          const fresh = unseen(d);
          const zero = fresh[0], first = fresh[1], last = fresh[fresh.length - 1];
          const fall = (kind: string) => (zero.loss_by_kind[kind] ?? 0) - (last.loss_by_kind[kind] ?? 0);
          const share = (kind: string) => ((zero.loss_by_kind[kind] ?? 0) - (first.loss_by_kind[kind] ?? 0)) / fall(kind);
          // The graded loss per token is a mean over tokens, so its fall splits exactly into fall times tokens, kind by kind.
          const counts = d.late_conversations.tokens_by_kind;
          const part = (kinds: string[]) => kinds.reduce((sum, k) => sum + (counts[k] ?? 0) * fall(k), 0);
          const whole = part(d.kinds.filter(k => !k.startsWith('not graded')));
          const doublings = fresh.filter((s, i) => i > 1 && s.step === 2 * fresh[i - 1].step);
          const changes = doublings.map(s => s.graded_change_from_the_snapshot_before ?? 0);
          const errors = doublings.map(s => s.graded_change_standard_error ?? 0);
          const even = Math.max(...changes) - Math.min(...changes) <= 2 * Math.max(...errors);
          const ends = d.snapshots.map(s => s.replies.filter(r => r['chat template'].ended).length);
          // The kind "thinking tags" split into the two tags and the line breaks the template writes after them.
          const partCounts = d.position?.tokens_by_part;
          const tags = zero.loss_by_part && first.loss_by_part && last.loss_by_part && partCounts
            ? { zero: zero.loss_by_part, first: first.loss_by_part, last: last.loss_by_part, counts: partCounts }
            : null;
          // The same losses apart for the places pretraining covered with text (side 0) and the places it never reached (side 1).
          const sides = (s: TuningSnapshot) => (s.loss_by_kind_before_the_edge && s.loss_by_kind_from_the_edge_on ? [s.loss_by_kind_before_the_edge, s.loss_by_kind_from_the_edge_on] : null);
          const perToken = (s: TuningSnapshot) => (s.graded_loss_per_token_before_the_edge !== undefined && s.graded_loss_per_token_from_the_edge_on !== undefined
            ? [s.graded_loss_per_token_before_the_edge, s.graded_loss_per_token_from_the_edge_on] : null);
          const edge = (() => {
            const p = d.position, t0 = perToken(zero), t1 = perToken(first), k0 = sides(zero), k1 = sides(first), k2 = sides(last);
            if (!p || !t0 || !t1 || !k0 || !k1 || !k2) return null;
            const fallBefore = p.graded_tokens_before_the_edge * (t0[0] - t1[0]), fallAfter = p.graded_tokens_from_the_edge_on * (t0[1] - t1[1]);
            const places = (first.reply_text_by_position ?? []).map(q => q.loss).filter((v): v is number => v !== null);
            return {
              at: p.edge + 1, before: [t0[0], t1[0]], after: [t0[1], t1[1]],
              tokensBefore: p.graded_tokens_before_the_edge, tokensAfter: p.graded_tokens_from_the_edge_on,
              shareOfTheFall: fallAfter / (fallBefore + fallAfter),
              spike: places.length ? [Math.min(...places), Math.max(...places)] : null,
              change: first.graded_change_before_the_edge_from_the_snapshot_before != null && first.graded_change_before_the_edge_standard_error != null
                ? [first.graded_change_before_the_edge_from_the_snapshot_before, first.graded_change_before_the_edge_standard_error] : null,
              share: (kind: string, side: number) => ((k0[side][kind] ?? 0) - (k1[side][kind] ?? 0)) / ((k0[side][kind] ?? 0) - (k2[side][kind] ?? 0)),
            };
          })();
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>Learning rate</th><th>Graded loss per conversation</th><th>Change from the row above, same conversations</th><th>Reply text</th><th>Written reasoning</th><th>End marker</th><th>Line break after it</th><th>Thinking tags</th><th>Tool call tags</th></tr></thead>
                  <tbody>
                    {d.snapshots.map(s => (
                      <tr key={s.step}>
                        <td>{n(s.step)}{s.has_seen_the_late_conversations ? ' (seen once)' : ''}</td><td>{s.learning_rate.toExponential(2)}</td>
                        <td>{f3(s.graded_loss)} ± {f3(s.graded_loss_standard_error)}</td>
                        <td>{s.graded_change_from_the_snapshot_before === null || s.graded_change_standard_error === null ? '—' : <>{signed(s.graded_change_from_the_snapshot_before)} ± {f3(s.graded_change_standard_error)}</>}</td>
                        <td>{f2(s.loss_by_kind[REPLY])}</td><td>{f2(s.loss_by_kind[REASONING])}</td><td>{f2(s.loss_by_kind[END])}</td><td>{f2(s.loss_by_kind[BREAK])}</td><td>{f2(s.loss_by_kind[THINK])}</td><td>{f2(s.loss_by_kind[TOOL])}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                The ± beside a loss is the standard error of the mean over
                the {n(d.late_conversations.conversations)} conversations. A single conversation differs
                from the mean by about {f1(zero.graded_loss_standard_error * Math.sqrt(d.late_conversations.conversations))},
                because some conversations are much harder than others. Two snapshots are compared on
                the same conversations, so the change from one to the next is known far more closely
                than either loss, and has its own column.
              </p>
              <p>
                By step {n(first.step)}, which is {pct(first.step / d.run.steps, 1)} of the run, the line
                break that follows the end marker has made {pct(share(BREAK))} of its whole fall and the
                thinking tags {pct(share(THINK))} of theirs.
                {!tags && Math.min(share(BREAK), share(THINK)) > 0.9 ? <> What stands directly after a marker is learned almost at once.</> : null}
                {' '}The end marker itself has made {pct(share(END))} of its fall by then, the reply
                text {pct(share(REPLY))} and the written reasoning {pct(share(REASONING))}.
                {share(END) < 0.9 ? <> Where a reply stops goes on being learned for as long as what it says.</> : null}
                {' '}The completions in the figure agree with that. Through the
                template, {listing(ends.map(String))} of the {d.questions.length} end
                within {d.new_tokens} tokens at the successive snapshots. “Whole” here means up to
                step {n(last.step)}, {d.run.finished
                  ? <>the last snapshot that had not yet trained on these conversations.</>
                  : <>the latest snapshot: the run had reached step {n(d.run.last_logged_step)} of {n(d.run.steps)} when this was measured.</>}
              </p>
              {tags && (
                <p>
                  The kind “thinking tags” holds two different things. {pct(tags.counts[AFTER_TAG] / (tags.counts[AFTER_TAG] + tags.counts[OPENING] + tags.counts[CLOSING]))} of
                  its tokens are the line breaks that the template writes after a tag, and the rest are
                  the tags themselves. The line breaks cost {f2(tags.zero[AFTER_TAG])} before fine-tuning
                  and {f2(tags.first[AFTER_TAG])} at step {n(first.step)}: what always follows a marker
                  is learned almost at once. The opening and the closing tag started
                  at {f2(tags.zero[OPENING])} and {f2(tags.zero[CLOSING])}, where an even guess over the
                  vocabulary costs {Math.log(d.run.vocabulary).toFixed(2)}: the pretrained model had
                  never read them and was sure that something else came next. They stand
                  at {f2(tags.first[OPENING])} and {f2(tags.first[CLOSING])} at step {n(first.step)} and
                  at {f2(tags.last[OPENING])} and {f2(tags.last[CLOSING])} at step {n(last.step)}, beside
                  the end marker’s {f2(first.loss_by_kind[END])} and {f2(last.loss_by_kind[END])}. So the
                  large early share of the tags comes from how high they started and not from being
                  learned faster. After step {n(first.step)} they go on being learned as the end marker
                  is{(tags.last[OPENING] ?? 0) > (tags.last[CLOSING] ?? 0) && (tags.last[OPENING] ?? 0) > (last.loss_by_kind[END] ?? 0)
                    ? ', and the opening tag, which is the decision whether this reply reasons in writing at all, stays the hardest of the three'
                    : ''}.
                </p>
              )}
              {edge && (
                <p>
                  Part of the first fall is not about conversations. Per token, the graded loss went
                  from {f3(edge.before[0])} to {f3(edge.before[1])} before
                  the {ordinal(edge.at)} token between step 0 and step {n(first.step)}, and
                  from {f3(edge.after[0])} to {f3(edge.after[1])} from it on. The places from
                  the {ordinal(edge.at)} on hold {pct(edge.tokensAfter / (edge.tokensBefore + edge.tokensAfter))} of
                  the graded tokens and made {pct(edge.shareOfTheFall)} of that fall.
                  {Math.abs(edge.after[1] - edge.before[1]) < 0.05 ? <> At step {n(first.step)} the two sides cost about the same: the model has unlearned where a pretraining text ended.</> : null}
                  {edge.spike ? <> Reply text at the places of the second table above costs between {f2(edge.spike[0])} and {f2(edge.spike[1])} by then.</> : null}
                  {edge.change ? <> On the graded tokens before the {ordinal(edge.at)} alone, the first change per conversation is {signed(edge.change[0])} ± {f3(edge.change[1])}, against {signed(first.graded_change_from_the_snapshot_before ?? 0)} ± {f3(first.graded_change_standard_error ?? 0)} on all of them.</> : null}
                  {' '}The shares of the paragraph above move with it. Counting only tokens before
                  the {ordinal(edge.at)}, the reply text had made {pct(edge.share(REPLY, 0))} of its fall
                  by step {n(first.step)}, and counting only tokens from it on, {pct(edge.share(REPLY, 1))}.
                  For the written reasoning the two are {pct(edge.share(REASONING, 0))} and {pct(edge.share(REASONING, 1))},
                  and for the end marker {pct(edge.share(END, 0))} and {pct(edge.share(END, 1))}.
                </p>
              )}
              {d.run.interruptions.length > 0 && (
                <p>
                  This machine’s run did not go through in one piece. It shared its graphics card with
                  other jobs, and errors there stopped it after {listing(d.run.interruptions.map((i) => `step ${n(i.last_step_in_the_log)}`))}.
                  Each time it was continued from the last save
                  ({listing(d.run.interruptions.map((i) => `step ${n(i.continued_from_the_save_at_step)}`))}) with the
                  trainer’s own <code>--from_resume 1</code>, which reloads the weights in full precision, the
                  optimizer’s state and the step counter, and skips the batches already used. The steps
                  between a save and a stop were therefore run twice.
                  {d.run.logged_twice.length > 0 && (
                    <> The log holds {d.run.logged_twice.length === 1 ? 'one' : d.run.logged_twice.length} of them from
                      both passes: {listing(d.run.logged_twice.map((t) => `step ${n(t.step)} with a loss of ${t.loss_before_the_stop.toFixed(4)} before the stop and ${t.loss_after_the_restart.toFixed(4)} after the restart`))}.
                      The two passes start from the same weights and read the same conversations in the same
                      order, but not the same tokens: the dataset draws its two random choices for each
                      conversation afresh (a system prompt for {pct(d.system_prompt_share)} of those without
                      tools, the empty thinking block kept for {pct(d.empty_think_kept_share)}). The curve
                      and every number here use the later pass.</>
                  )}
                </p>
              )}
              <p>
                Averaged over tokens, the graded loss fell
                by {f3(zero.graded_loss_per_token - last.graded_loss_per_token)} over those steps. A
                kind’s part in that is its own fall times its number of
                tokens: {pct(part([REPLY]) / whole)} of the fall is reply text, {pct(part([REASONING]) / whole)} written
                reasoning, and {pct(part([END, BREAK, THINK, TOOL]) / whole)} the markers and tags
                together. Token for token the markers fell furthest, and there are few of them. Most of
                what the loss curve of this run shows is the model predicting the words of replies and
                of reasoning better.
              </p>
              {doublings.length > 1 && (
                <p>
                  From step {n(doublings[0].step / 2)} to step {n(doublings[doublings.length - 1].step)} the
                  number of steps doubles {doublings.length} times. On the same conversations, those
                  doublings lowered the graded loss
                  by {listing(changes.map(v => Math.abs(v).toFixed(3)))}, each known to
                  within ± {f3(Math.max(...errors))}.
                  {even
                    ? <> The amounts agree within their errors. The {n(doublings[doublings.length - 1].step / 2)} steps of the last doubling bought about what the {n(doublings[0].step / 2)} steps of the first one did, while the learning rate went from {doublings[0].learning_rate.toExponential(2)} to {doublings[doublings.length - 1].learning_rate.toExponential(2)}. A loss that falls by a fixed amount per doubling is a straight line against the logarithm of the step, and each further gain of this size costs twice the steps of the one before.</>
                    : Math.max(...changes.map(Math.abs)) < 1.25 * Math.min(...changes.map(Math.abs))
                      ? <> The amounts differ by a little more than their errors, so the fall per doubling is not exactly constant, and it is close to it: the {n(doublings[doublings.length - 1].step / 2)} steps of the last doubling bought about what the {n(doublings[0].step / 2)} steps of the first one did, while the learning rate went from {doublings[0].learning_rate.toExponential(2)} to {doublings[doublings.length - 1].learning_rate.toExponential(2)}. Against the logarithm of the step the loss is nearly a straight line over this range, and each further gain of this size costs about twice the steps of the one before.</>
                      : <> The amounts differ by more than their errors, so the fall per doubling is not constant over this range.</>}
                  {(() => {
                    const latest = doublings[doublings.length - 1];
                    const gap = latest.graded_change_minus_the_change_before, gapError = latest.graded_change_minus_the_change_before_standard_error;
                    if (gap == null || gapError == null) return null;
                    return (
                      <> Two changes on the same conversations can also be set against each other
                        directly, which is closer than their separate errors allow. The last doubling
                        lowered the loss by {f3(Math.abs(gap))} ± {f3(gapError)} {gap > 0 ? 'less' : 'more'} than
                        the one before it{Math.abs(gap) <= 2 * gapError ? ', which is within its error' : gap > 0 ? ', so by then the fall per doubling had begun to shrink' : ', so the fall per doubling was still growing'}.</>
                    );
                  })()}
                </p>
              )}
              {(() => {
                // The stretch after the last doubling, set against the line the doublings draw.
                const end = d.snapshots[d.snapshots.length - 1];
                if (doublings.length < 2 || end.step <= last.step || doublings[doublings.length - 1].step !== last.step) return null;
                if (end.graded_change_from_the_snapshot_before === null || end.graded_change_standard_error === null) return null;
                const partOfADoubling = Math.log2(end.step / last.step);
                const predicted = partOfADoubling * changes.reduce((a, b) => a + b, 0) / changes.length;
                const measured = end.graded_change_from_the_snapshot_before;
                if (!(predicted < 0 && measured / predicted < 0.85)) return null;
                return (
                  <p>
                    The last row of the table does not follow that line. From step {n(last.step)} to
                    step {n(end.step)} is {partOfADoubling.toFixed(2)} of a doubling, for which the
                    average of the doublings gives a fall of {f3(Math.abs(predicted))}. The measured
                    change is {signed(measured)} ± {f3(end.graded_change_standard_error)}, {pct(measured / predicted)} of
                    that{end.has_seen_the_late_conversations ? ', and it is measured on conversations this snapshot has trained on once, which can only flatter it' : ''}.
                    Over those steps the learning rate fell
                    from {last.learning_rate.toExponential(2)} to {end.learning_rate.toExponential(2)}. The
                    fixed gain per doubling belongs to the part of the run in which the learning rate
                    was still most of what it started at. It gives way as the schedule brings the rate
                    down.
                  </p>
                );
              })()}
              {d.order_check && (
                <p>
                  Every row rests on knowing which conversations the run had not reached, and so on
                  rebuilding the trainer’s shuffle from its seed. The weights of a logged step were not
                  saved, and this script fixes the rendering where the trainer draws its random choices,
                  so no logged loss is recomputed to the digit here. A looser test is possible. The snapshot of step {n(d.order_check.snapshot)} was scored on the rebuilt
                  batches of the next {d.order_check.logged_steps} logged steps. If the order is right, its
                  losses rise and fall with the log, because some batches are harder than others. Their
                  correlation with the logged losses is {f3(d.order_check.correlation_with_the_log)}. On the
                  batches one step later, which the log does not describe, it
                  is {f2(d.order_check.correlation_one_batch_later)}.
                  {d.order_check_after_the_restarts && (
                    <>{d.run.interruptions.length > 0 && d.run.interruptions.every(i => i.continued_from_the_save_at_step >= d.order_check!.to_step && i.continued_from_the_save_at_step < d.late_conversations.from_step)
                      ? <> Those steps lie before the run’s restarts, and the held-back conversations after them.</>
                      : null}
                      {' '}The same snapshot on the batches of
                      steps {n(d.order_check_after_the_restarts.from_step)} to {n(d.order_check_after_the_restarts.to_step)}, which
                      follow the held-back conversations, gives {f3(d.order_check_after_the_restarts.correlation_with_the_log)} with
                      the log and {f2(d.order_check_after_the_restarts.correlation_one_batch_later)} one
                      batch later{d.order_check_after_the_restarts.correlation_with_the_log > 0.9 && d.order_check_after_the_restarts.correlation_one_batch_later < 0.6 ? ', so the rebuilt order holds there too' : ''}.</>
                  )}
                </p>
              )}
            </>
          );
        }}
      </Experiment>

      <p>
        The reply text makes a large part of its fall in the first few hundred steps. Two different
        things could be falling there. The model may be learning what such replies say. Or it may be
        learning to read a question inside the template as the kind of question it could already
        answer. The second can be separated out, because a pretraining text joins a question and its
        answer with nothing between them, and a conversation of one question and one answer can be
        written the same way.
      </p>
      <Experiment<FineTuningResult>
        command={RUN}
        result="fine_tuning.json"
        what={<>The {data ? n(data.snapshots[0].reply_in_two_forms.conversations) : ''} held-back conversations that are one question and one answer, with no system turn, tools or written reasoning, and short enough not to be cut. Every snapshot scores each of them twice: rendered through the chat template, and as the question followed directly by the reply. The reply is the same tokens in both. Losses are per reply token, averaged per conversation, and the fourth column is the difference per conversation with its standard error.{data?.position && data.snapshots[0].reply_in_two_forms.before_the_edge ? <> The last two columns take that difference on part of the reply: on the reply tokens that stand before the {ordinal(data.position.edge + 1)} token in both forms, and on those that stand past the {ordinal(pastCostly(data.position))} in both{data.snapshots[0].reply_in_two_forms.parts_of_the_difference?.at_the_costly_distance_from_the_reply_s_start_marker ? ', without the few tokens that the text below the table calls the second meeting' : ''}, for the conversations with at least 20 such tokens.</> : null}</>}
      >
        {d => {
          const fresh = unseen(d);
          const zero = fresh[0].reply_in_two_forms, first = fresh[1], last = fresh[fresh.length - 1];
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>Reply, through the template</th><th>The same reply, after the question as plain text</th><th>Template minus plain text, per conversation</th>
                    {zero.before_the_edge && d.position ? <><th>The same difference, reply tokens before the {ordinal(d.position.edge + 1)} token</th><th>The same difference, reply tokens past the {ordinal(pastCostly(d.position))}</th></> : null}</tr></thead>
                  <tbody>
                    {d.snapshots.map(s => (
                      <tr key={s.step}>
                        <td>{n(s.step)}{s.has_seen_the_late_conversations ? ' (seen once)' : ''}</td><td>{f3(s.reply_in_two_forms.through_the_template)}</td><td>{f3(s.reply_in_two_forms.after_the_question_as_plain_text)}</td>
                        <td>{signed(s.reply_in_two_forms.difference_per_conversation)} ± {f3(s.reply_in_two_forms.difference_standard_error)}</td>
                        {zero.before_the_edge && d.position ? (
                          <>
                            <td>{s.reply_in_two_forms.before_the_edge ? <>{signed(s.reply_in_two_forms.before_the_edge.difference_per_conversation)} ± {f3(s.reply_in_two_forms.before_the_edge.difference_standard_error)}</> : '—'}</td>
                            <td>{s.reply_in_two_forms.past_the_costly_places ? <>{signed(s.reply_in_two_forms.past_the_costly_places.difference_per_conversation)} ± {f3(s.reply_in_two_forms.past_the_costly_places.difference_standard_error)}</> : '—'}</td>
                          </>
                        ) : null}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Before fine-tuning, the template costs the
                reply {signed(zero.difference_per_conversation)} ± {f3(zero.difference_standard_error)} nats
                per token against the plain form. At step {n(first.step)} the difference
                is {signed(first.reply_in_two_forms.difference_per_conversation)} ± {f3(first.reply_in_two_forms.difference_standard_error)}, and
                at step {n(last.step)}, {signed(last.reply_in_two_forms.difference_per_conversation)} ± {f3(last.reply_in_two_forms.difference_standard_error)}.
                From step 0 to step {n(first.step)} the reply’s loss through the template changed
                by {signed(first.reply_in_two_forms.through_the_template - zero.through_the_template)}, and after the plain question
                by {signed(first.reply_in_two_forms.after_the_question_as_plain_text - zero.after_the_question_as_plain_text)}.
              </p>
              {(() => {
                const zb = zero.before_the_edge, za = zero.past_the_costly_places, fb = first.reply_in_two_forms.before_the_edge, fa = first.reply_in_two_forms.past_the_costly_places;
                const lb = last.reply_in_two_forms.before_the_edge, la = last.reply_in_two_forms.past_the_costly_places;
                if (!zb || !za || !fb || !fa || !lb || !la || !d.position || zero.share_of_reply_tokens_from_the_edge_on_as_plain_text === undefined) return null;
                const at = ordinal(d.position.edge + 1), past = ordinal(pastCostly(d.position));
                const gap = (t: { difference_per_conversation: number; difference_standard_error: number }) => <>{signed(t.difference_per_conversation)} ± {f3(t.difference_standard_error)}</>;
                const parts = zero.parts_of_the_difference;
                const part = (v: { mean: number; standard_error: number }) => <>{signed(v.mean)} ± {f3(v.standard_error)}</>;
                const list = (v: string[]) => v.join(', ').replace(/, ([^,]*)$/, ' and $1');
                // The same costly places, counted from the start marker that opens the assistant's turn.
                const costly = d.position.costly_places ?? [];
                const near = zero.by_distance_from_the_reply_s_start_marker ?? [];
                const met = near.filter(p => costly.includes(p.distance)), beside = near.filter(p => !costly.includes(p.distance));
                const later = (first.reply_in_two_forms.by_distance_from_the_reply_s_start_marker ?? []).filter(p => costly.includes(p.distance));
                const second = parts?.at_the_costly_distance_from_the_reply_s_start_marker;
                const twice = !!second && met.length > 0 && beside.length > 0
                  && Math.min(...met.map(p => p.through_the_template)) > 1.5 * Math.max(...beside.map(p => p.through_the_template))
                  && met.every(p => p.through_the_template > 2 * p.after_the_question_as_plain_text);
                const both = zero.on_the_conversations_counted_on_both_sides;
                return (
                  <>
                  <p>
                    The plain form is like a pretraining text in what it holds and not in how long it
                    is. In it, {pct(zero.share_of_reply_tokens_from_the_edge_on_as_plain_text, 1)} of a
                    conversation’s reply tokens, on average, stand at the {at} token or later, where the pretrained model expects a
                    text to be over. The two forms also put the same reply token at different places,
                    because the template’s markers push it back. The few places that cost the
                    pretrained model most, the {at} to the {past}, therefore fall on different reply
                    tokens in the two forms.
                    {twice && second && (
                      <>
                        {' '}And the template form meets them twice. A pretraining text has one start
                        marker, at its beginning. The template writes a second one to open the
                        assistant’s turn, and the pretrained model expects a text to end as many
                        tokens after that marker as after the first. The reply tokens that
                        stand {list(met.map(p => n(p.distance)))} tokens after it
                        cost {list(met.map(p => f2(p.through_the_template)))} nats through the template,
                        where the same tokens cost {list(met.map(p => f2(p.after_the_question_as_plain_text)))} in
                        the plain form and the reply tokens just before and after them
                        cost {f2(Math.min(...beside.map(p => p.through_the_template)))} to {f2(Math.max(...beside.map(p => p.through_the_template)))} through
                        the template.{later.length === met.length ? <> At step {n(first.step)} the same tokens cost {list(later.map(p => f2(p.through_the_template)))}.</> : null} That
                        the model counts from the marker is a reading of this step in the loss. No
                        other explanation was tested.
                      </>
                    )}
                  </p>
                  <p>
                    A comparison token by token therefore keeps {twice ? 'four' : 'three'} cases
                    apart, and the last two columns give two of them. On reply tokens that stand before
                    the {at} in both forms ({n(zb.conversations)} conversations) the template
                    costs {gap(zb)} before fine-tuning, {gap(fb)} at step {n(first.step)} and {gap(lb)} at
                    step {n(last.step)}. On reply tokens past the {past} in both
                    forms{twice ? ', with the tokens of the second meeting left out' : ''} ({n(za.conversations)} conversations) the three
                    are {gap(za)}, {gap(fa)} and {gap(la)}.
                    {parts && (
                      <>
                        {' '}The {twice ? 'other cases are' : 'third case is'} the tokens that stand at one of the costly places
                        in one form, or between the two{twice ? <>, and the tokens of the second meeting, which {n(zero.conversations_with_a_token_at_the_costly_distance_from_the_reply_s_start_marker ?? 0)} of the {n(zero.conversations)} conversations are long enough to have</> : ''}. What each case adds to the difference over
                        all positions can be counted, and they add up to it. Before fine-tuning
                        the tokens before the {at} add {part(parts.before_the_edge)}, the tokens at or between the costly places {part(parts.around_the_costly_places)}{twice && second ? <>, the tokens of the second meeting {part(second)}</> : ''} and
                        the other tokens past the {past} {part(parts.past_the_costly_places)}.
                        {within(parts.around_the_costly_places.mean, parts.around_the_costly_places.standard_error)
                          ? <> At the first meeting each form pays once, on different tokens, and the two cancel.</>
                          : null}
                        {twice && second && zero.difference_per_conversation > 0 && second.mean > Math.max(parts.before_the_edge.mean, parts.past_the_costly_places.mean)
                          ? <> So {pct(second.mean / zero.difference_per_conversation)} of the template’s cost before fine-tuning is the habit of ending a text, set off a second time on {met.length} tokens of a conversation. {pct(parts.before_the_edge.mean / zero.difference_per_conversation)} comes from the tokens inside the window and {pct(parts.past_the_costly_places.mean / zero.difference_per_conversation)} from every other token past it. Apart from that habit the markers cost the pretrained model little on either side of the edge.{both?.before_the_edge && both.past_the_costly_places ? <> In the {n(both.before_the_edge.conversations)} conversations counted on both sides the two columns read {gap(both.before_the_edge)} inside the window and {gap(both.past_the_costly_places)} past it.</> : null}</>
                          : null}
                      </>
                    )}
                  </p>
                  </>
                );
              })()}
              {(() => {
                // The template's later advantage by how far into its reply a token stands.
                const depths = last.reply_in_two_forms.by_depth_into_the_reply, before = zero.by_depth_into_the_reply;
                if (!depths || !before || depths.length < 3 || !d.position) return null;
                const opening = depths[0], deep = depths[depths.length - 1], opening0 = before[0], deep0 = before[before.length - 1];
                if (!opening.either_side || !deep.before_the_edge || !deep.past_the_costly_places || !opening0.either_side || !deep0.either_side) return null;
                const cell = (c: DepthCell) => <>{signed(c.difference_per_conversation)} ± {f3(c.difference_standard_error)}</>;
                const span = (r: { from: number; to: number | null }) => (r.to === null ? `from the ${ordinal(r.from)} on` : `${n(r.from)} to ${n(r.to)}`);
                const steady = Math.abs(deep.before_the_edge.difference_per_conversation - deep.past_the_costly_places.difference_per_conversation)
                  <= 2 * Math.hypot(deep.before_the_edge.difference_standard_error, deep.past_the_costly_places.difference_standard_error);
                const front = Math.abs(opening.either_side.difference_per_conversation) > 5 * Math.abs(deep.before_the_edge.difference_per_conversation);
                if (!front) return null;
                return (
                  <p>
                    The two columns differ later in the run as well, and the edge of the window is not
                    the reason. What the template gives a reply depends on how far into the reply a
                    token stands. At step {n(last.step)}, by the rank of a token in its reply and with
                    the costly places left out, the difference
                    is {depths.filter(r => r.either_side).map((r, i, all) => <span key={r.from}>{i > 0 ? (i === all.length - 1 ? ' and ' : ', ') : ''}{signed(r.either_side!.difference_per_conversation)} on tokens {span(r)}</span>)}.
                    {' '}From the {ordinal(deep.from)} reply token on it is {cell(deep.before_the_edge)} where
                    the token stands inside the window and {cell(deep.past_the_costly_places)} where it
                    stands past it{steady ? ', which the errors do not tell apart' : ''}. A reply always
                    opens inside the window, so the column for the tokens before the {ordinal(d.position.edge + 1)} holds
                    every opening and the other column holds none. Before fine-tuning the cost of the
                    template lies in the same place: {cell(opening0.either_side)} on the
                    first {n(opening0.to ?? 0)} reply tokens and {cell(deep0.either_side)} from
                    the {ordinal(deep0.from)} on. Whatever the markers do to the prediction of a reply, they do
                    most of it near themselves.
                  </p>
                );
              })()}
              {(() => {
                // Inside the pretraining window the plain form is a fair stand-in for a pretraining text, so the early fall is read there when that split was measured.
                const inside = !!zero.before_the_edge;
                const side = (t: TwoForms): TwoFormsSide => t.before_the_edge ?? t;
                const z = side(zero), f = side(first.reply_in_two_forms), l = side(last.reply_in_two_forms);
                const fall = f.through_the_template - z.through_the_template;
                const plain = f.after_the_question_as_plain_text - z.after_the_question_as_plain_text;
                const turned = z.difference_per_conversation - f.difference_per_conversation;
                const settled = (t: TwoFormsSide) => Math.abs(t.difference_per_conversation) > 2 * t.difference_standard_error;
                if (!(fall < 0 && plain < 0 && plain > fall)) return null;
                return (
                  <p>
                    {inside ? <>Inside the pretraining window, where the plain form is a fair stand-in for a pretraining text, the reply’s loss changed by {signed(fall)} through the template from step 0 to step {n(first.step)} and by {signed(plain)} after the plain question. </> : null}
                    Both things happen, and they differ in size. {pct(plain / fall)} of the early fall is
                    still there when the template is taken away, so that part cannot be about reading the
                    template. It is the model learning what replies in this file look like: their
                    language, length, manner and content. The rest, {f3(turned)} nats per token, is the
                    change in the {inside ? 'column for the tokens inside the window' : 'last column'}.
                    {settled(z) && settled(f) && z.difference_per_conversation > 0 && f.difference_per_conversation < 0
                      ? <> There the template changes sides: before fine-tuning it made the reply harder to predict than a plain question did, and {n(first.step)} steps later it makes the reply easier.</>
                      : <> There the template comes to help the reply relative to a plain question.</>}
                    {last.step > first.step && Math.abs(l.difference_per_conversation) > Math.abs(f.difference_per_conversation) && settled(l)
                      ? <> The template’s advantage keeps growing after that, slowly, while the loss after a plain question keeps falling too (by {signed(l.after_the_question_as_plain_text - f.after_the_question_as_plain_text)} from step {n(first.step)} to step {n(last.step)}, against {signed(l.through_the_template - f.through_the_template)} through the template){(l.after_the_question_as_plain_text - f.after_the_question_as_plain_text) / (l.through_the_template - f.through_the_template) > 0.5 ? ': most of what the rest of the run adds is not tied to the template either' : ''}.</>
                      : null}
                    {inside ? <> Counted over all positions, both early falls are larger, as the first paragraph gave them, because both forms also unlearn where a pretraining text ended.</> : null}
                  </p>
                );
              })()}
            </>
          );
        }}
      </Experiment>

      <h2 id="cost">What it costs elsewhere</h2>
      <p>
        A network trained on one task and then on another tends to lose the first. The effect has a name,
        catastrophic forgetting, and a standard description: as the network takes in what the new task
        needs, what it knew for the earlier ones is lost, and lost abruptly<Cite id="kirkpatrick2017" />.
        Fine-tuning is exactly that setting, and the fear of it is why the learning rate is low. Two
        things the model could do before are never graded now: predicting plain pretraining text, and
        predicting the turns it does not write itself. Both can be followed through the run.
      </p>
      <Experiment<FineTuningResult>
        command={RUN}
        result="fine_tuning.json"
        what={<>For every snapshot, the loss on the text of the turns that the labels leave out in the held-back conversations{data?.position?.tokens_by_part ? <> ({pct((data.position.tokens_by_part[ASKED] ?? 0) / ((data.position.tokens_by_part[ASKED] ?? 0) + (data.position.tokens_by_part[DECLARED] ?? 0) + (data.position.tokens_by_part[RESULTS] ?? 0)))} of those tokens are what a user asked, {pct((data.position.tokens_by_part[DECLARED] ?? 0) / ((data.position.tokens_by_part[ASKED] ?? 0) + (data.position.tokens_by_part[DECLARED] ?? 0) + (data.position.tokens_by_part[RESULTS] ?? 0)))} are the tool declarations of a system turn and {pct((data.position.tokens_by_part[RESULTS] ?? 0) / ((data.position.tokens_by_part[ASKED] ?? 0) + (data.position.tokens_by_part[DECLARED] ?? 0) + (data.position.tokens_by_part[RESULTS] ?? 0)))} are results a tool returned, which the template writes as a turn of their own)</> : null}, and the loss on {data ? n(data.pretraining_texts.texts_per_group) : ''} texts that this machine’s pretraining run used in the middle of its epoch, around step {data ? n(data.pretraining_texts.middle_used_at_step) : ''} of {data ? n(data.pretraining_texts.steps_of_pretraining) : ''}. The change is per text against the pretrained model, mean and standard error. The last column is the same change for the {data ? n(data.pretraining_texts.texts_per_group) : ''} texts pretraining used last. Lesson 7 asked whether a model still carries a trace of the texts it saw most recently. If it does, that trace fades here whatever fine-tuning does, so those texts are kept apart.</>}
      >
        {d => {
          const all = d.snapshots, zero = all[0], first = all[1], last = all[all.length - 1];
          const fresh = unseen(d), lastFresh = fresh[fresh.length - 1];
          const rising = all.slice(1).every((s, i) => s.pretraining_text_change > (i ? all[i].pretraining_text_change : 0));
          const likeRecent = within(last.pretraining_text_change - last.recent_pretraining_text_change,
            Math.hypot(last.pretraining_text_change_standard_error, last.recent_pretraining_text_change_standard_error));
          const users = all.map(s => s.loss_by_kind[OTHERS] ?? 0), markers = all.map(s => s.loss_by_kind[MARKERS] ?? 0);
          const lowest = markers.indexOf(Math.min(...markers));
          const opening = zero.replies[0]['question alone'].text.trim();
          const keepsOpening = all.every(s => s.replies[0]['question alone'].text.trim().startsWith(opening));
          // The ungraded text is of three sorts, which take different courses through the run.
          const split = all.every(s => s.loss_by_part && s.loss_by_part[ASKED] != null && s.loss_by_part[DECLARED] != null && s.loss_by_part[RESULTS] != null);
          const course = (part: string) => [zero, first, last].map(s => s.loss_by_part?.[part] ?? 0);
          const cut = zero.end_marker_of_cut_pretraining_texts, cutFirst = first.end_marker_of_cut_pretraining_texts, cutLast = last.end_marker_of_cut_pretraining_texts;
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th>
                    {split ? <><th>What the user asked, never graded</th><th>Tool declarations in a system turn, never graded</th><th>Tool results, never graded</th></> : <th>Text of the turns that are not graded</th>}
                    <th>Turn markers and role names, never graded</th><th>Pretraining text</th><th>Change from the pretrained model</th><th>The same change, texts used last</th></tr></thead>
                  <tbody>
                    {d.snapshots.map(s => (
                      <tr key={s.step}>
                        <td>{n(s.step)}</td>
                        {split ? <><td>{f3(s.loss_by_part?.[ASKED] ?? 0)}</td><td>{f3(s.loss_by_part?.[DECLARED] ?? 0)}</td><td>{f3(s.loss_by_part?.[RESULTS] ?? 0)}</td></> : <td>{f3(s.loss_by_kind[OTHERS] ?? 0)}</td>}
                        <td>{f2(s.loss_by_kind[MARKERS])}</td>
                        <td>{f3(s.pretraining_text_loss)}</td>
                        <td>{s.step === 0 ? '—' : <>{signed(s.pretraining_text_change)} ± {f3(s.pretraining_text_change_standard_error)}</>}</td>
                        <td>{s.step === 0 ? '—' : <>{signed(s.recent_pretraining_text_change)} ± {f3(s.recent_pretraining_text_change_standard_error)}</>}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                The loss on pretraining text is above its starting value
                of {f3(zero.pretraining_text_loss)} at every snapshot{rising ? ', and higher at each than at the one before' : ''}: {signed(first.pretraining_text_change)} at
                step {n(first.step)} and {signed(last.pretraining_text_change)} at step {n(last.step)}.
                {likeRecent
                  ? <> The texts that pretraining used last rose by the same amount within the errors, {signed(last.recent_pretraining_text_change)}. So this is not the fading of the memory of recent texts that lesson 7 measured. Text the model read long ago is affected as much as text it read last.</>
                  : last.recent_pretraining_text_change < last.pretraining_text_change
                    ? <> The texts that pretraining used last rose by {signed(last.recent_pretraining_text_change)}, less than the texts of the middle, by {f1((last.pretraining_text_change - last.recent_pretraining_text_change) / Math.hypot(last.pretraining_text_change_standard_error, last.recent_pretraining_text_change_standard_error))} standard errors of the gap. A fading memory of recent texts, which lesson 7 measured, would make them rise more. So the rise is not that: text the model read long ago is affected at least as much as text it read last.</>
                    : <> The texts that pretraining used last rose by {signed(last.recent_pretraining_text_change)}, more than the texts of the middle, by {f1((last.recent_pretraining_text_change - last.pretraining_text_change) / Math.hypot(last.pretraining_text_change_standard_error, last.recent_pretraining_text_change_standard_error))} standard errors of the gap. Part of their rise may then be the fading of the memory of recent texts that lesson 7 measured.</>}
              </p>
              <p>
                For scale: between step 0 and step {n(lastFresh.step)} the graded loss on conversations
                fell by {f3(fresh[0].graded_loss - lastFresh.graded_loss)}, and over the same steps the
                loss on pretraining text rose
                by {f3(lastFresh.pretraining_text_change)}, {pct(lastFresh.pretraining_text_change / (fresh[0].graded_loss - lastFresh.graded_loss))} as
                much. A higher loss on plain text is also not the same thing as a lost fact.
                {keepsOpening ? <> Given the first question alone, every snapshot still opens its completion with the sentence the pretrained model wrote, “{opening}”{englishFor(opening) ? <> ({englishFor(opening)})</> : null}.</> : null}
              </p>
              {cut && cutFirst && cutLast && cut.loss !== null && cutFirst.loss !== null && cutLast.loss !== null && last.pretraining_text_change_without_end_markers !== undefined && last.pretraining_text_change_without_end_markers_standard_error !== undefined && (
                <p>
                  One part of the rise is not forgetting in any useful sense. {n(cut.texts)} of
                  the {n(d.pretraining_texts.texts_per_group)} texts fill pretraining’s window and close
                  with an end marker at its last place. The pretrained model gives that end marker a
                  loss of {f3(cut.loss)}: it knows where a long text ends. At step {n(first.step)} the
                  same end marker costs {f2(cutFirst.loss)} and at step {n(last.step)}, {f2(cutLast.loss)},
                  because fine-tuning has taught the model that text goes on past that place. With the
                  closing end marker of every text left out, the change at step {n(last.step)} is {signed(last.pretraining_text_change_without_end_markers)} ± {f3(last.pretraining_text_change_without_end_markers_standard_error)},
                  against {signed(last.pretraining_text_change)} with it{first.pretraining_text_change_without_end_markers !== undefined ? <>, and at step {n(first.step)}, {signed(first.pretraining_text_change_without_end_markers)} against {signed(first.pretraining_text_change)}</> : null}.
                  {last.pretraining_text_change_without_end_markers > 0.5 * last.pretraining_text_change ? <> Most of the rise is in the words of the texts.</> : null}
                </p>
              )}
              {split ? (
                <p>
                  The text of the turns that no label grades went
                  from {f3(users[0])} to {f3(users[1])} by step {n(first.step)} as a whole, and has stayed
                  between {f3(Math.min(...users.slice(1)))} and {f3(Math.max(...users.slice(1)))} since.
                  That steadiness is a sum of different courses. What the user asked
                  went from {f3(course(ASKED)[0])} to {f3(course(ASKED)[1])} and then
                  to {f3(course(ASKED)[2])} at step {n(last.step)}.
                  {course(ASKED)[2] < course(ASKED)[1] && course(ASKED)[1] < course(ASKED)[0] ? <> It went on getting easier to predict through the whole run, although nothing asked for that. The weights are shared, and what they learn about conversations for the sake of the reply also describes the question.</> : null}
                  {' '}The tool declarations went
                  from {f3(course(DECLARED)[0])} to {f3(course(DECLARED)[1])} and then
                  to {f3(course(DECLARED)[2])}{course(DECLARED)[2] > course(DECLARED)[0] ? ', above where they started' : ''}, and
                  the tool results from {f3(course(RESULTS)[0])} to {f3(course(RESULTS)[1])} and
                  to {f3(course(RESULTS)[2])}.
                  {' '}The markers and role names that are never graded went
                  from {f2(markers[0])} to {f2(markers[lowest])} at step {n(all[lowest].step)}{lowest < all.length - 1
                    ? <> and stand at {f2(markers[markers.length - 1])} at step {n(last.step)}. They improved while the form of a conversation was being learned, and with no label to hold them they have drifted since.</>
                    : <>, their lowest so far.</>}
                </p>
              ) : (
              <p>
                The text of the turns that no label grades went
                from {f3(users[0])} to {f3(users[1])} by step {n(first.step)} and has stayed
                between {f3(Math.min(...users.slice(1)))} and {f3(Math.max(...users.slice(1)))} since.
                {users[1] < users[0] ? <> It became easier to predict although nothing asked for that. The weights are shared, and what they learned about conversations for the sake of the reply also describes the question.</> : null}
                {' '}The markers and role names that are never graded went
                from {f2(markers[0])} to {f2(markers[lowest])} at step {n(all[lowest].step)}{lowest < all.length - 1
                  ? <> and stand at {f2(markers[markers.length - 1])} at step {n(last.step)}. They improved while the form of a conversation was being learned, and with no label to hold them they have drifted since.</>
                  : <>, their lowest so far.</>}
              </p>
              )}
            </>
          );
        }}
      </Experiment>

      <h2 id="movement">How far the weights moved</h2>
      <p>
        The weights of two snapshots can be subtracted. Three numbers put the difference on a scale. One
        is the sum of the learning rates so far, from the first section. The typical size of a
        weight is what the move is a fraction of. And the saved files hold 16-bit floats, whose
        neighbouring values are a fixed distance apart, so a file cannot show a move smaller than half
        that distance: the weight is written back as the value it started from.
      </p>
      <Experiment<FineTuningResult>
        command={RUN}
        result="fine_tuning.json"
        what={<>Each saved snapshot minus the weights the run started from, over every stored value. The token embeddings are counted once, although the file stores them twice. The relative change of a group of weights is the length of its difference divided by the length it started with.{data?.snapshots.some(s => s.movement?.cosine_with_the_stretch_before != null) ? <> The last column of the first table takes the move between two successive snapshots as one vector over all the weights and gives its cosine with the move before it.</> : null}</>}
      >
        {d => {
          const moved = d.snapshots.filter(s => s.movement);
          const last = moved[moved.length - 1];
          const groups = Object.entries(last.movement!.relative_change).sort((a, b) => b[1] - a[1]);
          const blocks = groups.filter(([name]) => name.startsWith('block'));
          const ofSum = (s: TuningSnapshot) => s.movement!.mean_move_per_weight / s.sum_of_learning_rates;
          const sumGrew = last.sum_of_learning_rates / moved[0].sum_of_learning_rates;
          const moveGrew = last.movement!.mean_move_per_weight / moved[0].movement!.mean_move_per_weight;
          const power = Math.log(moveGrew) / Math.log(sumGrew);
          const cosines = moved.map(s => s.movement!.cosine_with_the_stretch_before).filter((v): v is number => v != null);
          // The first two stretches can be compared in length when they hold the same number of steps.
          const sameLength = moved.length > 1 && moved[1].step === 2 * moved[0].step && moved[0].movement!.length_of_this_stretch !== undefined && moved[1].movement!.length_of_this_stretch !== undefined
            ? [moved[0].movement!.length_of_this_stretch, moved[1].movement!.length_of_this_stretch] : null;
          const moves = last.movement!.mean_move_by_group, sizes = last.movement!.mean_size_by_group;
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>Learning rates added up</th><th>Mean move of a weight</th><th>Mean move as a share of that</th><th>Stored values unchanged</th>{cosines.length > 1 ? <th>Cosine of the move since the row above with the move before it</th> : null}</tr></thead>
                  <tbody>
                    {moved.map(s => (
                      <tr key={s.step}>
                        <td>{n(s.step)}</td><td>{s.sum_of_learning_rates.toFixed(4)}</td><td>{sci(s.movement!.mean_move_per_weight)}</td>
                        <td>{pct(s.movement!.mean_move_per_weight / s.sum_of_learning_rates, 1)}</td><td>{pct(s.movement!.share_of_stored_values_unchanged, 1)}</td>
                        {cosines.length > 1 ? <td>{f2(s.movement!.cosine_with_the_stretch_before)}</td> : null}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                A weight whose every update had the same sign would have moved by about the sum of the
                learning rates. The mean move is {pct(ofSum(moved[0]), 1)} of that sum at
                step {n(moved[0].step)} and {pct(ofSum(last), 1)} at step {n(last.step)}. Between the
                two the sum grew {sumGrew.toFixed(1)}-fold and the mean move {moveGrew.toFixed(1)}-fold,
                which is the sum raised to the power {power.toFixed(2)}.
                {power > 0.4 && power < 0.6
                  ? <> Updates that kept their direction would give a power of 1, and steps of unrelated sign, as in a random walk, a power of one half.{cosines.length > 1 ? <> The power alone does not make this a random walk, and the snapshots say it is not one.</> : null}</>
                  : null}
              </p>
              {cosines.length > 1 && (
                <p>
                  In a walk of unrelated steps, the move made in one stretch of the run is unrelated to
                  the move made in the next, and the cosine between the two is near 0. The last column
                  takes each stretch between two saved snapshots as one vector over all the weights and
                  gives its cosine with the stretch before. It runs
                  from {f2(Math.min(...cosines))} to {f2(Math.max(...cosines))}{cosines.every((c, i) => i === 0 || c > cosines[i - 1]) ? ' and rises through the run' : ''}.
                  {Math.min(...cosines) > 0.2 ? <> Successive stretches point partly the same way.</> : null}
                  {sameLength ? <> The first {n(moved[0].step)} steps moved the weights by a length of {f2(sameLength[0])} and the next {n(moved[0].step)}, at almost the same learning rate, by {f2(sameLength[1])}.</> : null}
                  {Math.min(...cosines) > 0.2 ? <> So the weights follow a direction that persists over tens of thousands of steps and slows, with noise on top. The low learning rate makes each step small. The whole move stays far under the sum of the rates for two reasons that the exponent cannot tell apart: a single update is smaller than the rate when a weight’s recent gradients disagree in sign, and later updates undo part of earlier ones.</> : null}
                </p>
              )}
              <p>
                The neighbouring 16-bit values of the median weight are {sci(d.sixteen_bit.median_spacing)} apart,
                and the first update moves every weight by the learning rate, {d.run.learning_rate}. For {pct(d.sixteen_bit.share_where_one_learning_rate_is_under_half_the_spacing)} of
                the weights that is less than half the distance to the next stored value. The trainer is
                not affected, because it keeps 32-bit weights in which small moves add up. A saved file is affected:
                a weight that a whole run moved by less than this is written out as the value that was
                read. {(first => first
                  ? <>At step {n(first.step)}, {pct(first.movement!.share_of_stored_values_unchanged, 1)} of the stored values are what they were before the run, and at step {n(last.step)}, {pct(last.movement!.share_of_stored_values_unchanged, 1)}. </>
                  : null)(moved[0])}
                Lesson 11 meets a trainer whose default rate is 250 times lower.
              </p>
              <div className="table-wrap">
                <table className="data data--text">
                  <thead><tr><th>Group of weights, at step {n(last.step)}</th><th>Relative change</th></tr></thead>
                  <tbody>
                    {groups.map(([name, v]) => <tr key={name}><td>{name}</td><td>{pct(v, 2)}</td></tr>)}
                  </tbody>
                </table>
              </div>
              <p>
                The group that changed most is “{groups[0][0]}” at {pct(groups[0][1], 2)}, and the one that
                changed least is “{groups[groups.length - 1][0]}” at {pct(groups[groups.length - 1][1], 2)}.
                {moves && sizes && (least => {
                  const others = Object.entries(moves).filter(([name]) => name !== least).map(([, v]) => v);
                  return moves[least] > Math.max(...others)
                    ? <> That is relative to their size{sizes[least] >= Math.max(...Object.values(sizes)) ? ', and these are the largest weights in the model' : ''}: {f2(sizes[least])} on average, where the median weight is {d.sixteen_bit.median_size_of_a_weight.toFixed(3)}. In absolute terms they moved furthest, {sci(moves[least])} each on average against {sci(Math.min(...others))} to {sci(Math.max(...others))} for the other groups.</>
                    : <> In absolute terms its weights moved {sci(moves[least])} each on average, against {sci(Math.min(...others))} to {sci(Math.max(...others))} for the other groups.</>;
                })(groups[groups.length - 1][0])}
                {' '}Among the {blocks.length} groups inside the blocks the range is
                from {pct(blocks[blocks.length - 1][1], 2)} to {pct(blocks[0][1], 2)}. No block was left
                near where it started, which is what one learning rate for every weight does.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="thinking">The empty thinking block</h2>
      <p>
        When a reply is asked for with thinking switched off, the chat template does not leave the
        thinking tags out. It writes an empty pair of them after the assistant’s role name, and the model
        begins its reply after the closing tag. In training, most conversations that have such an empty
        block lose it: the dataset class keeps it in one of five. So the model is trained mostly on
        replies that follow the role name directly, and used on replies that follow an empty block. The
        two can be compared on the same replies.
      </p>
      <Experiment<FineTuningResult>
        command={RUN}
        result="fine_tuning.json"
        what={data?.snapshots[0].empty_thinking_block.conversations_with_the_block !== undefined
          ? <>Of the {n(data.snapshots[0].empty_thinking_block.conversations_with_the_block)} held-back conversations whose rendering has an empty thinking block, the {n(data.snapshots[0].empty_thinking_block.conversations)} that fit the window in both forms, scored twice by every snapshot: with the block kept and with it removed. A conversation that the window cuts loses more of its reply when the block is kept, so only these hold the same reply tokens in both forms. The loss is on the reply text only. The first two columns average over all those tokens. The last averages the difference over conversations, with its standard error.</>
          : <>The {data ? n(data.late_conversations.with_an_empty_thinking_block) : ''} held-back conversations whose rendering has an empty thinking block, scored twice by every snapshot: with the block kept and with it removed. The loss is on the reply text only. The first two columns average over all those tokens. The last averages the difference over conversations, with its standard error.</>}
      >
        {d => {
          const zero = d.snapshots[0].empty_thinking_block, later = d.snapshots.slice(1);
          const apart = later.filter(s => !within(s.empty_thinking_block.difference_per_conversation, s.empty_thinking_block.difference_standard_error));
          const largest = Math.max(...later.map(s => Math.abs(s.empty_thinking_block.difference_per_conversation)));
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>Block kept, as at inference</th><th>Block removed, as in most of training</th><th>Kept minus removed, per conversation</th></tr></thead>
                  <tbody>
                    {d.snapshots.map(s => (
                      <tr key={s.step}><td>{n(s.step)}</td><td>{f3(s.empty_thinking_block.kept)}</td><td>{f3(s.empty_thinking_block.removed)}</td><td>{signed(s.empty_thinking_block.difference_per_conversation)} ± {f3(s.empty_thinking_block.difference_standard_error)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Before fine-tuning, an empty block in front of a reply costs
                it {signed(zero.difference_per_conversation)} ± {f3(zero.difference_standard_error)} nats per
                token: the pretrained model has never read the tags.
                {apart.length === 0
                  ? <> At every snapshot from step {n(later[0].step)} on, the difference is within two standard errors of zero. Keeping the block in one conversation of five is enough. From the first snapshot the model reads a reply the same way with the block or without it, so the form that inference uses costs nothing that this measurement can see.</>
                  : <> At step {listing(apart.map(s => n(s.step)))} the difference is more than two standard errors from zero, and within two at the other snapshots.{largest < 0.1 * Math.abs(zero.difference_per_conversation) ? <> None of them is larger than {f3(largest)} in size{apart.every(s => s.empty_thinking_block.difference_per_conversation < 0) ? ', and where one is clear of zero it is the kept block that costs less' : ''}. Keeping the block in one conversation of five is enough: from the first snapshot on, the form that inference uses costs the reply nothing that matters at this scale.</> : null}</>}
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="released">Beside the released weights</h2>
      <Experiment<FineTuningResult>
        command={RUN}
        result="fine_tuning.json"
        what={<>The same conversations and texts for this run{data ? (fresh => <>’s snapshot of step {n(fresh[fresh.length - 1].step)}, the last that had not trained on these conversations{data.snapshots.length > fresh.length ? <>, for its snapshot of step {n(data.snapshots[data.snapshots.length - 1].step)}, which has trained on them once,</> : null}</>)(unseen(data)) : null} and for <code>full_sft_768.pth</code>, the chat model the repository’s author released. The README names the larger file <code>sft_t2t.jsonl</code> as the data for reproducing that model and does not say for how long it was trained. It may have trained on these conversations, so the row is for orientation and is not a ranking.</>}
      >
        {d => {
          const fresh = unseen(d), mine = fresh[fresh.length - 1], last = d.snapshots[d.snapshots.length - 1];
          const rows: [string, { graded_loss: number; loss_by_kind: Record<string, number | null>; pretraining_text_loss: number; reply_in_two_forms: TwoForms; replies: Record<'chat template' | 'question alone', Reply>[] }][] = [
            [`This run, step ${n(mine.step)}`, mine],
            ...(last === mine ? [] : [[`This run, step ${n(last.step)}, which has trained on these conversations once`, last] as [string, TuningSnapshot]]),
            ['Released: full_sft_768.pth', d.released],
          ];
          const capital = d.released.replies[0]['chat template'].text;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Weights</th><th>Graded loss per conversation</th><th>Reply text</th><th>End marker</th><th>Thinking tags</th><th>Pretraining text</th><th>A reply after its question as plain text</th></tr></thead>
                  <tbody>
                    {rows.map(([name, r]) => (
                      <tr key={name}><td>{name}</td><td>{f3(r.graded_loss)}</td><td>{f2(r.loss_by_kind[REPLY])}</td><td>{f2(r.loss_by_kind[END])}</td><td>{f2(r.loss_by_kind[THINK])}</td><td>{f3(r.pretraining_text_loss)}</td><td>{f3(r.reply_in_two_forms.after_the_question_as_plain_text)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                On these conversations the released weights score {f3(d.released.graded_loss)} against
                this run’s {f3(mine.graded_loss)}, and on pretraining
                text {f3(d.released.pretraining_text_loss)} against {f3(mine.pretraining_text_loss)}. The
                last column is the plain form of the section on the run: the same replies, read after
                their questions with no template.
              </p>
              <p>
                The completions below are a different kind of evidence. Each is the single most
                probable continuation of one question. It shows what a set of weights can write, and
                says nothing about how often it is right.
                {d.released.graded_loss < mine.graded_loss && capital.includes('四川')
                  ? <> The released weights have the lower loss over {n(d.late_conversations.conversations)} conversations, and answer the first question with “{capital.trim()}”.</>
                  : null}
              </p>
              <div className="replies">
                {d.questions.map((question, i) => (
                  <div className="replies__group" key={question.text}>
                    <h4>{question.text}{question.english && <> ({question.english})</>}</h4>
                    {rows.map(([name, r]) => (
                      <p key={name}>
                        <span className="replies__cut">{name}: </span>{r.replies[i]['chat template'].text.replace(/\n/g, ' ↵ ') || '(nothing)'}
                        {englishFor(r.replies[i]['chat template'].text) && <span className="unit__english">{englishFor(r.replies[i]['chat template'].text)}</span>}
                      </p>
                    ))}
                  </div>
                ))}
              </div>
            </>
          );
        }}
      </Experiment>

      <Deeper title="What this trainer leaves out, and what the larger data file changes">
        <p>
          The trainer applies one learning rate to every weight and trains all of them from the first
          step. The paper quoted above on forgetting proposed two refinements that it does not use.
          One gives the lower layers smaller rates: “discriminative fine-tuning allows us to tune each
          layer with different learning rates”. The other trains the top of the model first: “we propose
          to gradually unfreeze the model starting from the last layer”<Cite id="howard2018" />. A third
          line of work keeps one rate and adds a penalty that “slows down learning on certain weights
          based on how important they are to previously seen tasks”<Cite id="kirkpatrick2017" />. The
          table of groups above is what such methods would act on: it shows where a single rate let the
          model change.
        </p>
        <p>
          Fine-tuning on conversations is often called instruction tuning, after work that
          defined it as “finetuning language models on a collection of datasets described via
          instructions” and found that “increasing the number of task clusters in instruction tuning
          improves performance on unseen tasks”<Cite id="wei2022" />. That result is about breadth: the
          model learns to follow instructions in general from seeing many kinds. The repository’s README
          makes a related remark about its own larger data file. With 14 GB of conversations, it says,
          this stage “is already more than simple format alignment and is closer to a continued
          mid-training process”. The run of this lesson used the small file, and the split by kind of
          token is a first way to tell the two effects apart in it, and not a clean one. The markers
          are format. The reply text mixes content with the cost of reading the template and of
          reading past the pretraining window, which the table of the two forms and the split by
          place separate.
        </p>
      </Deeper>

      <h2 id="check">Check yourself</h2>
      <Check question="The fine-tuning learning rate is fifty times lower than the pretraining rate. Why is the most a weight can travel in one epoch not fifty times lower?">
        <p>
          Because the number of updates changed too. Pretraining updates once for every eight batches,
          and fine-tuning at every batch, with half the batch size, of a file that has fewer
          examples ({data ? `${(data.run.conversations / (data.budget.pretraining.steps * data.run.pretraining.batch_size)).toFixed(2)} times as many` : 'about 0.7 times as many'}). The
          scale is the sum of the learning rates over the updates,
          and {data ? (data.budget.fine_tuning.updates / data.budget.pretraining.updates).toFixed(1) : 'several'} times
          as many updates give back part of what the lower rate took away.
        </p>
      </Check>
      <Check question="The dataset class adds a system prompt at random and removes the empty thinking block at random. Why do the experiments switch both off?">
        <p>
          So that every snapshot is scored on identical tokens. With the random choices left on, two
          snapshots would see different renderings of the same conversation, and part of any difference
          in their loss would come from the draw and not from the weights.
        </p>
      </Check>
      <Check question="A stored weight is identical before and after a run. Does that show the trainer never moved it?">
        <p>
          No. The trainer keeps 32-bit weights and writes 16-bit ones. A weight that ended less than half
          a step of the 16-bit grid from where it began is written back as the same value. It may have
          moved by less than that, or moved away and come back.
        </p>
      </Check>
      <Check question="The user’s text is never graded in fine-tuning. Why can the loss on it still change?">
        <p>
          The labels decide which predictions enter the loss. They do not decide which weights the
          gradient reaches. Every weight takes part in predicting the reply, every weight is updated, and
          the same weights predict the user’s text. Whatever they become for the reply’s sake changes what
          they predict everywhere else.
        </p>
      </Check>
      <Check question="At inference with thinking switched off, what does the model read between the assistant’s role name and its own first token, and how often did training show it that?">
        <p>
          An empty pair of thinking tags, written by the chat template. In training, a conversation that
          renders with such an empty block keeps it one time in five, and conversations with written
          reasoning have a filled block instead. So the form used at inference is a minority of what the
          model was trained on.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <Sources
        groups={[
          {
            title: 'Fine-tuning a pretrained language model',
            items: [
              { id: 'radford2018', why: 'The two-stage recipe this repository follows: a language model pretrained on unlabelled text, then supervised fine-tuning of all its weights. Section 3.2 is half a page. Its second stage predicts a label, where this repository’s goes on predicting the next token.' },
              { id: 'howard2018', why: 'Fine-tuning of a language model made to work, with the reasons it had failed before. Section 3.2 on lower rates for lower layers and section 3.3 on gradual unfreezing are the two ideas this trainer does without.' },
              { id: 'devlin2019', why: 'Appendix A.3 lists what changes between pre-training and fine-tuning: the batch size, the learning rate and the number of epochs. Two of those three change here, the batch size and the learning rate.' },
              { id: 'wei2022', why: 'Where the term instruction tuning comes from, with the finding that more kinds of task in fine-tuning help on tasks not seen.' },
            ],
          },
          {
            title: 'How far an update moves, and what is lost',
            items: [
              { id: 'kingma2015', why: 'Section 2.1 works out how large a step of Adam can be: about the learning rate in the usual case, and a small multiple of it at most. It is what turns a learning-rate schedule into a scale for how far a weight can travel.' },
              { id: 'kirkpatrick2017', why: 'A clear statement of catastrophic forgetting, and a remedy that protects the weights that mattered to the earlier task. The introduction is enough for this lesson.' },
            ],
          },
        ]}
      />
    </>
  );
}
