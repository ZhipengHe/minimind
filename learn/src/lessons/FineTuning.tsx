import trainerSource from '@repo/trainer/train_full_sft.py?raw';
import utilsSource from '@repo/trainer/trainer_utils.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { FineTuningRun, englishFor, type Reply, type TuningSnapshot, type TwoForms } from './FineTuningDemos';
import './pretraining.css';

interface Budget { steps: number; updates: number; sum_of_learning_rates: number }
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
  order_check: { snapshot: number; logged_steps: number; from_step: number; to_step: number; correlation_with_the_log: number; correlation_one_batch_later: number } | null;
  kinds: string[];
  overlap: { conversations_searched: number; characters_compared: number; question_found_in_the_pretraining_file: number; control_pieces_of_the_pretraining_file: number; control_pieces_found: number };
  budget: { pretraining: Budget; fine_tuning: Budget };
  sixteen_bit: { median_spacing: number; median_size_of_a_weight: number; share_where_one_learning_rate_is_under_half_the_spacing: number };
  data_shape: { conversations: number; empty_thinking_block: number; written_reasoning: number; system_turn: number; tools: number; more_than_one_exchange: number; mean_tokens: number; cut_at_the_window: number };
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
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const sci = (v: number) => v.toExponential(1);
const REPLY = 'reply text', REASONING = 'written reasoning', END = 'end marker', BREAK = 'line break after the end marker', THINK = 'thinking tags', TOOL = 'tool call tags';
const OTHERS = 'not graded: text of the other turns', MARKERS = 'not graded: turn markers and role names';
// The held-back conversations are used late in the run. A snapshot taken after that has trained on them, and no claim about new conversations may rest on it.
const unseen = (d: FineTuningResult) => d.snapshots.filter(s => !s.has_seen_the_late_conversations);
const within = (value: number, error: number) => Math.abs(value) <= 2 * error;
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
        A lower rate for the second stage is the oldest advice there is about fine-tuning. The paper that
        made fine-tuning of language models work for text classification warned that “overly aggressive
        fine-tuning will cause catastrophic forgetting”<Cite id="howard2018" />. BERT was pretrained
        “with learning rate of 1e-4” and fine-tuned at one of “5e-5, 3e-5, 2e-5”, keeping
        “most model hyperparameters” as in pre-training “with the exception of the batch size, learning
        rate, and number of training epochs”<Cite id="devlin2019" />. This repository changes the same
        three kinds of number, and lowers the rate by far more than BERT did.
      </p>
      <p>
        How much smaller does that make the change to the model? Lesson 7 found that the first update of
        a run moves every weight by the learning rate, whatever the size of its gradient, and reasoned
        that a later update moves a weight by about that much when its gradients keep agreeing in sign
        and by less when they do not. The Adam paper gives the same rule of thumb: the steps “are
        approximately bounded by the stepsize setting”<Cite id="kingma2015" />. The strict bound, with the
        constants this trainer uses, is about three times the learning rate, and the paper notes that it
        is reached only by a gradient that “has been zero at all timesteps except at the current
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
                  <tr><td>have more than one exchange</td><td>{pct(d.data_shape.more_than_one_exchange, 1)}</td></tr>
                  <tr><td>open with a system turn of their own</td><td>{pct(d.data_shape.system_turn, 1)}</td></tr>
                  <tr><td>declare tools the assistant may call</td><td>{pct(d.data_shape.tools, 1)}</td></tr>
                  <tr><td>render with an empty thinking block before the reply</td><td>{pct(d.data_shape.empty_thinking_block, 1)}</td></tr>
                  <tr><td>render with written reasoning inside the thinking tags</td><td>{pct(d.data_shape.written_reasoning, 1)}</td></tr>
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
              the questions searched for are in the pretraining file word for word. The search compares
              exact characters, so a question that was reworded counts as absent and the true overlap can
              only be higher.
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
        what={<>The weights fine-tuning starts from, scored on {data ? n(data.late_conversations.conversations) : ''} conversations that the run used between steps {data ? n(data.late_conversations.from_step) : ''} and {data ? n(data.late_conversations.to_step) : ''}, rendered with no added system prompt and with the empty thinking block removed. The loss is the average over all tokens of a kind. Reply text includes the body of a tool call, and written reasoning is what stands between a pair of thinking tags. The last two rows are tokens the trainer never grades. The completions under the table take the most probable token at every step, for at most {data?.new_tokens ?? ''} tokens.</>}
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
                The ± beside a loss is the spread over conversations, which is wide because some
                conversations are much harder than others. Two snapshots are compared on the same
                conversations, so the change from one to the next is known far more closely than
                either loss, and has its own column.
              </p>
              <p>
                By step {n(first.step)}, which is {pct(first.step / d.run.steps, 1)} of the run, the line
                break that follows the end marker has made {pct(share(BREAK))} of its whole fall and the
                thinking tags {pct(share(THINK))} of theirs.
                {Math.min(share(BREAK), share(THINK)) > 0.9 ? <> What stands directly after a marker is learned almost at once.</> : null}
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
                    ? <> The amounts agree within their errors. The {n(doublings[doublings.length - 1].step / 2)} steps of the last doubling bought about what the {n(doublings[0].step / 2)} steps of the first one did, while the learning rate went from {doublings[0].learning_rate.toExponential(2)} to {doublings[doublings.length - 1].learning_rate.toExponential(2)}. A loss that falls by a fixed amount per doubling is a straight line against the logarithm of the step. By step {n(last.step)} that line has not begun to flatten, and each further gain of this size costs twice the steps of the one before.</>
                    : Math.max(...changes.map(Math.abs)) < 1.25 * Math.min(...changes.map(Math.abs))
                      ? <> The amounts differ by a little more than their errors, so the fall per doubling is not exactly constant, and it is close to it: the {n(doublings[doublings.length - 1].step / 2)} steps of the last doubling bought about what the {n(doublings[0].step / 2)} steps of the first one did, while the learning rate went from {doublings[0].learning_rate.toExponential(2)} to {doublings[doublings.length - 1].learning_rate.toExponential(2)}. Against the logarithm of the step the loss is nearly a straight line over this range, and each further gain of this size costs about twice the steps of the one before.</>
                      : <> The amounts differ by more than their errors, so the fall per doubling is not constant over this range.</>}
                </p>
              )}
              {d.order_check && (
                <p>
                  Every row rests on knowing which conversations the run had not reached, and so on
                  rebuilding the trainer’s shuffle from its seed. The trainer renders each conversation
                  with random choices, so no logged loss can be recomputed to the digit. A looser test
                  is possible. The snapshot of step {n(d.order_check.snapshot)} was scored on the rebuilt
                  batches of the next {d.order_check.logged_steps} logged steps. If the order is right, its
                  losses rise and fall with the log, because some batches are harder than others. Their
                  correlation with the logged losses is {f2(d.order_check.correlation_with_the_log)}. On the
                  batches one step later, which the log does not describe, it
                  is {f2(d.order_check.correlation_one_batch_later)}.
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
        what={<>The {data ? n(data.snapshots[0].reply_in_two_forms.conversations) : ''} held-back conversations that are one question and one answer, with no system turn, tools or written reasoning, and short enough not to be cut. Every snapshot scores each of them twice: rendered through the chat template, and as the question followed directly by the reply. The reply is the same tokens in both. Losses are per reply token, averaged per conversation, and the last column is the difference per conversation with its standard error.</>}
      >
        {d => {
          const fresh = unseen(d);
          const zero = fresh[0].reply_in_two_forms, first = fresh[1], last = fresh[fresh.length - 1];
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>Reply, through the template</th><th>The same reply, after the question as plain text</th><th>Template minus plain text, per conversation</th></tr></thead>
                  <tbody>
                    {d.snapshots.map(s => (
                      <tr key={s.step}>
                        <td>{n(s.step)}{s.has_seen_the_late_conversations ? ' (seen once)' : ''}</td><td>{f3(s.reply_in_two_forms.through_the_template)}</td><td>{f3(s.reply_in_two_forms.after_the_question_as_plain_text)}</td>
                        <td>{signed(s.reply_in_two_forms.difference_per_conversation)} ± {f3(s.reply_in_two_forms.difference_standard_error)}</td>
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
                const fall = first.reply_in_two_forms.through_the_template - zero.through_the_template;
                const plain = first.reply_in_two_forms.after_the_question_as_plain_text - zero.after_the_question_as_plain_text;
                const turned = zero.difference_per_conversation - first.reply_in_two_forms.difference_per_conversation;
                const settled = (t: TwoForms) => Math.abs(t.difference_per_conversation) > 2 * t.difference_standard_error;
                if (!(fall < 0 && plain < 0 && plain > fall)) return null;
                return (
                  <p>
                    Both things happen, and they differ in size. {pct(plain / fall)} of the early fall is
                    still there when the template is taken away, so that part cannot be about reading the
                    template. It is the model learning what replies in this file look like: their
                    language, length, manner and content. The rest, {f3(turned)} nats per token, is the
                    change in the last column.
                    {settled(zero) && settled(first.reply_in_two_forms) && zero.difference_per_conversation > 0 && first.reply_in_two_forms.difference_per_conversation < 0
                      ? <> There the template changes sides: before fine-tuning it made the reply harder to predict than a plain question did, and {n(first.step)} steps later it makes the reply easier.</>
                      : <> There the template comes to help the reply relative to a plain question.</>}
                    {last.step > first.step && Math.abs(last.reply_in_two_forms.difference_per_conversation) > Math.abs(first.reply_in_two_forms.difference_per_conversation) && settled(last.reply_in_two_forms)
                      ? <> The template’s advantage keeps growing after that, slowly, while the loss after a plain question keeps falling too (by {signed(last.reply_in_two_forms.after_the_question_as_plain_text - first.reply_in_two_forms.after_the_question_as_plain_text)} from step {n(first.step)} to step {n(last.step)}, against {signed(last.reply_in_two_forms.through_the_template - first.reply_in_two_forms.through_the_template)} through the template){(last.reply_in_two_forms.after_the_question_as_plain_text - first.reply_in_two_forms.after_the_question_as_plain_text) / (last.reply_in_two_forms.through_the_template - first.reply_in_two_forms.through_the_template) > 0.5 ? ': most of what the rest of the run adds is not tied to the template either' : ''}.</>
                      : null}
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
        catastrophic forgetting, and a standard description: learning a new task causes “knowledge of
        previously learnt task(s) (e.g. task A) to be abruptly lost”<Cite id="kirkpatrick2017" />.
        Fine-tuning is exactly that setting, and the fear of it is why the learning rate is low. Two
        things the model could do before are never graded now: predicting plain pretraining text, and
        predicting what the user writes. Both can be followed through the run.
      </p>
      <Experiment<FineTuningResult>
        command={RUN}
        result="fine_tuning.json"
        what={<>For every snapshot, the loss on the user’s text in the held-back conversations, which the labels leave out, and the loss on {data ? n(data.pretraining_texts.texts_per_group) : ''} texts that this machine’s pretraining run used in the middle of its epoch, around step {data ? n(data.pretraining_texts.middle_used_at_step) : ''} of {data ? n(data.pretraining_texts.steps_of_pretraining) : ''}. The change is per text against the pretrained model, mean and standard error. The last column is the same change for the {data ? n(data.pretraining_texts.texts_per_group) : ''} texts pretraining used last. Lesson 7 asked whether a model still carries a trace of the texts it saw most recently. If it does, that trace fades here whatever fine-tuning does, so those texts are kept apart.</>}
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
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>User’s text, never graded</th><th>Turn markers and role names, never graded</th><th>Pretraining text</th><th>Change from the pretrained model</th><th>The same change, texts used last</th></tr></thead>
                  <tbody>
                    {d.snapshots.map(s => (
                      <tr key={s.step}>
                        <td>{n(s.step)}</td><td>{f3(s.loss_by_kind[OTHERS] ?? 0)}</td><td>{f2(s.loss_by_kind[MARKERS])}</td>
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
              <p>
                The user’s text, which no label grades, went
                from {f3(users[0])} to {f3(users[1])} by step {n(first.step)} and has stayed
                between {f3(Math.min(...users.slice(1)))} and {f3(Math.max(...users.slice(1)))} since.
                {users[1] < users[0] ? <> It became easier to predict although nothing asked for that. The weights are shared, and what they learned about conversations for the sake of the reply also describes the question.</> : null}
                {' '}The markers and role names that are never graded went
                from {f2(markers[0])} to {f2(markers[lowest])} at step {n(all[lowest].step)}{lowest < all.length - 1
                  ? <> and stand at {f2(markers[markers.length - 1])} at step {n(last.step)}. They improved while the form of a conversation was being learned, and with no label to hold them they have drifted since.</>
                  : <>, their lowest so far.</>}
              </p>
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
        what={<>Each saved snapshot minus the weights the run started from, over every stored value. The token embeddings are counted once, although the file stores them twice. The relative change of a group of weights is the length of its difference divided by the length it started with.</>}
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
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>Learning rates added up</th><th>Mean move of a weight</th><th>Mean move as a share of that</th><th>Stored values unchanged</th></tr></thead>
                  <tbody>
                    {moved.map(s => (
                      <tr key={s.step}>
                        <td>{n(s.step)}</td><td>{s.sum_of_learning_rates.toFixed(4)}</td><td>{sci(s.movement!.mean_move_per_weight)}</td>
                        <td>{pct(s.movement!.mean_move_per_weight / s.sum_of_learning_rates, 1)}</td><td>{pct(s.movement!.share_of_stored_values_unchanged, 1)}</td>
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
                  ? <> Updates that kept their direction would give a power of 1. A power of one half is what steps of unrelated sign add up to, as in a random walk: most of what one update does to a weight, later updates undo. The low learning rate makes each step small, and the disagreement between batches is what keeps the sum of the steps small.</>
                  : null}
              </p>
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
                Among the {blocks.length} groups inside the blocks the range is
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
        what={<>The {data ? n(data.late_conversations.with_an_empty_thinking_block) : ''} held-back conversations whose rendering has an empty thinking block, scored twice by every snapshot: with the block kept and with it removed. The loss is on the reply text only, which is the same tokens in both. The first two columns average over all those tokens. The last averages the difference over conversations, with its standard error.</>}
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
        what={<>The same conversations and texts for this run’s latest snapshot and for <code>full_sft_768.pth</code>, the chat model the repository’s author released. The README does not say on which data or for how long that file was trained, and it may have trained on these conversations, so the row is for orientation and is not a ranking.</>}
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
          token is the way to tell the two effects apart in it: the markers are format, and the reply
          text is everything else.
        </p>
      </Deeper>

      <h2 id="check">Check yourself</h2>
      <Check question="The fine-tuning learning rate is fifty times lower than the pretraining rate. Why is the most a weight can travel in one epoch not fifty times lower?">
        <p>
          Because the number of updates changed too. Pretraining updates once for every eight batches,
          and fine-tuning at every batch of a file with more examples and half the batch size. The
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
              { id: 'devlin2019', why: 'Appendix A.3 lists what changes between pre-training and fine-tuning: the batch size, the learning rate and the number of epochs. The same three kinds of number change here.' },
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
