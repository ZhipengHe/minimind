import trainerSource from '@repo/trainer/train_pretrain.py?raw';
import utilsSource from '@repo/trainer/trainer_utils.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { MemoryTrace, ScheduleFigure, TrainingRun, englishFor, trace, unusedRow, type MemoryRow, type Snapshot } from './PretrainingDemos';
import './pretraining.css';

interface Labelled {
  loss_on_late_texts: number; loss_on_late_texts_standard_error: number; context: Snapshot['context']; completions: { text: string; ended: boolean }[];
}
interface PretrainingResult {
  run: {
    command: string[]; seconds: number; gpu: string; exit_code: number; texts: number; steps: number; batch_size: number;
    accumulation_steps: number; updates: number; learning_rate: number; gradient_clip: number; window: number; seed: number;
    default_epochs: number; default_save_interval: number; snapshots: number[]; vocabulary: number;
  };
  schedule: { logged_learning_rate_max_error: number; weight_decay: number; gradient_average_keeps: number; weights_shrink_to: number; first_update_learning_rate: number; last_update_learning_rate: number };
  log: { steps: number[]; loss: number[]; learning_rate: number[] };
  order_check: { step: number; logged: number; recomputed: number; same_weights_on_the_batch_before: number; same_weights_on_the_batch_after: number };
  first_steps: {
    command: string[]; exit_code: number; last_logged_step: number; snapshots: number[];
    log: { steps: number[]; loss: number[] };
    compared_with_the_first_run: { steps: number[]; first_run: number[]; second_run: number[]; largest_difference: number };
    step_one: { logged: number; untrained_model_on_the_first_batch: number };
    snapshot_check_largest_error: number;
    first_update: { steps: number[]; untrained_weights: number; logged_after_it: number };
  };
  tokens: { texts: number; mean_real_tokens: number; padding_share: number; texts_at_the_window: number };
  late_texts: { from_step: number; to_step: number; texts: number };
  context_test: { texts: number; targets: number; cuts: number[]; shortest_text: number; resamples_of_the_texts?: number; interval?: number };
  baselines: { uniform: number; unigram: number; bigram: number; counted_texts: number; counted_tokens: number; bigram_weight: number };
  snapshots: Snapshot[];
  first_update: {
    learning_rate: number; epsilon: number; weights: number; gradient_size_before_the_clip: number; median_gradient_after_the_clip: number;
    median_move_in_learning_rates: number; share_within_5_percent_of_the_learning_rate: number; share_moved_less_than_half: number; share_not_moved: number;
  };
  released: Labelled;
  released_small_data: Labelled;
  memory: { texts_per_group: number; snapshots: { step: number; rows: MemoryRow[] }[] };
  half_precision: {
    texts: number; loss_full_precision: number; loss_half_precision: number; mean_difference: number; difference_standard_error: number;
    largest_weight_difference: number; largest_weight: number;
  };
  prompts: { text: string; english: string | null }[];
  new_tokens: number;
}

const RUN = 'uv run --python .venv python learn/lab/pretraining.py';
const TRAIN = 'uv run --python .venv python learn/lab/run_trainer.py local_pretrain --keep 500,1000,2000,4000,8000,16000,32000 -- train_pretrain.py --epochs 1 --save_weight local_pretrain --save_interval 500';
const { Cite, Sources } = makeReferences(pickReferences([
  'bengio2003', 'radford2018', 'kingma2015', 'loshchilov2019', 'loshchilov2017', 'vaswani2017', 'khandelwal2018', 'pascanu2013', 'micikevicius2018',
]));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
/** Which of three options a value falls in: below the first bound, below the second, or above. */
const bucket = (v: number, low: number, high: number) => (v < low ? 0 : v < high ? 1 : 2);
const at = (d: PretrainingResult, step: number) => d.snapshots.find(s => s.step === step)!;

export default function Pretraining() {
  const data = useResult<PretrainingResult>('pretraining.json');
  const run = data?.run;
  const dense = data?.first_steps;
  return (
    <>
      <header className="head">
        <h1>Pretraining</h1>
        <div className="head__meta">
          <span>Lesson <b>7 of 14</b></span>
          <span>Reads <b>trainer/train_pretrain.py</b></span>
          <span>Needs <b>a pretraining run on this machine, about two hours on one GPU</b></span>
        </div>
      </header>
      <p className="lede">
        Six lessons took apart a model that already knew things. This one watches a model come to know them.
        The repository’s pretraining script was run on this machine, unmodified, from random weights
        through {run ? n(run.steps) : '39,695'} batches of text, and the lesson reads the run back from its
        log and from the weights it saved along the way.
      </p>

      <h2 id="objective">Nothing new in the objective</h2>
      <p>
        Pretraining is lesson 2’s loss applied to a great deal of plain text. Every position of every text
        is asked for the next token, and the weights move so as to make the true token a little more
        probable. Predicting the next word with a neural network is as old as the neural language
        model<Cite id="bengio2003" />. Doing it at scale on unlabelled text first, and adapting the result to
        a task afterwards, is the recipe that gave this family of models its name<Cite id="radford2018" />.
        What this lesson adds is the machinery around the loss: how many texts go into one update, how
        large a step each update takes, and what is written to disk.
      </p>
      {run && data ? (
        <div className="table-wrap">
          <table className="data data--text">
            <thead><tr><th>The run on this machine</th><th>Value</th></tr></thead>
            <tbody>
              <tr><td>Texts, each seen once</td><td>{n(run.texts)}</td></tr>
              <tr><td>Window (tokens per text, padded or cut)</td><td>{run.window}</td></tr>
              <tr><td>Texts per batch</td><td>{run.batch_size}</td></tr>
              <tr><td>Batches (steps)</td><td>{n(run.steps)}</td></tr>
              <tr><td>Batches per update</td><td>{run.accumulation_steps}</td></tr>
              <tr><td>Starting learning rate</td><td>{run.learning_rate}</td></tr>
              <tr><td>Share of a batch that is padding (measured on {n(data.tokens.texts)} texts)</td><td>{pct(data.tokens.padding_share)}</td></tr>
              <tr><td>Weights saved at steps</td><td>{run.snapshots.map(n).join(', ')}</td></tr>
            </tbody>
          </table>
        </div>
      ) : <NeedsResult command={RUN} />}
      <p>
        The trainer’s default is {run?.default_epochs ?? 2} epochs. This run was given one, so that every
        text is seen exactly once. That choice makes one thing simple: at any step, the batch in front of
        the model is text it has never trained on, so the loss the trainer logs is a loss on unseen text
        all the way through. The command was
      </p>
      <pre className="command"><code>{TRAIN}</code></pre>

      <h2 id="loop">The loop</h2>
      <Code
        source={trainerSource}
        file="trainer/train_pretrain.py"
        show={[{ from: 'def train_epoch(epoch, loader, iters, start_step=0, wandb=None):', to: 'del input_ids, labels, res, loss' }]}
        notes={[
          { at: 'lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)', text: 'The learning rate is recomputed at every step from the step number alone and written into the optimizer. No state is kept, so a resumed run lands on the same curve.' },
          { at: 'with autocast_ctx:', text: 'Inside this block the forward pass runs in 16-bit floats of the bfloat16 kind where that is safe. The weights themselves stay in 32 bits.' },
          { at: 'loss = res.loss + res.aux_loss', text: 'The model computed the loss itself, as lesson 2 read. aux_loss is the balance term of the mixture of experts from lesson 5, and zero for the dense model.' },
          { at: 'loss = loss / args.accumulation_steps', text: 'Dividing by 8 before the backward pass turns the sum of eight batches’ gradients into their mean.' },
          { at: 'scaler.scale(loss).backward()', text: 'backward() adds this batch’s gradient to whatever is already stored on the weights. Nothing clears the store until an update has been made.' },
          { at: 'if step % args.accumulation_steps == 0 or step == iters:', text: 'Every eighth step, and at the very last step, so that an incomplete group at the end of the epoch is not thrown away.' },
          { at: 'torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)', text: 'The stored gradient, all 63.9 million numbers taken as one vector, is measured. If it is longer than 1.0 it is scaled down to length 1.0. Its direction is kept.' },
          { at: 'scaler.step(optimizer)', text: 'The update itself, by AdamW. The scaler is a pass-through here: it only does something for the float16 setting.' },
          { at: 'optimizer.zero_grad(set_to_none=True)', text: 'The store is emptied for the next group of eight.' },
          { at: 'current_loss = loss.item() * args.accumulation_steps', text: 'The number in the log is the loss of this one batch, multiplied back by 8. It is not an average over the 100 steps since the last line, which is why the curve below is jagged.' },
          { at: 'torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)', text: 'The weights are written in 16-bit floats, half the size of what was trained. The next line writes a second 16-bit copy and a file for resuming, with full precision and the optimizer’s state.' },
        ]}
      />
      <p>
        One pass of this loop is a <em>step</em>: one batch of {run?.batch_size ?? 32} texts forward and
        backward. An <em>update</em> is what happens on every {run?.accumulation_steps ?? 8}th step, when the
        optimizer moves the weights. The two are easy to confuse and nearly every number in a training
        setup refers to one or the other.
      </p>
      {run ? (
        <Predict
          id="pretrain-updates"
          question={<>The epoch has {n(run.steps)} steps and the weights move on every {run.accumulation_steps}th step, and once more at the last step. How many times do the weights move?</>}
          answer={{ kind: 'number', value: run.updates, tolerance: 2 }}
        >
          <p>
            {n(run.updates)}: {n(Math.floor(run.steps / run.accumulation_steps))} full groups
            of {run.accumulation_steps} and one group of {run.steps % run.accumulation_steps} at the end. Each
            update rests on {run.batch_size * run.accumulation_steps} texts. Accumulating is a way to get the
            gradient of a batch of {run.batch_size * run.accumulation_steps} while only ever
            holding {run.batch_size} texts in memory. The result is close to that gradient and not identical
            to it. Each batch’s loss is an average over its own unpadded tokens and the eight averages are
            then averaged, so a token in a batch with more padding counts for slightly more.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}

      <h2 id="schedule">How large a step</h2>
      <Code
        source={utilsSource}
        file="trainer/trainer_utils.py"
        show={[{ from: 'def get_lr(current_step, total_steps, lr):', lines: 2 }]}
        notes={[
          { at: 'return lr*(0.1 + 0.45*(1 + math.cos(math.pi * current_step / total_steps)))', text: 'Half a cosine wave. At step 0 the bracket is 0.1 + 0.9 = 1, so the rate starts at its full value. At the last step the cosine is −1 and the bracket is 0.1.' },
        ]}
      />
      <Tex block>{'\\eta_t \\;=\\; \\eta \\Big( 0.1 + 0.45\\,\\big(1 + \\cos\\frac{\\pi t}{T}\\big) \\Big)'}</Tex>
      <p>
        Lowering the rate along a cosine comes from a paper on restarting training runs, whose rule within
        one run reads “we decay the learning rate with a cosine annealing for each
        batch”<Cite id="loshchilov2017" />. The version here has no restarts and a floor at one tenth of
        the starting rate. It also has no warm-up. The original Transformer began with a small rate,
        “increasing the learning rate linearly for the first warmup_steps training steps”, with
        “warmup_steps = 4000”<Cite id="vaswani2017" />. This trainer takes its first update at the full
        rate.
      </p>
      {run ? <ScheduleFigure steps={run.steps} lr={run.learning_rate} accumulation={run.accumulation_steps} /> : <NeedsResult command={RUN} />}
      <p>
        Two details the figure makes visible. The rate is set at every step, and only the value at an
        update step is ever used. And the curve is stretched over the whole run, so a run of two epochs
        does not repeat the curve twice: it is one descent, twice as long.
      </p>

      <h2 id="adamw">What the optimizer does with a gradient</h2>
      <Code
        source={trainerSource}
        file="trainer/train_pretrain.py"
        show={[
          { from: 'autocast_ctx = nullcontext() if device_type == "cpu"', lines: 1 },
          { from: "scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))", lines: 2 },
        ]}
        notes={[
          { at: 'autocast_ctx = nullcontext() if device_type == "cpu"', text: 'Mixed precision: on a GPU the forward pass computes in a 16-bit format, which is faster and uses less memory, while the optimizer keeps and updates 32-bit weights.' },
          { at: "scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))", text: 'The gradient scaler exists for float16, whose small range lets tiny gradients round to zero. The default here is bfloat16, which has the range of a 32-bit float and fewer digits, and needs no scaling.' },
          { at: 'optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)', text: 'One optimizer over every parameter, with the library’s defaults for everything but the rate. Embeddings, weight matrices and the norms’ gains are all treated alike.' },
        ]}
      />
      <p>
        Adam keeps two running averages for every weight: of its gradient, and of its gradient squared. The
        step is the first divided by the square root of the second<Cite id="kingma2015" />:
      </p>
      <Tex block>{'m_t = \\beta_1 m_{t-1} + (1-\\beta_1)\\,g_t, \\qquad v_t = \\beta_2 v_{t-1} + (1-\\beta_2)\\,g_t^2, \\qquad \\theta_t = \\theta_{t-1} - \\eta_t\\,\\frac{\\hat m_t}{\\sqrt{\\hat v_t} + \\epsilon}'}</Tex>
      <p>
        The hats are corrections for the averages starting at zero. The installed library’s defaults
        are <Tex>{'\\beta_1 = 0.9'}</Tex>, <Tex>{'\\beta_2 = 0.999'}</Tex> and <Tex>{'\\epsilon = 10^{-8}'}</Tex>.
        The consequence to hold on to is in the paper’s abstract: the method “is invariant to diagonal rescaling of the gradients”. Multiply a
        weight’s gradient by ten at every step and both averages grow so that the ratio is unchanged. A
        weight moves by about the learning rate per update when its gradients keep agreeing in sign, and by
        less when they do not. The size of the gradient drops out. One case can be worked out by hand: at the
        very first update both averages are built from a single gradient, the ratio is that gradient divided
        by its own absolute value, and every weight should move by the learning rate, up or down, however
        small its gradient, as long as the gradient is large beside <Tex>{'\\epsilon'}</Tex>. With no
        warm-up, that is {run ? run.learning_rate : '0.0005'} for nearly every weight at once.
      </p>
      <Experiment<PretrainingResult>
        command={RUN}
        result="pretraining.json"
        what={<>The trainer’s first update, repeated: the untrained model, the first {run?.accumulation_steps ?? 8} batches of the run, the clip, one step of AdamW. Each weight’s move is divided by the learning rate.</>}
      >
        {d => (
          <>
          <div className="table-wrap">
            <table className="data data--text">
              <thead><tr><th>The first update, over {n(d.first_update.weights)} weights</th><th>Value</th></tr></thead>
              <tbody>
                <tr><td>Length of the gradient before the clip</td><td>{f2(d.first_update.gradient_size_before_the_clip)}</td></tr>
                <tr><td>Median size of one weight’s gradient after the clip</td><td>{d.first_update.median_gradient_after_the_clip.toExponential(1)}</td></tr>
                <tr><td>Median move, in learning rates</td><td>{f3(d.first_update.median_move_in_learning_rates)}</td></tr>
                <tr><td>Weights that moved by the learning rate, within 5%</td><td>{pct(d.first_update.share_within_5_percent_of_the_learning_rate, 1)}</td></tr>
                <tr><td>Weights that moved by less than half of it</td><td>{pct(d.first_update.share_moved_less_than_half, 2)}</td></tr>
                <tr><td>Weights that did not move</td><td>{pct(d.first_update.share_not_moved, 2)}</td></tr>
              </tbody>
            </table>
          </div>
          <p>
            The {pct(1 - d.first_update.share_within_5_percent_of_the_learning_rate, 1)} that are not within 5% of the
            rate are what <Tex>{'\\epsilon'}</Tex> leaves out. At the first update the move
            is <Tex>{'\\eta\\,|g| / (|g| + \\epsilon)'}</Tex>, which is below 95% of the rate when the gradient
            is smaller than <Tex>{'19\\epsilon'}</Tex>, about {(19 * d.first_update.epsilon).toExponential(1)}. That
            is {pct(19 * d.first_update.epsilon / d.first_update.median_gradient_after_the_clip)} of the median
            gradient in the table, and a small share of the weights have gradients below it.
          </p>
          </>
        )}
      </Experiment>
      <p>
        The W in AdamW is weight decay, done separately from the gradient. Folding a penalty on large
        weights into the gradient, as was usual, sends it through the same division, with the result that
        weights with large gradients are “regularized less”. The fix is
        “decoupling the weight decay from the optimization steps taken w.r.t. the loss
        function”<Cite id="loshchilov2019" />: at each update every weight is also multiplied
        by <Tex>{'1 - \\eta_t \\lambda'}</Tex>, where <Tex>{'\\eta_t'}</Tex> is the learning rate, as
        in the installed library. In the paper’s own algorithm the same symbol is a multiplier of the
        schedule, so its <Tex>{'\\lambda'}</Tex> is not on the library’s scale.
        {data && run && <> With the installed default <Tex>{`\\lambda = ${data.schedule.weight_decay}`}</Tex> and this run’s {n(run.updates)} updates, those factors multiply out to {data.schedule.weights_shrink_to.toFixed(4)}. Decay alone would shrink a weight by {pct(1 - data.schedule.weights_shrink_to, 1)} over the whole run, a mild pull.</>}
      </p>

      <h2 id="curve">The run</h2>
      <p>
        Before the curve, three levels to read it against, all in nats per token as in lesson 2. A model
        that gives every one of the {run ? n(run.vocabulary) : '6,400'} tokens the same probability has a
        loss of <Tex>{`\\ln ${run?.vocabulary ?? 6400}`}</Tex>. A table of how often each token occurs does
        better. A table of which token follows which does better still. The second and third were counted
        for this lesson on texts from the start of the run, and they are scored on the target tokens of the
        section on context below, which lie in texts from near the end of the run and at
        least {data ? data.context_test.cuts[data.context_test.cuts.length - 1] + 1 : 65} tokens into them. The curve and the dots
        of the figure are averages over every position of a text, so the levels are a guide and not an exact
        yardstick{data && <>: on the snapshots, the loss over the targets and the loss over all positions differ by up to {f2(Math.max(...data.snapshots.map(s => Math.abs(s.context.whole - s.loss_on_late_texts))))} nats</>}.
      </p>
      <p>
        The run saved its weights for the first time at step 500 and logged one line in a hundred
        steps{data && <>, and by that first save the loss on the later texts had gone from {f2(at(data, 0).loss_on_late_texts)} to {f2(at(data, 500).loss_on_late_texts)}</>}.
        Its own files say little about how training begins. So the same command was started a second time,
        with a line of log at every step and a save every 32 steps, and stopped by hand after
        step {dense ? n(dense.last_logged_step) : '541'}:
      </p>
      {dense && <pre className="command"><code>{`uv run --python .venv python learn/lab/run_trainer.py local_pretrain_first_steps --keep ${dense.snapshots.join(',')} -- ${dense.command.join(' ')}`}</code></pre>}
      <p>
        A second run of the same command on a GPU does not have to repeat the first to the last digit.
        {dense && <> At the steps both logs contain ({dense.compared_with_the_first_run.steps.map(n).join(', ')}) the two logged losses differ by at most {dense.compared_with_the_first_run.largest_difference.toFixed(4)}.</>} The
        lesson uses the second run as a close view of how the first one began. In every table below, the
        rows for steps {dense ? `${dense.snapshots[0]} to ${dense.snapshots[dense.snapshots.length - 1]}` : '32 to 384'} are
        saves of the second run, and in the figure the curve up to
        step {dense ? n(dense.last_logged_step) : '541'} is the second run’s log.
      </p>
      {dense && run ? (
        <Predict
          id="pretrain-first-update"
          after={data ? (
            <TrainingRun run={{
              log: {
                steps: [...dense.log.steps, ...data.log.steps.filter(s => s > dense.last_logged_step)],
                loss: [...dense.log.loss, ...data.log.loss.filter((_, i) => data.log.steps[i] > dense.last_logged_step)],
              },
              snapshots: data.snapshots, baselines: data.baselines, prompts: data.prompts, cuts: data.context_test.cuts, steps: run.steps,
            }} />
          ) : undefined}
          question={<>The untrained model’s loss is about {f2(dense.step_one.logged)}. The first update then moves nearly every weight by {run.learning_rate}, up or down. By how much does that one update lower the loss?</>}
          answer={{
            kind: 'choice',
            options: ['By less than 0.05 nats', 'By 0.05 to 0.25 nats', 'By more than 0.25 nats'],
            correct: bucket(dense.first_update.untrained_weights - dense.first_update.logged_after_it, 0.05, 0.25),
          }}
        >
          <p>
            By {f2(dense.first_update.untrained_weights - dense.first_update.logged_after_it)}. On the batches of
            steps {dense.first_update.steps[0]} to {dense.first_update.steps[dense.first_update.steps.length - 1]} the
            untrained weights give {f3(dense.first_update.untrained_weights)} on average, and the trainer of the
            second run, which reached those batches after its first update, logged {f3(dense.first_update.logged_after_it)}. The
            log of the first steps is a staircase, {run.accumulation_steps} steps to a tread, because the weights
            only change on every {run.accumulation_steps}th step:
          </p>
          <div className="table-wrap">
            <table className="data">
              <thead><tr><th>Steps</th><th>Logged losses</th></tr></thead>
              <tbody>
                {[0, 1, 2].map(group => (
                  <tr key={group}>
                    <td>{group * run.accumulation_steps + 1} to {(group + 1) * run.accumulation_steps}</td>
                    <td>{dense.log.loss.slice(group * run.accumulation_steps, (group + 1) * run.accumulation_steps).map(v => v.toFixed(2)).join('  ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<PretrainingResult>
        command={RUN}
        result="pretraining.json"
        what={<>The loss of every saved snapshot on the same {data ? n(data.late_texts.texts) : ''} texts, which the run used between steps {data ? n(data.late_texts.from_step) : ''} and {data ? n(data.late_texts.to_step) : ''}. Every snapshot but the last had not trained on them. Step 0 is a model built with the trainer’s seed and not trained. Rows marked “second” are saves of the second run.</>}
      >
        {d => {
          const zero = at(d, 0), last = d.snapshots[d.snapshots.length - 1];
          const half = d.snapshots.find(s => s.loss_on_late_texts < (zero.loss_on_late_texts + last.loss_on_late_texts) / 2)!;
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>Run</th><th>Updates</th><th>Learning rate</th><th>Loss on the later texts</th><th>Logged at that step</th></tr></thead>
                  <tbody>
                    {d.snapshots.map(s => (
                      <tr key={s.step}>
                        <td>{n(s.step)}</td><td>{s.step === 0 ? '—' : s.from_the_second_run ? 'second' : 'first'}</td><td>{n(s.updates_so_far)}</td><td>{s.learning_rate.toExponential(2)}</td>
                        <td>{f3(s.loss_on_late_texts)}{s.has_seen_the_late_texts ? ' (seen once)' : ''}</td><td>{s.logged_loss === null ? '—' : s.logged_loss.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                The untrained model starts at {f2(zero.loss_on_late_texts)}, a little above <Tex>{`\\ln ${d.run.vocabulary}`}</Tex> = {f2(d.baselines.uniform)}:
                random weights do not give a perfectly even guess. Half of the whole fall
                to {f2(last.loss_on_late_texts)} is behind the model by step {n(half.step)}, which
                is {pct(half.step / d.run.steps)} of the run. The rest of the run buys the second half.
              </p>
              <p>
                Can the logged numbers be trusted as losses on particular texts? The trainer shuffles
                with a fixed seed, so the script rebuilds which {d.run.batch_size} texts each step used. The
                snapshot of step {d.order_check.step} is the one saved between two updates, so it holds exactly
                the weights that produced that step’s log line. On the rebuilt batch it gives a loss
                of {d.order_check.recomputed.toFixed(4)}, and the log says {d.order_check.logged.toFixed(4)}.
                The same weights give {f2(d.order_check.same_weights_on_the_batch_before)} on the batch before
                and {f2(d.order_check.same_weights_on_the_batch_after)} on the batch after, which is the size of
                the jitter in the logged curve: it comes from which texts a batch happens to hold, and not
                from the weights moving.
              </p>
              <p>
                The same test covers the second run. Each of its saves falls right after an update, so it
                holds the weights behind the loss logged one step later, and recomputing those losses gives
                a largest error of {d.first_steps.snapshot_check_largest_error.toFixed(4)}. The row for step 0
                is checked as well: the model the script builds from the trainer’s seed
                gives {d.first_steps.step_one.untrained_model_on_the_first_batch.toFixed(4)} on the first
                batch, and the first line of the log says {d.first_steps.step_one.logged.toFixed(4)}.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="context">What is learned first</h2>
      <p>
        A loss says how well the model predicts and nothing about how. One way to look inside is to take
        context away and watch the loss. The method is an established one: a study of recurrent language
        models measured “the increase in perplexity when prior context words are shuffled, replaced, or
        dropped” and concluded that its model “is capable of using about 200 tokens of context on
        average”<Cite id="khandelwal2018" />. Perplexity is the exponential of the loss per token. All three are used here, on the same target tokens
        for every snapshot. Dropping: the model reads the start marker and then only the last 1, 4, 16 or
        64 tokens before the target. Replacing: the target stays where it is in a text of full length,
        and every token before the last 1, 4, 16 or 64 is taken from another text. Shuffling: every
        token stays in the context, and those before the last 1, 4, 16 or 64 are put in a random
        order, which keeps what the text has mentioned and destroys what it has said.
      </p>
      <Experiment<PretrainingResult>
        command={RUN}
        result="pretraining.json"
        what={<>{data ? n(data.context_test.targets) : ''} target tokens in {data ? n(data.context_test.texts) : ''} of the later texts, each at least {data?.context_test.shortest_text ?? ''} tokens long and each target at least {data ? data.context_test.cuts[data.context_test.cuts.length - 1] + 1 : ''} tokens into its text. The same targets for every row and all three tables. The last row is the table of which token follows which from the previous section, scored on these targets. It was counted on {data ? n(data.baselines.counted_tokens) : ''} tokens from the first texts of the run and mixed with the frequency table at {data ? pct(1 - data.baselines.bigram_weight) : ''}, so that no pair is impossible. It is one such table and not the best that can be built. Rows for steps {dense ? `${dense.snapshots[0]} to ${dense.snapshots[dense.snapshots.length - 1]}` : '32 to 384'} are saves of the second run.</>}
      >
        {d => {
          const cuts = d.context_test.cuts;
          const k1 = String(cuts[0]), kLast = String(cuts[cuts.length - 1]);
          const last = d.snapshots[d.snapshots.length - 1];
          type Entry = 'with_start_marker' | 'earlier_tokens_from_another_text' | 'earlier_tokens_shuffled';
          // A difference from the whole context has an interval from resampling the texts. Where the file holds
          // it, a difference counts as above or within a mark only when its whole interval is.
          const intervalOf = (s: Snapshot, which: Entry, k: number | string) => s.context.interval_of_the_difference_from_the_whole_context?.[which][String(k)];
          const differenceOf = (s: Snapshot, which: Entry, k: number | string) => s.context[which][String(k)] - s.context.whole;
          const above = (s: Snapshot, which: Entry, k: number | string, mark: number) => (intervalOf(s, which, k)?.[0] ?? differenceOf(s, which, k)) > mark;
          const within = (s: Snapshot, which: Entry, k: number | string, mark: number) => {
            const i = intervalOf(s, which, k);
            return i ? i[0] > -mark && i[1] < mark : Math.abs(differenceOf(s, which, k)) < mark;
          };
          const withIntervals = d.snapshots.every(s => s.context.interval_of_the_difference_from_the_whole_context);
          const flat = d.snapshots.filter(s => within(s, 'with_start_marker', k1, 0.05) && within(s, 'earlier_tokens_from_another_text', k1, 0.05));
          const lastFlat = flat[flat.length - 1];
          type Shown = 'with_start_marker' | 'earlier_tokens_from_another_text' | 'earlier_tokens_shuffled';
          const spread = (s: Snapshot) => Math.max(...(['with_start_marker', 'earlier_tokens_from_another_text', 'earlier_tokens_shuffled'] as Shown[]).flatMap(w => cuts.map(k => Math.abs(s.context[w][String(k)] - s.context.whole))));
          const noise = spread(at(d, 0));
          const afterFlat = d.snapshots[d.snapshots.indexOf(lastFlat) + 1] as Snapshot | undefined;
          const early = at(d, 500), middle = at(d, 2000);
          type Way = 'with_start_marker' | 'earlier_tokens_from_another_text' | 'earlier_tokens_shuffled';
          const cost = (s: Snapshot, which: Way, k: number | string) => s.context[which][String(k)] - s.context.whole;
          const far = (s: Snapshot, which: Way) => cost(s, which, kLast);
          // steps where the tokens before the last one matter by their presence and not by their order
          const unordered = d.snapshots.filter(s => above(s, 'with_start_marker', k1, 0.1) && above(s, 'earlier_tokens_from_another_text', k1, 0.1)
            && Math.abs(cost(s, 'earlier_tokens_shuffled', k1)) < 0.01 && !((intervalOf(s, 'earlier_tokens_shuffled', k1)?.[0] ?? 0) > 0));
          const range = (values: number[]) => `${f2(Math.min(...values))} and ${f2(Math.max(...values))}`;
          const orderFirstCosts = (k: number) => d.snapshots.find(s => above(s, 'earlier_tokens_shuffled', k, 0.05));
          // the entry of a row that lies furthest from the whole context, and the widest interval in the three tables
          const entries = (['with_start_marker', 'earlier_tokens_from_another_text', 'earlier_tokens_shuffled'] as Entry[]).flatMap(w => cuts.map(k => [w, k] as [Entry, number]));
          const furthest = (s: Snapshot) => entries.reduce((a, b) => (Math.abs(differenceOf(s, ...b)) > Math.abs(differenceOf(s, ...a)) ? b : a));
          const halfWidths = d.snapshots.flatMap(s => entries.map(e => intervalOf(s, ...e)).filter((i): i is [number, number] => !!i).map(i => (i[1] - i[0]) / 2));
          const z2 = (v: number) => (Math.abs(v) < 0.005 ? '0.00' : f2(v));
          // the save from which the loss without a start marker rises at every later save
          const bare = (s: Snapshot) => s.context.without_start_marker[k1];
          const worseFrom = d.snapshots.find((_, i) => i < d.snapshots.length - 1 && d.snapshots.slice(i + 1).every((later, j) => bare(later) > bare(d.snapshots[i + j])));
          const three = (s: Snapshot) => <>{z2(far(s, 'with_start_marker'))}, {z2(far(s, 'earlier_tokens_from_another_text'))} and {z2(far(s, 'earlier_tokens_shuffled'))}</>;
          const table = (which: 'with_start_marker' | 'earlier_tokens_from_another_text' | 'earlier_tokens_shuffled', head: string) => {
            // the shuffled test has one more column: nothing kept in place but the start marker
            const columns = which === 'earlier_tokens_shuffled' ? [0, ...cuts] : cuts;
            return (
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>{head}</th>{columns.map(k => <th key={k}>{k === 0 ? 'None in order' : `Last ${k}`}</th>)}<th>Everything before</th></tr></thead>
                  <tbody>
                    {d.snapshots.map(s => (
                      <tr key={s.step}><td>Step {n(s.step)}</td>{columns.map(k => <td key={k}>{f2(s.context[which][String(k)])}</td>)}<td>{f2(s.context.whole)}</td></tr>
                    ))}
                    {which !== 'earlier_tokens_shuffled' && <tr><td>Count tables</td><td>{f2(d.baselines.bigram)}</td>{cuts.slice(1).map(k => <td key={k}>—</td>)}<td>—</td></tr>}
                  </tbody>
                </table>
              </div>
            );
          };
          return (
            <>
              {table('with_start_marker', 'Earlier tokens dropped')}
              {table('earlier_tokens_from_another_text', 'Earlier tokens replaced')}
              {table('earlier_tokens_shuffled', 'Earlier tokens shuffled')}
              <p>
                Read each table along its rows. The numbers are means over {n(d.context_test.targets)} targets
                in {n(d.context_test.texts)} texts, with one fixed shuffle and one fixed other text for
                each{withIntervals && halfWidths.length > 0
                  ? <>. What the prose below reads is the difference between an entry and the last column of its row, on the same
                    targets. The targets of one text are not independent, so the texts are resampled, {n(d.context_test.resamples_of_the_texts ?? 0)} times,
                    which gives each difference a {Math.round((d.context_test.interval ?? 0.95) * 100)}% interval. The widest
                    in the three tables reaches {f3(Math.max(...halfWidths))} to either side, and a difference is called larger or
                    smaller than a mark below only when its whole interval is. The intervals say nothing about a second training run</>
                  : <>, and they come without standard errors</>}. The untrained model’s row gives a sense of the noise: its
                columns should all be equal, and they differ from the last column by up to {f2(noise)}. Up to
                step {n(lastFlat.step)} the columns of a row agree to within {(0.05).toFixed(2)}: no amount of
                the text’s own tokens changes the prediction.{afterFlat && (() => {
                  const i = intervalOf(afterFlat, ...furthest(afterFlat));
                  return <> At the next save, step {n(afterFlat.step)}, the largest difference is {f3(spread(afterFlat))}{i && <>, with an interval from {f3(i[0])} to {f3(i[1])}</>}, so where exactly the flat stretch ends is not settled to the step.</>;
                })()} At step {n(lastFlat.step)}{' '}
                the loss on these targets is {f2(lastFlat.context.whole)}, and a table of how often each
                token occurs scores {f2(d.baselines.unigram)}. After {n(lastFlat.updates_so_far)} updates
                the model has learned which tokens are common and nothing about what follows what, and
                what it writes in the figure above is one frequent token, over and over.
              </p>
              {unordered.length > 0 && (
                <p>
                  Context then starts to pay, and the third table shows in what form. From
                  step {n(unordered[0].step)} to step {n(unordered[unordered.length - 1].step)}, taking away the tokens
                  before the last one costs between {range(unordered.map(s => cost(s, 'with_start_marker', k1)))} nats,
                  and replacing them between {range(unordered.map(s => cost(s, 'earlier_tokens_from_another_text', k1)))}.
                  The second number is the one that isolates what this text’s own tokens say. A replaced
                  context keeps its length and its place in a text, and a dropped one also loses those, so
                  part of the cost of dropping is paid for a text that starts in its middle.
                  Shuffling them costs at most {f3(Math.max(...unordered.map(s => Math.abs(cost(s, 'earlier_tokens_shuffled', k1)))))}{withIntervals && <>, and at none of those steps does the interval lie above zero</>}.
                  Over those steps the model uses which tokens the text contains and not the order they came in.
                  The one position that counts is the last: at step {n(unordered[unordered.length - 1].step)}, shuffling
                  it in with the rest costs {f2(cost(unordered[unordered.length - 1], 'earlier_tokens_shuffled', 0))}.
                </p>
              )}
              <p>
                Order comes later, and from the near end outward. Shuffling first costs more than {(0.05).toFixed(2)} nats{withIntervals && <>, by its whole interval,</>}
                {' '}{cuts.map((k, i) => <span key={k}>{i > 0 && (i === cuts.length - 1 ? ' and ' : ', ')}at step {orderFirstCosts(k) ? n(orderFirstCosts(k)!.step) : 'none'} before the last {k === 1 ? 'token' : k}</span>)}.
                The far end of the other two tables agrees. What lies more than {kLast} tokens back is
                worth {three(early)} nats at step {n(early.step)}, by dropping, replacing and shuffling
                it, {three(middle)} at step {n(middle.step)}, and {three(last)} at the end of the run. The use of
                distant text, in its order, is the last thing to arrive.
                {far(last, 'earlier_tokens_shuffled') > 0.5 * far(last, 'with_start_marker') && <> Here this model differs from the recurrent model of the study cited above, which “ignores word order in the long-range context (beyond 50 tokens)”<Cite id="khandelwal2018" />: at the end of this run, shuffling what lies more than {kLast} tokens back costs most of what dropping it costs.</>}
              </p>
              <p>
                The columns must not be read as what a smaller model could do. The last row shows it. A
                table that counts which token follows which
                scores {f2(d.baselines.bigram)} from one token of context. The trained model, given one token of
                context, scores {f2(last.context.with_start_marker[k1])} in the first table
                and {f2(last.context.earlier_tokens_from_another_text[k1])} in the second. It was trained to
                predict from everything before, and it is not a good model of pairs when everything before
                is taken away. A dropped context is a text that begins in its middle, which training never
                showed it. A replaced context avoids that and misleads it instead, with a beginning that
                is about something else. A shuffled context keeps the right tokens in an arrangement no
                text has. So each table has its own distortion, and what can be trusted is what all three
                show: the order in which the columns separate, and a cost of shuffling that stays at zero
                in the early steps while the other two costs grow. The result file holds a third
                variant, the dropped context without its start marker. There the final model
                scores {f2(last.context.without_start_marker[k1])} from one token, against {f2(d.baselines.uniform)} for an even guess over
                the vocabulary{worseFrom && <>, and from step {n(worseFrom.step)} on the number gets worse at every save</>}. A
                likely reason, which this lesson does not test: the better a model fits its training inputs,
                the more confidently wrong it can be on an input unlike all of them.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="memory">Does one look leave a trace?</h2>
      <p>
        With one epoch every text is used once. Whether the model remembers a text from that one use is a
        different question from whether it has learned the language, and it has a practical side: it
        decides how far a loss measured on text the model has trained on can stand in for its loss on new
        text.
      </p>
      {data ? (() => {
        const first = data.memory.snapshots[0];
        const used = first.rows.filter(r => r.from_steps_before !== null);
        const newest = used[0];
        const later = used.find(r => r.from_steps_before! >= 64)!;
        const clear = (r: MemoryRow) => trace(first, r) < -2 * Math.hypot(r.relative_standard_error, unusedRow(first).relative_standard_error);
        return (
          <Predict
            id="pretrain-memory"
            question={<>The snapshot of step {n(first.step)} is scored on three groups of texts: the ones it trained on in its very last update, ones it trained on {later.from_steps_before} to {later.to_steps_before! - 1} steps earlier, and ones the run had not reached yet. Where is its loss lowest?</>}
            answer={{
              kind: 'choice',
              options: ['On the texts of the last update', `On the texts of ${later.from_steps_before} to ${later.to_steps_before! - 1} steps earlier`, 'Nowhere: one use of a text leaves no trace that can be measured'],
              correct: !clear(newest) && !clear(later) ? 2 : trace(first, newest) < trace(first, later) ? 0 : 1,
            }}
          >
            <p>
              Against the texts not yet used, the loss is {signed(trace(first, newest), 2)} on the texts of the
              last update and {signed(trace(first, later), 2)} on the texts of {later.from_steps_before} to {later.to_steps_before! - 1} steps
              earlier. The reason the newest texts are not the best remembered is in the optimizer. Adam
              does not apply a gradient when it arrives. The gradient enters the running average with a
              weight of {(1 - data.schedule.gradient_average_keeps).toFixed(1)} and goes on being applied at
              the updates that follow: after <Tex>j</Tex> updates, a share <Tex>{`1 - ${data.schedule.gradient_average_keeps}^{\\,j}`}</Tex> of
              it has been spent. The texts of the last update have had a tenth of their push.
            </p>
          </Predict>
        );
      })() : <NeedsResult command={RUN} />}
      <Experiment<PretrainingResult>
        command={RUN}
        result="pretraining.json"
        what={<>Three snapshots from the middle of the run. For each, up to {data ? n(data.memory.texts_per_group) : ''} texts from each of several groups: texts used in the last update before the snapshot, texts used further and further back, and texts the run had not reached yet. Texts differ a great deal in how hard they are, so each text’s loss is first taken relative to the same text’s loss under the released pretrained weights, and a group is then compared with the group not yet used. Mean and standard error, in nats per token. Negative means lower than on unused text.</>}
      >
        {d => {
          const snaps = d.memory.snapshots.map(s => ({ ...s, learning_rate: at(d, s.step).learning_rate }));
          const groups = snaps[0].rows.filter(r => r.from_steps_before !== null);
          const keep = d.schedule.gradient_average_keeps, per = d.run.accumulation_steps;
          // The share of a text's gradient that Adam's running average has applied, averaged over the steps of a group.
          const spent = (r: MemoryRow) => {
            const to = Math.min(r.to_steps_before!, r.from_steps_before! + 4096);
            let sum = 0;
            for (let s = r.from_steps_before!; s < to; s++) sum += 1 - keep ** (Math.floor(s / per) + 1);
            return sum / (to - r.from_steps_before!);
          };
          const deepest = snaps.map(s => s.rows.filter(r => r.from_steps_before !== null).reduce((a, b) => (trace(s, a) < trace(s, b) ? a : b)));
          const oldest = snaps.map(s => s.rows.filter(r => r.from_steps_before !== null).slice(-1)[0]);
          const row = (s: typeof snaps[number], label: string) => s.rows.find(r => r.texts_used === label)!;
          const span = (values: number[]) => `${f2(Math.min(...values))} to ${f2(Math.max(...values))}`;
          // the group of the last snapshot that is as old as the later texts are for the final weights
          const age = d.run.steps - d.late_texts.to_step;
          const aged = snaps[snaps.length - 1].rows.find(r => r.from_steps_before !== null && r.from_steps_before <= age && age < r.to_steps_before!);
          return (
            <>
              <MemoryTrace snapshots={snaps} />
              <div className="table-wrap">
                <table className="data data--long">
                  <thead>
                    <tr><th>Texts used</th><th>Share of their gradient applied so far</th>{snaps.map(s => <th key={s.step}>Step {n(s.step)}</th>)}</tr>
                  </thead>
                  <tbody>
                    {groups.map(g => (
                      <tr key={g.texts_used}>
                        <td>{g.texts_used}</td><td>{g.to_steps_before! - g.from_steps_before! > 4096 ? 'all' : pct(spent(g))}</td>
                        {snaps.map(s => {
                          const r = row(s, g.texts_used);
                          return <td key={s.step}>{signed(trace(s, r))} ± {f3(Math.hypot(r.relative_standard_error, unusedRow(s).relative_standard_error))}</td>;
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                One use leaves a trace, and not a small one. At the snapshot of step {n(snaps[0].step)} the
                loss on texts used {deepest[0].texts_used.replace(' steps before', '')} steps earlier
                is {Math.abs(trace(snaps[0], deepest[0])).toFixed(2)} nats lower than on texts the run had
                not reached. The trace keeps growing for a while after a text is used, as the second
                column says it should, and then fades as later updates overwrite it:
                by {oldest[0].texts_used.replace(' steps before', '')} steps it
                is {signed(trace(snaps[0], oldest[0]), 2)}.
                {' '}The later snapshots show a smaller trace. Their learning rate is lower
                ({snaps.map(s => s.learning_rate.toExponential(1)).join(', ')}), every update writes
                less, and the deepest trace goes
                from {deepest.map((r, i) => Math.abs(trace(snaps[i], r)).toFixed(2)).join(' to ')}. A lower rate
                also overwrites less, so the smaller trace fades more slowly: in the oldest group, the share of
                the deepest trace that is left
                is {snaps.map((s, i) => pct(trace(s, oldest[i]) / trace(s, deepest[i]))).join(', ')} at the three
                snapshots.
              </p>
              <p>
                Two things follow. The loss this trainer logs is a loss on new text only in the first
                epoch. In a second epoch every batch has been seen before, and the logged loss is lower
                than the model’s loss on new text by whatever is left of this trace. No second epoch was
                run for this lesson, so this is a prediction: the curve should step down where a second
                epoch begins, by about the trace of the oldest texts in the table,
                {' '}{span(oldest.map((r, i) => Math.abs(trace(snaps[i], r))))} nats. And the last row of the
                snapshot tables above, the final weights on texts they trained
                on {n(d.run.steps - d.late_texts.to_step)} steps before the end, is too low by about the trace
                of texts that old{aged && <>: at step {n(snaps[snaps.length - 1].step)}, texts used {aged.texts_used.replace(' steps before', '')} steps earlier show {signed(trace(snaps[snaps.length - 1], aged), 2)} ± {f2(Math.hypot(aged.relative_standard_error, unusedRow(snaps[snaps.length - 1]).relative_standard_error))}</>}.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="clip">Is the clip doing anything?</h2>
      <p>
        Gradient clipping comes from work on recurrent networks, whose loss surface can have “a valley with a
        single steep wall”: one step from the wall throws the weights far away. The remedy was to leave
        gradients alone unless they are too long, and to “rescale them whenever they go over a
        threshold”<Cite id="pascanu2013" />. Here the threshold is {run?.gradient_clip ?? 1.0} and it is
        applied to the accumulated gradient of each update. Whether it is a rare safety catch or an
        everyday event can be measured.
      </p>
      <Experiment<PretrainingResult>
        command={RUN}
        result="pretraining.json"
        what={<>For each snapshot, the length of the accumulated gradient of the next six updates, computed on the batches the run really used next, with the weights held at the snapshot, so only the first of each six is a gradient the run itself had. Like the trainer, in bfloat16. Rows for steps {dense ? `${dense.snapshots[0]} to ${dense.snapshots[dense.snapshots.length - 1]}` : '32 to 384'} are saves of the second run.</>}
      >
        {d => {
          const rows = d.snapshots.filter(s => s.update_gradient_sizes);
          const all = rows.flatMap(s => s.update_gradient_sizes!);
          const above = all.filter(v => v > d.run.gradient_clip).length;
          const over = rows.filter(s => s.update_gradient_sizes!.some(v => v > d.run.gradient_clip));
          const calm = rows.find(s => rows.filter(later => later.step >= s.step).every(later => later.update_gradient_sizes!.every(v => v <= d.run.gradient_clip)));
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Step</th><th>Shortest</th><th>Longest</th><th>Above {d.run.gradient_clip}</th></tr></thead>
                  <tbody>
                    {rows.map(s => (
                      <tr key={s.step}>
                        <td>{n(s.step)}</td><td>{f2(Math.min(...s.update_gradient_sizes!))}</td><td>{f2(Math.max(...s.update_gradient_sizes!))}</td>
                        <td>{s.update_gradient_sizes!.filter(v => v > d.run.gradient_clip).length} of {s.update_gradient_sizes!.length}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                {above} of the {all.length} measured gradients are longer than the threshold, and all of them
                are at {over.length === 1 ? 'step' : 'steps'} {over.map(s => n(s.step)).join(' and ')}.
                {calm && <> From step {n(calm.step)} on, none of the {rows.filter(s => s.step >= calm.step).flatMap(s => s.update_gradient_sizes!).length} measured gradients reaches {d.run.gradient_clip}: the longest is {f2(Math.max(...rows.filter(s => s.step >= calm.step).flatMap(s => s.update_gradient_sizes!)))}.</>} As
                far as this sample goes, the clip acts at the very start of the run and not after it. The
                sample is a few gradients at each of {rows.length} saves out of {n(d.run.updates)} updates, and
                the trainer does not log the length, so a rare long gradient between the saves cannot be
                ruled out. Even
                where it acts it changes less than it seems to. At the very first update it changes
                almost nothing: the table of the first update above shows nearly every weight moving by the
                learning rate, and scaling the gradient by any factor leaves that ratio as it was. In the updates
                that follow, a clipped gradient enters Adam’s two averages at a reduced size. That
                changes how much the update counts against its neighbours in those averages. It does not
                scale the step, which stays a ratio of the two. What a clip is for is the exception, an update many times
                longer than the ones around it, which would otherwise pass into the averages at full
                size. Nothing of that kind is in this sample.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="disk">What is written to disk</h2>
      <p>
        At every {run?.default_save_interval ? n(run.default_save_interval) : '1,000'}th step by default
        (every 500th in this run) the trainer writes three files. One, in <code>out/</code>, holds the
        weights as 16-bit floats and is what every later stage loads, and a second copy of it goes
        to <code>checkpoints/</code>. The third holds the weights in full precision together with the
        optimizer’s two running averages and the position in the epoch, and exists so that an interrupted
        run can go on. Resuming replays the same shuffle and skips the batches already used. Training in
        16-bit arithmetic while keeping a full-precision copy of the weights for the updates is the
        standard arrangement for mixed precision<Cite id="micikevicius2018" />. Rounding the finished
        weights to 16 bits for storage is a separate step, and its cost can be measured, because the resume
        file of the last step still has the unrounded weights.
      </p>
      <Experiment<PretrainingResult>
        command={RUN}
        result="pretraining.json"
        what={<>The final weights from the full-precision resume file and from the saved 16-bit file, both loaded into 32-bit floats and scored on the same {data ? n(data.half_precision.texts) : ''} texts.</>}
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data data--text">
                <thead><tr><th>Final weights</th><th>Loss</th></tr></thead>
                <tbody>
                  <tr><td>As trained, 32-bit</td><td>{d.half_precision.loss_full_precision.toFixed(5)}</td></tr>
                  <tr><td>As saved, 16-bit</td><td>{d.half_precision.loss_half_precision.toFixed(5)}</td></tr>
                  <tr><td>Difference per text, mean ± standard error</td><td>{d.half_precision.mean_difference.toExponential(1)} ± {d.half_precision.difference_standard_error.toExponential(1)}</td></tr>
                  <tr><td>Largest change to any one weight</td><td>{d.half_precision.largest_weight_difference.toExponential(1)}</td></tr>
                </tbody>
              </table>
            </div>
          </>
        )}
      </Experiment>

      <h2 id="released">Beside the released weights</h2>
      <Experiment<PretrainingResult>
        command={RUN}
        result="pretraining.json"
        what={<>The same texts and targets as above, for this run’s final weights and for two files the repository’s author released. <code>pretrain_768.pth</code> is the released pretrained model. <code>pretrain_zero_768.pth</code> was released beside the chat model the README calls Zero, which it says can be trained from the same two small data files this course uses. The README does not say how either pretrained file was made, so this is for orientation and is not a ranking. The texts are also training text for this run’s final weights, which saw them once.</>}
      >
        {d => {
          const last = d.snapshots[d.snapshots.length - 1];
          const cuts = d.context_test.cuts;
          const rows: [string, Labelled | Snapshot][] = [['This run, final weights', last], ['Released: pretrain_768.pth', d.released], ['Released: pretrain_zero_768.pth', d.released_small_data]];
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Weights</th><th>Loss on the later texts</th><th>Previous {cuts[0]} token</th><th>Everything before</th></tr></thead>
                  <tbody>
                    {rows.map(([name, r]) => <tr key={name}><td>{name}</td><td>{f3(r.loss_on_late_texts)}</td><td>{f2(r.context.with_start_marker[String(cuts[0])])}</td><td>{f2(r.context.whole)}</td></tr>)}
                  </tbody>
                </table>
              </div>
              <div className="replies">
                {d.prompts.map((prompt, i) => (
                  <div className="replies__group" key={prompt.text}>
                    <h4>{prompt.text}{prompt.english && <> ({prompt.english})</>}</h4>
                    {rows.map(([name, r]) => (
                      <p key={name}>
                        <span className="replies__cut">{name}: </span>{r.completions[i].text.replace(/\n/g, ' ↵ ')}
                        {englishFor(r.completions[i].text) && <span className="unit__english">{englishFor(r.completions[i].text)}</span>}
                      </p>
                    ))}
                  </div>
                ))}
              </div>
            </>
          );
        }}
      </Experiment>

      <Deeper title="Several GPUs, and what resuming really restores">
        <p>
          The same script runs on several GPUs. Each process gets its own slice of the data from a
          distributed sampler, the gradients are averaged across processes, and only the first process
          logs and saves. A step then covers as many batches as there are GPUs, which is why
          the resume file records how many there were and rescales the step count if that number changes.
        </p>
        <p>
          A resume restores the weights, the optimizer’s running averages, and the step. It does not
          restore the gradient that was being accumulated when the file was written, because that is not
          saved. The save interval is normally a multiple of the accumulation, so the store is empty at
          that moment and nothing is lost. With an interval that is not, a resumed run drops the part of a
          group that came before the save.
        </p>
      </Deeper>

      <h2 id="check">Check yourself</h2>
      <Check question="The batch size is 32 and the accumulation is 8. Someone halves the batch size to fit a smaller GPU. What else should change, and what then stays the same?">
        <p>
          Double the accumulation to 16. Each update then still averages the gradient of 256 texts, and the
          number of updates in an epoch is unchanged. The number of steps doubles, the save and log
          intervals now cover half as many texts, and the learning-rate curve still spans the run because
          it is defined by the share of steps done.
        </p>
      </Check>
      <Check question="Why can the logged loss of a one-epoch run be read as a loss on unseen text, and when does that stop being true?">
        <p>
          The loss of a batch is computed before the update that uses it, and in the first epoch no text
          has occurred before. In a second epoch every batch is text the model has trained on once. How
          much that matters is what the section on memory measures.
        </p>
      </Check>
      <Check question="The gradient of every update is found to be about three times longer than the clipping threshold. Does removing the clip make the steps three times larger?">
        <p>
          No. Adam divides each weight’s averaged gradient by the square root of its averaged square, so a
          gradient that is three times longer at every update gives the same step. Removing the clip would
          matter for a single update much longer than the rest, which would then enter the running averages
          unscaled.
        </p>
      </Check>
      <Check question="At the very first update, how far does each weight move, and why does the size of its gradient not matter?">
        <p>
          By the learning rate, 0.0005, in the direction that lowers the loss. Both running averages are
          built from the one gradient seen so far, and after the corrections for starting at zero their
          ratio is the gradient divided by its absolute value: plus or minus one. The exception is a
          gradient so small that ε in the denominator matters, and such a weight moves by less.
        </p>
      </Check>
      <Check question="The saved weights are 16-bit, the training was in bfloat16, and the optimizer kept 32-bit weights. Which of the three could be changed to 32 bits without changing the trained model?">
        <p>
          Only the saving, which happens after the fact: storing 32 bits would keep the exact weights
          instead of a rounded copy. The arithmetic of the forward pass affects every gradient, so changing
          it changes the run, if only slightly. The optimizer’s weights are already 32-bit.
        </p>
      </Check>

      <Sources
        groups={[
          {
            title: 'The objective',
            items: [
              { id: 'bengio2003', why: 'The neural language model: predict the next word from the previous ones with a network trained by gradient descent. The loss is the same one this trainer minimises.' },
              { id: 'radford2018', why: 'Pretrain a Transformer on unlabelled text by next-token prediction, then fine-tune. The two-stage recipe that lessons 7 and 8 follow.' },
            ],
          },
          {
            title: 'The optimizer and its schedule',
            items: [
              { id: 'kingma2015', why: 'Adam. Algorithm 1 is a dozen lines and section 2.1 explains why the step size is approximately bounded by the learning rate.' },
              { id: 'loshchilov2019', why: 'Why weight decay should not pass through Adam’s division, and the two-line change that makes AdamW.' },
              { id: 'loshchilov2017', why: 'The source of the cosine curve. The paper is about restarts, which this trainer does not use.' },
              { id: 'vaswani2017', why: 'Section 5.3 gives the original Transformer’s schedule with its warm-up, for contrast with a trainer that has none.' },
            ],
          },
          {
            title: 'Keeping the run stable and cheap',
            items: [
              { id: 'pascanu2013', why: 'Analyses and motivates clipping the gradient’s norm, with the geometric picture of a wall in the loss surface.' },
              { id: 'micikevicius2018', why: 'Training in 16-bit arithmetic with a full-precision copy of the weights, and the loss scaling that the float16 setting of this trainer relies on.' },
            ],
          },
        ]}
      />
    </>
  );
}
