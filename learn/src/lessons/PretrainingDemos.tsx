import { useEffect, useId, useState } from 'react';
import { PlayerKeys, Stage, Timeline } from '../stage';

// ------------------------------------------------------------------ the learning rate and the updates

const cosine = (step: number, total: number, lr: number) => lr * (0.1 + 0.45 * (1 + Math.cos((Math.PI * step) / total)));

/** The trainer's schedule, with the steps at which the optimizer really moves the weights. */
export function ScheduleFigure({ steps, lr, accumulation }: { steps: number; lr: number; accumulation: number }) {
  const [epochs, setEpochs] = useState(1);
  const [at, setAt] = useState(Math.round(steps / 4));
  const a = useId(), b = useId();
  const total = steps * epochs;
  const W = 640, H = 170, PAD = 8;
  const x = (s: number) => (s / total) * W;
  const y = (v: number) => PAD + (1 - v / lr) * (H - 2 * PAD);
  const path = Array.from({ length: 201 }, (_, i) => (i / 200) * total).map((s, i) => `${i ? 'L' : 'M'}${x(s).toFixed(1)} ${y(cosine(s, total, lr)).toFixed(1)}`).join(' ');
  const now = cosine(at, total, lr);
  // The trainer counts steps from 1 in every epoch and also updates at an epoch's last step, so the
  // last group of an epoch can be shorter than the others.
  const inEpoch = ((at - 1) % steps) + 1;
  const tail = steps % accumulation;
  const size = tail > 0 && inEpoch > steps - tail ? tail : accumulation;
  const inUpdate = ((inEpoch - 1) % accumulation) + 1;
  const updates = Math.floor((at - 1) / steps) * Math.ceil(steps / accumulation) + Math.floor(inEpoch / accumulation) + (tail > 0 && inEpoch === steps ? 1 : 0);
  return (
    <Stage
      title="The learning rate over a run"
      status={`step ${at.toLocaleString('en')}: ${now.toExponential(2)}`}
      label="An interactive figure: the learning rate at every step of a run, and which steps move the weights"
    >
      <div className="lab__text">
        <div className="norm__controls">
          <label htmlFor={a}>Step: <b>{at.toLocaleString('en')}</b> of {total.toLocaleString('en')}</label>
          <input id={a} type="range" min={1} max={total} step={1} value={Math.min(at, total)} onChange={e => setAt(Number(e.target.value))} />
          <label htmlFor={b}>Epochs in the run: <b>{epochs}</b></label>
          <input id={b} type="range" min={1} max={2} step={1} value={epochs} aria-valuetext={epochs === 1 ? '1, as in the run on this machine' : '2, the trainer’s default'} onChange={e => { const next = Number(e.target.value); setEpochs(next); setAt(Math.min(at, steps * next)); }} />
        </div>
        <svg className="actv sched" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`The learning rate falls along half a cosine wave from ${lr} to one tenth of it`}>
          <line className="actv__axis" x1="0" x2={W} y1={y(0.1 * lr)} y2={y(0.1 * lr)} />
          {epochs === 2 && <line className="actv__axis" x1={x(steps)} x2={x(steps)} y1="0" y2={H} />}
          <path className="actv__line actv__line--silu" d={path} />
          <line className="actv__at" x1={x(at)} x2={x(at)} y1="0" y2={H} />
        </svg>
        <div className="axis-ends"><span>step 1</span>{epochs === 2 && <span>end of the first epoch</span>}<span>step {total.toLocaleString('en')}</span></div>
        <div className="unit__sum" role="status">
          <span>learning rate<b>{now.toExponential(2)}</b></span>
          <span>share of the starting rate<b>{Math.round((now / lr) * 100)}%</b></span>
          <span>updates so far<b>{updates.toLocaleString('en')}</b></span>
        </div>
        <div className="accum" aria-hidden="true">
          {Array.from({ length: size }, (_, i) => <i key={i} className={i < inUpdate ? 'accum__on' : ''} />)}
        </div>
        <p className="lab__caption norm__verdict">
          Step {at.toLocaleString('en')} is batch {inUpdate} of {size} in its update{size < accumulation ? ', the short one that ends an epoch' : ''}.{' '}
          {inUpdate === size
            ? 'Its gradient completes the sum, the sum is clipped, and the optimizer moves the weights with the learning rate of this step.'
            : 'Its gradient is added to the sum and the weights stay where they are. The learning rate set at this step is never used.'}
          {epochs === 2 && ' With two epochs the curve is stretched over both, so the first epoch ends at 55% of the starting rate and not at 10%.'}
        </p>
      </div>
    </Stage>
  );
}

// ------------------------------------------------------------------ the run, snapshot by snapshot

export interface Snapshot {
  step: number; updates_so_far: number; learning_rate: number; logged_loss: number | null; from_the_second_run: boolean;
  loss_on_late_texts: number; loss_on_late_texts_standard_error: number; has_seen_the_late_texts: boolean;
  context: { whole: number; with_start_marker: Record<string, number>; without_start_marker: Record<string, number>; earlier_tokens_from_another_text: Record<string, number>; earlier_tokens_shuffled: Record<string, number>;
    interval_of_the_difference_from_the_whole_context?: Record<'with_start_marker' | 'without_start_marker' | 'earlier_tokens_from_another_text' | 'earlier_tokens_shuffled', Record<string, [number, number]>>;
  };
  completions: { text: string; ended: boolean }[];
  update_gradient_sizes?: number[]; updates_above_the_clip?: number;
}
export interface RunView {
  log: { steps: number[]; loss: number[] };
  snapshots: Snapshot[];
  baselines: { uniform: number; unigram: number; bigram: number };
  prompts: { text: string; english: string | null }[];
  cuts: number[];
  steps: number;
}

// English for the displayed continuations, keyed by the text shown, so that a rerun which changes a
// continuation drops its line. An ellipsis stands for a character the excerpt shows only as bytes.
const ENGLISH: Record<string, string> = {
  "gege cal的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核的核答案答案答案答案答案答案答案": "No meaning: a fragment, then “of” and “nucleus” repeated, then “answer” repeated.",
  "は今天今天今天今天今天今天今天今天 off改改改改改改改改改改改改改改改改改改改改改改改改改改改改改": "No meaning: “today” repeated, then “change” repeated.",
  "cess脚本脚本脚本脚本脚本脚本脚本脚本考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑考虑": "No meaning: “script” repeated, then “consider” repeated.",
  "。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。。": "The full stop, repeated.",
  "，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，": "The comma, repeated.",
  "": "Line breaks only.",
  "一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一": "The character for “one”, repeated.",
  "在一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一": "“At”, then “one” repeated.",
  "我我我一个我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我": "“I” repeated, with “a” once.",
  "请一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一一": "“Please”, then “one” repeated.",
  "我一篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇一篇篇篇篇篇篇篇篇篇篇篇篇": "“I”, “one”, then the counting word for an article, repeated.",
  "我一篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇篇": "“I”, “one”, then the counting word for an article, repeated.",
  "《《《《《《《《《《《《《《《《《《《》》》》》》》》》》》》》》：《《《《《《": "Opening and closing title marks, repeated.",
  "夏天，夏天，夏天，\n在夏天，\n夏天，\n夏天，\n夏天。\n夏天，\n夏天，\n夏天，": "Summer, summer, summer, / in summer, / summer, / summer, / summer. / Summer, / summer, / summer,",
  "中国的中国古代文学作品是中国古代文学作品，主要是中国文学作品的代表作之一。中国文学作品是中国文学作品，也是中国文学作品中最著名的艺术作品": "China’s ancient Chinese literary works are ancient Chinese literary works, mainly one of the representative works of Chinese literature. Chinese literary works are Chinese literary works, and also the most famous works of art among Chinese literary works",
  "好的，请问您需要什么样的主题是什么？可以写一篇关于秋天的文章。好的，以下是我为您写的文章：\n秋风吹过，秋风": "All right, may I ask what kind of topic you need is what? I can write an article about autumn. All right, here is the article I wrote for you: / The autumn wind blows past, the autumn wind…",
  "中国的首都是华盛顿，是世界上最高的山峰之一。华盛顿是世界上最高的山峰，也是世界上最高的山峰之一": "The capital of China is Washington, one of the highest mountains in the world. Washington is the highest mountain in the world, and also one of the highest mountains in the world",
  "春天来了，春天来了，春天来了，春天来了，春天来了，春天来了，春天来了，春天来了，": "Spring has come, spring has come, spring has come, (and so on)",
  "中国的首都是北京，位于中国的首都是北京。北京是中国的首都，也是中国最大的城市之一。": "The capital of China is Beijing, located in the capital of China is Beijing. Beijing is the capital of China, and also one of China’s largest cities.",
  "春天的花朵，\n万物生长，\n万物生长，\n万物生长，\n万物生长，\n春风拂面，\n万物生长，": "The flowers of spring, / all things grow, (four times) / the spring breeze brushes the face, / all things grow,",
  "中国的首都是北京。": "The capital of China is Beijing.",
  "春风拂面，花香四溢，\n草木葱茏，花香四溢。\n桃花盛开，花香四溢，": "The spring breeze brushes the face, the scent of flowers is everywhere, / grass and trees are lush, the scent of flowers is everywhere. / The peach trees are in bloom, the scent of flowers is everywhere,",
  "春天来了，大地复苏，万物复苏，万物复苏。\n万物复苏，生机勃勃，万物复苏，生机": "Spring has come, the earth revives, all things revive, all things revive. / All things revive, full of life, all things revive, full of…",
  "春天来了，大地复苏，\n万物复苏，生机勃勃。\n花儿开放，鸟儿欢唱，\n春天，是大自然的": "Spring has come, the earth revives, / all things revive, full of life. / The flowers open, the birds sing, / spring is nature’s",
  "春天来了，大地苏醒，万物复苏，花儿绽放，鸟儿欢唱。春风拂面，温暖如春，阳光明媚": "Spring has come, the earth awakens, all things revive, the flowers bloom, the birds sing. The spring breeze brushes the face, warm as spring, the sun is bright",
  "春天来了，大地复苏，万物复苏，春天的到来，让人们感受到了生命的力量。春天，是大自然的馈赠，让我们感受到": "Spring has come, the earth revives, all things revive, and the coming of spring lets people feel the force of life. Spring is nature’s gift, and lets us feel",
};
export const englishFor = (text: string): string | undefined => ENGLISH[text.replace(/�/g, '').trim()];

/** Position on a step axis that gives the early steps room: close to linear over the first steps, logarithmic after. */
const place = (step: number, last: number) => Math.log1p(step / 20) / Math.log1p(last / 20);
/** Snapshots that get a label under the axis: the others would overlap their neighbours. */
const labelled = (step: number) => step === 0 || [32, 64, 128, 256, 500].includes(step) || (step % 1000 === 0 && Number.isInteger(Math.log2(step / 1000)));

export function TrainingRun({ run }: { run: RunView }) {
  const last = run.snapshots.length - 1;
  const [at, setAt] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    if (at >= last) { setPlaying(false); return; }
    const timer = setTimeout(() => setAt(at + 1), 1600);
    return () => clearTimeout(timer);
  }, [playing, at, last]);
  const snap = run.snapshots[at];
  const W = 640, H = 220, TOP = 9.2, BOTTOM = 1.4;
  const x = (step: number) => place(step, run.steps) * W;
  const y = (v: number) => ((TOP - v) / (TOP - BOTTOM)) * H;
  const curve = run.log.steps.map((s, i) => `${i ? 'L' : 'M'}${x(s).toFixed(1)} ${y(run.log.loss[i]).toFixed(1)}`).join(' ');
  const lines: [string, number][] = [['any token equally likely', run.baselines.uniform], ['token frequencies alone', run.baselines.unigram], ['the previous token alone', run.baselines.bigram]];
  const bars: [string, number][] = [...run.cuts.map(k => [`previous ${k} token${k === 1 ? '' : 's'}`, snap.context.with_start_marker[String(k)]] as [string, number]), ['everything before', snap.context.whole]];
  const gain = snap.context.with_start_marker[String(run.cuts[0])] - snap.context.whole;
  return (
    <Stage
      title="One run, snapshot by snapshot"
      status={`step ${snap.step.toLocaleString('en')}, ${snap.updates_so_far.toLocaleString('en')} updates`}
      label={`An interactive figure: the loss curve of the pretraining run, and what the weights saved at ${run.snapshots.length} points of it can do`}
      className="run"
    >
      <div className="lab__text">
        <svg className="actv run__chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="The loss the trainer logged, against the step, with three reference levels">
          {lines.map(([name, v]) => <line key={name} className="run__level" x1="0" x2={W} y1={y(v)} y2={y(v)} />)}
          <path className="actv__line actv__line--silu" d={curve} />
          <line className="actv__at" x1={x(snap.step)} x2={x(snap.step)} y1="0" y2={H} />
          {run.snapshots.map((s, i) => <circle key={s.step} className={i === at ? 'run__dot run__dot--on' : 'run__dot'} cx={x(s.step)} cy={y(s.loss_on_late_texts)} r={i === at ? 5 : 3.5} />)}
        </svg>
        <div className="run__ticks" aria-hidden="true">
          {run.snapshots.filter(s => labelled(s.step)).map(s => <span key={s.step} style={{ insetInlineStart: `${place(s.step, run.steps) * 100}%` }}>{s.step >= 1000 ? `${Math.round(s.step / 1000)}k` : s.step}</span>)}
        </div>
        <p className="lab__hint run__key">
          <span><i className="actv__swatch actv__swatch--silu" />loss the trainer logged, one batch per point: every step at first, every 100th after</span>
          <span><i className="run__swatch-dot" />loss of each saved snapshot on the same later texts</span>
          <span>thin lines, from the top: {lines.map(([name, v]) => `${name} (${v.toFixed(2)})`).join(', ')}</span>
        </p>

        <div className="run__body">
          <div>
            <h4>Loss when the model may read only<b>{snap.loss_on_late_texts.toFixed(2)} on whole texts</b></h4>
            <ul className="run__bars">
              {bars.map(([name, v]) => (
                <li key={name}>
                  <span>{name}</span>
                  <span className="run__track" aria-hidden="true"><i style={{ inlineSize: `${Math.min(100, (v / TOP) * 100).toFixed(1)}%` }} /></span>
                  <b>{v.toFixed(2)}</b>
                </li>
              ))}
            </ul>
            <p className="lab__hint">
              {Math.abs(gain) < 0.05
                ? 'Reading further back changes nothing yet.'
                : `Cutting off everything before the last token costs ${gain.toFixed(2)} nats per token at this point.`}
            </p>
          </div>
          <div>
            <h4>What it writes, always taking the most probable token</h4>
            {run.prompts.map((prompt, i) => {
              const reply = snap.completions[i];
              const english = englishFor(reply.text);
              return (
                <div className="run__sample" key={prompt.text}>
                  <p className="run__prompt">{prompt.text}{prompt.english && <em> ({prompt.english})</em>}</p>
                  <p className="run__text">{reply.text.replace(/\n/g, ' ↵ ') || '(nothing)'}</p>
                  {english && <p className="unit__english">{english}</p>}
                </div>
              );
            })}
          </div>
        </div>
      </div>
      <div className="lab__player">
        <PlayerKeys
          playing={playing}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onRestart={() => { setPlaying(false); setAt(0); }}
          onBack={() => { setPlaying(false); setAt(Math.max(0, at - 1)); }}
          onForward={() => { setPlaying(false); setAt(Math.min(last, at + 1)); }}
          atStart={at === 0}
          atEnd={at >= last}
          names={{ forward: 'Next snapshot', back: 'Previous snapshot' }}
        />
        <Timeline
          value={at}
          max={last}
          onChange={v => { setPlaying(false); setAt(v); }}
          label="Snapshot of the run"
          valueText={`step ${snap.step.toLocaleString('en')}`}
          readout={`step ${snap.step.toLocaleString('en')}`}
          ends={['untrained', 'end of the epoch']}
        />
      </div>
    </Stage>
  );
}

// ------------------------------------------------------------------ the trace one use of a text leaves

export interface MemoryRow {
  texts_used: string; from_steps_before: number | null; to_steps_before: number | null; texts: number;
  loss: number; loss_standard_error: number; loss_relative_to_released: number; relative_standard_error: number;
}
export interface MemorySnapshot { step: number; learning_rate: number; rows: MemoryRow[] }

/** The row of texts the run had not reached yet: the level every other row is read against. */
export const unusedRow = (snapshot: { rows: MemoryRow[] }) => snapshot.rows.find(r => r.from_steps_before === null)!;
/** Loss of a group of texts against the texts not used yet, each taken relative to the released weights. */
export const trace = (snapshot: { rows: MemoryRow[] }, row: MemoryRow) => row.loss_relative_to_released - unusedRow(snapshot).loss_relative_to_released;

const TONES = ['silu', 'gelu', 'relu'];

/** How much lower the loss is on texts the run used a given number of steps ago, for several snapshots. */
export function MemoryTrace({ snapshots }: { snapshots: MemorySnapshot[] }) {
  const W = 640, H = 200;
  const used = (s: MemorySnapshot) => s.rows.filter(r => r.from_steps_before !== null);
  const middle = (r: MemoryRow) => Math.sqrt((r.from_steps_before! + 1) * r.to_steps_before!);  // the middle of a group on a logarithmic axis
  const far = Math.max(...snapshots.flatMap(s => used(s).map(middle)));
  const deepest = Math.min(...snapshots.flatMap(s => used(s).map(r => trace(s, r))));
  const TOP = 0.06, BOTTOM = deepest * 1.12;
  const x = (steps: number) => (Math.log(steps / 2) / Math.log(far / 2)) * W;
  const y = (v: number) => ((TOP - v) / (TOP - BOTTOM)) * H;
  const ticks = [8, 64, 512, 4096].filter(v => v < far);
  return (
    <Stage
      title="What one use of a text leaves behind"
      status={`deepest: ${deepest.toFixed(2)} nats`}
      label={`A figure: the loss on texts the run used a given number of steps earlier, against texts it had not used yet, for ${snapshots.length} snapshots. The deepest point is ${deepest.toFixed(2)} nats below the unused texts.`}
      className="run"
    >
      <div className="lab__text">
        <svg className="actv run__chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="Loss against texts not used yet, by how many steps ago the texts were used">
          <line className="run__level" x1="0" x2={W} y1={y(0)} y2={y(0)} />
          {snapshots.map((s, i) => (
            <path key={s.step} className={`actv__line actv__line--${TONES[i % TONES.length]}`} d={used(s).map((r, j) => `${j ? 'L' : 'M'}${x(middle(r)).toFixed(1)} ${y(trace(s, r)).toFixed(1)}`).join(' ')} />
          ))}
        </svg>
        <div className="run__ticks" aria-hidden="true">
          <span style={{ insetInlineStart: '0%' }}>used in the last update</span>
          {ticks.map(v => <span key={v} style={{ insetInlineStart: `${(x(v) / W) * 100}%` }}>{v.toLocaleString('en')} steps ago</span>)}
          <span style={{ insetInlineStart: '100%' }}>long ago</span>
        </div>
        <p className="lab__hint run__key">
          {snapshots.map((s, i) => (
            <span key={s.step}><i className={`actv__swatch actv__swatch--${TONES[i % TONES.length]}`} />snapshot of step {s.step.toLocaleString('en')}, learning rate {s.learning_rate.toExponential(1)}</span>
          ))}
          <span>dotted line: texts the run had not used yet. Below it, the loss is lower than on those.</span>
        </p>
      </div>
    </Stage>
  );
}
