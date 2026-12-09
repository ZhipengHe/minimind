import { useEffect, useId, useRef, useState, type CSSProperties } from 'react';
import { Choice, PlayerKeys, SpeedSwitch, Stage, Timeline } from '../stage';

// A token holding only part of a multi-byte character has no printable form.
const visible = (piece: string) =>
  piece.includes('�') ? '(bytes)' : piece.replace(/\n/g, '↵').replace(/ /g, '␣') || '·';
const pct = (v: number) => `${Math.round(v * 100)}%`;
const count = (n: number) => Math.round(n).toLocaleString('en');
const Hidden = ({ children }: { children: string }) => <span className="visually-hidden">{children}</span>;

// ------------------------------------------------------------------ rotary positions

const DIAL_PAIRS = [0, 8, 16, 24];
const SPAN = 256;

/** Rotation pairs as clock hands: the angle between two tokens' hands depends only on their distance. */
export function RotationDials({ frequency }: { frequency: number[] }) {
  const [distance, setDistance] = useState(3);
  const [start, setStart] = useState(0);
  const a = useId(), b = useId();
  const score = (d: number) => frequency.reduce((s, f) => s + Math.cos(d * f), 0) / frequency.length;
  const curve = Array.from({ length: SPAN + 1 }, (_, d) => score(d));
  const low = Math.min(0, ...curve);
  const W = 640, H = 120;
  const x = (d: number) => (d / SPAN) * W;
  const y = (v: number) => 8 + (1 - (v - low) / (1 - low)) * (H - 16);
  const now = score(distance);
  const hand = (angle: number, r: number) => ({ x2: 50 + r * Math.cos(angle), y2: 50 - r * Math.sin(angle) });
  return (
    <Stage
      title="Position as rotation"
      status={`${distance} apart, starting at position ${start}`}
      label="Rotary position encoding shown as clock hands for four of the rotation pairs"
    >
      <div className="lab__text">
        <div className="norm__controls">
          <label htmlFor={a}>Distance between the two tokens: <b>{distance}</b></label>
          <input id={a} type="range" min={0} max={SPAN} step={1} value={distance} onChange={e => setDistance(Number(e.target.value))} />
          <label htmlFor={b}>Position of the earlier token: <b>{start}</b></label>
          <input id={b} type="range" min={0} max={2000} step={1} value={start} onChange={e => setStart(Number(e.target.value))} />
        </div>
        <div className="dials">
          {DIAL_PAIRS.filter(i => i < frequency.length).map(i => {
            const f = frequency[i];
            const between = ((distance * f) % (2 * Math.PI)) * (180 / Math.PI);
            return (
              <div className="dial" key={i}>
                <svg viewBox="0 0 100 100" role="img" aria-label={`Pair ${i + 1}: the two hands are ${between.toFixed(0)} degrees apart`}>
                  <circle cx="50" cy="50" r="42" className="dial__face" />
                  <line x1="50" y1="50" {...hand(start * f, 38)} className="dial__key" />
                  <line x1="50" y1="50" {...hand((start + distance) * f, 30)} className="dial__query" />
                  <circle cx="50" cy="50" r="2.5" className="dial__hub" />
                </svg>
                <p>Pair {i + 1} of {frequency.length}<br />one turn every {((2 * Math.PI) / f).toLocaleString('en', { maximumSignificantDigits: 3 })} tokens<br /><b>{between.toFixed(0)}°</b> between the hands</p>
              </div>
            );
          })}
        </div>
        <p className="lab__hint dials__key">
          <span><i className="dials__swatch dials__swatch--key" />the earlier token (the key), longer hand</span>
          <span><i className="dials__swatch dials__swatch--query" />the later token (the query), shorter hand</span>
        </p>
        <h4>Score of two tokens with identical content, by distance<b>{now.toFixed(2)}</b></h4>
        <svg className="kernel" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`The score falls from 1 at distance 0 to ${curve[SPAN].toFixed(2)} at distance ${SPAN}; at distance ${distance} it is ${now.toFixed(2)}`}>
          <line x1="0" x2={W} y1={y(0)} y2={y(0)} className="kernel__zero" />
          <path d={curve.map((v, d) => `${d ? 'L' : 'M'}${x(d).toFixed(1)} ${y(v).toFixed(1)}`).join(' ')} className="kernel__line" />
          <line x1={x(distance)} x2={x(distance)} y1="0" y2={H} className="kernel__at" />
          <circle cx={x(distance)} cy={y(now)} r="4" className="kernel__dot" />
        </svg>
        <div className="axis-ends"><span>distance 0</span><span>{SPAN}</span></div>
        <p className="lab__caption norm__verdict">
          {distance === 0
            ? 'A token compared with itself: every pair of hands lines up, and the score is at its maximum.'
            : `Move the position slider: every hand turns, but the angle between the two hands of a pair stays put, so the score stays at ${now.toFixed(2)}. Only the distance changes it.`}
        </p>
        <p className="lab__hint">
          The score shown is the average of the cosines of all {frequency.length} angles, which is what the dot product comes to when query
          and key hold the same content and every pair has the same length. The frequencies are read from the model’s own table.
        </p>
      </div>
    </Stage>
  );
}

// ------------------------------------------------------------------ attention maps

export interface MapPrompt {
  label: string;
  text: string;
  gloss: string | null;
  tokens: string[];
  next: { piece: string; p: number };
  /** The same prediction when the model is given only the last sentence. */
  without_context?: { text: string; p_of_same_token: number; top_piece: string; top_p: number };
  /** [block][head][query position][key position up to the query] */
  weights: number[][][][];
}

export interface HeadRow {
  layer: number;
  head: number;
  to_start_marker: number;
  to_itself: number;
  to_previous_token: number;
  mean_distance: number;
  entropy_bits: number;
  start_value_length: number;
  other_value_length: number;
  start_part_share_of_output: number;
  loss_increase_when_removed: number;
  loss_increase_when_averaged: number;
  loss_increase_without_start_part: number;
  loss_increase_without_text_part: number;
}

const numbered = (n: number) => Array.from({ length: n }, (_, i) => ({ value: i, label: `${i + 1}` }));

/** One head on one sentence: step through the tokens and see where each one looks. */
export function AttentionMap({ maps, heads }: { maps: MapPrompt[]; heads: HeadRow[] }) {
  const [which, setWhich] = useState(0);
  const [block, setBlock] = useState(3);
  const [head, setHead] = useState(4);
  const [chosen, setChosen] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const map = maps[which];
  const last = map.tokens.length - 1;
  const at = Math.min(chosen ?? last, last);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!playing) return;
    if (at >= last) { setPlaying(false); return; }
    timer.current = window.setTimeout(() => setChosen(at + 1), 900 / speed);
    return () => window.clearTimeout(timer.current);
  }, [playing, at, last, speed]);

  const grid = map.weights[block][head];
  const row = grid[at];
  const ranked = row.map((w, j) => ({ w, j })).sort((p, q) => q.w - p.w);
  const name = (j: number) => (j === 0 ? 'the start marker' : `“${visible(map.tokens[j])}”`);
  const facts = heads.find(h => h.layer === block + 1 && h.head === head + 1);
  const caption =
    at === 0
      ? 'The first position can see nothing before it, so all of its attention falls on itself.'
      : `Reading ${name(at)}, this head puts ${pct(ranked[0].w)} of its attention on ${ranked[0].j === at ? 'the token itself' : name(ranked[0].j)}${ranked.length > 1 ? ` and ${pct(ranked[1].w)} on ${ranked[1].j === at ? 'the token itself' : name(ranked[1].j)}` : ''}.`;
  const cell = 100 / map.tokens.length;
  return (
    <Stage title="Where one head looks" status={`Block ${block + 1}, head ${head + 1}`} label="Attention weights of one head on one sentence, token by token">
      <div className="lab__text amap__picks">
        <span className="amap__pick"><span>Sentence</span><Choice legend="Sentence" value={which} onChange={v => { setWhich(v); setPlaying(false); setChosen(null); }} options={maps.map((m, i) => ({ value: i, label: m.label }))} /></span>
        <span className="amap__pick"><span>Block</span><Choice legend="Block" value={block} onChange={setBlock} options={numbered(map.weights.length)} /></span>
        <span className="amap__pick"><span>Head</span><Choice legend="Head" value={head} onChange={setHead} options={numbered(map.weights[0].length)} /></span>
      </div>
      <div className="lab__spot amap__spot">
        <ol className="amap__strip">
          {map.tokens.map((t, j) => {
            const w = j <= at ? row[j] : null;
            return (
              <li key={j} className={`amap__tok${j === at ? ' amap__tok--query' : ''}${w === null ? ' amap__tok--later' : ''}`} style={{ '--w': w ?? 0 } as CSSProperties}>
                <span className="amap__piece">{j === 0 ? 'start' : visible(t)}{j === at && <Hidden>, the token that is reading</Hidden>}</span>
                <span className="amap__w">{w === null ? <Hidden>not visible yet</Hidden> : pct(w)}</span>
              </li>
            );
          })}
        </ol>
        {map.gloss && <p className="lens__gloss">In English: “{map.gloss}”</p>}
        <p className="lab__caption" role="status" aria-live={playing ? 'off' : 'polite'}>{caption}</p>
      </div>
      <div className="lab__text amap__under">
        <div>
          <h4>All rows of this head at once</h4>
          <svg className="amap__grid" viewBox="0 0 100 100" aria-hidden="true">
            {grid.map((r, i) => r.map((w, j) => (
              <rect key={`${i}-${j}`} x={j * cell} y={i * cell} width={cell} height={cell} style={{ fillOpacity: Math.max(0.04, w) }} onClick={() => { setPlaying(false); setChosen(i); }} />
            )))}
            <rect className="amap__row" x="0" y={at * cell} width={(at + 1) * cell} height={cell} />
          </svg>
          <p className="lab__hint">Each row is one token reading, each column a token being read. The upper right is empty: no token sees a later one.</p>
        </div>
        {facts && (
          <div>
            <h4>The same head across the sample of real text</h4>
            <dl className="amap__facts">
              <div><dt>to the start marker</dt><dd>{pct(facts.to_start_marker)}</dd></div>
              <div><dt>to the token itself</dt><dd>{pct(facts.to_itself)}</dd></div>
              <div><dt>to the token before</dt><dd>{pct(facts.to_previous_token)}</dd></div>
              <div><dt>average distance looked back</dt><dd>{facts.mean_distance.toFixed(1)} tokens</dd></div>
              <div><dt>loss added when this head is removed</dt><dd>{facts.loss_increase_when_removed.toFixed(2)}</dd></div>
            </dl>
          </div>
        )}
      </div>
      <div className="lab__player">
        <PlayerKeys
          playing={playing}
          onPlay={() => { if (at >= last) setChosen(0); setPlaying(true); }}
          onPause={() => setPlaying(false)}
          onRestart={() => { setPlaying(false); setChosen(0); }}
          onBack={() => { setPlaying(false); setChosen(Math.max(0, at - 1)); }}
          onForward={() => { setPlaying(false); setChosen(Math.min(last, at + 1)); }}
          atStart={at === 0}
          atEnd={false}
          busy={at >= last}
          names={{ forward: 'Next token', back: 'Previous token' }}
        />
        <Timeline
          value={at}
          max={last}
          onChange={v => { setPlaying(false); setChosen(v); }}
          label="Token that is reading"
          valueText={at === 0 ? 'the start marker' : visible(map.tokens[at])}
          readout={at === 0 ? 'start' : visible(map.tokens[at])}
          ends={['first token', 'last token']}
        />
        <SpeedSwitch value={speed} onChange={setSpeed} />
      </div>
    </Stage>
  );
}

// ------------------------------------------------------------------ all heads at once

type Measure = 'to_start_marker' | 'to_itself' | 'to_previous_token' | 'loss_increase_when_removed' | 'loss_increase_when_averaged';
const MEASURES: { value: Measure; label: string; about: string; share: boolean }[] = [
  { value: 'loss_increase_when_removed', label: 'Loss when removed', about: 'How much the loss on the sample rises when this one head’s output is set to zero.', share: false },
  { value: 'loss_increase_when_averaged', label: 'Loss when averaged', about: 'How much the loss rises when this one head’s output is replaced, at every position, by its average over the texts of the sample.', share: false },
  { value: 'to_start_marker', label: 'To the start marker', about: 'Share of the head’s attention that falls on the first position, averaged over every later position.', share: true },
  { value: 'to_itself', label: 'To itself', about: 'Share of the head’s attention that a token gives to its own position, averaged over every position after the first.', share: true },
  { value: 'to_previous_token', label: 'To the token before', about: 'Share of the head’s attention that falls on the position just before. The token right after the start marker is left out, since for it that position is the start marker.', share: true },
];

/** Every head of the model in one table, shaded by one measure at a time. */
export function HeadGrid({ heads, uniform, perKeyHead, baseLoss }: { heads: HeadRow[]; uniform: Record<string, number>; perKeyHead: number; baseLoss: number }) {
  const [measure, setMeasure] = useState<Measure>('loss_increase_when_removed');
  const info = MEASURES.find(m => m.value === measure)!;
  const blocks = Math.max(...heads.map(h => h.layer));
  const perBlock = Math.max(...heads.map(h => h.head));
  const top = Math.max(...heads.map(h => h[measure]));
  const show = (v: number) => (info.share ? pct(v) : v.toFixed(2));
  return (
    <Stage title="All 64 heads" status={info.label} label="One measure for every attention head, by block and head">
      <div className="lab__text">
        <div className="hgrid__pick">
          <Choice legend="Measure" value={measure} onChange={setMeasure} options={MEASURES.map(m => ({ value: m.value, label: m.label }))} />
        </div>
        <div className="hgrid__wrap">
          <table className="hgrid">
            <caption className="visually-hidden">{info.label}, for each head of each block</caption>
            <thead>
              <tr>
                <td />
                {Array.from({ length: perBlock / perKeyHead }, (_, k) => <th key={k} colSpan={perKeyHead} scope="colgroup">keys {k + 1}</th>)}
              </tr>
              <tr>
                <td />
                {Array.from({ length: perBlock }, (_, h) => <th key={h} scope="col" className={h % perKeyHead === 0 ? 'hgrid__first' : undefined}>head {h + 1}</th>)}
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: blocks }, (_, b) => (
                <tr key={b}>
                  <th scope="row">Block {b + 1}</th>
                  {heads.filter(h => h.layer === b + 1).map(h => (
                    <td key={h.head} className={(h.head - 1) % perKeyHead === 0 ? 'hgrid__first' : undefined} style={{ '--w': info.share ? h[measure] / top : Math.sqrt(Math.max(0, h[measure]) / top) } as CSSProperties}>{show(h[measure])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="lab__hint">
          {info.about}{' '}
          {info.share
            ? `A head that spread its attention evenly over everything it can see would score ${pct(uniform[measure])}.`
            : `The loss with every head in place is ${baseLoss.toFixed(2)}. The shading follows the square root of the value, so that small costs stay visible.`}{' '}
          Two heads under one “keys” heading read the same keys and values and differ only in their queries.
        </p>
      </div>
    </Stage>
  );
}

// ------------------------------------------------------------------ the cache

const SHOWN_STEPS = 8;

/** Generation step by step, with and without stored keys and values. */
export function CacheStepper({ pieces, promptTokens }: { pieces: string[]; promptTokens: number }) {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [prompt, setPrompt] = useState(50);
  const [fresh, setFresh] = useState(200);
  const a = useId(), b = useId();
  const last = Math.min(SHOWN_STEPS, pieces.length - promptTokens) - 1;
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!playing) return;
    if (step >= last) { setPlaying(false); return; }
    timer.current = window.setTimeout(() => setStep(s => s + 1), 1300 / speed);
    return () => window.clearTimeout(timer.current);
  }, [playing, step, last, speed]);

  const length = promptTokens + step; // tokens in the sequence when this step runs
  const sum = (from: number, n: number, f: (v: number) => number) => Array.from({ length: n }, (_, i) => f(from + i)).reduce((s, v) => s + v, 0);
  const plainPositions = sum(promptTokens, step + 1, v => v);
  const cachedPositions = promptTokens + step;
  const plainScores = sum(promptTokens, step + 1, v => v * v);
  const cachedScores = promptTokens * promptTokens + sum(promptTokens + 1, step, v => v);
  const lane = (cached: boolean) => (
    <ol className="cache__lane">
      {pieces.slice(0, length).map((p, j) => {
        const kept = cached && step > 0 && j < length - 1;
        return (
          <li key={j} className={`cache__tok ${kept ? 'cache__tok--kept' : 'cache__tok--run'}`}>
            {j === 0 ? 'start' : visible(p)}<Hidden>{kept ? ', read from the cache' : ', computed in this step'}</Hidden>
          </li>
        );
      })}
      <li className="cache__tok cache__tok--next" aria-label={`next token: ${visible(pieces[length])}`}>→ {visible(pieces[length])}</li>
    </ol>
  );
  const totalPlain = fresh * prompt + (fresh * (fresh - 1)) / 2;
  const totalCached = prompt + fresh - 1;
  return (
    <Stage title="Writing one token at a time" status={`Token ${step + 1} of ${last + 1}`} label="Which positions are recomputed at each generation step, with and without the cache">
      <div className="lab__text cache">
        <h4>Without the cache: every position goes through every block again<b>{count(plainPositions)} positions so far, {count(plainScores)} scores per head</b></h4>
        {lane(false)}
        <h4>With the cache: only the newest position is computed<b>{count(cachedPositions)} positions so far, {count(cachedScores)} scores per head</b></h4>
        {lane(true)}
        <p className="lab__hint cache__key">
          <span><i className="cache__swatch cache__swatch--run" />computed in this step</span>
          <span><i className="cache__swatch cache__swatch--kept" />keys and values read from the cache</span>
          <span>Scores are counted as computed, including those the mask then discards.</span>
        </p>
        <p className="lab__caption norm__verdict" role="status" aria-live={playing ? 'off' : 'polite'}>
          {step === 0
            ? `The first step is the same either way: all ${promptTokens} prompt positions are computed. With the cache switched on, their keys and values are kept.`
            : `Step ${step + 1}: without the cache all ${length} positions are computed again to produce one token. With it, one position is computed and compared against ${length} keys: its own and the ${length - 1} stored ones.`}
        </p>
      </div>
      <div className="lab__player">
        <PlayerKeys
          playing={playing}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onRestart={() => { setPlaying(false); setStep(0); }}
          onBack={() => { setPlaying(false); setStep(Math.max(0, step - 1)); }}
          onForward={() => { setPlaying(false); setStep(Math.min(last, step + 1)); }}
          atStart={step === 0}
          atEnd={step >= last}
          names={{ forward: 'Write one more token', back: 'Take one token back' }}
        />
        <Timeline value={step} max={last} onChange={v => { setPlaying(false); setStep(v); }} label="Generation step" valueText={`Token ${step + 1}`} ends={['first new token', `token ${last + 1}`]} />
        <SpeedSwitch value={speed} onChange={setSpeed} />
      </div>
      <div className="lab__text cache__sum">
        <div className="norm__controls">
          <label htmlFor={a}>Prompt length: <b>{prompt}</b> tokens</label>
          <input id={a} type="range" min={10} max={2000} step={10} value={prompt} onChange={e => setPrompt(Number(e.target.value))} />
          <label htmlFor={b}>New tokens to write: <b>{fresh}</b></label>
          <input id={b} type="range" min={10} max={2000} step={10} value={fresh} onChange={e => setFresh(Number(e.target.value))} />
        </div>
        <p className="lab__caption norm__verdict" role="status" aria-live="polite">
          Positions pushed through the blocks: <b>{count(totalPlain)}</b> without the cache, <b>{count(totalCached)}</b> with it,
          a factor of <b>{count(totalPlain / totalCached)}</b>.
        </p>
      </div>
    </Stage>
  );
}

// ------------------------------------------------------------------ small charts

interface Series { name: string; values: number[]; tone: 'blue' | 'hot' | 'plain' }
interface CurvesProps {
  title: string;
  label: string;
  series: Series[];
  /** The x value of the first point and the distance between points. */
  xStart: number;
  xStep: number;
  xLabel: string;
  /** A vertical marker, in x units. */
  mark?: { x: number; text: string };
  hint: string;
}

/** A few curves over one axis on a dark stage. The numbers are also in a table beside it. */
export function Curves({ title, label, series, xStart, xStep, xLabel, mark, hint }: CurvesProps) {
  const W = 640, H = 220, L = 36, B = 22;
  const n = series[0].values.length;
  const highest = Math.max(...series.flatMap(s => s.values));
  const rough = highest / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map(m => m * power).find(s => s >= rough) ?? rough;
  const ticks = Array.from({ length: Math.ceil(highest / step - 1e-9) + 1 }, (_, k) => k * step);
  const decimals = step >= 1 ? 0 : Math.min(3, Math.ceil(-Math.log10(step)) + (Number.isInteger(Math.round(step / power * 10) / 10) ? 0 : 1));
  const top = ticks[ticks.length - 1];
  const x = (k: number) => L + (n > 1 ? k / (n - 1) : 0) * (W - L - 8);
  const xOf = (v: number) => x((v - xStart) / xStep);
  const y = (v: number) => 8 + (1 - v / top) * (H - B - 8);
  return (
    <Stage title={title} label={label}>
      <div className="lab__text">
        <div className="ledger__key">
          {series.map(s => <span key={s.name}><i className={`curves__swatch curves__swatch--${s.tone}`} />{s.name}</span>)}
        </div>
        <svg className="curves" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
          {ticks.map(t => (
            <g key={t}>
              <line x1={L} x2={W - 8} y1={y(t)} y2={y(t)} className="curves__rule" />
              <text x={L - 6} y={y(t) + 4} textAnchor="end" className="curves__tick">{t.toFixed(decimals)}</text>
            </g>
          ))}
          {mark && (
            <g>
              <line x1={xOf(mark.x)} x2={xOf(mark.x)} y1="4" y2={H - B} className="curves__mark" />
              <text x={xOf(mark.x) + 6} y="14" className="curves__tick">{mark.text}</text>
            </g>
          )}
          {series.map(s => (
            <g key={s.name} className={`curves__s curves__s--${s.tone}`}>
              <path d={s.values.map((v, k) => `${k ? 'L' : 'M'}${x(k).toFixed(1)} ${y(v).toFixed(1)}`).join(' ')} />
              {n <= 40 && s.values.map((v, k) => <circle key={k} cx={x(k)} cy={y(v)} r="2.6" />)}
            </g>
          ))}
          <text x={L} y={H - 5} className="curves__tick">{xLabel} {xStart}</text>
          <text x={W - 8} y={H - 5} textAnchor="end" className="curves__tick">{xStart + (n - 1) * xStep}</text>
        </svg>
        <p className="lab__hint">{hint}</p>
      </div>
    </Stage>
  );
}

/** How much each rotation pair is slowed when the stretch is switched on. */
export function StretchBars({ ratio, wavelength }: { ratio: number[]; wavelength: number[] }) {
  const lowest = Math.min(...ratio);
  const kind = (r: number) => (r > 1 - 1e-6 ? 'same' : r < lowest + 1e-6 ? 'full' : 'ramp');
  const turn = (w: number) => w.toLocaleString('en', { maximumSignificantDigits: 2 });
  return (
    <Stage title="What the stretch does to each rotation pair" label="Speed of each rotation pair with the stretch on, relative to its normal speed">
      <div className="lab__text">
        <div className="ledger__key" aria-hidden="true">
          <span><i className="stretch__swatch stretch__swatch--same" />left alone</span>
          <span><i className="stretch__swatch stretch__swatch--ramp" />partly slowed</span>
          <span><i className="stretch__swatch stretch__swatch--full" />slowed {Math.round(1 / lowest)} times</span>
        </div>
        <div className="stretch" role="img" aria-label={`${ratio.filter(r => kind(r) === 'same').length} pairs keep their speed, ${ratio.filter(r => kind(r) === 'ramp').length} are partly slowed and ${ratio.filter(r => kind(r) === 'full').length} turn ${Math.round(1 / lowest)} times more slowly`}>
          {ratio.map((r, i) => <i key={i} className={`stretch__bar stretch__bar--${kind(r)}`} style={{ blockSize: `${Math.max(2, r * 100)}%` }} />)}
        </div>
        <div className="axis-ends"><span>fastest pair: one turn every {turn(wavelength[0])} tokens</span><span>slowest: every {turn(wavelength[wavelength.length - 1])}</span></div>
        <p className="lab__hint">Bar height is the pair’s speed with the stretch on, as a fraction of its normal speed.</p>
      </div>
    </Stage>
  );
}
