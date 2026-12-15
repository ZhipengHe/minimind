import { useId, useMemo, useState } from 'react';
import { Choice, Stage } from '../stage';
import { visible } from './FeedForwardDemos';

export interface DefaultSet { where: string; temperature: number; top_k: number; top_p: number }
export interface BenchPosition {
  question: string; reply_so_far: string; greedy_next: string; entropy_bits: number; logits: number[]; seen: number[];
  check: { temperature: number; top_k: number; top_p: number; candidates: number; top_probability: number; with_penalty_1_2_top_token: number; with_penalty_1_2_top_probability: number };
}
export interface Bench { vocabulary: string[]; end_marker: number; positions: BenchPosition[] }
export interface Settings { temperature: number; top_k: number; top_p: number; penalty: number }

const KEPT = 0, CUT_BY_TOP_K = 1, CUT_BY_TOP_P = 2;

/**
 * The arithmetic of generate() for one position, in its order: divide by the temperature, apply the
 * repetition penalty to every token already in the sequence, keep the k largest, keep the smallest
 * leading group whose probability passes p, and turn what is left into probabilities.
 */
export function nextTokenDistribution(logits: number[], seen: number[], s: Settings) {
  const x = Float64Array.from(logits, v => v / s.temperature);
  if (s.penalty !== 1) for (const id of seen) x[id] = x[id] > 0 ? x[id] / s.penalty : x[id] * s.penalty;
  const order = Array.from(x.keys()).sort((a, b) => x[b] - x[a]);
  const fate = new Uint8Array(x.length);
  let alive = order;
  if (s.top_k > 0 && s.top_k < order.length) {
    const smallestKept = x[order[s.top_k - 1]];
    alive = order.filter(i => x[i] >= smallestKept);
    for (const i of order) if (x[i] < smallestKept) fate[i] = CUT_BY_TOP_K;
  }
  const weight = (ids: number[]) => {
    const top = x[ids[0]];
    const w = ids.map(i => Math.exp(x[i] - top));
    const total = w.reduce((a, b) => a + b, 0);
    return w.map(v => v / total);
  };
  if (s.top_p < 1) {
    const w = weight(alive);
    const kept: number[] = [];
    let before = 0;  // the probability of everything ranked above this token
    alive.forEach((id, rank) => {
      if (rank > 0 && before > s.top_p) fate[id] = CUT_BY_TOP_P; else kept.push(id);
      before += w[rank];
    });
    alive = kept;
  }
  const p = new Float64Array(x.length);
  weight(alive).forEach((v, rank) => { p[alive[rank]] = v; });
  return { p, fate, candidates: alive.length, top: alive[0] };
}

const entropyBits = (p: ArrayLike<number>) => {
  let h = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) h -= p[i] * Math.log2(p[i]);
  return h;
};
const pct = (v: number) => (v >= 0.9995 ? '100%' : v < 0.0005 ? (v > 0 ? '<0.1%' : '0%') : `${(v * 100).toFixed(1)}%`);
const PLAIN: Settings = { temperature: 1, top_k: 0, top_p: 1, penalty: 1 };
const SHOWN = 12;
const DRAWS = 100;

export function SamplerBench({ bench, sets }: { bench: Bench; sets: DefaultSet[] }) {
  const [at, setAt] = useState(0);
  const [s, setS] = useState<Settings>({ ...sets[0], penalty: 1 });
  const [drawn, setDrawn] = useState<{ key: string; counts: Map<number, number> } | null>(null);
  const ids = { t: useId(), k: useId(), p: useId(), r: useId() };
  const position = bench.positions[at];
  const key = JSON.stringify([at, s]);

  const model = useMemo(() => nextTokenDistribution(position.logits, position.seen, PLAIN), [position]);
  const now = useMemo(() => nextTokenDistribution(position.logits, position.seen, s), [position, s]);
  const shown = useMemo(() => Array.from(model.p.keys()).sort((a, b) => model.p[b] - model.p[a]).slice(0, SHOWN), [model]);
  const seen = useMemo(() => new Set(position.seen), [position]);

  const others = { model: 1 - shown.reduce((a, i) => a + model.p[i], 0), now: 1 - shown.reduce((a, i) => a + now.p[i], 0), candidates: now.candidates - shown.filter(i => now.fate[i] === KEPT).length };
  const largest = Math.max(model.p[shown[0]], now.p[now.top], others.model, others.now);
  const full = largest > 0.5 ? 1 : largest > 0.25 ? 0.5 : 0.25;
  const width = (v: number) => `${Math.min(100, (v / full) * 100).toFixed(2)}%`;
  const counts = drawn?.key === key ? drawn.counts : null;
  const preset = sets.findIndex(d => d.temperature === s.temperature && d.top_k === s.top_k && d.top_p === s.top_p && s.penalty === 1);
  const isPlain = s.temperature === 1 && s.top_k === 0 && s.top_p === 1 && s.penalty === 1;
  const matchesCheck = preset === 0;

  const draw = () => {
    const tally = new Map<number, number>();
    const candidates = Array.from(now.p.keys()).filter(i => now.p[i] > 0).sort((a, b) => now.p[b] - now.p[a]);
    for (let n = 0; n < DRAWS; n++) {
      let u = Math.random();
      let pick = candidates[candidates.length - 1];
      for (const id of candidates) { u -= now.p[id]; if (u < 0) { pick = id; break; } }
      tally.set(pick, (tally.get(pick) ?? 0) + 1);
    }
    setDrawn({ key, counts: tally });
  };
  const drawnElsewhere = counts ? DRAWS - shown.reduce((a, i) => a + (counts.get(i) ?? 0), 0) : 0;
  const tail = position.reply_so_far.length > 150 ? `…${position.reply_so_far.slice(-150)}` : position.reply_so_far;

  return (
    <Stage
      title="From scores to one token"
      status={`${now.candidates.toLocaleString('en')} of ${bench.vocabulary.length.toLocaleString('en')} tokens can be drawn`}
      label="An interactive figure: the model's scores at one place in a reply, and what temperature, top-k, top-p and the repetition penalty leave of them"
      className="bench"
    >
      <div className="lab__text">
        <div className="unit__picks">
          <Choice legend="Place in a reply" options={bench.positions.map((p, i) => ({ value: i, label: `${p.entropy_bits.toFixed(1)} bits of uncertainty` }))} value={at} onChange={setAt} />
        </div>
        <p className="bench__context">
          <span className="bench__who">User</span>{position.question}
          <br />
          <span className="bench__who">Model</span>{tail.replace(/\n/g, ' ↵ ')}<span className="bench__slot">?</span>
        </p>

        <div className="unit__picks">
          <Choice
            legend="Start from the defaults of"
            options={[...sets.map((d, i) => ({ value: i, label: d.where.replace('scripts/', '').replace('model.', '') })), { value: -1, label: 'nothing changed' }]}
            value={preset >= 0 ? preset : isPlain ? -1 : -2}
            onChange={v => setS(v === -1 ? PLAIN : { ...sets[v], penalty: 1 })}
          />
        </div>
        <div className="norm__controls bench__controls">
          <label htmlFor={ids.t}>Temperature: <b>{s.temperature.toFixed(2)}</b></label>
          <input id={ids.t} type="range" min={0.1} max={2} step={0.05} value={s.temperature} onChange={e => setS({ ...s, temperature: Number(e.target.value) })} />
          <label htmlFor={ids.k}>Top-k: <b>{s.top_k === 0 ? 'off' : s.top_k}</b></label>
          <input id={ids.k} type="range" min={0} max={200} step={1} value={s.top_k} aria-valuetext={s.top_k === 0 ? 'off' : `keep the ${s.top_k} largest`} onChange={e => setS({ ...s, top_k: Number(e.target.value) })} />
          <label htmlFor={ids.p}>Top-p: <b>{s.top_p === 1 ? 'off' : s.top_p.toFixed(2)}</b></label>
          <input id={ids.p} type="range" min={0.05} max={1} step={0.01} value={s.top_p} aria-valuetext={s.top_p === 1 ? 'off' : s.top_p.toFixed(2)} onChange={e => setS({ ...s, top_p: Number(e.target.value) })} />
          <label htmlFor={ids.r}>Repetition penalty: <b>{s.penalty === 1 ? 'off' : s.penalty.toFixed(2)}</b></label>
          <input id={ids.r} type="range" min={1} max={2} step={0.05} value={s.penalty} aria-valuetext={s.penalty === 1 ? 'off' : s.penalty.toFixed(2)} onChange={e => setS({ ...s, penalty: Number(e.target.value) })} />
        </div>

        <ol className="bench__rows" aria-label={`The ${SHOWN} tokens the model rates highest here, with their probability under the settings`}>
          {shown.map(id => {
            const cut = now.fate[id];
            return (
              <li key={id} className={cut ? 'bench__row bench__row--cut' : 'bench__row'}>
                <span className="bench__token">
                  <code>{visible(bench.vocabulary[id])}</code>
                  {id === bench.end_marker && <em>end of reply</em>}
                  {seen.has(id) && <i title="Already in the prompt or the reply">seen</i>}
                </span>
                <span className="bench__track" aria-hidden="true">
                  <i className="bench__model" style={{ inlineSize: width(model.p[id]) }} />
                  <i className="bench__now" style={{ inlineSize: width(now.p[id]) }} />
                </span>
                <span className="bench__value">{cut === CUT_BY_TOP_K ? 'cut by top-k' : cut === CUT_BY_TOP_P ? 'cut by top-p' : pct(now.p[id])}</span>
                <span className="bench__drawn">{counts ? (counts.get(id) ?? 0) : ''}</span>
              </li>
            );
          })}
          <li className="bench__row bench__row--rest">
            <span className="bench__token">the other {(bench.vocabulary.length - SHOWN).toLocaleString('en')} tokens</span>
            <span className="bench__track" aria-hidden="true">
              <i className="bench__model" style={{ inlineSize: width(others.model) }} />
              <i className="bench__now" style={{ inlineSize: width(Math.max(0, others.now)) }} />
            </span>
            <span className="bench__value">{pct(Math.max(0, others.now))}{others.candidates > 0 ? ` over ${others.candidates.toLocaleString('en')}` : ''}</span>
            <span className="bench__drawn">{counts ? drawnElsewhere : ''}</span>
          </li>
        </ol>
        <p className="lab__hint bench__key">
          <span><i className="bench__swatch bench__swatch--model" />the model’s own probability (temperature 1, nothing cut)</span>
          <span><i className="bench__swatch bench__swatch--now" />the probability under the settings</span>
          <span>a bar the full width of the track is {pct(full)}</span>
        </p>

        <div className="bench__foot">
          <div className="unit__sum">
            <span>candidates<b>{now.candidates.toLocaleString('en')}</b></span>
            <span>uncertainty left<b>{entropyBits(now.p).toFixed(2)} bits</b></span>
            <span>most probable<b>{pct(now.p[now.top])}</b></span>
          </div>
          <button type="button" className="bench__draw" onClick={draw}>Draw {DRAWS} tokens</button>
        </div>
        <p className="lab__caption bench__caption">
          {counts
            ? `${DRAWS} draws landed on ${counts.size} different token${counts.size === 1 ? '' : 's'}. The counts are in the last column.`
            : now.candidates === 1
              ? `One token is left, so sampling here cannot differ from taking the most probable token, ${JSON.stringify(visible(bench.vocabulary[now.top]))}.`
              : `Greedy decoding would take ${JSON.stringify(visible(bench.vocabulary[now.top]))} here. Sampling takes it ${pct(now.p[now.top])} of the time.`}
          {matchesCheck && ` At these settings the script, whose filter was checked against generate(), counts ${position.check.candidates.toLocaleString('en')} candidate${position.check.candidates === 1 ? '' : 's'} here, and this figure counts ${now.candidates.toLocaleString('en')}.`}
        </p>
      </div>
    </Stage>
  );
}
