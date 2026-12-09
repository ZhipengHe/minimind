import { useEffect, useId, useRef, useState, type CSSProperties } from 'react';
import { Choice, PlayerKeys, SpeedSwitch, Stage, Timeline } from '../stage';

// A token holding only part of a multi-byte character has no printable form.
const visible = (piece: string) =>
  piece.includes('�') ? '(bytes)' : piece.replace(/\n/g, '↵').replace(/ /g, '␣') || '·';

export interface LensPrompt {
  label: string;
  text: string;
  gloss: string | null;
  last_token: string;
  last_token_row_norm: number;
  depth_zero_own_logit: number;
  depth_zero_runner_up_logit: number;
  answer: string;
  answer_id: number;
  rows: { after_block: number; top: { id: number; piece: string; p: number }[]; answer_p: number; answer_rank: number; entropy_bits: number }[];
}

/** The output layer applied to the stream after every block: watch the answer form. */
export function LogitLens({ prompts, vocabulary }: { prompts: LensPrompt[]; vocabulary: number }) {
  const [which, setWhich] = useState(0);
  const prompt = prompts[which];
  const last = prompt.rows.length - 1;
  const [depthChosen, setDepth] = useState(0);
  const depth = Math.min(depthChosen, last);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!playing) return;
    if (depth >= last) { setPlaying(false); return; }
    timer.current = window.setTimeout(() => setDepth(d => d + 1), 1100 / speed);
    return () => window.clearTimeout(timer.current);
  }, [playing, depth, last, speed]);

  const row = prompt.rows[depth];
  const best = row.top[0];
  const caption =
    depth === 0
      ? `Before any block, the output layer applied to the embedding returns the token that was just read, “${visible(best.piece)}”, with probability ${best.p.toFixed(2)}. Input and output share one matrix.`
      : depth < last
        ? `After block ${depth} the top guess is “${visible(best.piece)}” (${best.p.toFixed(2)}). The model’s final answer, “${visible(prompt.answer)}”, has probability ${row.answer_p.toFixed(2)} and is ranked ${row.answer_rank.toLocaleString('en')} of ${vocabulary.toLocaleString('en')}.`
        : `After the last block the model’s answer is “${visible(prompt.answer)}” with probability ${row.answer_p.toFixed(2)}. This is the prediction the model actually makes.`;
  return (
    <Stage title="Reading the stream after every block" status={depth === 0 ? 'Embeddings only' : `After block ${depth} of ${last}`} label="The output layer applied to the residual stream at each depth">
      <div className="lab__text lens__pick">
        <Choice legend="Prompt" value={which} onChange={v => { setWhich(v); setPlaying(false); }} options={prompts.map((p, i) => ({ value: i, label: p.label }))} />
      </div>
      <div className="lab__spot">
        <div className="lab__eq">
          <span className="lens__prompt">{prompt.text}</span>
          <span className="lab__op">→</span>
          <span className={`big${depth === last ? ' big--fresh' : ''}`} style={{ '--d': depth >= last ? 0 : Math.min(5, Math.round(best.p * 5)) } as CSSProperties}>{visible(best.piece)}</span>
        </div>
        {prompt.gloss && <p className="lens__gloss">In English: “{prompt.gloss} …”</p>}
        <p className="lab__caption" role="status" aria-live="polite">{caption}</p>
      </div>
      <div className="lab__rank lens__rank">
        <h4>Five most probable next tokens at this depth</h4>
        <ol>
          {row.top.map(t => (
            <li className={`rk${t.id === prompt.answer_id ? ' rk--next' : ''}`} key={t.id}>
              <span className="rk__name">{visible(t.piece)}</span>
              <span className="rk__bar"><i style={{ inlineSize: `${Math.max(1, t.p * 100)}%` }} /></span>
              <span className="rk__n">{t.p.toFixed(2)}</span>
            </li>
          ))}
        </ol>
        <p className="lab__hint">Amber marks the token the model finally answers with. Spread of the whole distribution: {row.entropy_bits.toFixed(1)} bits.</p>
      </div>
      <div className="lab__player">
        <PlayerKeys
          playing={playing}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onRestart={() => { setPlaying(false); setDepth(0); }}
          onBack={() => { setPlaying(false); setDepth(Math.max(0, depth - 1)); }}
          onForward={() => { setPlaying(false); setDepth(Math.min(last, depth + 1)); }}
          atStart={depth === 0}
          atEnd={depth >= last}
          names={{ forward: 'Next block', back: 'Previous block' }}
        />
        <Timeline
          value={depth}
          max={last}
          onChange={v => { setPlaying(false); setDepth(v); }}
          label="Depth in the model"
          valueText={depth === 0 ? 'Embeddings only' : `After block ${depth}`}
          readout={`answer: ${row.answer_p.toFixed(2)}`}
          ends={['embeddings', `block ${last}`]}
          curve={prompt.rows.map(r => r.answer_p)}
          curveTop={1}
        />
        <SpeedSwitch value={speed} onChange={setSpeed} />
      </div>
    </Stage>
  );
}

export interface StreamRow { layer: number; stream_rms: number; attention_update_rms: number; feed_forward_update_rms: number }
const Hidden = ({ children }: { children: string }) => <span className="visually-hidden">{children}</span>;

/** Per block: how large the stream is on entry and how much each sub-layer writes into it. */
export function StreamLedger({ rows, finalRms }: { rows: StreamRow[]; finalRms: number }) {
  const top = Math.max(finalRms, ...rows.flatMap(r => [r.stream_rms, r.attention_update_rms, r.feed_forward_update_rms]));
  const bar = (v: number) => ({ inlineSize: `${Math.max(0.5, (v / top) * 100)}%` });
  return (
    <Stage title="What each block finds in the stream, and what it adds" label="Size of the residual stream and of each block’s updates">
      <div className="lab__text">
        <div className="ledger__key" aria-hidden="true">
          <span><i className="ledger__swatch ledger__swatch--stream" />stream on entry</span>
          <span><i className="ledger__swatch ledger__swatch--attn" />attention adds</span>
          <span><i className="ledger__swatch ledger__swatch--ff" />feed-forward adds</span>
        </div>
        <div className="ledger" role="table" aria-label="Root-mean-square size per block">
          {rows.map(r => (
            <div className="ledger__row" role="row" key={r.layer}>
              <span className="ledger__name" role="rowheader">Block {r.layer}</span>
              <span className="ledger__bars" role="cell">
                <span className="ledger__bar ledger__bar--stream"><i style={bar(r.stream_rms)} /><b><Hidden>stream on entry </Hidden>{r.stream_rms.toFixed(2)}</b></span>
                <span className="ledger__bar ledger__bar--attn"><i style={bar(r.attention_update_rms)} /><b><Hidden>attention adds </Hidden>{r.attention_update_rms.toFixed(2)}</b></span>
                <span className="ledger__bar ledger__bar--ff"><i style={bar(r.feed_forward_update_rms)} /><b><Hidden>feed-forward adds </Hidden>{r.feed_forward_update_rms.toFixed(2)}</b></span>
              </span>
            </div>
          ))}
          <div className="ledger__row" role="row">
            <span className="ledger__name" role="rowheader">Out</span>
            <span className="ledger__bars" role="cell">
              <span className="ledger__bar ledger__bar--stream"><i style={bar(finalRms)} /><b><Hidden>stream reaching the final norm </Hidden>{finalRms.toFixed(2)}</b></span>
            </span>
          </div>
        </div>
        <p className="lab__hint">Each number is a root mean square over every position except the first of each text, and over all dimensions. “Out” is the stream as it reaches the final norm.</p>
      </div>
    </Stage>
  );
}

const INPUT = [1.2, -0.4, 0.8, 2.0, -1.5, 0.3, -0.9, 0.6];

function Bars({ values, scale, label }: { values: number[]; scale: number; label: string }) {
  return (
    <div className="nbars" role="img" aria-label={`${label}: ${values.map(v => v.toFixed(2)).join(', ')}`}>
      {values.map((v, i) => (
        <span className="nbars__slot" key={i}>
          <i className={v < 0 ? 'nbars__neg' : 'nbars__pos'} style={{ blockSize: `${Math.min(50, (Math.abs(v) / scale) * 50)}%` }} />
        </span>
      ))}
    </div>
  );
}

/** Scale and shift a vector and compare what RMSNorm and LayerNorm return. */
export function NormPlayground() {
  const [scaleStep, setScaleStep] = useState(0);
  const [shiftStep, setShiftStep] = useState(0);
  const shift = shiftStep / 10;
  const a = useId(), b = useId();
  const factor = 2 ** (scaleStep / 10);
  const x = INPUT.map(v => v * factor + shift);
  const mean = x.reduce((s, v) => s + v, 0) / x.length;
  const rmsOf = (v: number[]) => Math.sqrt(v.reduce((s, t) => s + t * t, 0) / v.length);
  const rmsNorm = x.map(v => v / rmsOf(x));
  const centred = x.map(v => v - mean);
  const layerNorm = centred.map(v => v / (rmsOf(centred) || 1));
  const inputScale = Math.max(2.5, ...x.map(Math.abs));
  return (
    <Stage title="Scale it, shift it: what each norm removes" status={`× ${factor.toFixed(2)}, + ${shift.toFixed(1)}`} label="A vector under scaling and shifting, with its RMSNorm and LayerNorm outputs">
      <div className="lab__text">
        <div className="norm__controls">
          <label htmlFor={a}>Multiply the vector by <b>{factor.toFixed(2)}</b></label>
          <input id={a} type="range" min={-20} max={20} step={1} value={scaleStep} onChange={e => setScaleStep(Number(e.target.value))} />
          <label htmlFor={b}>Add <b>{shift.toFixed(1)}</b> to every entry</label>
          <input id={b} type="range" min={-20} max={20} step={1} value={shiftStep} onChange={e => setShiftStep(Number(e.target.value))} />
        </div>
        <div className="norm__grid">
          <div>
            <h4>Input (8 entries)</h4>
            <Bars values={x} scale={inputScale} label="Input" />
            <p className="lab__hint">mean {mean.toFixed(2)}, RMS {rmsOf(x).toFixed(2)}</p>
          </div>
          <div>
            <h4>After RMSNorm</h4>
            <Bars values={rmsNorm} scale={2.5} label="After RMSNorm" />
            <p className="lab__hint">mean {(rmsNorm.reduce((s, v) => s + v, 0) / x.length).toFixed(2)}, RMS 1.00</p>
          </div>
          <div>
            <h4>After LayerNorm</h4>
            <Bars values={layerNorm} scale={2.5} label="After LayerNorm" />
            <p className="lab__hint">mean 0.00, RMS 1.00</p>
          </div>
        </div>
        <p className="lab__caption norm__verdict" role="status" aria-live="polite">
          {shiftStep === 0
            ? 'Scaling alone changes neither output: both norms divide the scale back out.'
            : 'The shift changes RMSNorm’s output and leaves LayerNorm’s alone: LayerNorm subtracts the mean first, RMSNorm does not.'}
        </p>
      </div>
    </Stage>
  );
}
