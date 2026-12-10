import { useState } from 'react';
import { Choice, Stage } from '../stage';
import './runlines.css';

/** One run on the chart. `ramp1` to `ramp4` are steps of one colour for runs that differ in one ordered setting, `again` is a repeat of `ramp3`, and `contrast` is the run of a different kind. */
export interface RunLine<M extends string> {
  label: string;
  tone: 'ramp1' | 'ramp2' | 'ramp3' | 'ramp4' | 'again' | 'contrast';
  points: { step: number; values: Record<M, { value: number; error?: number }> }[];
}
interface RunLinesProps<M extends string> {
  title: string;
  /** What can be plotted, in the reader's words, with how a value is written. */
  measures: { value: M; label: string }[];
  runs: RunLine<M>[];
  /** Where every run stands at step 0 for a measure, when that is known (a change is 0 there). */
  start?: Partial<Record<M, number>>;
  format: (value: number) => string;
  /** Names the vertical axis for a measure. */
  axis: (measure: string) => string;
  /** How a standard error is written, when three decimals would print it as zero. */
  formatError?: (error: number) => string;
  /** For runs whose values differ by orders of magnitude: choosing a run scales the chart to that run, so a line that lies flat beside the others can be read. */
  scaleToTheChosenRun?: boolean;
}

/** Several training runs on one chart, at the steps where their weights were kept. */
export function RunLines<M extends string>({ title, measures, runs, start, format, axis, formatError = e => e.toFixed(3), scaleToTheChosenRun = false }: RunLinesProps<M>) {
  const [measure, setMeasure] = useState<M>(measures[0].value);
  const [on, setOn] = useState<number | null>(null);
  const W = 640, H = 220;
  const last = Math.max(...runs.flatMap(r => r.points.map(p => p.step)));
  const origin = start?.[measure];
  const scaled = scaleToTheChosenRun && on !== null ? [runs[on]] : runs;
  const values = [...scaled.flatMap(r => r.points.map(p => p.values[measure].value)), ...(origin === undefined ? [] : [origin])];
  const low = Math.min(...values), high = Math.max(...values);
  const pad = (high - low) * 0.08 || 0.01;
  const x = (step: number) => (step / last) * W;
  const y = (v: number) => ((high + pad - v) / (high - low + 2 * pad)) * H;
  const name = measures.find(m => m.value === measure)!.label;
  const steps = [...new Set(runs.flatMap(r => r.points.map(p => p.step)))].sort((a, b) => a - b);
  return (
    <Stage title={title} status={name} label={`An interactive figure: ${runs.length} training runs compared on ${name}, at each step where their weights were kept`} className="run runlines">
      <div className="lab__text">
        <div className="mask__bar">
          <Choice legend="Measured" options={measures} value={measure} onChange={setMeasure} />
        </div>
        <svg className="actv run__chart runlines__chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`${axis(name)}, against the step, one line per run`}>
          {origin !== undefined && <line className="run__level" x1="0" x2={W} y1={y(origin)} y2={y(origin)} />}
          {runs.map((r, i) => (
            <path
              key={r.label}
              className={`runlines__line runlines__line--${r.tone}${on !== null && on !== i ? ' runlines__line--dim' : ''}`}
              d={(origin === undefined ? '' : `M0 ${y(origin).toFixed(1)} `) + r.points.map((p, j) => `${origin === undefined && j === 0 ? 'M' : 'L'}${x(p.step).toFixed(1)} ${y(p.values[measure].value).toFixed(1)}`).join(' ')}
            />
          ))}
        </svg>
        <div className="run__ticks" aria-hidden="true">
          {[0, ...steps].map(step => <span key={step} style={{ insetInlineStart: `${(step / last) * 100}%` }}>{step}</span>)}
        </div>
        <p className="lab__hint run__key">
          <span>across: the step of the run</span>
          <span>up and down: {axis(name)}, from {format(low)} to {format(high)}{origin === undefined ? '' : '; the dashed line is where every run starts'}{!scaleToTheChosenRun ? '' : on === null ? '; choose a run below to scale the chart to it' : `; scaled to ${runs[on].label}, and the other lines may leave the chart`}</span>
        </p>
        <ul className="runlines__runs">
          {runs.map((r, i) => {
            const end = r.points[r.points.length - 1].values[measure];
            return (
              <li key={r.label}>
                <button type="button" aria-pressed={on === i} onClick={() => setOn(on === i ? null : i)}>
                  <i className={`runlines__swatch runlines__swatch--${r.tone}`} />
                  <span>{r.label}</span>
                  <b>{format(end.value)}{end.error === undefined ? '' : ` ± ${formatError(end.error)}`}</b>
                </button>
              </li>
            );
          })}
        </ul>
      </div>
    </Stage>
  );
}
