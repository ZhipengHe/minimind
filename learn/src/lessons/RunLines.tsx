import { useState, type CSSProperties } from 'react';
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
  /** The words in front of the switch between the measures, which is also the title of the vertical axis. */
  plotted?: string;
  /** What holds for every measure (how it was averaged, which files it came from), after the switch. */
  note?: string;
  runs: RunLine<M>[];
  /** Where every run stands at step 0 for a measure, when that is known (a change is 0 there). */
  start?: Partial<Record<M, number>>;
  format: (value: number) => string;
  /** Names the vertical axis for a measure, for readers who cannot see the chart. */
  axis: (measure: string) => string;
  /** How a standard error is written, when three decimals would print it as zero. */
  formatError?: (error: number) => string;
  /** For runs whose values differ by orders of magnitude: choosing a run scales the chart to that run, so a line that lies flat beside the others can be read. */
  scaleToTheChosenRun?: boolean;
  /** Heads the column of each run's last plotted value, when that value is not the value at the run's last step. */
  end?: string;
}

/** Three to five round values inside a range, for the horizontal lines of a chart, each with its name written to as many decimals as their spacing needs. */
function roundValues(low: number, high: number): { value: number; name: string }[] {
  const span = high - low;
  const power = 10 ** Math.floor(Math.log10(span / 4));
  const gap = [1, 2, 5, 10].map(m => m * power).find(g => span / g <= 5)!;
  const decimals = Math.max(0, -Math.floor(Math.log10(gap) + 1e-9));
  const out: { value: number; name: string }[] = [];
  for (let k = Math.ceil(low / gap); k * gap <= high; k++) out.push({ value: k * gap, name: (k * gap).toFixed(decimals).replace('-', '−') });
  return out;
}

/** Several training runs on one chart, at the steps where their weights were kept. */
export function RunLines<M extends string>({ title, measures, plotted = 'Plotted', note, runs, start, format, axis, formatError = e => e.toFixed(3), scaleToTheChosenRun = false, end = 'at its last step' }: RunLinesProps<M>) {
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
  const levels = roundValues(low - pad, high + pad);
  const gutter = Math.max(...levels.map(v => v.name.length));
  // A step is named under the chart only where its number has room: runs often keep their last
  // weights a few steps after a round one, and the two numbers would print over each other.
  const steps = [...new Set(runs.flatMap(r => r.points.map(p => p.step)))].sort((a, b) => a - b);
  const named = steps.reduce<number[]>((kept, step) => {
    const before = kept[kept.length - 1];
    const room = step === last || ((step - before) / last >= (before === 0 ? 0.16 : 0.12) && (last - step) / last >= 0.12);
    return room ? [...kept, step] : kept;
  }, [0]);
  const hint = [
    origin === undefined ? '' : 'The dashed line is where every run starts.',
    !scaleToTheChosenRun ? '' : on === null ? 'Choose a run to scale the chart to it.' : `Scaled to ${runs[on].label}: the other lines may leave the chart.`,
  ].filter(Boolean).join(' ');
  return (
    <Stage title={title} label={`An interactive figure: ${runs.length} training run${runs.length === 1 ? '' : 's'} compared on ${name}, at each step where their weights were kept`} className="run runlines">
      <div className="lab__text">
        <div className="mask__bar">
          <Choice legend={plotted} options={measures} value={measure} onChange={setMeasure} />
          {note !== undefined && <p className="lab__hint">{note}</p>}
        </div>
        <div className="runlines__plot" style={{ '--gutter': `${gutter}ch` } as CSSProperties}>
          <div className="runlines__scale" aria-hidden="true">
            {levels.map(v => <span key={v.name} style={{ insetBlockStart: `${(y(v.value) / H) * 100}%` }}>{v.name}</span>)}
          </div>
          <svg className="actv run__chart runlines__chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`${axis(name)}, against the step, one line per run`}>
            {levels.map(v => <line key={v.name} className="actv__axis" x1="0" x2={W} y1={y(v.value)} y2={y(v.value)} />)}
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
            {named.map(step => <span key={step} style={{ insetInlineStart: `${(step / last) * 100}%` }}>{step === 0 ? 'step 0' : step}</span>)}
          </div>
        </div>
        {hint !== '' && <p className="lab__hint run__key">{hint}</p>}
        <p className="runlines__head"><span>Run</span><span>{end}</span></p>
        <ul className="runlines__runs">
          {runs.map((r, i) => {
            const end = r.points[r.points.length - 1].values[measure];
            const row = (
              <>
                <i className={`runlines__swatch runlines__swatch--${r.tone}`} />
                <span>{r.label}</span>
                <b>{format(end.value)}{end.error === undefined ? '' : ` ± ${formatError(end.error)}`}</b>
              </>
            );
            return (
              <li key={r.label}>
                {runs.length > 1
                  ? <button type="button" className="runlines__run" aria-pressed={on === i} onClick={() => setOn(on === i ? null : i)}>{row}</button>
                  : <span className="runlines__run">{row}</span>}
              </li>
            );
          })}
        </ul>
      </div>
    </Stage>
  );
}
