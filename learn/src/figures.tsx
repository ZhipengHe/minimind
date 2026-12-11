import { createContext, useContext, useId, useState, type CSSProperties, type PointerEvent, type ReactNode } from 'react';
import { Stage } from './stage';
import './figures.css';

// The charts and the diagram pieces the lessons share. Every one is drawn on the dark stage, takes
// its numbers from the lesson (which reads them from a result file), and prints each value it
// plots, so nothing has to be read off an axis.

/** The colour of a mark. Blue, aqua and orange name different things; the four ramp steps are one thing at four ordered settings. */
export type Tone = 'blue' | 'aqua' | 'orange' | 'soft' | 'ramp1' | 'ramp2' | 'ramp3' | 'ramp4';
const toned = (tone: Tone = 'blue') => `fig-tone--${tone}`;
const vars = (v: Record<string, string | number>) => v as CSSProperties;

/** Three to six round values inside a range, each written to as many decimals as their spacing needs. */
export function roundValues(low: number, high: number): { value: number; name: string }[] {
  const span = high - low || 1;
  const power = 10 ** Math.floor(Math.log10(span / 4));
  const gap = [1, 2, 5, 10].map(m => m * power).find(g => span / g <= 5)!;
  const decimals = Math.max(0, -Math.floor(Math.log10(gap) + 1e-9));
  const out: { value: number; name: string }[] = [];
  for (let k = Math.ceil(low / gap - 1e-9); k * gap <= high + gap * 1e-9; k++) out.push({ value: k * gap, name: (k * gap).toFixed(decimals).replace('-', '−') });
  return out;
}
/** Every power of ten inside a range. */
const decades = (low: number, high: number) => {
  const out: number[] = [];
  for (let k = Math.ceil(Math.log10(low) - 1e-9); k <= Math.floor(Math.log10(high) + 1e-9); k++) out.push(10 ** k);
  return out;
};
/** Where a value sits between the two ends of an axis, from 0 to 1. */
const place = (v: number, [low, high]: [number, number], log = false) =>
  log ? (Math.log10(v) - Math.log10(low)) / (Math.log10(high) - Math.log10(low)) : (v - low) / (high - low);

// ---- The frame ------------------------------------------------------------------------------

interface FigureProps {
  /** What the figure shows, in the bar across its top. */
  title: string;
  /** The same for a reader who cannot see it, with the form of the figure named. */
  label: string;
  status?: ReactNode;
  /** What a reader needs in order to read the marks (what a whisker is, what was averaged). Not a second title. */
  note?: ReactNode;
  className?: string;
  children: ReactNode;
}

/** One figure on the dark stage. Its children are panels, drawings or charts. */
export function Figure({ title, label, status, note, className, children }: FigureProps) {
  return (
    <Stage className={`fig${className ? ` ${className}` : ''}`} title={title} status={status} label={label}>
      {children}
      {note !== undefined && <p className="fig-note">{note}</p>}
    </Stage>
  );
}

/** A part of a figure with its own heading. `total` is a value that sums the panel up, printed after the heading. */
export function Panel({ title, total, children }: { title?: ReactNode; total?: ReactNode; children: ReactNode }) {
  return (
    <div className="fig-panel">
      {title !== undefined && <h4>{title}{total !== undefined && <b>{total}</b>}</h4>}
      {children}
    </div>
  );
}

/** A drawing with words beside it. Below 520 px of figure width the words go under the drawing. */
export function Split({ drawing, width = 340, children }: { drawing: ReactNode; width?: number; children: ReactNode }) {
  return (
    <div className="fig-split" style={vars({ '--drawing': `${width}px` })}>
      <div>{drawing}</div>
      <div className="fig-says">{children}</div>
    </div>
  );
}

/** Named facts beside a drawing: what goes in, what comes out, how large. */
export function Facts({ items }: { items: { term: string; value: ReactNode }[] }) {
  return <dl className="fig-facts">{items.map(i => <div key={i.term}><dt>{i.term}</dt><dd>{i.value}</dd></div>)}</dl>;
}

/** The controls of a figure, in one row above what they change. */
export function Controls({ children }: { children: ReactNode }) {
  return <div className="fig-controls">{children}</div>;
}

/** What each colour or mark stands for. Needed whenever a chart has two or more kinds of mark. */
export function Key({ items }: { items: { name: ReactNode; tone?: Tone; mark?: 'bar' | 'line' | 'dashed' | 'dot' | 'outline' | 'tick' }[] }) {
  return (
    <ul className="fig-key">
      {items.map((k, i) => <li key={i}><i className={`${toned(k.tone)} fig-key--${k.mark ?? 'bar'}`} />{k.name}</li>)}
    </ul>
  );
}

// ---- Rows of values: bars and dots ----------------------------------------------------------

/** One row of a bar or dot chart. */
export interface Mark {
  name: ReactNode;
  /** A few words after the name, in the quiet colour (how many runs, which lesson). */
  detail?: ReactNode;
  value: number;
  /** Half the length of the line drawn through the mark. The figure's note says what it is (one standard error, a 95% interval). */
  error?: number;
  /** A value this row is read against (what chance gives, the value before training), drawn as a thin upright tick. The figure's key says what the tick is. */
  against?: number;
  /** The value as printed, when `format` does not fit this row. */
  shown?: string;
  tone?: Tone;
}

interface RowsProps {
  rows: Mark[];
  /** How a value is written, unit included when the heading does not give it. */
  format: (value: number) => string;
  formatError?: (error: number) => string;
  /** The two ends of the axis. Bars default to a range that holds zero and every value. */
  domain?: [number, number];
  /** The width of the column of names, as a CSS length. */
  names?: string;
}

const printed = (r: Mark, format: (v: number) => string, formatError: (e: number) => string) => (
  <b className="fig-row__value">{r.shown ?? format(r.value)}{r.error !== undefined && <span> ± {formatError(r.error)}</span>}</b>
);
const named = (r: Mark) => <span className="fig-row__name">{r.name}{r.detail !== undefined && <span>{r.detail}</span>}</span>;

/**
 * Horizontal bars from zero, one row per thing, each value printed at the right. For magnitudes
 * that can be compared on one scale. Values below zero grow to the left of a zero line.
 */
export function Bars({ rows, format, formatError = format, domain, names }: RowsProps) {
  const reach = rows.flatMap(r => [r.value - (r.error ?? 0), r.value + (r.error ?? 0), ...(r.against === undefined ? [] : [r.against])]);
  const ends: [number, number] = domain ?? [Math.min(0, ...reach), Math.max(0, ...reach)];
  const zero = place(0, ends);
  return (
    <div className="fig-rows" style={names ? vars({ '--names': names }) : undefined}>
      {rows.map((r, i) => {
        const at = place(r.value, ends);
        return (
          <div className="fig-row" key={i}>
            {named(r)}
            <span className="fig-row__plot">
              {ends[0] < 0 && <i className="fig-zero" style={vars({ '--at': zero })} />}
              <i className={`fig-bar ${toned(r.tone)}${r.value < 0 ? ' fig-bar--down' : ''}`} style={vars({ '--from': Math.min(at, zero), '--len': Math.abs(at - zero) })} />
              {r.error !== undefined && <i className="fig-whisker" style={vars({ '--from': place(r.value - r.error, ends), '--len': place(r.value + r.error, ends) - place(r.value - r.error, ends) })} />}
              {r.against !== undefined && <i className="fig-against" style={vars({ '--at': place(r.against, ends) })} />}
            </span>
            {printed(r, format, formatError)}
          </div>
        );
      })}
    </div>
  );
}

interface DotsProps extends RowsProps {
  /** What the axis measures, with its unit, under the ticks. */
  axis: string;
  /** A logarithmic axis, for values that span several powers of ten. */
  log?: boolean;
  /** How a tick is written, when it differs from how a value is written. */
  formatTick?: (value: number) => string;
  /** A value every row is read against (no change, the starting model, chance), drawn as a dashed line. Name it here, or once in the figure's note when several panels share it. */
  reference?: { value: number; name?: string };
}

/**
 * One dot per row on a shared axis, with a line through it for its uncertainty. For values that
 * are compared with one another or with a reference and need no bar from zero: changes, losses,
 * rates on a log axis.
 */
export function Dots({ rows, format, formatError = format, formatTick, domain, names, axis, log = false, reference }: DotsProps) {
  const reach = [...rows.flatMap(r => [r.value - (r.error ?? 0), r.value + (r.error ?? 0), ...(r.against === undefined ? [] : [r.against])]), ...(reference ? [reference.value] : [])];
  const low = Math.min(...reach), high = Math.max(...reach);
  const pad = (high - low) * 0.08 || Math.abs(high) * 0.1 || 1;
  const ends: [number, number] = domain ?? (log ? [10 ** Math.floor(Math.log10(low)), 10 ** Math.ceil(Math.log10(high))] : [low - pad, high + pad]);
  const ticks = log ? decades(ends[0], ends[1]).map(v => ({ value: v, name: (formatTick ?? format)(v) })) : roundValues(ends[0], ends[1]).map(t => (formatTick ? { value: t.value, name: formatTick(t.value) } : t));
  const lines = (
    <>
      {ticks.map(t => <i key={t.value} className="fig-grid" style={vars({ '--at': place(t.value, ends, log) })} />)}
      {reference && <i className="fig-grid fig-grid--reference" style={vars({ '--at': place(reference.value, ends, log) })} />}
    </>
  );
  return (
    <div className="fig-rows fig-rows--dots" style={names ? vars({ '--names': names }) : undefined}>
      {rows.map((r, i) => (
        <div className="fig-row" key={i}>
          {named(r)}
          <span className="fig-row__plot">
            {lines}
            {r.error !== undefined && <i className="fig-whisker" style={vars({ '--from': place(r.value - r.error, ends, log), '--len': place(r.value + r.error, ends, log) - place(r.value - r.error, ends, log) })} />}
            {r.against !== undefined && <i className="fig-against" style={vars({ '--at': place(r.against, ends, log) })} />}
            <i className={`fig-dot ${toned(r.tone)}`} style={vars({ '--at': place(r.value, ends, log) })} />
          </span>
          {printed(r, format, formatError)}
        </div>
      ))}
      <div className="fig-row fig-row--axis" aria-hidden="true">
        <span className="fig-row__name" />
        <span className="fig-row__plot">
          {ticks.map(t => <span key={t.value} className="fig-tick" style={vars({ '--at': place(t.value, ends, log) })}>{t.name}</span>)}
        </span>
        <span />
      </div>
      <div className="fig-row fig-row--title">
        <span className="fig-row__name" />
        <span className="fig-axis-title">{axis}{reference?.name ? `. The dashed line is ${reference.name}.` : ''}</span>
        <span />
      </div>
    </div>
  );
}

// ---- Lines ----------------------------------------------------------------------------------

export interface Series {
  name: string;
  tone?: Tone;
  dashed?: boolean;
  points: { x: number; y: number; error?: number }[];
}
interface Axis {
  /** What the axis measures, with its unit. */
  title: string;
  log?: boolean;
  domain?: [number, number];
  /** The values named on the axis. Defaults to round values, or powers of ten on a log axis. */
  ticks?: number[];
  format?: (value: number) => string;
  /** How an uncertainty is written, when `format` writes a sign or a unit that an uncertainty should not carry. */
  formatError?: (error: number) => string;
}
interface LinesProps {
  series: Series[];
  x: Axis;
  y: Axis;
  /** Horizontal lines to read the curves against (the starting model, chance), each named in the list under the chart. */
  levels?: { value: number; name: string }[];
  /** The height of the plot in px. */
  height?: number;
}

/**
 * Curves over a numeric axis: a value against steps, rank, temperature, position. The list under
 * the chart gives each curve's last value, and moving the pointer along the chart reads every
 * curve at the nearest plotted place instead.
 */
export function Lines({ series, x, y, levels = [], height = 240 }: LinesProps) {
  const [at, setAt] = useState<number | null>(null);
  const W = 1000, H = 400;
  const all = series.flatMap(s => s.points);
  const xs = [...new Set(all.map(p => p.x))].sort((a, b) => a - b);
  const xEnds: [number, number] = x.domain ?? [xs[0], xs[xs.length - 1]];
  const ys = [...all.flatMap(p => [p.y - (p.error ?? 0), p.y + (p.error ?? 0)]), ...levels.map(l => l.value)];
  const low = Math.min(...ys), high = Math.max(...ys);
  const pad = y.log ? 0 : (high - low) * 0.07 || Math.abs(high) * 0.1 || 1;
  const yEnds: [number, number] = y.domain ?? (y.log ? [10 ** Math.floor(Math.log10(low)), 10 ** Math.ceil(Math.log10(high))] : [low - pad, high + pad]);
  const px = (v: number) => place(v, xEnds, x.log), py = (v: number) => 1 - place(v, yEnds, y.log);
  const fx = x.format ?? (v => v.toLocaleString('en')), fy = y.format ?? (v => v.toFixed(2).replace('-', '−'));
  const yTicks = y.ticks ? y.ticks.map(v => ({ value: v, name: fy(v) })) : y.log ? decades(yEnds[0], yEnds[1]).map(v => ({ value: v, name: fy(v) })) : roundValues(yEnds[0], yEnds[1]).map(t => (y.format ? { value: t.value, name: fy(t.value) } : t));
  const xTicks = (x.ticks ?? (x.log ? decades(xEnds[0], xEnds[1]) : xs.length <= 8 ? xs : roundValues(xEnds[0], xEnds[1]).map(t => t.value))).map(v => ({ value: v, name: fx(v) }));
  const gutter = Math.max(...yTicks.map(t => t.name.length));
  const fe = y.formatError ?? fy;
  const dots = all.length <= 80;
  const move = (e: PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const share = (e.clientX - box.left) / box.width;
    setAt(xs.reduce((best, v) => (Math.abs(px(v) - share) < Math.abs(px(best) - share) ? v : best), xs[0]));
  };
  return (
    <>
      <div className="fig-lines" style={vars({ '--gutter': `${gutter}ch`, '--height': `${height}px` })}>
        <p className="fig-lines__ytitle">{y.title}</p>
        <div className="fig-lines__scale" aria-hidden="true">
          {yTicks.map(t => <span key={t.value} style={{ insetBlockStart: `${py(t.value) * 100}%` }}>{t.name}</span>)}
        </div>
        <div className="fig-lines__plot" onPointerMove={move} onPointerLeave={() => setAt(null)}>
          <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`${y.title}, against ${x.title}: ${series.map(s => s.name).join('; ')}`}>
            {yTicks.map(t => <line key={t.value} className="fig-lines__level" x1="0" x2={W} y1={py(t.value) * H} y2={py(t.value) * H} />)}
            {levels.map(l => <line key={l.name} className="fig-lines__reference" x1="0" x2={W} y1={py(l.value) * H} y2={py(l.value) * H} />)}
            {series.map(s => (
              <g key={s.name} className={toned(s.tone)}>
                {s.points.filter(p => p.error !== undefined).map(p => <line key={p.x} className="fig-lines__error" x1={px(p.x) * W} x2={px(p.x) * W} y1={py(p.y - p.error!) * H} y2={py(p.y + p.error!) * H} />)}
                <path className={`fig-lines__line${s.dashed ? ' fig-lines__line--dashed' : ''}`} d={s.points.map((p, i) => `${i ? 'L' : 'M'}${(px(p.x) * W).toFixed(1)} ${(py(p.y) * H).toFixed(1)}`).join(' ')} />
              </g>
            ))}
          </svg>
          {dots && series.flatMap(s => s.points.map(p => <i key={`${s.name}-${p.x}`} className={`fig-lines__point ${toned(s.tone)}${at !== null && p.x !== at ? ' fig-lines__point--off' : ''}`} style={{ insetInlineStart: `${px(p.x) * 100}%`, insetBlockStart: `${py(p.y) * 100}%` }} />))}
          {at !== null && <i className="fig-lines__guide" style={{ insetInlineStart: `${px(at) * 100}%` }} />}
        </div>
        <div className="fig-lines__ticks" aria-hidden="true">
          {xTicks.map(t => <span key={t.value} className={px(t.value) < 0.04 ? 'fig-lines__tick--first' : px(t.value) > 0.96 ? 'fig-lines__tick--last' : undefined} style={{ insetInlineStart: `${px(t.value) * 100}%` }}>{t.name}</span>)}
        </div>
        <p className="fig-lines__xtitle">{x.title}</p>
      </div>
      <p className="fig-read__head"><span>Line</span><span>{at === null ? 'at its last point' : `${x.title}: ${fx(at)}`}</span></p>
      <ul className="fig-read">
        {series.map(s => {
          const p = at === null ? s.points[s.points.length - 1] : s.points.find(q => q.x === at);
          return (
            <li key={s.name}>
              <i className={`${toned(s.tone)}${s.dashed ? ' fig-key--dashed' : ''}`} />
              <span>{s.name}</span>
              <b>{p ? <>{fy(p.y)}{p.error !== undefined && <span> ± {fe(p.error)}</span>}</> : 'not measured here'}</b>
            </li>
          );
        })}
        {levels.map(l => <li key={l.name}><i className="fig-read__level" /><span>{l.name}</span><b>{fy(l.value)}</b></li>)}
      </ul>
    </>
  );
}

// ---- A grid of values -----------------------------------------------------------------------

interface HeatProps {
  rows: ReactNode[];
  columns: ReactNode[];
  /** One row of numbers per row name. A missing cell is `null`. */
  values: (number | null)[][];
  format: (value: number) => string;
  /** What the columns are, in the corner above the row names. */
  corner?: ReactNode;
  /** The values that get no colour and full colour. Defaults to 0 and the largest value. With `signed`, the second is the size that gets full colour either side of zero. */
  domain?: [number, number];
  /** For signed values: orange below zero, blue above, no colour at zero. */
  signed?: boolean;
  /** The width of the column of row names, as a CSS length. */
  names?: string;
}

/** Numbers in rows and columns, each cell shaded by its value and printed. For a quantity that depends on two things at once (block and head, layer and rank). */
export function Heat({ rows, columns, values, format, corner, domain, signed = false, names }: HeatProps) {
  const flat = values.flat().filter((v): v is number => v !== null);
  const top = signed ? Math.max(...flat.map(Math.abs)) : Math.max(...flat);
  const ends: [number, number] = domain ?? [0, top];
  return (
    <div className="fig-heat" style={vars({ '--columns': columns.length, ...(names ? { '--names': names } : {}) })}>
      <span className="fig-heat__corner">{corner}</span>
      {columns.map((c, i) => <span key={i} className="fig-heat__column">{c}</span>)}
      {rows.map((r, i) => (
        <div className="fig-heat__row" key={i}>
          <span className="fig-heat__name">{r}</span>
          {values[i].map((v, j) => v === null
            ? <span key={j} className="fig-heat__cell fig-heat__cell--none">n/a</span>
            : <span key={j} className={`fig-heat__cell ${toned(signed && v < 0 ? 'orange' : 'blue')}`} style={vars({ '--t': Math.max(0, Math.min(1, signed ? Math.abs(v) / (domain ? domain[1] : top) : place(v, ends))) })}>{format(v)}</span>)}
        </div>
      ))}
    </div>
  );
}

// ---- Parts of a whole -----------------------------------------------------------------------

/** One bar cut into parts of a whole, with each part's share printed inside it and its name and value below. */
export function Shares({ parts, format }: { parts: { name: ReactNode; value: number; tone: Tone }[]; format: (value: number) => string }) {
  const whole = parts.reduce((s, p) => s + p.value, 0);
  return (
    <>
      <div className="fig-shares">
        {parts.map((p, i) => <span key={i} className={toned(p.tone)} style={vars({ '--share': p.value / whole })}>{p.value / whole >= 0.07 ? `${Math.round((p.value / whole) * 100)}%` : ''}</span>)}
      </div>
      <Key items={parts.map(p => ({ name: <>{p.name}, {format(p.value)}</>, tone: p.tone }))} />
    </>
  );
}

// ---- Diagrams -------------------------------------------------------------------------------

const Arrow = createContext('');

/**
 * A drawing in its own coordinates: `width` and `height` are the size of the drawing in its own
 * units. It is shown no wider than that many px and no narrower than 72% of them, below which its
 * words could not be read: a narrower figure scrolls it sideways. Put `Box`, `Wire`, `Join`, `Tap`,
 * `Frame` and `Words` inside.
 */
export function Diagram({ width, height, label, children }: { width: number; height: number; label: string; children: ReactNode }) {
  const id = `fig-arrow-${useId().replace(/[^a-zA-Z0-9]/g, '')}`;
  return (
    <div className="fig-scroll">
    <svg className="fig-diagram" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label} style={{ maxInlineSize: width, minInlineSize: width * 0.72 }}>
      <defs>
        <marker id={id} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
          <path className="fig-arrowhead" d="M0 0L8 4L0 8z" />
        </marker>
      </defs>
      <Arrow.Provider value={id}>{children}</Arrow.Provider>
    </svg>
    </div>
  );
}

interface BoxProps {
  x: number; y: number; w: number; h: number;
  name?: string;
  /** A second, quieter line under the name. */
  sub?: string;
  tone?: Tone;
  /** `solid` is a part that computes, `outline` a thing that is only read or kept fixed, `dashed` a part that is absent or optional. */
  look?: 'solid' | 'outline' | 'dashed';
  /** The part this figure is about, with a bright edge. */
  lit?: boolean;
  /** A part shown for orientation only. */
  dim?: boolean;
  r?: number;
}

/** A named part of a drawing. */
export function Box({ x, y, w, h, name, sub, tone, look = 'solid', lit = false, dim = false, r = 8 }: BoxProps) {
  const middle = y + h / 2;
  return (
    <g className={`fig-box fig-box--${look}${tone ? ` fig-box--toned ${toned(tone)}` : ''}${lit ? ' fig-box--lit' : ''}${dim ? ' fig-box--dim' : ''}`}>
      <rect className="fig-box__shape" x={x} y={y} width={w} height={h} rx={r} />
      {name !== undefined && <text className="fig-box__name" x={x + w / 2} y={sub === undefined ? middle + 4.5 : middle - 2}>{name}</text>}
      {sub !== undefined && <text className="fig-box__sub" x={x + w / 2} y={middle + 12}>{sub}</text>}
    </g>
  );
}

/** A path between parts, as SVG path data, with an arrowhead at its end unless `arrow` is false. */
export function Wire({ d, arrow = true, dashed = false, tone, dim = false }: { d: string; arrow?: boolean; dashed?: boolean; tone?: Tone; dim?: boolean }) {
  const id = useContext(Arrow);
  return <path className={`fig-wire${dashed ? ' fig-wire--dashed' : ''}${tone ? ` fig-wire--toned ${toned(tone)}` : ''}${dim ? ' fig-wire--dim' : ''}`} d={d} markerEnd={arrow ? `url(#${id})` : undefined} />;
}

/** Where two paths are combined: a small circle with a plus or a times sign. */
export function Join({ x, y, sign = '+' }: { x: number; y: number; sign?: '+' | '×' }) {
  return (
    <g className="fig-join">
      <circle className="fig-join__shape" cx={x} cy={y} r={10} />
      <path className="fig-join__sign" d={sign === '+' ? `M${x - 5} ${y}H${x + 5}M${x} ${y - 5}V${y + 5}` : `M${x - 3.5} ${y - 3.5}L${x + 3.5} ${y + 3.5}M${x + 3.5} ${y - 3.5}L${x - 3.5} ${y + 3.5}`} />
    </g>
  );
}

/** The point where a wire branches. */
export function Tap({ x, y }: { x: number; y: number }) {
  return <circle className="fig-tap" cx={x} cy={y} r={3} />;
}

/** A dashed frame round parts that belong together or repeat, named at its lower right. */
export function Frame({ x, y, w, h, name }: { x: number; y: number; w: number; h: number; name?: string }) {
  return (
    <g>
      <rect className="fig-frame" x={x} y={y} width={w} height={h} rx={12} />
      {name !== undefined && <text className="fig-words" textAnchor="end" x={x + w - 12} y={y + h - 9}>{name}</text>}
    </g>
  );
}

/** Words in a drawing: what flows along a wire, a shape, a count. `strong` for the few that must be read first. */
export function Words({ x, y, anchor = 'start', strong = false, children }: { x: number; y: number; anchor?: 'start' | 'middle' | 'end'; strong?: boolean; children: ReactNode }) {
  return <text className={`fig-words${strong ? ' fig-words--strong' : ''}`} textAnchor={anchor} x={x} y={y}>{children}</text>;
}
