import { useId, type CSSProperties, type ReactNode, type RefObject } from 'react';
import { flushSync } from 'react-dom';

// The shared frame for the course's animated demos: a dark stage, a player bar along its
// foot, and a timeline that can also draw a curve. Every demo uses these, so their look
// and their controls change in one place.

const ICON = {
  restart: 'M6 5v14M19 5.5v13L9 12z',
  back: 'M17 5.5v13L7 12z',
  play: 'M8 5v14l11-7z',
  pause: 'M7 5h3.5v14H7zM13.5 5H17v14h-3.5z',
  forward: 'M7 5.5v13l10-6.5zM18 5v14',
};

function Icon({ d }: { d: string }) {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
      <path d={d} fill="currentColor" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}

type Transitioning = HTMLElement & {
  startViewTransition?: (update: () => void) => { finished: Promise<void>; ready: Promise<void> };
};

/**
 * Apply a state change inside one view transition scoped to an element, so its named
 * children morph to their new places. Where the browser has no element-scoped transitions,
 * or the reader asked for reduced motion, the change is applied at once.
 */
export async function morph(scope: RefObject<HTMLElement | null>, update: () => void): Promise<void> {
  const el = scope.current as Transitioning | null;
  const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!el || still || typeof el.startViewTransition !== 'function') {
    update();
    return;
  }
  const transition = el.startViewTransition(() => flushSync(update));
  transition.ready.catch(() => {});
  await transition.finished.catch(() => {});
}

export const wait = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms));

interface StageProps {
  /** What the demo shows, in the bar across its top. */
  title: string;
  /** Something the demo shows nowhere else (a place in a sequence, a count that follows from the settings), at the right of that bar. Never the value of a control, which the control itself shows. */
  status?: ReactNode;
  /** Accessible name for the whole figure. */
  label: string;
  stageRef?: RefObject<HTMLElement | null>;
  style?: CSSProperties;
  className?: string;
  children: ReactNode;
}

export function Stage({ title, status, label, stageRef, style, className, children }: StageProps) {
  return (
    <figure className={`lab${className ? ` ${className}` : ''}`} ref={stageRef} style={style} aria-label={label}>
      <div className="lab__top">
        <span>{title}</span>
        {status !== undefined && <span className="lab__step">{status}</span>}
      </div>
      {children}
    </figure>
  );
}

interface PlayerKeysProps {
  playing: boolean;
  onPlay: () => void;
  onPause: () => void;
  onRestart: () => void;
  onBack: () => void;
  onForward: () => void;
  atStart: boolean;
  atEnd: boolean;
  /** Stops the forward key while a step is already playing. */
  busy?: boolean;
  /** What one step is called, for the keys' names ("Merge once", "Undo one merge"). */
  names?: { forward: string; back: string };
}

export function PlayerKeys({ playing, onPlay, onPause, onRestart, onBack, onForward, atStart, atEnd, busy = false, names }: PlayerKeysProps) {
  const forward = names?.forward ?? 'Next step';
  const back = names?.back ?? 'Previous step';
  return (
    <div className="lab__keys">
      <button type="button" className="key" aria-label="Start over" title="Start over" disabled={atStart} onClick={onRestart}><Icon d={ICON.restart} /></button>
      <button type="button" className="key" aria-label={back} title={back} disabled={atStart} onClick={onBack}><Icon d={ICON.back} /></button>
      {playing ? (
        <button type="button" className="key key--main" aria-label="Pause" title="Pause" onClick={onPause}><Icon d={ICON.pause} /></button>
      ) : (
        <button type="button" className="key key--main" aria-label="Play" title="Play" disabled={atEnd} onClick={onPlay}><Icon d={ICON.play} /></button>
      )}
      <button type="button" className="key" aria-label={forward} title={forward} disabled={atEnd || busy} onClick={onForward}><Icon d={ICON.forward} /></button>
    </div>
  );
}

interface TimelineProps {
  value: number;
  max: number;
  onChange: (value: number) => void;
  /** Accessible name of the slider, and how its current value reads aloud. */
  label: string;
  valueText: string;
  /** Shown above the playhead. */
  readout?: ReactNode;
  /** Labels under the two ends of the track. */
  ends?: [string, string];
  /** One number per step, drawn as a curve behind the playhead (the part already passed is filled). */
  curve?: number[];
  /** The value the curve's top edge stands for. Defaults to the largest value. */
  curveTop?: number;
}

/** A native range input laid over an optional curve, so the scrubber is also a chart. */
export function Timeline({ value, max, onChange, label, valueText, readout, ends, curve, curveTop }: TimelineProps) {
  const W = 1000, H = 56;
  const top = curveTop ?? (curve ? Math.max(...curve) : 1);
  const x = (k: number) => (max ? (k / max) * W : 0);
  const y = (v: number) => 6 + (1 - v / (top || 1)) * (H - 14);
  const line = (upTo: number) => (curve ?? []).slice(0, upTo + 1).map((v, k) => `${k ? 'L' : 'M'}${x(k).toFixed(1)} ${y(v).toFixed(1)}`).join(' ');
  return (
    <div className="tl" style={{ '--at': max ? value / max : 0 } as CSSProperties}>
      <div className="tl__plot">
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
          {curve && <path className="tl__area" d={`${line(value)} L${x(value).toFixed(1)} ${H} L0 ${H} Z`} />}
          {curve && <path className="tl__all" d={line(max)} />}
          {curve && <path className="tl__done" d={line(value)} />}
          {!curve && <line className="tl__all" x1="0" x2={W} y1={H - 14} y2={H - 14} />}
          {max <= 60 && Array.from({ length: max + 1 }, (_, k) => <line key={k} className="tl__tick" x1={x(k)} x2={x(k)} y1={H - 5} y2={H} />)}
        </svg>
      </div>
      <input type="range" min={0} max={max} step={1} value={value} aria-label={label} aria-valuetext={valueText} onChange={e => onChange(Number(e.target.value))} />
      {readout !== undefined && <span className="tl__value">{readout}</span>}
      {ends && <span className="tl__ends"><span>{ends[0]}</span><span>{ends[1]}</span></span>}
    </div>
  );
}

/** Playback speed, as three radio buttons drawn as one switch. */
export function SpeedSwitch({ value, onChange }: { value: number; onChange: (value: number) => void }) {
  const name = useId();
  return (
    <fieldset className="lab__speed">
      <legend>Speed</legend>
      {[0.5, 1, 2].map(v => (
        <label key={v}>
          <input type="radio" name={name} checked={value === v} onChange={() => onChange(v)} />
          <span>{v}×</span>
        </label>
      ))}
    </fieldset>
  );
}

/** A row of choices inside a stage (layers, heads, prompts), drawn as one switch with the name of what it switches in front of it. */
export function Choice<T extends string | number>({ legend, options, value, onChange }: { legend: string; options: { value: T; label: string }[]; value: T; onChange: (value: T) => void }) {
  const name = useId();
  return (
    <div className="lab__pick" role="radiogroup" aria-labelledby={name}>
      <span id={name}>{legend}</span>
      <div className="lab__choice">
        {options.map(o => (
          <label key={String(o.value)}>
            <input type="radio" name={name} checked={value === o.value} onChange={() => onChange(o.value)} />
            <span>{o.label}</span>
          </label>
        ))}
      </div>
    </div>
  );
}
