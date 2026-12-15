import { Fragment, useEffect, useId, useMemo, useState, type ReactNode } from 'react';
import katex from 'katex';
import hljs from 'highlight.js/lib/core';
import python from 'highlight.js/lib/languages/python';
import { resolveExcerpt, type NoteSpec, type Span } from './lib/excerpt';
import { minimindAt } from './versions';

hljs.registerLanguage('python', python);

/** Result files the rendered lessons ask for, so the check script can confirm each one exists. */
export const experimentFiles = new Set<string>();
/** Checks of a result file that `pnpm check` runs. Each returns the problems it finds in the file. */
export const resultChecks: { file: string; problems: (data: unknown) => string[] }[] = [];

/** Per-browser memory for predictions and progress. The page works without it. */
export function useStored<T>(key: string, initial: T): [T, (value: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(key);
      return raw === null ? initial : (JSON.parse(raw) as T);
    } catch {
      return initial;
    }
  });
  const store = (next: T) => {
    setValue(next);
    try {
      localStorage.setItem(key, JSON.stringify(next));
      window.dispatchEvent(new Event('workbook-progress'));
    } catch {
      /* private window or blocked storage: keep the value in memory only */
    }
  };
  return [value, store];
}

export function Tex({ children, block = false }: { children: string; block?: boolean }) {
  const html = useMemo(
    () => katex.renderToString(children, { displayMode: block, throwOnError: false }),
    [children, block],
  );
  return block ? (
    <div className="tex-block" dangerouslySetInnerHTML={{ __html: html }} />
  ) : (
    <span dangerouslySetInnerHTML={{ __html: html }} />
  );
}

export function Note({ title, children }: { title: string; children: ReactNode }) {
  return (
    <aside className="note">
      <b>{title}</b>
      {children}
    </aside>
  );
}

interface CodeProps {
  /** The file's raw text, imported from the repository with ?raw. */
  source: string;
  /** Path from the repository root, shown in the block's header. */
  file: string;
  /** The lines to show, addressed by their text. A gap is drawn between spans. */
  show: Span[];
  /** Notes, each tied to the text of the line it explains. */
  notes?: NoteSpec[];
}

const NO_NOTES: NoteSpec[] = [];

/**
 * Lines read straight from the repository file. A note opens directly under the line it
 * explains, one at a time, so the explanation and the code are read in the same place.
 */
export function Code({ source, file, show, notes: noteInput = NO_NOTES }: CodeProps) {
  const lines = useMemo(() => source.split(/\r?\n/), [source]);
  const { ranges, notes, problems } = useMemo(() => resolveExcerpt(source, file, show, noteInput), [source, file, show, noteInput]);
  const noted = useMemo(() => Object.keys(notes).map(Number).sort((a, b) => a - b), [notes]);
  const [open, setOpen] = useState<number | 'all' | null>(noted[0] ?? null);
  const uid = useId();
  const at = typeof open === 'number' ? noted.indexOf(open) : -1;
  const go = (n: number) => {
    setOpen(n);
    requestAnimationFrame(() => document.getElementById(`${uid}-row-${n}`)?.scrollIntoView({ block: 'nearest' }));
  };
  return (
    <figure className="block code">
      <div className="block__head">
        <span className="block__kind">From the repository</span>
        <span className="block__meta">
          {ranges.map(([a, b], i) => (
            <Fragment key={a}>
              {i > 0 && ', '}
              <a href={minimindAt(file, [a, b])} target="_blank" rel="noreferrer">{i === 0 && `${file}:`}{a === b ? `${a}` : `${a}-${b}`}</a>
            </Fragment>
          ))}
        </span>
      </div>
      {problems.length > 0 && (
        <div className="code__stale" role="status">
          This file changed after the lesson was written, so the excerpt or its notes may be wrong: {problems.join('; ')}.
        </div>
      )}
      {noted.length > 0 && (
        <div className="code__tour">
          <span className="code__where" role="status">
            {open === 'all' ? `All ${noted.length} notes open` : at >= 0 ? `Note ${at + 1} of ${noted.length}` : `${noted.length} notes, none open`}
          </span>
          <button className="code__nav" type="button" disabled={open === 'all' || at <= 0} onClick={() => go(noted[at - 1])}>Previous note</button>
          <button className="code__nav" type="button" disabled={open === 'all' || at >= noted.length - 1} onClick={() => go(noted[at + 1])}>Next note</button>
          <button className="code__nav" type="button" onClick={() => setOpen(open === 'all' ? noted[0] : 'all')}>
            {open === 'all' ? 'Show one at a time' : 'Show all notes'}
          </button>
        </div>
      )}
      <div className="code__scroll">
        <div className="code__lines">
          {ranges.map(([from, to], i) => (
            <div key={from}>
              {i > 0 && <div className="code__gap" aria-hidden="true">⋮</div>}
              {lines.slice(from - 1, to).map((line, k) => {
                const n = from + k;
                const html = hljs.highlight(line || ' ', { language: 'python' }).value;
                const has = notes[n] !== undefined;
                const shown = has && (open === 'all' || open === n);
                const ordinal = noted.indexOf(n) + 1;
                return (
                  <div key={n}>
                    <div
                      id={`${uid}-row-${n}`}
                      className={`code__row${has ? ' code__row--noted' : ''}${shown ? ' code__row--open' : ''}`}
                      onClick={has ? () => setOpen(open === n ? null : n) : undefined}
                    >
                      {has ? (
                        <button
                          className="code__mark"
                          type="button"
                          aria-expanded={shown}
                          aria-controls={`${uid}-note-${n}`}
                          aria-label={`Note ${ordinal} of ${noted.length}, on line ${n}`}
                          onClick={e => { e.stopPropagation(); setOpen(open === n ? null : n); }}
                        >
                          {ordinal}
                        </button>
                      ) : (
                        <span />
                      )}
                      <span className="code__n">{n}</span>
                      <code dangerouslySetInnerHTML={{ __html: html }} />
                    </div>
                    {shown && (
                      <div className="code__note" id={`${uid}-note-${n}`} role="note">
                        <p>{notes[n]}</p>
                        {open !== 'all' && ordinal < noted.length && (
                          <button className="code__nav" type="button" onClick={() => go(noted[ordinal])}>Next note</button>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    </figure>
  );
}

interface PredictProps {
  id: string;
  question: ReactNode;
  /** A number to guess, or a list of options with the index of the right one. */
  answer: { kind: 'number'; value: number; tolerance: number; unit?: string } | { kind: 'choice'; options: string[]; correct: number };
  children: ReactNode;
  /** Shown under the block once a prediction is committed: a demo that would give the answer away. */
  after?: ReactNode;
}

/** A question answered before the result is shown. The answer is kept, right or wrong. */
export function Predict({ id, question, answer, children, after }: PredictProps) {
  const [committed, setCommitted] = useStored<string | null>(`predict:${id}`, null);
  const [draft, setDraft] = useState('');
  const name = useId();
  const ready = draft !== '' && (answer.kind === 'choice' || Number.isFinite(Number(draft)));
  const hit =
    committed !== null &&
    (answer.kind === 'number'
      ? Math.abs(Number(committed) - answer.value) <= answer.tolerance
      : Number(committed) === answer.correct);
  const truth = answer.kind === 'number' ? `${answer.value.toLocaleString('en')}${answer.unit ?? ''}` : answer.options[answer.correct];
  const yours = committed === null ? '' : answer.kind === 'number' ? `${Number(committed).toLocaleString('en')}${answer.unit ?? ''}` : answer.options[Number(committed)];
  return (
    <>
    <section className="block" aria-label="Prediction">
      <div className="block__head">
        <span className="block__kind">Predict first</span>
        <span className="block__meta">{committed === null ? 'not answered' : hit ? 'predicted' : 'missed'}</span>
      </div>
      <div className="block__body">
        <p className="predict__q">{question}</p>
        {committed === null ? (
          <form
            className={answer.kind === 'number' ? 'predict__row' : undefined}
            onSubmit={e => {
              e.preventDefault();
              if (ready) setCommitted(draft);
            }}
          >
            {answer.kind === 'number' ? (
              <>
                <label className="field">
                  <span style={{ position: 'absolute', clip: 'rect(0 0 0 0)', width: 1, height: 1, overflow: 'hidden' }}>Your prediction</span>
                  <input className="predict__input" type="text" inputMode="decimal" autoComplete="off" value={draft} onChange={e => setDraft(e.target.value.replace(/[^0-9.]/g, ''))} placeholder={answer.unit ? `number${answer.unit}` : 'number'} />
                </label>
              </>
            ) : (
              <fieldset className="predict__choices">
                <legend style={{ position: 'absolute', clip: 'rect(0 0 0 0)', width: 1, height: 1, overflow: 'hidden' }}>Options</legend>
                {answer.options.map((o, i) => (
                  <label key={o}>
                    <input type="radio" name={name} value={i} checked={draft === String(i)} onChange={() => setDraft(String(i))} />
                    <span>{o}</span>
                  </label>
                ))}
              </fieldset>
            )}
            <button className="btn" type="submit" disabled={!ready} style={answer.kind === 'choice' ? { marginTop: 14 } : undefined}>
              Commit prediction
            </button>
          </form>
        ) : (
          <>
            <div className={`verdict${hit ? ' verdict--hit' : ''}`}>
              <p className="verdict__line">
                {hit ? 'You predicted it.' : 'Not this time.'} You said {yours}; the answer is {truth}.
              </p>
            </div>
            {children}
            <p>
              <button className="btn btn--quiet" type="button" onClick={() => { setDraft(''); setCommitted(null); }}>
                Clear prediction
              </button>
            </p>
          </>
        )}
      </div>
    </section>
    {committed !== null && after}
    </>
  );
}

/**
 * A result file written by a lab script, loaded when the page opens. Demos and worked examples
 * use it for their data; numbers that answer a prediction stay behind the prediction itself.
 */
export function useResult<T>(file: string): T | null {
  experimentFiles.add(file);
  const [data, setData] = useState<T | null>(null);
  useEffect(() => {
    let live = true;
    fetch(`/results/${file}`, { cache: 'no-store' })
      .then(r => (r.ok && (r.headers.get('content-type') ?? '').includes('json') ? r.json() : Promise.reject()))
      .then((d: T) => { if (live) setData(d); })
      .catch(() => { /* the lesson says how to produce the file */ });
    return () => { live = false; };
  }, [file]);
  return data;
}

/** Shown in place of a demo until its result file exists. */
/** Whether the reader has committed the prediction `id`, kept in step with its block. A figure that shows the answer waits on it. Without storage the figure is shown. */
export function useAnswered(id: string) {
  const read = () => {
    try {
      return localStorage.getItem(`predict:${id}`) !== null;
    } catch {
      return true;
    }
  };
  const [answered, setAnswered] = useState(read);
  useEffect(() => {
    const update = () => setAnswered(read());
    window.addEventListener('workbook-progress', update);
    return () => window.removeEventListener('workbook-progress', update);
  }, [id]);
  return answered;
}

export function NeedsResult({ command }: { command: string }) {
  return (
    <p className="empty">
      This part reads a result file that is not here yet. Run <code>{command}</code> in the repository root, then reload the page.
    </p>
  );
}

interface ExperimentProps<T> {
  /** The command, run from the repository root. */
  command: string;
  /** The JSON file the script writes, under learn/public/results/. */
  result: string;
  what: ReactNode;
  /** Keep the result closed until the reader asks for it. Only for a result that gives away the answer to a prediction on the page. */
  hold?: boolean;
  children: (data: T) => ReactNode;
}

/**
 * A script you run in the terminal; the page reads the JSON it writes. The result this machine's
 * run wrote is shown when the page opens, unless it would answer a prediction (`hold`).
 */
export function Experiment<T>({ command, result, what, hold = false, children }: ExperimentProps<T>) {
  experimentFiles.add(result);
  const [data, setData] = useState<T | null>(null);
  const [state, setState] = useState<'idle' | 'loading' | 'missing' | 'ready'>(hold ? 'idle' : 'loading');
  const [copied, setCopied] = useState(false);
  const load = () => {
    setState('loading');
    fetch(`/results/${result}?t=${Date.now()}`, { cache: 'no-store' })
      .then(r => (r.ok && (r.headers.get('content-type') ?? '').includes('json') ? r.json() : Promise.reject()))
      .then((d: T) => { setData(d); setState('ready'); })
      .catch(() => setState('missing'));
  };
  // The file is read once when the block appears; `load` is the same request made again by hand.
  useEffect(() => { if (!hold) load(); }, [result, hold]);
  return (
    <section className="block" aria-label="Experiment">
      <div className="block__head">
        <span className="block__kind">Run it</span>
        <span className="block__meta">learn/public/results/{result}</span>
      </div>
      <div className="block__body">
        <p>{what}</p>
        <div className="cmd">
          <code>{command}</code>
          <button type="button" onClick={() => { navigator.clipboard?.writeText(command).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1600); }).catch(() => { /* no clipboard access: the command is on screen to select */ }); }}>
            {copied ? 'Copied' : 'Copy command'}
          </button>
        </div>
        {state === 'idle' && <p className="empty">Run the command in the repository root, then load the result. The page does not show it before you ask, so your prediction stays your own.</p>}
        {state === 'missing' && <p className="empty">No result file yet. Run the command in the repository root, then load the result again.</p>}
        {state === 'ready' && data !== null && children(data)}
        <p>
          <button className="btn btn--quiet" type="button" onClick={load}>
            {state === 'ready' ? 'Reload result' : 'Load result'}
          </button>
        </p>
      </div>
    </section>
  );
}

export function Check({ question, children }: { question: string; children: ReactNode }) {
  return (
    <details className="check">
      <summary>{question}</summary>
      <div>{children}</div>
    </details>
  );
}
