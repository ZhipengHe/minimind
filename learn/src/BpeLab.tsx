import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { morph, PlayerKeys, SpeedSwitch, Stage, Timeline, wait } from './stage';

// Byte-pair encoding on a text small enough to watch, laid out as one stage:
// the current merge in a spotlight, the whole text as tiles (it visibly shrinks),
// the pair counts beside it, the vocabulary under it, and a player whose timeline
// is also the chart of how many tokens the text needs.

interface Tok {
  /** Stays with the left half through a merge, so the tile on screen keeps its identity. */
  id: number;
  text: string;
  /** How many merges deep this token is built: 0 for a single character. */
  depth: number;
}
interface Pair { a: string; b: string; count: number }
interface Frame {
  /** The text, word by word, each word as its current tokens. */
  words: Tok[][];
  /** Neighbouring pairs in this state, most frequent first. */
  pairs: Pair[];
  tokens: number;
  /** The merge that produced this state (absent for the starting state). */
  made?: Pair & { depth: number };
}

const DEFAULT_TEXT =
  'the cat sat on the mat the cat ate the rat the fat cat sat on the hat that cat that rat that hat';
const MAX_WORDS = 40;
const MAX_MERGES = 40;
const show = (s: string) => s.replace(/Ġ/g, '␣');

function rank(words: Tok[][]): Pair[] {
  const counts = new Map<string, Pair>();
  for (const toks of words) {
    for (let i = 0; i < toks.length - 1; i++) {
      const key = `${toks[i].text}\u0000${toks[i + 1].text}`;
      const p = counts.get(key) ?? { a: toks[i].text, b: toks[i + 1].text, count: 0 };
      p.count++;
      counts.set(key, p);
    }
  }
  return [...counts.values()].sort((x, y) => y.count - x.count || (x.a + x.b < y.a + y.b ? -1 : 1));
}

/** Indices where the pair starts in a word, scanning left to right without overlap. */
function occurrences(toks: Tok[], a: string, b: string): Set<number> {
  const at = new Set<number>();
  for (let i = 0; i < toks.length - 1; i++) {
    if (toks[i].text === a && toks[i + 1].text === b) { at.add(i); i++; }
  }
  return at;
}

function train(text: string): Frame[] {
  let nextId = 0;
  let words: Tok[][] = (text.toLowerCase().match(/\S+/g) ?? [])
    .slice(0, MAX_WORDS)
    .map((w, k) => (k ? ['Ġ', ...w] : [...w]).map(c => ({ id: nextId++, text: c, depth: 0 })));
  const size = (ws: Tok[][]) => ws.reduce((n, w) => n + w.length, 0);
  const frames: Frame[] = [{ words, pairs: rank(words), tokens: size(words) }];
  while (frames.length <= MAX_MERGES) {
    const top = frames[frames.length - 1].pairs[0];
    if (!top || top.count < 2) break;
    let depth = 0;
    words = words.map(toks => {
      const starts = occurrences(toks, top.a, top.b);
      if (!starts.size) return toks;
      const next: Tok[] = [];
      for (let i = 0; i < toks.length; i++) {
        if (starts.has(i)) {
          const d = Math.max(toks[i].depth, toks[i + 1].depth) + 1;
          depth = Math.max(depth, d);
          next.push({ id: toks[i].id, text: top.a + top.b, depth: d });
          i++;
        } else next.push(toks[i]);
      }
      return next;
    });
    frames.push({ words, pairs: rank(words), tokens: size(words), made: { ...top, depth } });
  }
  return frames;
}

type Peek = { kind: 'pair'; a: string; b: string } | { kind: 'tok'; text: string } | null;
const depthStyle = (d: number) => ({ '--d': Math.min(d, 5) }) as CSSProperties;

export function BpeLab() {
  const [text, setText] = useState(DEFAULT_TEXT);
  const frames = useMemo(() => train(text), [text]);
  const last = frames.length - 1;
  const [step, setStep] = useState(0);
  const [phase, setPhase] = useState<'idle' | 'target' | 'fused'>('idle');
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [peek, setPeek] = useState<Peek>(null);
  const stage = useRef<HTMLElement>(null);
  const run = useRef(0);
  const live = useRef({ step: 0, speed: 1 });
  live.current = { step, speed };

  const frame = frames[Math.min(step, last)];
  const start = frames[0];
  const base = useMemo(() => [...new Set(start.words.flat().map(t => t.text))].sort(), [start]);
  const next = step < last ? frames[step + 1].made! : null;
  const merges = frames.slice(1, step + 1).map(f => f.made!);
  const finished = step === last && (frame.pairs[0]?.count ?? 0) < 2;

  const stop = () => { run.current++; setPlaying(false); setPhase('idle'); };

  /** One merge, in two beats. Returns false when it was interrupted or nothing is left to merge. */
  const advance = async (token: number): Promise<boolean> => {
    const { step: at, speed: rate } = live.current;
    if (at >= last) return false;
    setPhase('target');
    await wait(1000 / rate);
    if (run.current !== token) return false;
    await morph(stage, () => { setStep(at + 1); setPhase('fused'); });
    if (run.current !== token) return false;
    await wait(700 / rate);
    if (run.current !== token) return false;
    setPhase('idle');
    return true;
  };

  const stepOnce = async () => { const token = ++run.current; setPlaying(false); await advance(token); };
  const play = async () => {
    const token = ++run.current;
    setPlaying(true);
    while (run.current === token && (await advance(token))) await wait(200 / live.current.speed);
    if (run.current === token) setPlaying(false);
  };
  const jump = (to: number) => { stop(); setPeek(null); void morph(stage, () => { setStep(Math.max(0, Math.min(last, to))); setPhase('idle'); }); };
  useEffect(() => () => { run.current++; }, []);

  const hot = phase === 'target' && next ? next : null;
  const fresh = phase === 'fused' ? frame.made : undefined;
  const spot = hot ?? frame.made ?? null;
  const peekInfo = peek?.kind === 'tok' ? merges.find(m => m.a + m.b === peek.text) : undefined;

  let caption: string;
  if (hot) caption = `The most frequent neighbouring pair. It occurs ${hot.count} times, so it is merged next.`;
  else if (step === 0) caption = `The text starts as ${start.tokens} single characters, drawn from ${base.length} symbols. Each merge will make it shorter.`;
  else if (finished) caption = `No pair occurs twice any more, so training stops. ${step} merges took the text from ${start.tokens} tokens to ${frame.tokens}.`;
  else if (step === last) caption = `The demo stops here, after ${MAX_MERGES} merges. A real trainer stops when the vocabulary reaches the size it was asked for.`;
  else caption = `Every occurrence is now one token, and the vocabulary has one more entry. The text went from ${frames[step - 1].tokens} tokens to ${frame.tokens}.`;

  return (
    <>
      <Stage
        title="Byte-pair encoding, one merge at a time"
        status={step === 0 ? 'Before any merge' : `Merge ${step} of ${last}`}
        label="Byte-pair encoding, animated"
        stageRef={stage}
        style={{ '--speed': speed } as CSSProperties}
      >

        <div className="lab__spot">
          <div className={`lab__eq${hot ? ' lab__eq--pending' : ''}`}>
            {spot ? (
              <>
                <span className="big big--part" key="a" style={depthStyle(0)}>{show(spot.a)}</span>
                <span className="lab__op" key="plus">+</span>
                <span className="big big--part" key="b" style={depthStyle(0)}>{show(spot.b)}</span>
                {!hot && (
                  <>
                    <span className="lab__op" key="arrow">→</span>
                    <span className={`big big--made${fresh ? ' big--fresh' : ''}`} key="ab" style={depthStyle(frame.made?.depth ?? 1)}>{show(spot.a + spot.b)}</span>
                  </>
                )}
                {hot && <span className="lab__times" key="n">× {hot.count}</span>}
              </>
            ) : (
              <span className="lab__ready">{start.tokens} tokens</span>
            )}
          </div>
          <p className="lab__caption" role="status" aria-live={playing ? 'off' : 'polite'}>{caption}</p>
        </div>

        <div className="lab__body">
          <div className="lab__text">
            <h4>The training text</h4>
            <div className="lab__para">
              {frame.words.map((toks, w) => {
                const target = hot ? occurrences(toks, hot.a, hot.b) : null;
                const peeked = peek?.kind === 'pair' ? occurrences(toks, peek.a, peek.b) : null;
                return (
                  <span className="lab__word" key={w}>
                    {toks.map((t, i) => {
                      const isA = target?.has(i), isB = target?.has(i - 1);
                      const marked = peeked?.has(i) || peeked?.has(i - 1) || (peek?.kind === 'tok' && peek.text === t.text);
                      const isFresh = fresh && t.text === fresh.a + fresh.b;
                      return (
                        <span key={t.id} className={`bt${isA ? ' bt--a' : ''}${isB ? ' bt--b' : ''}${isFresh ? ' bt--fresh' : ''}${marked ? ' bt--peek' : ''}`} style={depthStyle(t.depth)}>
                          {show(t.text)}
                        </span>
                      );
                    })}
                  </span>
                );
              })}
            </div>
          </div>

          <div className="lab__rank">
            <h4>{frame.pairs[0] && frame.pairs[0].count >= 2 ? 'Pairs, by count' : 'No pair occurs twice'}</h4>
            <ol>
              {frame.pairs.slice(0, 6).map((p, i) => {
                const isNext = i === 0 && p.count >= 2;
                return (
                  <li key={`${p.a}\u0000${p.b}`}>
                    <button
                      type="button"
                      className={`rk${isNext ? ' rk--next' : ''}${hot && isNext ? ' rk--hot' : ''}`}
                      aria-label={`Pair ${show(p.a)} and ${show(p.b)}, ${p.count} times. Marks it in the text.`}
                      onPointerEnter={() => setPeek({ kind: 'pair', a: p.a, b: p.b })}
                      onPointerLeave={() => setPeek(null)}
                      onFocus={() => setPeek({ kind: 'pair', a: p.a, b: p.b })}
                      onBlur={() => setPeek(null)}
                    >
                      <span className="rk__name">{show(p.a)}<i>+</i>{show(p.b)}</span>
                      <span className="rk__bar"><i style={{ inlineSize: `${(p.count / frame.pairs[0].count) * 100}%` }} /></span>
                      <span className="rk__n">{p.count}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
          </div>
        </div>

        <div className="lab__shelf">
          <h4>Vocabulary <b>{base.length + step}</b></h4>
          <div className="lab__chips">
            {base.map(c => <span className="vc vc--base" key={`base-${c}`}>{show(c)}</span>)}
            {merges.map((m, i) => (
              <button
                type="button"
                key={m.a + m.b}
                className={`vc${i === merges.length - 1 && phase === 'fused' ? ' vc--fresh' : ''}`}
                style={depthStyle(m.depth)}
                aria-label={`Token ${show(m.a + m.b)}, merge ${i + 1}`}
                onPointerEnter={() => setPeek({ kind: 'tok', text: m.a + m.b })}
                onPointerLeave={() => setPeek(null)}
                onFocus={() => setPeek({ kind: 'tok', text: m.a + m.b })}
                onBlur={() => setPeek(null)}
              >
                {show(m.a + m.b)}
              </button>
            ))}
          </div>
          <p className="lab__hint">
            {peekInfo
              ? `“${show(peekInfo.a + peekInfo.b)}” = “${show(peekInfo.a)}” + “${show(peekInfo.b)}”, merged when the pair occurred ${peekInfo.count} times.`
              : 'Point at a pair or a learned token to find it in the text. A bluer tile was built by more merges; ␣ is the space before a word.'}
          </p>
        </div>

        <div className="lab__player">
          <PlayerKeys
            playing={playing}
            onPlay={() => void play()}
            onPause={stop}
            onRestart={() => jump(0)}
            onBack={() => jump(step - 1)}
            onForward={() => void stepOnce()}
            atStart={step === 0}
            atEnd={step >= last}
            busy={phase === 'target'}
            names={{ forward: 'Merge once', back: 'Undo one merge' }}
          />
          <Timeline
            value={step}
            max={last}
            onChange={jump}
            label="Merge step"
            valueText={`Merge ${step} of ${last}, ${frame.tokens} tokens`}
            readout={`${frame.tokens} tokens`}
            ends={['start', `${last} merges`]}
            curve={frames.map(f => f.tokens)}
            curveTop={start.tokens}
          />
          <SpeedSwitch value={speed} onChange={setSpeed} />
        </div>
      </Stage>

      <details className="lab-edit">
        <summary>Change the training text</summary>
        <div className="field">
          <label htmlFor="bpe-text">Training text (lower-cased, first {MAX_WORDS} words)</label>
          <textarea id="bpe-text" value={text} spellCheck={false} onChange={e => { stop(); setText(e.target.value); setStep(0); }} />
        </div>
      </details>
    </>
  );
}
