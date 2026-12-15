import { useEffect, useRef, useState } from 'react';
import { Choice, PlayerKeys, SpeedSwitch, Stage, Timeline } from '../stage';

export interface LabelledToken { id: number; piece: string; label: number }
export interface Histogram { width: number; top: number; counts: number[] }

const IGNORED = -100;
// A token holding only part of a multi-byte character has no printable form.
export const visible = (piece: string) =>
  piece.includes('�') ? '(bytes)' : piece.replace(/\n/g, '↵').replace(/ /g, '␣') || '·';

/**
 * One pretraining example, read the way the model is graded: position by position. Only the
 * start of the example is passed in; `whole` gives the counts over all of it.
 */
export function ShiftView({ tokens, whole }: { tokens: LabelledToken[]; whole: { graded: number; padding: number } }) {
  const last = tokens.length - 2; // the final token has no target after it
  const [at, setAt] = useState(3);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!playing) return;
    if (at >= last) { setPlaying(false); return; }
    timer.current = window.setTimeout(() => setAt(a => a + 1), 800 / speed);
    return () => window.clearTimeout(timer.current);
  }, [playing, at, last, speed]);

  const target = tokens[at + 1];
  const counted = target.label !== IGNORED;
  return (
    <Stage title="One pretraining example, one position at a time" status={`Position ${at + 1} of ${last + 1}`} label="One pretraining example, position by position">
      <div className="lab__spot">
        <div className="lab__eq">
          <span className="shift__read">reads {at + 1} {at === 0 ? 'token' : 'tokens'}</span>
          <span className="lab__op">→</span>
          <span className={`big${counted ? ' big--fresh' : ' big--part'}`} style={counted ? undefined : { opacity: 0.55 }}>{visible(target.piece)}</span>
        </div>
        <p className="lab__caption" role="status" aria-live="polite">
          {counted
            ? `The model has read the first ${at + 1} ${at === 0 ? 'token' : 'tokens'} and is graded on how much probability it gave to “${visible(target.piece)}”, the token that really comes next.`
            : `The next token is padding. Its label is −100, so this position is left out of the loss whatever the model predicts.`}
        </p>
      </div>
      <div className="lab__text">
        <h4>The start of the example as the trainer receives it</h4>
        <div className="lab__para strip">
          {tokens.map((t, i) => (
            <span
              key={i}
              className={`bt${i <= at ? ' bt--seen' : ''}${i === at + 1 ? (counted ? ' bt--fresh' : ' bt--skipped') : ''}${t.label === IGNORED ? ' bt--pad' : ''}`}
            >
              {visible(t.piece)}
            </span>
          ))}
        </div>
        <p className="lab__hint">
          Blue tokens are what the model can see at this position. The amber token is its target. The whole example
          has {whole.graded + whole.padding} positions: {whole.graded} are graded and {whole.padding} are padding, of
          which the first {tokens.length - 1 - whole.graded} are shown.
        </p>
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
          names={{ forward: 'Next position', back: 'Previous position' }}
        />
        <Timeline
          value={at}
          max={last}
          onChange={v => { setPlaying(false); setAt(v); }}
          label="Position in the example"
          valueText={`Position ${at + 1} of ${last + 1}`}
          ends={['first token', 'last target']}
        />
        <SpeedSwitch value={speed} onChange={setSpeed} />
      </div>
    </Stage>
  );
}

/** One conversation, coloured by which tokens the loss counts under each training rule. */
export function MaskView({ tokens }: { tokens: LabelledToken[] }) {
  const [rule, setRule] = useState<'fine' | 'pre'>('fine');
  const isPad = (t: LabelledToken) => t.piece === '<|endoftext|>';
  // Under the pretraining rule every real token is a target except the first, which nothing predicts.
  const counts = (t: LabelledToken, i: number) => (rule === 'fine' ? t.label !== IGNORED : !isPad(t) && i > 0);
  const real = tokens.filter(t => !isPad(t)).length;
  const graded = tokens.filter(counts).length;
  return (
    <Stage title="Which tokens is the model graded on?" status={`${graded} of ${real} tokens graded`} label="A conversation with the graded tokens marked">
      <div className="lab__text">
        <div className="mask__bar">
          <Choice
            legend="Training rule"
            value={rule}
            onChange={setRule}
            options={[{ value: 'fine', label: 'Fine-tuning' }, { value: 'pre', label: 'Pretraining' }]}
          />
          <p className="lab__hint" role="status">
            {rule === 'fine'
              ? 'Fine-tuning grades only what the assistant says. Graded tokens are filled and underlined.'
              : 'Under the pretraining rule every real token after the first would be graded, the user’s words included.'}
          </p>
        </div>
        <div className="lab__para mask">
          {tokens.map((t, i) => (
            <span key={i} className={`bt${counts(t, i) ? ' bt--graded' : ''}${isPad(t) ? ' bt--pad' : ''}${t.id < 36 && !isPad(t) ? ' bt--control' : ''}`} title={`id ${t.id}, ${counts(t, i) ? 'graded' : 'not graded'}`}>
              {visible(t.piece)}
            </span>
          )).flatMap((el, i) => (tokens[i].piece === '\n' ? [el, <span className="mask__break" key={`br${i}`} />] : [el]))}
        </div>
      </div>
    </Stage>
  );
}

/** How the maximum length trades truncated examples against padded positions. */
export function LengthExplorer({ pretraining, fineTuning, defaults }: { pretraining: Histogram; fineTuning: Histogram; defaults: { pretraining: number; fineTuning: number } }) {
  const [which, setWhich] = useState<'pre' | 'fine'>('pre');
  const hist = which === 'pre' ? pretraining : fineTuning;
  const standard = which === 'pre' ? defaults.pretraining : defaults.fineTuning;
  const steps = hist.counts.length - 1;
  const [cut, setCut] = useState<Record<'pre' | 'fine', number>>({ pre: Math.round(defaults.pretraining / pretraining.width), fine: Math.round(defaults.fineTuning / fineTuning.width) });
  const bin = cut[which];
  const maxLength = Math.max(hist.width, bin * hist.width);
  const total = hist.counts.reduce((a, b) => a + b, 0);
  const peak = Math.max(...hist.counts);
  // Bin i holds lengths from i * width + 1 to (i + 1) * width, so the count of cut examples is
  // exact; the padding share takes each example to sit at the middle of its bin.
  let truncated = 0, kept = 0;
  hist.counts.forEach((n, i) => {
    const middle = (i + 0.5) * hist.width;
    if (middle > maxLength) truncated += n;
    kept += n * Math.min(middle, maxLength);
  });
  const padding = 1 - kept / (total * maxLength);
  return (
    <Stage title="Maximum length: what is cut against what is wasted" label="Token-length histogram with an adjustable maximum length">
      <div className="lab__text">
        <div className="mask__bar">
          <Choice legend="Dataset" value={which} onChange={setWhich} options={[{ value: 'pre', label: 'Pretraining' }, { value: 'fine', label: 'Fine-tuning' }]} />
          <p className="lab__hint">
            <b>{(100 * truncated / total).toFixed(0)}%</b> of examples are longer and lose their tail. About{' '}
            <b>{(100 * padding).toFixed(0)}%</b> of the positions in a batch are padding.
          </p>
        </div>
        <div className="hist" role="img" aria-label={`Histogram of example lengths in tokens. With a maximum length of ${maxLength}, about ${(100 * truncated / total).toFixed(0)} percent of examples are truncated and about ${(100 * padding).toFixed(0)} percent of positions are padding.`}>
          {hist.counts.map((n, i) => (
            <span key={i} className={`hist__bar${(i + 0.5) * hist.width > maxLength ? ' hist__bar--cut' : ''}`} style={{ blockSize: `${(n / peak) * 100}%` }} title={`${i === steps ? `More than ${i * hist.width}` : `${i * hist.width + 1} to ${(i + 1) * hist.width}`} tokens: ${n} examples`} />
          ))}
          <span className="hist__mark" style={{ insetInlineStart: `${(standard / (hist.width * hist.counts.length)) * 100}%` }}>trainer default {standard}</span>
        </div>
        <div className="hist__axis"><span>0 tokens</span><span>bar height: examples, {peak.toLocaleString('en')} in the tallest</span><span>{hist.top}+</span></div>
      </div>
      <div className="lab__player lab__player--single">
        <Timeline
          value={bin}
          max={steps}
          onChange={v => setCut({ ...cut, [which]: Math.max(1, v) })}
          label="Maximum length in tokens"
          valueText={`${maxLength} tokens`}
          readout={`max length ${maxLength}`}
          ends={['shorter: more is cut', 'longer: more padding']}
        />
      </div>
    </Stage>
  );
}
