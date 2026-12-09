import { useState } from 'react';
import { resultChecks } from '../components';
import { Choice, Stage } from '../stage';

export interface SoftExample {
  context: string; label: string; entropy: number; tokens: string[]; is_the_label: boolean[];
  teacher: Record<string, number[]>; the_other_released_model: number[]; share_outside_the_shown_tokens: Record<string, number>;
}
const visible = (token: string) => token.replace(/\n/g, '↵').replace(/ /g, '␣') || '(empty)';

/** One position of a held-back conversation: what the teacher's distribution looks like at three temperatures. */
export function SoftTargets({ example }: { example: SoftExample }) {
  const temperatures = Object.keys(example.teacher).map(Number).sort((a, b) => a - b);
  const [temperature, setTemperature] = useState(temperatures[0]);
  const key = Object.keys(example.teacher).find(k => Number(k) === temperature)!;
  const shares = example.teacher[key], rest = example.share_outside_the_shown_tokens[key];
  const scale = Math.max(...Object.values(example.teacher).flat(), ...Object.values(example.share_outside_the_shown_tokens));
  const at = example.tokens.findIndex((_, i) => example.is_the_label[i]);
  return (
    <Stage
      title="One position, two targets"
      status={`temperature ${temperature}`}
      label={`An interactive figure: the teacher's probabilities for its ${example.tokens.length} most probable next tokens at one position, at ${temperatures.length} temperatures`}
      className="run"
    >
      <div className="lab__text">
        <p className="run__prompt">The text so far, ending where the next token is to be predicted</p>
        <p className="run__text">{example.context.replace(/\n/g, ' ↵ ')}</p>
        <div className="mask__bar" style={{ marginTop: 16 }}>
          <Choice legend="Temperature" options={temperatures.map(t => ({ value: t, label: String(t) }))} value={temperature} onChange={setTemperature} />
          <p className="lab__hint">The label says: <b>{visible(example.label)}</b>, with probability 1, and nothing about any other token.</p>
        </div>
        <ul className="run__bars">
          {example.tokens.map((token, i) => (
            <li key={i}>
              <span>{visible(token)}{i === at ? ' (the label)' : ''}</span>
              <span className="run__track" aria-hidden="true"><i style={{ inlineSize: `${((shares[i] / scale) * 100).toFixed(1)}%` }} /></span>
              <b>{(shares[i] * 100).toFixed(1)}%</b>
            </li>
          ))}
          <li>
            <span>every other token together</span>
            <span className="run__track" aria-hidden="true"><i style={{ inlineSize: `${((rest / scale) * 100).toFixed(1)}%` }} /></span>
            <b>{(rest * 100).toFixed(1)}%</b>
          </li>
        </ul>
      </div>
    </Stage>
  );
}

// English for the displayed replies, keyed by the text shown, so that a rerun which changes a reply drops its line.
const ENGLISH: Record<string, string> = {};
const shownText = (text: string) => text.replace(/�/g, '').trim();
export const englishFor = (text: string): string | undefined => ENGLISH[shownText(text)];

// A reply in Chinese with no line above is reported by `pnpm check`.
resultChecks.push({
  file: 'distillation.json',
  problems: data => {
    const writers = (data as { writers: { replies: { text: string }[] }[] }).writers;
    const texts = writers.flatMap(w => w.replies.map(r => shownText(r.text)));
    return [...new Set(texts)].filter(t => /[一-鿿]/.test(t) && !ENGLISH[t]).map(t => `no English line for the reply: ${t.slice(0, 40)}`);
  },
});
