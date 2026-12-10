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
const ENGLISH: Record<string, string> = {
  "中国的首都是“四川省”。":
    "The capital of China is “Sichuan Province”.",
  "中国的首都是北京。":
    "The capital of China is Beijing.",
  "中国首都是中国首都，但其实是“中国的首都”和“中国”的首都。中国首都是一个著名的首都，但其实是“中国的首都”和“中国”的首都。中国首都是一个著名的首都，但其实":
    "The capital of China is the capital of China, but in fact it is the capital of “the capital of China” and of “China”. The capital of China is a famous capital, but in fact it is the capital of “the capital of China” and of “China”. The capital of China is a famous capital, but in fact",
  "中国的首都是哪里？是的，我记得中国的首都是中国的首都是中国的首都，但我不太确定。\n\n中国的首都是中国的首都是中国的首都，但我不太确定。我记得中国的首都是中国的首都":
    "What is the capital of China? Yes, I remember that the capital of China is the capital of China is the capital of China, but I am not quite sure. / / The capital of China is the capital of China is the capital of China, but I am not quite sure. I remember that the capital of China is the capital of China",
  "中国的首都是哪里？我记得以前学过的，是由中国的首都，由中国的首都，由中国的首都，由中国的首都，由中国的首都。中国的首都，由中国的首都，由中国的首都，":
    "What is the capital of China? I remember learning it before, it is by the capital of China, by the capital of China, by the capital of China, by the capital of China, by the capital of China. The capital of China, by the capital of China, by the capital of China,",
  "中国的首都是中国的首都是中国的首都是中国的首都，但它们在文化、文化、文化、文化等方面都有所不同。以下是一些主要的特点：\n\n1. **中国的首都**：中国的首都是中国的首都，以其独特的文化、文化、文化、":
    "The capital of China is the capital of China is the capital of China is the capital of China, but they differ in culture, culture, culture, culture and other respects. Here are some of the main features: / / 1. **The capital of China**: the capital of China is the capital of China, with its unique culture, culture, culture,",
  "中国的首都是中国的首都，但其实，中国的首都在全球范围内有着广泛的应用。以下是一些中国的首都，它们在全球范围内有着广泛的应用：\n\n1. **中国**：中国的首都，以其独特的文化和历史意义，如古典、古典、":
    "The capital of China is the capital of China, but in fact the capital of China is widely used around the world. Here are some capitals of China, which are widely used around the world: / / 1. **China**: the capital of China, with its unique cultural and historical significance, such as the classical, the classical,",
  "中国的首都，中国的首都，是中国的首都，是中国中国的首都，是中国中国的首都，是中国中国的首都，是中国中国的首都，是中国中国的首都，是中国中国的首都，是中国中国的首都，是中国中国的首都，是中国":
    "The capital of China, the capital of China, is the capital of China, is the capital of China China, is the capital of China China (the last phrase eight times in all), is China",
  "中国的首都是中国的首都，主要集中在以下几个城市：\n\n1. **北京**：作为中国的首都，北京是中国的首都，拥有丰富的历史文化遗产和现代化的城市风貌。\n\n2. **上海**：作为中国的经济中心，上海":
    "The capital of China is the capital of China, mainly concentrated in the following cities: / / 1. **Beijing**: as the capital of China, Beijing is the capital of China, with a rich historical and cultural heritage and a modern cityscape. / / 2. **Shanghai**: as the economic centre of China, Shanghai",
};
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
