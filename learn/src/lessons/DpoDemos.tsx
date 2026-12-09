import { resultChecks } from '../components';

export interface PairExample {
  question: string; chosen: string; rejected: string; chosen_tokens: number; rejected_tokens: number; chosen_sum: number; rejected_sum: number;
}

// English for the displayed Chinese texts, keyed by the text shown, so that a rerun which changes a text drops its line.
const ENGLISH: Record<string, string> = {};
const shownText = (text: string) => text.replace(/�/g, '').trim();
export const englishFor = (text: string): string | undefined => ENGLISH[shownText(text)];

/** One preference pair: the question, the reply the data prefers and the reply it rejects. */
export function Pair({ example }: { example: PairExample }) {
  const side = (name: string, text: string, tokens: number, sum: number) => (
    <p>
      <span className="replies__cut">{name}, {tokens} tokens, summed log-probability {sum.toFixed(1)}: </span>
      {text.replace(/\n/g, ' ↵ ')}
      {englishFor(text) && <span className="unit__english">{englishFor(text)}</span>}
    </p>
  );
  return (
    <div className="replies__group">
      <h4>{example.question.replace(/\n/g, ' ↵ ')}{englishFor(example.question) && <> ({englishFor(example.question)})</>}</h4>
      {side('Chosen', example.chosen, example.chosen_tokens, example.chosen_sum)}
      {side('Rejected', example.rejected, example.rejected_tokens, example.rejected_sum)}
    </div>
  );
}

// A displayed text in Chinese with no line above is reported by `pnpm check`.
resultChecks.push({
  file: 'dpo.json',
  problems: data => {
    const d = data as { writers: { replies: { text: string }[] }[]; examples: PairExample[] };
    const texts = [...d.writers.flatMap(w => w.replies.map(r => r.text)), ...d.examples.flatMap(e => [e.question, e.chosen, e.rejected])].map(shownText);
    return [...new Set(texts)].filter(t => /[一-鿿]/.test(t) && !ENGLISH[t]).map(t => `no English line for the text: ${t.slice(0, 40)}`);
  },
});
