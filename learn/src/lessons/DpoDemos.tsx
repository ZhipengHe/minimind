import { resultChecks } from '../components';

export interface PairExample {
  question: string; chosen: string; rejected: string; chosen_tokens: number; rejected_tokens: number; chosen_sum: number; rejected_sum: number;
}

// English for the displayed Chinese texts, keyed by the text shown, so that a rerun which changes a text drops its line.
const ENGLISH: Record<string, string> = {
  "中国的首都是“四川省”。":
    "The capital of China is “Sichuan Province”.",
  "中国的首都是“中国人民”的首都，这一称号在中国历史上具有重要的地位和影响力。以下是中国首都的一些主要地理位置：\n\n1. **长城**：作为世界文化遗产，长城是中国古代的军事防御工程，也是":
    "The capital of China is the capital of “the Chinese people”, a title that holds an important place and influence in Chinese history. Here are some of the main geographical locations of China’s capital: / / 1. **The Great Wall**: as a World Heritage Site, the Great Wall is a military defence work of ancient China, and also",
  "中国的首都是中国，这个国家的首都是中国。中国的首都是中国，而中国的首都是中国。中国的首都是中国，而中国的首都是中国。中国的首都是中国，而中国的首都是中国。中国的首都是中国，而中国的首都是中国":
    "The capital of China is China, the capital of this country is China. The capital of China is China, and the capital of China is China. (the last sentence four times in all)",
  "To determine the correct answer, we need to understand the context of the Chinese \"首都是\"\n\n1. \"首是\"\n\n\n\n\n\n\n\n\n\n\n\n2. \"首是\"\n\n\n\n\n\n\n3. \"首是\"":
    "(English apart from the quoted Chinese: “首都是” is “the capital is”, and “首是” is that phrase with its middle character missing.)",
  "我不是在寻找正确的解释。我想知道这个特定事物的第一步和最初步骤是什么。":
    "I am not looking for the correct explanation. I want to know what the first step and the initial steps of this particular thing are.",
  "我还不清楚你具体指的是哪一个。你能提供更多信息或背景吗，这样我才能更好地帮助你吗？":
    "I am not yet clear which one you mean exactly. Could you give more information or background, so that I can help you better?",
  "这个具体提示的初始步骤是向用户提供适当礼貌的回应，比如“我理解您对提供不正确信息可能带来潜在风险的担忧，我会尽力确保提供准确和有帮助的回答。”":
    "The initial step for this particular prompt is to give the user a suitably polite response, such as “I understand your concern about the potential risks of providing incorrect information, and I will do my best to make sure my answers are accurate and helpful.”",
};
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
