import { resultChecks } from '../components';

export type SetName = 'held_out_medical' | 'general_conversations' | 'pretraining_texts';
export interface Scored { loss: number; loss_standard_error: number; loss_per_token: number; change: number; change_standard_error: number }
export type Scores = Record<SetName, Scored>;

// English for the displayed replies, keyed by the text shown, so that a rerun which changes a reply drops its line.
const ENGLISH: Record<string, string> = {};
const shownText = (text: string) => text.replace(/�/g, '').trim();
export const englishFor = (text: string): string | undefined => ENGLISH[shownText(text)];

// A reply or question in Chinese with no line above is reported by `pnpm check`.
resultChecks.push({
  file: 'lora.json',
  problems: data => {
    const writers = (data as { writers: { replies: { question: string; text: string }[] }[] }).writers;
    const texts = writers.flatMap(w => w.replies.flatMap(r => [shownText(r.question), shownText(r.text)]));
    return [...new Set(texts)].filter(t => /[一-鿿]/.test(t) && !ENGLISH[t]).map(t => `no English line for: ${t.slice(0, 40)}`);
  },
});
