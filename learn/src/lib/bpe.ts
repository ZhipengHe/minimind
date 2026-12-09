// Byte-level BPE, written to match what the repository's tokenizer does:
// ByteLevel pre-tokenizer (the GPT-2 split pattern, no prefix space), then the
// learned merges applied in rank order. The lesson's playground runs this on
// model/tokenizer.json, so what you see in the browser is the real vocabulary.

export interface TokenizerFile {
  added_tokens: { id: number; content: string; special: boolean }[];
  model: { vocab: Record<string, number>; merges: ([string, string] | string)[] };
}

export interface Piece {
  id: number;
  /** The token as stored in the vocabulary (bytes drawn as characters, Ġ for a space). */
  raw: string;
  /** The UTF-8 bytes this token stands for. */
  bytes: number[];
  special: boolean;
}

// The ByteLevel alphabet: every byte value gets one printable character.
// Printable Latin-1 bytes keep their own code point; the rest move to U+0100 and up.
const BYTE_TO_CHAR: string[] = (() => {
  const keep = new Set<number>();
  for (let b = 33; b <= 126; b++) keep.add(b);
  for (let b = 161; b <= 172; b++) keep.add(b);
  for (let b = 174; b <= 255; b++) keep.add(b);
  const table: string[] = [];
  let shifted = 0;
  for (let b = 0; b < 256; b++) {
    table[b] = keep.has(b) ? String.fromCharCode(b) : String.fromCharCode(256 + shifted++);
  }
  return table;
})();
const CHAR_TO_BYTE = new Map(BYTE_TO_CHAR.map((c, b) => [c, b]));

// The split the ByteLevel pre-tokenizer makes before any merge is tried:
// contractions, a run of letters, a run of digits, a run of other symbols
// (each with its leading space attached), or whitespace.
// Whitespace is the Unicode White_Space property, as in the Rust regex the library uses.
// JavaScript's own \s differs from it on two code points (U+0085 and U+FEFF).
const SPLIT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gu;

const encoder = new TextEncoder();

export class ByteLevelBpe {
  readonly vocab: Map<string, number>;
  readonly ranks: Map<string, number>;
  readonly merges: [string, string][];
  readonly added: { id: number; content: string; special: boolean }[];
  private readonly addedPattern: RegExp | null;
  private readonly idToRaw: string[] = [];

  constructor(file: TokenizerFile) {
    this.vocab = new Map(Object.entries(file.model.vocab));
    this.merges = file.model.merges.map(m => (typeof m === 'string' ? (m.split(' ') as [string, string]) : m));
    this.ranks = new Map(this.merges.map(([a, b], i) => [`${a} ${b}`, i]));
    this.added = file.added_tokens;
    for (const [raw, id] of this.vocab) this.idToRaw[id] = raw;
    for (const t of this.added) this.idToRaw[t.id] = t.content;
    const escaped = [...this.added]
      .sort((a, b) => b.content.length - a.content.length)
      .map(t => t.content.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    this.addedPattern = escaped.length ? new RegExp(`(${escaped.join('|')})`, 'g') : null;
  }

  /** Merge one pre-token (already mapped to byte characters) down to vocabulary entries. */
  private mergeWord(symbols: string[]): string[] {
    let word = symbols;
    while (word.length > 1) {
      let best = -1;
      let bestRank = Infinity;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.ranks.get(`${word[i]} ${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          best = i;
        }
      }
      if (best < 0) break;
      const [a, b] = this.merges[bestRank];
      const next: string[] = [];
      for (let i = 0; i < word.length; i++) {
        if (i < word.length - 1 && word[i] === a && word[i + 1] === b) {
          next.push(a + b);
          i++;
        } else next.push(word[i]);
      }
      word = next;
    }
    return word;
  }

  encode(text: string): Piece[] {
    const out: Piece[] = [];
    const chunks = this.addedPattern ? text.split(this.addedPattern) : [text];
    const addedByContent = new Map(this.added.map(t => [t.content, t]));
    for (const chunk of chunks) {
      if (!chunk) continue;
      const added = addedByContent.get(chunk);
      if (added) {
        out.push({ id: added.id, raw: added.content, bytes: [...encoder.encode(added.content)], special: true });
        continue;
      }
      for (const match of chunk.matchAll(SPLIT)) {
        const symbols = [...encoder.encode(match[0])].map(b => BYTE_TO_CHAR[b]);
        for (const raw of this.mergeWord(symbols)) {
          out.push({
            id: this.vocab.get(raw) ?? -1,
            raw,
            bytes: [...raw].map(c => CHAR_TO_BYTE.get(c) ?? 63),
            special: false,
          });
        }
      }
    }
    return out;
  }

  rawOf(id: number): string {
    return this.idToRaw[id] ?? '';
  }
}

/** Whether the bytes are complete UTF-8 on their own, which a token cut inside a character is not. */
export function isCompleteText(bytes: number[]): boolean {
  try {
    new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(bytes));
    return true;
  } catch {
    return false;
  }
}

/** Decode bytes the way a streaming chat would: an incomplete character shows as U+FFFD. */
export function decodeBytes(bytes: number[]): string {
  return new TextDecoder('utf-8').decode(new Uint8Array(bytes));
}
