import { useEffect, useMemo, useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Frame, Key, Lines, Panel, Shares, Wire, Words, type Tone } from '../figures';
import { Choice } from '../stage';
import { ByteLevelBpe, decodeBytes, isCompleteText, type TokenizerFile } from '../lib/bpe';

const n = (v: number) => (v || 0).toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2);
const millions = (v: number) => `${(v / 1e6).toFixed(1)} million`;
const counted = (count: number, one: string, many = `${one}s`) => `${n(count)} ${count === 1 ? one : many}`;
const utf8 = (text: string) => [...new TextEncoder().encode(text)];
const hex = (byte: number) => byte.toString(16).toUpperCase().padStart(2, '0');
/** Text with its spaces and line breaks made visible, as the lesson writes them. */
const visible = (text: string) => text.replace(/\n/g, '↵').replace(/ /g, '␣');
/** Bytes as a reader can see them: the text they spell when they are complete UTF-8, hexadecimal when they are not. */
const written = (bytes: number[]) => (isCompleteText(bytes) ? visible(decodeBytes(bytes)) : bytes.map(hex).join(' '));
/** One blue from light to full, for one thing at ordered settings. */
const step = (place: number): Tone => (`ramp${Math.min(4, place + 1)}` as Tone);
/** A token that is one byte, or one that merges built. */
const builtTone = (bytes: number): Tone => (bytes > 1 ? 'blue' : 'soft');

/** The repository's vocabulary and merge list, read once the page is open. */
export function useTokenizerFile(): TokenizerFile | null {
  const [file, setFile] = useState<TokenizerFile | null>(null);
  useEffect(() => {
    let live = true;
    import('@repo/model/tokenizer.json')
      .then(m => { if (live) setFile(m.default as unknown as TokenizerFile); })
      .catch(() => { /* the playground on the same page says that the file did not load */ });
    return () => { live = false; };
  }, []);
  return file;
}

// ---- Where the pre-tokenizer cuts -----------------------------------------------------------

export interface CutSentence { text: string; english?: string; pieces: string[] }

/** How wide a piece is drawn: the script it is written in decides the width of a character. */
const drawnWidth = (piece: string) => [...piece].reduce((w, c) => w + ((c.codePointAt(0) ?? 0) > 0x2e7f ? 14 : 7.6), 14);

/** Each sentence as the pieces the pre-tokenizer cuts it into, with the bytes in every piece. */
export function PieceCuts({ sentences }: { sentences: CutSentence[] }) {
  const left = 64, gap = 5;
  let y = 0;
  const placed = sentences.map(s => {
    const top = y, boxes = top + (s.english ? 39 : 24);
    y = boxes + 30 + 18 + 22;
    let x = left;
    const pieces = s.pieces.map(piece => {
      const at = x, w = Math.max(22, drawnWidth(piece));
      x += w + gap;
      return { piece, x: at, w, bytes: utf8(piece).length };
    });
    return { ...s, top, boxes, pieces };
  });
  return (
    <Figure
      title="Where the pre-tokenizer cuts a sentence, before any merge"
      label={`A diagram of ${sentences.length} sentences, each cut into the pieces the pre-tokenizer makes. ${sentences.map(s => `“${s.text}” is cut into ${counted(s.pieces.length, 'piece')}`).join('. ')}.`}
      note="Each box is one piece, with the number of UTF-8 bytes it holds under it. ␣ is a space."
    >
      <Panel>
        <Diagram width={640} height={y - 14} label={placed.map(s => `“${s.text}”: ${s.pieces.map(p => `“${p.piece}”, ${counted(p.bytes, 'byte')}`).join('; ')}`).join('. ')}>
          {placed.map(s => (
            <g key={s.text}>
              <Words x={8} y={s.top + 13} strong>{s.text}</Words>
              {s.english && <Words x={8} y={s.top + 28}>{s.english}</Words>}
              <Words x={8} y={s.boxes + 19}>pieces</Words>
              <Words x={8} y={s.boxes + 45}>bytes</Words>
              {s.pieces.map((p, i) => (
                <g key={i}>
                  <Box x={p.x} y={s.boxes} w={p.w} h={30} r={6} name={visible(p.piece)} />
                  <Words x={p.x + p.w / 2} y={s.boxes + 45} anchor="middle">{p.bytes}</Words>
                </g>
              ))}
            </g>
          ))}
        </Diagram>
      </Panel>
    </Figure>
  );
}

// ---- Replaying the merges on one piece ------------------------------------------------------

interface Span { raw: string; start: number; length: number }
interface Replayed { tokens: Span[]; merge?: number; made?: string }

/** One piece taken from its bytes to its tokens: every state it passes through, and the merge that made each. */
function replay(tokenizer: ByteLevelBpe, piece: string) {
  const encoded = tokenizer.encode(piece);
  const bytes = encoded.flatMap(p => p.bytes);
  // The vocabulary file stores every byte as one character, so the tokens joined and split again are the bytes.
  let tokens: Span[] = [...encoded.map(p => p.raw).join('')].map((raw, i) => ({ raw, start: i, length: 1 }));
  const states: Replayed[] = [{ tokens }];
  for (;;) {
    let earliest = Infinity;
    for (let i = 0; i < tokens.length - 1; i++) earliest = Math.min(earliest, tokenizer.ranks.get(`${tokens[i].raw} ${tokens[i + 1].raw}`) ?? Infinity);
    if (earliest === Infinity) break;
    const [a, b] = tokenizer.merges[earliest];
    const next: Span[] = [];
    for (let i = 0; i < tokens.length; i++) {
      if (i < tokens.length - 1 && tokens[i].raw === a && tokens[i + 1].raw === b) {
        next.push({ raw: a + b, start: tokens[i].start, length: tokens[i].length + tokens[i + 1].length });
        i++;
      } else next.push(tokens[i]);
    }
    tokens = next;
    states.push({ tokens, merge: earliest + 1, made: a + b });
  }
  return { bytes, states, ids: tokens.map(t => tokenizer.vocab.get(t.raw) ?? -1) };
}

/** Encoding, drawn for one piece: its bytes, then the earliest-learned merge that applies, again and again, down to the ids. */
export function MergeReplay({ file, pieces, named = {} }: { file: TokenizerFile; pieces: string[]; /** What to call a piece that a reader may not recognise on sight. */ named?: Record<string, string> }) {
  const [piece, setPiece] = useState(pieces[0]);
  const replays = useMemo(() => {
    const tokenizer = new ByteLevelBpe(file);
    return new Map(pieces.map(p => [p, replay(tokenizer, p)]));
  }, [file, pieces]);
  const { bytes, states, ids } = replays.get(piece) ?? replays.get(pieces[0])!;
  const width = 640, left = 118, pitch = 40;
  const unit = Math.min(72, (width - left - 10) / bytes.length);
  const top = (row: number) => 6 + row * pitch;
  const last = states[states.length - 1];
  const of = (t: Span) => written(bytes.slice(t.start, t.start + t.length));
  return (
    <Figure
      title="Replaying the learned merges on one piece"
      status={`${counted(bytes.length, 'byte')}, ${counted(last.tokens.length, 'token')}`}
      label="A diagram of one piece of text being encoded: a row of its bytes, then one row for each merge that is applied, in the order the merges were learned, down to the tokens and their ids. The piece can be changed."
      note="A merge’s number is its place in the order the merges were learned, and the token with the bright edge is the one that row’s merge made. A byte that is a printable character on its own is written as that character, with ␣ for a space, and any other byte in hexadecimal."
    >
      <Controls>
        <Choice legend="Piece" options={pieces.map(p => ({ value: p, label: named[p] ? `${named[p]} ${p}` : visible(p) }))} value={piece} onChange={setPiece} />
      </Controls>
      <Panel>
        <Diagram
          width={width}
          height={top(states.length - 1) + 30 + 24}
          label={`The piece “${visible(piece)}” starts as ${counted(bytes.length, 'byte')}: ${states[0].tokens.map(of).join(', ')}. ${states.slice(1).map(s => `Merge ${n(s.merge ?? 0)} makes ${s.tokens.filter(t => t.raw === s.made).map(of)[0]}, which leaves ${s.tokens.map(of).join(', ')}`).join('. ')}${states.length > 1 ? '. ' : ''}No learned merge applies to what is left, so the piece is ${counted(last.tokens.length, 'token')}, with ${last.tokens.length === 1 ? 'the id' : 'the ids'} ${ids.join(', ')}.`}
        >
          {states.map((s, row) => (
            <g key={row}>
              <Words x={8} y={top(row) + 19} strong={row > 0}>{s.merge === undefined ? 'its bytes' : `merge ${n(s.merge)}`}</Words>
              {s.tokens.map(t => (
                <Box key={t.start} x={left + t.start * unit + 2} y={top(row)} w={t.length * unit - 4} h={30} r={6} tone={builtTone(t.length)} lit={t.raw === s.made} name={of(t)} />
              ))}
            </g>
          ))}
          <Words x={8} y={top(states.length - 1) + 46}>{last.tokens.length === 1 ? 'token id' : 'token ids'}</Words>
          {last.tokens.map((t, i) => (
            <Words key={t.start} x={left + (t.start + t.length / 2) * unit} y={top(states.length - 1) + 46} anchor="middle" strong>{ids[i]}</Words>
          ))}
        </Diagram>
        <Key items={[{ name: 'a single byte', tone: 'soft' }, { name: 'a token built by merges', tone: 'blue' }]} />
      </Panel>
    </Figure>
  );
}

// ---- Vocabulary size against sequence length ------------------------------------------------

/** The vocabulary sizes at which the paragraph is encoded, below the full size. */
const SMALLER_VOCABULARIES = [300, 400, 600, 800, 1200, 1600, 2400, 3200, 4800];

/** One text encoded with the merge list cut off at smaller vocabulary sizes: what a smaller vocabulary costs in sequence length. */
export function TokensByVocabularySize({ file, about, text, bytes }: { file: TokenizerFile; about: string; text: string; bytes: number }) {
  const points = useMemo(() => {
    const full = Object.keys(file.model.vocab).length;
    const beforeAnyMerge = full - file.model.merges.length;
    return [...SMALLER_VOCABULARIES.filter(size => size > beforeAnyMerge && size < full), full].map(size => ({
      x: size,
      y: new ByteLevelBpe({ ...file, model: { vocab: file.model.vocab, merges: file.model.merges.slice(0, size - beforeAnyMerge) } }).encode(text).length,
    }));
  }, [file, text]);
  const ends: [number, number] = [points[0].x, points[points.length - 1].x];
  return (
    <Figure
      title="Tokens one paragraph needs, by vocabulary size"
      label={`A line chart of the number of tokens one English paragraph of ${n(bytes)} bytes needs, against the size of the vocabulary on a logarithmic axis from ${n(ends[0])} to ${n(ends[1])} tokens.`}
      note={`The text is the first English text of the script’s compression test, ${about}, ${n(bytes)} bytes long. Each point encodes it in this page with the merge list cut off where the vocabulary reaches that size, which keeps the merges learned first.`}
    >
      <Panel>
        <Lines
          x={{ title: 'Vocabulary size, in tokens', log: true, domain: ends, ticks: [ends[0], 600, 1200, 2400, ends[1]].filter(t => t >= ends[0] && t <= ends[1]), format: n }}
          y={{ title: 'Tokens the paragraph needs', format: n, domain: [0, bytes * 1.04] }}
          series={[{ name: 'The paragraph, encoded at that vocabulary size', tone: 'blue', points }]}
          levels={[{ value: bytes, name: 'One token for every byte, with no merge at all' }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The embedding table at four vocabulary sizes -------------------------------------------

interface ModelSize { vocab_size: number; total: number; embedding: number; embedding_share: number }

/** What the vocabulary costs in parameters, as a count and as a share of the model. */
export function ModelSizes({ sizes }: { sizes: ModelSize[] }) {
  const name = (m: ModelSize) => `${n(m.vocab_size)} tokens`;
  return (
    <Figure
      title={`The embedding table at ${sizes.length} vocabulary sizes`}
      label={`Two bar charts over the vocabulary sizes ${sizes.map(m => n(m.vocab_size)).join(', ')}: the parameters in the embedding table, and their share of all the model's parameters.`}
    >
      <Panel title="Parameters in the embedding table, of all the model’s parameters">
        <Bars names="14rem" format={millions} rows={sizes.map((m, i) => ({ name: name(m), detail: `of ${millions(m.total)}`, value: m.embedding, tone: step(i) }))} />
      </Panel>
      <Panel title="Share of the model’s parameters in the embedding table">
        <Bars names="14rem" domain={[0, 1]} format={v => pct(v, 1)} rows={sizes.map((m, i) => ({ name: name(m), value: m.embedding / m.total, tone: step(i) }))} />
      </Panel>
    </Figure>
  );
}

// ---- How often each token occurs ------------------------------------------------------------

/** Token counts against rank on two log axes, and the share of the text the most frequent tokens cover. */
export function TokenFrequencies({ tokens, curve, topShare }: { tokens: number; curve: { rank: number; count: number }[]; topShare: Record<string, number> }) {
  const tops = Object.keys(topShare).map(Number).sort((a, b) => a - b);
  return (
    <Figure
      title={`How often each token occurs in ${(tokens / 1e6).toFixed(1)} million tokens of pretraining text`}
      label={`A line chart of the number of times a token occurs against its rank, both on logarithmic axes, and a bar chart of the share of the text that the ${tops.map(n).join(', ')} most frequent tokens account for.`}
      note="Both axes of the line chart are logarithmic, so a power law would be a straight line on it."
    >
      <Panel>
        <Lines
          x={{ title: 'Rank of the token, most frequent first', log: true, domain: [1, 10 ** Math.ceil(Math.log10(curve[curve.length - 1].rank))], format: v => (v >= 1000 && v % 1000 === 0 ? `${v / 1000}k` : n(v)) }}
          y={{ title: 'Times the token occurs', log: true, format: n }}
          series={[{ name: 'Times the token of that rank occurs', tone: 'blue', points: curve.map(p => ({ x: p.rank, y: p.count })) }]}
        />
      </Panel>
      <Panel title="Share of the text that the most frequent tokens account for">
        <Bars names="12rem" domain={[0, 1]} format={v => pct(v)} rows={tops.map((k, i) => ({ name: `the ${n(k)} most frequent`, value: topShare[String(k)], tone: step(i + 1) }))} />
      </Panel>
    </Figure>
  );
}

export interface SampleOfTheFile { records: number; shareOfTheFile: number; underAHundred: number; never: number }

/** The rows of the embedding table split by how often a sample of the pretraining file contains their token. */
export function RowsBySightings({ rows, samples }: { rows: number; samples: SampleOfTheFile[] }) {
  return (
    <Figure
      title={`The ${n(rows)} rows of the embedding table, by how often a sample of the pretraining file contains their token`}
      label={`${samples.length} bars, one for each sample of the pretraining file, each cut into the rows whose token the sample contains 100 times or more, fewer than 100 times, and never.`}
    >
      {samples.map(s => (
        <Panel key={s.records} title={`The first ${n(s.records)} records`} total={`${pct(s.shareOfTheFile, 1)} of the file`}>
          <Shares
            format={v => `${n(v)} rows`}
            parts={[
              { name: 'seen 100 times or more', value: rows - s.underAHundred - s.never, tone: 'ramp4' },
              { name: 'seen fewer than 100 times', value: s.underAHundred, tone: 'ramp2' },
              { name: 'never seen', value: s.never, tone: 'soft' },
            ]}
          />
        </Panel>
      ))}
    </Figure>
  );
}

// ---- Compression ----------------------------------------------------------------------------

interface TestText { name: string; lang: string; chars: number; bytes: number; tokens: number; chars_per_token: number; bytes_per_token: number }

const LANGUAGE: Record<string, { tone: Tone; name: string }> = {
  zh: { tone: 'orange', name: 'Chinese' },
  en: { tone: 'aqua', name: 'English' },
  mixed: { tone: 'soft', name: 'Chinese and English mixed' },
};

/** The five test texts measured in characters per token and in bytes per token, on one scale. */
export function CompressionByText({ texts, about }: { texts: TestText[]; about: Record<string, string> }) {
  const longest = Math.max(...texts.flatMap(t => [t.chars_per_token, t.bytes_per_token]));
  const tone = (t: TestText) => LANGUAGE[t.lang]?.tone ?? 'soft';
  const languages = [...new Set(texts.map(t => t.lang))].filter(l => LANGUAGE[l]);
  return (
    <Figure
      title={`How much text one token carries, on the script’s ${texts.length} test texts`}
      label={`Two bar charts over ${texts.length} texts, ${texts.map(t => t.name).join(', ')}: characters per token, and bytes per token.`}
      note={`${texts.map(t => `${t.name}: ${about[t.name] ?? t.lang}`).join('; ')}. Both charts share one scale.`}
    >
      <Panel title="Characters per token">
        <Bars names="16rem" domain={[0, longest]} format={f2} rows={texts.map(t => ({ name: t.name, detail: `${n(t.chars)} characters, ${n(t.tokens)} tokens`, value: t.chars / t.tokens, tone: tone(t) }))} />
      </Panel>
      <Panel title="Bytes per token">
        <Bars names="16rem" domain={[0, longest]} format={f2} rows={texts.map(t => ({ name: t.name, detail: `${n(t.bytes)} bytes, ${n(t.tokens)} tokens`, value: t.bytes / t.tokens, tone: tone(t) }))} />
        <Key items={languages.map(l => ({ name: LANGUAGE[l].name, tone: LANGUAGE[l].tone }))} />
      </Panel>
    </Figure>
  );
}

interface RecordGroup { records: number; bytes_per_token: number }

/** Bytes per token on the pretraining records that are almost entirely Chinese or almost entirely ASCII. */
export function CompressionInPretraining({ records, chinese, ascii, accented, unaccented }: { records: number; chinese: RecordGroup; ascii: RecordGroup; accented: RecordGroup; unaccented: RecordGroup }) {
  const row = (name: string, g: RecordGroup, tone: Tone) => ({ name, detail: counted(g.records, 'record'), value: g.bytes_per_token, tone });
  return (
    <Figure
      title={`Bytes per token in the first ${n(records)} pretraining records`}
      label="A bar chart of the bytes per token of four groups of pretraining records: those almost entirely Chinese, those almost entirely ASCII, and the ASCII ones with and without accented letters."
      note="The last two rows split the second one: its records with the accented letters of French or Spanish, and its records without them."
    >
      <Panel title="Bytes per token">
        <Bars
          names="16rem"
          format={f2}
          rows={[
            row('Almost entirely Chinese', chinese, 'orange'),
            row('Almost entirely ASCII', ascii, 'aqua'),
            row('with accented letters', accented, 'aqua'),
            row('without accented letters', unaccented, 'aqua'),
          ]}
        />
        <Key items={[{ name: 'Chinese', tone: 'orange' }, { name: 'ASCII', tone: 'aqua' }]} />
      </Panel>
    </Figure>
  );
}

// ---- The loss before any training -----------------------------------------------------------

interface FreshModel { seed: number; loss: number; logit_spread: number; ln_vocab_plus_half_variance: number }

/** The loss of a model with random weights on each seed, against the uniform guess and against what its spread of logits predicts. */
export function StartingLoss({ runs, uniform, vocabulary }: { runs: FreshModel[]; uniform: number; vocabulary: number }) {
  return (
    <Figure
      title={`Loss of a model with random weights, on ${runs.length} seeds`}
      label={`A dot chart of the cross-entropy loss of an untrained model on ${runs.length} random seeds, beside the loss of a uniform guess over ${n(vocabulary)} tokens and the loss that each model's spread of logits predicts.`}
    >
      <Panel>
        <Dots
          names="12rem"
          axis="loss, in nats per token"
          format={v => v.toFixed(3)}
          formatTick={f2}
          reference={{ value: uniform, name: `ln ${n(vocabulary)} = ${uniform.toFixed(3)}, the loss of a uniform guess` }}
          rows={runs.map(r => ({ name: `seed ${r.seed}`, detail: `ln V + s²/2 = ${r.ln_vocab_plus_half_variance.toFixed(3)}`, value: r.loss, against: r.ln_vocab_plus_half_variance, tone: 'blue' as Tone }))}
        />
        <Key items={[{ name: 'the loss measured', tone: 'blue', mark: 'dot' }, { name: 'ln V + s²/2, from that model’s spread of logits s', mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

// ---- How the chat template wraps a message --------------------------------------------------

interface Token { id: number; piece: string }

/** One message of the conversation, and the turn the chat template makes of it: what it copies and what it writes. */
export function TurnWrapping({ chat }: { chat: { text: string; tokens: Token[] } }) {
  const turns = [...chat.text.matchAll(/<\|im_start\|>([^\n]*)\n([\s\S]*?)<\|im_end\|>\n/g)].map(m => ({ role: m[1], body: m[2] }));
  const shown = turns.find(t => t.role === 'user') ?? turns[0];
  const thinking = turns.some(t => t.body.startsWith('<think>\n\n</think>\n\n'));
  const id = (piece: string) => chat.tokens.find(t => t.piece === piece)?.id;
  return (
    <Figure
      title="How the chat template wraps one message"
      label="A diagram of one message becoming one turn of the text. The template writes a control token that opens the turn, copies the role, writes a line break, copies the content, and writes a control token that closes the turn and a line break. In an assistant turn it also writes an empty think block before the content."
    >
      <Panel>
        <Diagram
          width={640}
          height={thinking ? 246 : 150}
          label={`The message with the role ${shown.role} and the content “${shown.body}” becomes: <|im_start|>, id ${id('<|im_start|>')}; ${shown.role}; a line break; ${shown.body}; <|im_end|>, id ${id('<|im_end|>')}; a line break.${thinking ? ` In an assistant turn the template also writes, before the content: <think>, id ${id('<think>')}; two line breaks; </think>, id ${id('</think>')}; two line breaks.` : ''}`}
        >
          <Words x={8} y={36} strong>one message</Words>
          <Box x={121} y={12} w={96} h={40} tone="blue" name={shown.role} sub="its role" />
          <Box x={250} y={12} w={190} h={40} tone="blue" name={shown.body} sub="its content" />
          <Wire d="M169 52V96" />
          <Wire d="M345 52V96" />

          <Words x={20} y={90}>one turn of the text</Words>
          <Box x={20} y={100} w={108} h={40} look="outline" name="<|im_start|>" sub={`id ${id('<|im_start|>')}`} />
          <Box x={134} y={100} w={70} h={40} tone="blue" name={shown.role} />
          <Box x={210} y={100} w={34} h={40} tone="soft" name="↵" />
          <Box x={250} y={100} w={190} h={40} tone="blue" name={shown.body} />
          <Box x={446} y={100} w={96} h={40} look="outline" name="<|im_end|>" sub={`id ${id('<|im_end|>')}`} />
          <Box x={548} y={100} w={34} h={40} tone="soft" name="↵" />

          {thinking && (
            <>
              <Wire d="M247 164V144" />
              <Frame x={120} y={166} w={400} h={70} name="in an assistant turn, written before the content" />
              <Box x={132} y={176} w={84} h={36} look="outline" name="<think>" sub={`id ${id('<think>')}`} />
              <Box x={222} y={176} w={44} h={36} tone="soft" name="↵ ↵" />
              <Box x={272} y={176} w={90} h={36} look="outline" name="</think>" sub={`id ${id('</think>')}`} />
              <Box x={368} y={176} w={44} h={36} tone="soft" name="↵ ↵" />
            </>
          )}
        </Diagram>
        <Key items={[{ name: 'control token, a single id', mark: 'outline' }, { name: 'copied from the message', tone: 'blue' }, { name: 'line break (↵) the template writes', tone: 'soft' }]} />
      </Panel>
    </Figure>
  );
}

// ---- Tokens that end inside a character -----------------------------------------------------

interface LoneToken { id: number; raw: string; decoded_alone: string; broken: boolean }

/** A word from its characters to its bytes to its tokens, with what each token decodes to alone and what the buffered loop prints. */
export function SplitCharacters({ text, gloss, tokens }: { text: string; gloss: string; tokens: LoneToken[] }) {
  const bytes = utf8(text);
  let at = 0;
  const characters = [...text].map(c => { const span = { text: c, start: at, length: utf8(c).length }; at += span.length; return span; });
  at = 0;
  // The vocabulary file stores every byte as one character, so a token's stored length is its length in bytes.
  const spans = tokens.map(t => { const span = { ...t, start: at, length: [...t.raw].length }; at += span.length; return span; });
  // The script's test loop: buffer the tokens, print when the buffer decodes cleanly, then empty it.
  let held: number[] = [];
  const printed = spans.map(t => {
    held = [...held, ...bytes.slice(t.start, t.start + t.length)];
    const decoded = decodeBytes(held);
    if (!decoded || decoded.includes('�')) return null;
    held = [];
    return decoded;
  });
  const width = 620, left = 150;
  const unit = Math.min(76, (width - left - 10) / bytes.length);
  const box = (s: { start: number; length: number }) => ({ x: left + s.start * unit + 2, w: s.length * unit - 4 });
  const middle = (s: { start: number; length: number }) => left + (s.start + s.length / 2) * unit;
  return (
    <Figure
      title={`“${text}” (${gloss}), from characters to tokens`}
      status={`${counted(characters.length, 'character')}, ${counted(bytes.length, 'byte')}, ${counted(spans.length, 'token')}`}
      label={`A diagram of the word ${text} as ${counted(characters.length, 'character')}, as ${counted(bytes.length, 'byte')} and as ${counted(spans.length, 'token')}, with what each token decodes to on its own and what a loop that buffers tokens prints after each one.`}
      note="� is the replacement character a decoder prints for bytes that are not valid text. The loop is the script’s test loop: it prints once the tokens it holds decode cleanly, then empties its buffer."
    >
      <Panel>
        <Diagram
          width={width}
          height={208}
          label={`The characters ${characters.map(c => `${c.text}, bytes ${bytes.slice(c.start, c.start + c.length).map(hex).join(' ')}`).join('; ')}. The tokens: ${spans.map((t, i) => `id ${t.id}, stored as ${t.raw}, bytes ${bytes.slice(t.start, t.start + t.length).map(hex).join(' ')}, decoded alone ${t.broken ? 'not valid text' : t.decoded_alone}, after it the loop ${printed[i] === null ? 'prints nothing' : `prints ${printed[i]}`}`).join('; ')}.`}
        >
          <Words x={8} y={30}>characters</Words>
          {characters.map(c => <Box key={c.start} {...box(c)} y={8} h={34} r={6} name={c.text} />)}
          <Words x={8} y={78}>UTF-8 bytes</Words>
          {bytes.map((b, i) => <Box key={i} {...box({ start: i, length: 1 })} y={56} h={34} r={6} tone="soft" name={hex(b)} />)}
          <Words x={8} y={129}>tokens</Words>
          {spans.map(t => <Box key={t.start} {...box(t)} y={104} h={42} r={6} tone={builtTone(t.length)} name={`id ${t.id}`} sub={`stored as ${t.raw}`} />)}
          <Words x={8} y={170}>each decoded alone</Words>
          {spans.map(t => <Words key={t.start} x={middle(t)} y={170} anchor="middle" strong>{t.broken ? '�' : t.decoded_alone}</Words>)}
          <Words x={8} y={196}>the loop prints</Words>
          {spans.map((t, i) => <Words key={t.start} x={middle(t)} y={196} anchor="middle" strong={printed[i] !== null}>{printed[i] ?? 'nothing yet'}</Words>)}
        </Diagram>
        <Key items={[{ name: 'a single byte', tone: 'soft' }, { name: 'a token built by merges', tone: 'blue' }]} />
      </Panel>
    </Figure>
  );
}
