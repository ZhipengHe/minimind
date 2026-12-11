import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Figure, Key, Panel, Shares, Tap, Wire, Words, type Tone } from '../figures';
import { Choice } from '../stage';
import { visible, type LabelledToken } from './DataDemos';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2);
const f4 = (v: number) => v.toFixed(4);

// The colours of this lesson: blue is a real token that the loss counts, aqua a real token that is
// read but not graded, soft is padding, and orange is what goes wrong: a cut, or a wrong target.

/** A run of positions in a sequence of tokens, drawn as one filled bar. */
function Run({ x, y, w, tone }: { x: number; y: number; w: number; tone: Tone }) {
  return <rect className={`fig-tone--${tone}`} x={x} y={y} width={w} height={18} rx={2} style={{ fill: 'var(--tone)' }} />;
}

// ---- The loss at one position -------------------------------------------------------------

/** What cross-entropy does with the scores at one position and that position's label. */
export function LossAtOnePosition({ vocabulary }: { vocabulary: number }) {
  return (
    <Figure
      title="From the scores at one position to the loss"
      label={`A diagram of the cross-entropy loss. The ${n(vocabulary)} scores at one position go through a softmax, the probability of the label is looked up, and the loss at that position is minus its logarithm. The loss is the mean of this over the counted positions.`}
    >
      <Panel>
        <Diagram
          width={660}
          height={204}
          label={`The ${n(vocabulary)} scores at one position are turned into probabilities by a softmax. The label, which is the token that really came next, picks one of them, p. The loss at this position is minus the logarithm of p, in nats. The same is done at every other position, and the loss is the mean over the counted positions only.`}
        >
          <Words x={8} y={40} strong>scores</Words>
          <Words x={8} y={55}>{n(vocabulary)}, one per token</Words>
          <Wire d="M130 44H152" />
          <Box x={156} y={22} w={120} h={44} name="softmax" sub="into probabilities" />
          <Wire d="M276 44H298" />
          <Box x={302} y={22} w={150} h={44} name="look up the label" sub="its probability, p" />
          <Words x={377} y={112} anchor="middle" strong>label</Words>
          <Words x={377} y={127} anchor="middle">the token that really came next</Words>
          <Wire d="M377 96V70" />
          <Wire d="M452 44H474" />
          <Box x={478} y={22} w={70} h={44} name="−ln p" />
          <Wire d="M513 66V146" />
          <Words x={521} y={104}>the loss at this</Words>
          <Words x={521} y={118}>position, in nats</Words>
          <Words x={292} y={176} anchor="end">the same, at every other position</Words>
          <Wire d="M300 172H392" />
          <Box x={396} y={150} w={196} h={44} name="mean" sub="over the counted positions only" />
          <Wire d="M592 172H610" />
          <Words x={616} y={176} strong>loss</Words>
        </Diagram>
      </Panel>
    </Figure>
  );
}

// ---- One line of the pretraining file -----------------------------------------------------

type TextLength = 'short' | 'long';

/**
 * The four steps of the pretraining dataset class, each with the sequence it leaves behind drawn to
 * scale. `textTokens` is the length of the example's text without its two markers.
 */
export function LineToExample({ text, textTokens, maxLength, ids, start = 'short' }: { text: string; textTokens: number; maxLength: number; ids: { start: number; end: number; padding: number }; start?: TextLength }) {
  const [which, setWhich] = useState<TextLength>(start);
  const room = maxLength - 2;
  const long = which === 'long';
  const kept = long ? room : textTokens;
  const padding = maxLength - kept - 2;
  // 340 positions are 374 units wide. A marker is 5 units, so that it can be seen.
  const from = 204, full = 374, marker = 5, gap = 1.5;
  const textAt = from + marker + gap, textWide = kept * ((full - 2 * marker - 2 * gap) / room);
  const endAt = textAt + textWide + gap, paddingAt = endAt + marker + gap, paddingWide = from + full - paddingAt;
  const rows = [8, 78, 148, 218];
  const strip = (row: number) => rows[row] + 13;
  const real = (row: number) => (
    <>
      <Run x={from} y={strip(row)} w={marker} tone="blue" />
      <Run x={textAt} y={strip(row)} w={textWide} tone="blue" />
      <Run x={endAt} y={strip(row)} w={marker} tone={long ? 'orange' : 'blue'} />
    </>
  );
  return (
    <Figure
      title="From one line of the pretraining file to input ids and labels"
      label={`A diagram of the four steps of the pretraining dataset class: the tokenizer keeps at most ${room} tokens of the text, a start and an end marker are added, the result is padded to ${maxLength} positions, and the labels are a copy with −100 in the padded positions. The length of the text can be changed.`}
      note={`Lengths are drawn to one scale, except that a marker is drawn wider than one token${long ? ' and the dropped text is drawn cut short' : ''}.`}
    >
      <Controls>
        <Choice
          legend="The text of the line"
          options={[{ value: 'short', label: `${n(textTokens)} tokens` }, { value: 'long', label: `more than ${n(room)} tokens` }]}
          value={which}
          onChange={setWhich}
        />
      </Controls>
      <Panel>
        {!long && <p>One line of the file: <code>{`{"text": "${text}"}`}</code></p>}
        <Diagram
          width={640}
          height={270}
          label={long
            ? `The tokenizer keeps the first ${n(room)} tokens of the text and drops the rest. With the two markers that is ${n(maxLength)} tokens, so no padding is added, and the end marker follows a cut. The labels are the same ${n(maxLength)} ids.`
            : `The tokenizer turns the text into ${n(kept)} tokens. With the two markers that is ${n(kept + 2)} tokens. ${n(padding)} padding tokens bring it to ${n(maxLength)} input ids. The labels are the same ids, with −100 in the ${n(padding)} padded positions.`}
        >
          <Box x={8} y={rows[0]} w={176} h={44} name="tokenizer" sub={`keeps at most ${n(room)} tokens`} />
          <Box x={8} y={rows[1]} w={176} h={44} name="add two markers" sub={`start (id ${ids.start}), end (id ${ids.end})`} />
          <Box x={8} y={rows[2]} w={176} h={44} name="pad on the right" sub={`with id ${ids.padding}, up to ${n(maxLength)}`} />
          <Box x={8} y={rows[3]} w={176} h={44} name="copy, hide the padding" sub="padding becomes −100" />
          {rows.slice(0, 3).map(y => <Wire key={y} d={`M96 ${y + 44}V${y + 68}`} />)}
          {rows.map(y => <Wire key={y} d={`M184 ${y + 22}H200`} />)}

          <Words x={from} y={rows[0] + 7}>{long ? `the text: the first ${n(room)} tokens are kept, the rest is dropped` : `the text: ${n(kept)} tokens`}</Words>
          <Run x={textAt} y={strip(0)} w={textWide} tone="blue" />
          {long && <Run x={endAt} y={strip(0)} w={632 - endAt} tone="orange" />}

          <Words x={from} y={rows[1] + 7}>{long ? `${n(maxLength)} tokens: the end marker now follows a cut` : `${n(kept + 2)} tokens: start marker, text, end marker`}</Words>
          {real(1)}

          <Words x={from} y={rows[2] + 7}>{long ? `input_ids: ${n(maxLength)} positions, no padding` : `input_ids: ${n(maxLength)} positions, ${n(padding)} of them padding`}</Words>
          {real(2)}
          {!long && <Run x={paddingAt} y={strip(2)} w={paddingWide} tone="soft" />}

          <Words x={from} y={rows[3] + 7}>{long ? 'labels: the same ids, none of them −100' : `labels: the same ids, and −100 in the ${n(padding)} padded positions`}</Words>
          {real(3)}
          {!long && <Box x={paddingAt} y={strip(3)} w={paddingWide} h={18} r={2} look="dashed" name="−100" />}
        </Diagram>
        <Key
          items={[
            { name: 'real tokens', tone: 'blue' },
            ...(long
              ? [{ name: 'the text that is dropped, and the end marker put after the cut', tone: 'orange' as Tone }]
              : [{ name: 'padding', tone: 'soft' as Tone }]),
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The two slices -----------------------------------------------------------------------

/**
 * The scores and the labels of one pretraining example as two rows, with the pairs that the two
 * slices in `forward` leave. `tokens` is the start of the example, `length` its real tokens.
 */
export function ShiftedPairs({ tokens, length, maxLength, counted, skipped, vocabulary }: { tokens: LabelledToken[]; length: number; maxLength: number; counted: number; skipped: number; vocabulary: number }) {
  const wide = 66, narrow = 20, gap = 6;
  // The first position, the last three real tokens, the first padding position and the last position.
  const shown = [
    { position: 1, token: tokens[0], name: 'start' },
    null,
    { position: length - 2, token: tokens[length - 3], name: visible(tokens[length - 3].piece) },
    { position: length - 1, token: tokens[length - 2], name: visible(tokens[length - 2].piece) },
    { position: length, token: tokens[length - 1], name: 'end' },
    { position: length + 1, token: tokens[length], name: 'pad' },
    null,
    { position: maxLength, token: tokens[length], name: 'pad' },
  ];
  let x = 148;
  const columns = shown.map(cell => {
    const w = cell ? wide : narrow, at = x;
    x += w + gap;
    return { cell, x: at, w, middle: at + w / 2 };
  });
  const ignored = (k: number) => { const c = columns[k].cell; return c !== null && c.token.label === -100; };
  // The label of a pair is one column to the right; inside a gap it is whatever its neighbours are.
  const skips = (k: number) => (columns[k + 1].cell ? ignored(k + 1) : ignored(k));
  const last = columns.length - 1;
  return (
    <Figure
      title="The shift: the scores at each position meet the label one place later"
      label={`A diagram of the two slices in the model's forward, on the pretraining example above. The scores at each position are paired with the label one position later. The last position's scores and the first label are dropped. In this example ${n(counted)} pairs are counted and ${n(skipped)} are skipped because their label is −100.`}
      note="A line pairs the scores at one position with the label of the next. A cell with a dashed edge is the one its slice drops. The loss is the mean cross-entropy of the counted pairs."
    >
      <Panel>
        <Diagram
          width={640}
          height={262}
          label={`The model reads ${n(maxLength)} input ids: a start marker, the text, an end marker at position ${n(length)}, then padding. It gives ${n(vocabulary)} scores at every position. The scores at position t are compared with the label at position t + 1. Pairs whose label is −100 are skipped.`}
        >
          <Words x={8} y={14}>position</Words>
          <Words x={8} y={38} strong>input_ids</Words>
          <Words x={8} y={53}>what the model reads</Words>
          <Words x={8} y={142} strong>logits</Words>
          <Words x={8} y={157}>[:-1] drops the last</Words>
          <Words x={8} y={222} strong>labels</Words>
          <Words x={8} y={237}>[1:] drops the first</Words>
          <Box x={148} y={76} w={x - gap - 148} h={36} name="the model" sub={`position t reads positions 1 to t and gives ${n(vocabulary)} scores for what comes next`} />
          {columns.map((c, k) => (c.cell ? (
            <g key={k}>
              <Words x={c.middle} y={14} anchor="middle">{n(c.cell.position)}</Words>
              <Box x={c.x} y={22} w={c.w} h={38} r={5} tone={ignored(k) ? 'soft' : 'blue'} name={c.cell.name} sub={`id ${c.cell.token.id}`} />
              <Wire d={`M${c.middle} 60V72`} />
              <Wire d={`M${c.middle} 112V124`} />
              <Box x={c.x} y={128} w={c.w} h={32} r={5} look={k === last ? 'dashed' : 'solid'} name="scores" />
              {ignored(k)
                ? <Box x={c.x} y={206} w={c.w} h={38} r={5} tone="soft" name="−100" />
                : <Box x={c.x} y={206} w={c.w} h={38} r={5} tone="blue" look={k === 0 ? 'dashed' : 'solid'} name={c.cell.name} sub={`id ${c.cell.token.id}`} />}
            </g>
          ) : (
            <g key={k}>
              <Words x={c.middle} y={45} anchor="middle" strong>…</Words>
              <Words x={c.middle} y={148} anchor="middle" strong>…</Words>
              <Words x={c.middle} y={229} anchor="middle" strong>…</Words>
            </g>
          )))}
          {columns.slice(0, last).map((c, k) => (
            <Wire key={k} d={`M${c.middle} 162L${columns[k + 1].middle} 203`} tone={skips(k) ? 'soft' : 'blue'} dashed={skips(k)} />
          ))}
        </Diagram>
        <Key
          items={[
            { name: `a pair the loss counts: ${n(counted)} in this example`, tone: 'blue', mark: 'line' },
            { name: `a pair it skips, the label is −100: ${n(skipped)}`, tone: 'soft', mark: 'dashed' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- One line of the fine-tuning file -----------------------------------------------------

/** The steps of the fine-tuning dataset class, from a conversation to input ids and labels. */
export function ConversationToExample({ maxLength, paddingId, systemPromptShare, emptyThinkDeletedShare }: { maxLength: number; paddingId: number; systemPromptShare: number; emptyThinkDeletedShare: number }) {
  return (
    <Figure
      title="From one line of the fine-tuning file to input ids and labels"
      label={`A diagram of the steps of the fine-tuning dataset class. A system prompt is added at random, the chat template turns the conversation into one text, an empty think block is deleted at random, the tokenizer's output is cut after ${n(maxLength)} tokens and padded to ${n(maxLength)}, and the labels keep the assistant's turns and are −100 everywhere else.`}
      note="A box with a dashed edge is a step the code takes at random. A conversation that defines tools, or that already opens with a system turn, gets no system prompt added."
    >
      <Panel>
        <Diagram
          width={660}
          height={246}
          label={`One conversation gets a system prompt ${pct(systemPromptShare, 0)} of the time. The chat template writes its turns as one text. An empty think block in that text is deleted ${pct(emptyThinkDeletedShare, 0)} of the time. The tokenizer's ids are cut after ${n(maxLength)} and padded on the right with id ${paddingId} up to ${n(maxLength)}: these are the input ids. The labels are made from the input ids by keeping the assistant's turns and writing −100 in every other position.`}
        >
          <Words x={8} y={40} strong>one line</Words>
          <Words x={8} y={55}>a conversation</Words>
          <Wire d="M98 44H112" />
          <Box x={116} y={22} w={150} h={44} look="dashed" name="add a system prompt" sub={`${pct(systemPromptShare, 0)} of the time`} />
          <Wire d="M266 44H280" />
          <Box x={284} y={22} w={130} h={44} name="chat template" sub="the turns as one text" />
          <Wire d="M414 44H426" />
          <Box x={430} y={22} w={216} h={44} look="dashed" name="delete an empty think block" sub={`${pct(emptyThinkDeletedShare, 0)} of the time`} />
          <Wire d="M538 66V96H76V124" />
          <Box x={8} y={128} w={136} h={44} name="tokenizer" sub={`cut after ${n(maxLength)} tokens`} />
          <Wire d="M144 150H162" />
          <Box x={166} y={128} w={140} h={44} name="pad on the right" sub={`with id ${paddingId}, up to ${n(maxLength)}`} />
          <Wire d="M306 150H320" arrow={false} />
          <Tap x={320} y={150} />
          <Wire d="M320 150H356" />
          <Words x={362} y={146} strong>input_ids</Words>
          <Words x={362} y={161}>{n(maxLength)} positions</Words>
          <Wire d="M320 150V214H336" />
          <Box x={340} y={192} w={206} h={44} name="keep the assistant’s turns" sub="every other label is −100" />
          <Wire d="M546 214H562" />
          <Words x={568} y={210} strong>labels</Words>
          <Words x={568} y={225}>{n(maxLength)} positions</Words>
        </Diagram>
      </Panel>
    </Figure>
  );
}

// ---- The loss, computed several ways ------------------------------------------------------

interface LossesProps {
  examples: number;
  vocabulary: number;
  blindGuess: number;
  model: number;
  byHand: number;
  withoutTheShift: number;
  randomTarget: number;
  paddingCounted: number;
  positions: { counted: number; total: number };
}

/** The loss of one batch under the right pairing and under three wrong ones, and the positions it is averaged over. */
export function LossesByComputation({ examples, vocabulary, blindGuess, model, byHand, withoutTheShift, randomTarget, paddingCounted, positions }: LossesProps) {
  return (
    <Figure
      title={`The loss of ${n(examples)} pretraining examples, computed five ways`}
      label={`A bar chart of the loss of the released pretrained model on ${n(examples)} examples: as the model's forward reports it, by hand with the two slices, without the shift, against a random token, and with padding counted, each beside the loss of a blind guess. A second bar splits the positions into counted ones and padding.`}
    >
      <Panel title="Loss, in nats per token">
        <Bars
          names="14rem"
          format={f4}
          rows={[
            { name: 'The model’s own forward', value: model, against: blindGuess, tone: 'blue' },
            { name: 'By hand, with the two slices', value: byHand, against: blindGuess, tone: 'blue' },
            { name: 'Without the shift', value: withoutTheShift, against: blindGuess, tone: 'orange' },
            { name: 'A random token as the target', value: randomTarget, against: blindGuess, tone: 'orange' },
            { name: 'Padding counted as a target', value: paddingCounted, against: blindGuess, tone: 'orange' },
          ]}
        />
        <Key
          items={[
            { name: 'the loss the trainer minimises', tone: 'blue' },
            { name: 'the same scores against other targets', tone: 'orange' },
            { name: `a blind guess over ${n(vocabulary)} tokens, ln ${vocabulary} = ${f4(blindGuess)}`, mark: 'tick' },
          ]}
        />
      </Panel>
      <Panel title={`The pairs of token and target in these ${n(examples)} examples`} total={n(positions.total)}>
        <Bars
          names="11rem"
          domain={[0, positions.total]}
          format={n}
          rows={[
            { name: 'counted', value: positions.counted, tone: 'blue' },
            { name: 'padding, skipped', value: positions.total - positions.counted, tone: 'soft' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The two files, measured --------------------------------------------------------------

interface MeasuredFile { name: string; maxLength: number; median: number; ninetieth: number; cut: number; lines: number; sampled: number }

/** The median and the 90th percentile length of each file's examples, against the trainer's maximum length. */
export function LengthsAgainstTheLimit({ files }: { files: MeasuredFile[] }) {
  const row = (f: MeasuredFile, which: string, value: number) => ({ name: `${f.name}, ${which}`, value, against: f.maxLength, tone: (value > f.maxLength ? 'orange' : 'blue') as Tone });
  return (
    <Figure
      title="How long an example is, against the maximum length"
      label={`A bar chart of the median and the 90th percentile length in tokens of the examples in ${files.map(f => `${f.name.toLowerCase()} (${n(f.sampled)} lines sampled of ${n(f.lines)})`).join(' and ')}, each beside the trainer's maximum length.`}
    >
      <Panel title="Length of an example, in tokens">
        <Bars names="14rem" format={n} rows={files.flatMap(f => [row(f, 'median', f.median), row(f, '90th percentile', f.ninetieth)])} />
        <Key
          items={[
            { name: 'an example of this length is kept whole', tone: 'blue' },
            { name: 'an example of this length is cut', tone: 'orange' },
            { name: `the maximum length (trainer default): ${files.map(f => `${n(f.maxLength)} tokens in ${f.name.toLowerCase()}`).join(', ')}`, mark: 'tick' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

interface FilledFile extends MeasuredFile { parts: { name: string; value: number; tone: Tone }[] }

/** What padding every example to one length does: the examples it cuts, and what the positions of a batch hold. */
export function WhatOneLengthCosts({ files }: { files: FilledFile[] }) {
  return (
    <Figure
      title="What one fixed length does to each file"
      label={`A bar chart of the share of examples cut by the maximum length in each file, and for each file a bar that splits the positions of a batch into graded tokens, real tokens that are not graded, and padding.`}
    >
      <Panel title="Examples cut by the maximum length">
        <Bars names="14rem" domain={[0, 1]} format={v => pct(v)} rows={files.map(f => ({ name: f.name, detail: `at ${n(f.maxLength)} tokens`, value: f.cut, tone: 'orange' as Tone }))} />
      </Panel>
      {files.map(f => (
        <Panel key={f.name} title={`${f.name}: the positions of a batch`} total={`${n(f.sampled)} lines sampled of ${n(f.lines)}`}>
          <Shares format={v => pct(v)} parts={f.parts} />
        </Panel>
      ))}
    </Figure>
  );
}

/** The share of the sampled fine-tuning conversations that carry each of three things. */
export function ConversationContents({ sampled, withTools, withReasoning, withSeveralReplies }: { sampled: number; withTools: number; withReasoning: number; withSeveralReplies: number }) {
  return (
    <Figure
      title="What the fine-tuning conversations contain"
      label={`A bar chart of the share of ${n(sampled)} sampled fine-tuning conversations that have tool definitions, written reasoning, and more than one reply.`}
    >
      <Panel title={`Share of the ${n(sampled)} sampled conversations`}>
        <Bars
          names="14rem"
          domain={[0, 1]}
          format={v => pct(v)}
          rows={[
            { name: 'With tool definitions', value: withTools, tone: 'soft' },
            { name: 'With written reasoning', value: withReasoning, tone: 'soft' },
            { name: 'With more than one reply', value: withSeveralReplies, tone: 'soft' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- What the cut costs -------------------------------------------------------------------

export interface WeightsAtTheCut { name: string; endMarker: number; nextToken: number; rowsWhereTheEndMarkerIsFirst: number }

interface CutProps {
  maxLength: number;
  sampled: number;
  tokensLost: number;
  vocabulary: number;
  blindGuess: number;
  batch: { examples: number; cut: number; afterACut: number; atARealEnding: number };
  rowsCut: number;
  weights: WeightsAtTheCut[];
}

/** What cutting at the maximum length costs pretraining: the tokens never seen, and an end marker as the label of a place where the text goes on. */
export function CostOfTheCut({ maxLength, sampled, tokensLost, vocabulary, blindGuess, batch, rowsCut, weights }: CutProps) {
  const top = Math.max(blindGuess, batch.afterACut, batch.atARealEnding, ...weights.flatMap(w => [w.endMarker, w.nextToken]));
  const key = (
    <Key
      items={[
        { name: 'an end marker after a cut', tone: 'orange' },
        { name: 'what the text really does', tone: 'blue' },
        { name: `a blind guess over ${n(vocabulary)} tokens, ${f2(blindGuess)} nats`, mark: 'tick' },
      ]}
    />
  );
  return (
    <Figure
      title={`What the cut at ${n(maxLength)} tokens costs pretraining`}
      label={`A bar that splits the tokens of ${n(sampled)} sampled pretraining lines into those inside the maximum length and those beyond it, a bar chart of the loss of predicting the end marker after a cut and at a real ending, and bar charts of the loss of the end marker and of the text's own next token at the last place of ${n(rowsCut)} cut rows, each beside the loss of a blind guess.`}
    >
      <Panel title={`All the tokens of the ${n(sampled)} sampled lines`}>
        <Shares
          format={v => pct(v)}
          parts={[
            { name: 'within the maximum length', value: 1 - tokensLost, tone: 'blue' },
            { name: 'beyond it, never seen', value: tokensLost, tone: 'orange' },
          ]}
        />
      </Panel>
      <Panel title={`Loss of predicting the end marker, in nats: the released weights on the batch of ${n(batch.examples)}`}>
        <Bars
          names="14rem"
          domain={[0, top]}
          format={f2}
          rows={[
            { name: 'After a cut', detail: `${n(batch.cut)} examples`, value: batch.afterACut, against: blindGuess, tone: 'orange' },
            { name: 'At a real ending', detail: `${n(batch.examples - batch.cut)} examples`, value: batch.atARealEnding, against: blindGuess, tone: 'blue' },
          ]}
        />
        {weights.length === 0 && key}
      </Panel>
      {weights.map((w, i) => (
        <Panel key={w.name} title={`Loss at the last place of ${n(rowsCut)} cut rows, in nats: ${w.name}`} total={`end marker first choice in ${n(w.rowsWhereTheEndMarkerIsFirst)} of ${n(rowsCut)} rows`}>
          <Bars
            names="14rem"
            domain={[0, top]}
            format={f2}
            rows={[
              { name: 'The end marker', detail: 'the label', value: w.endMarker, against: blindGuess, tone: 'orange' },
              { name: 'The text’s own next token', value: w.nextToken, against: blindGuess, tone: 'blue' },
            ]}
          />
          {i === weights.length - 1 && key}
        </Panel>
      ))}
    </Figure>
  );
}
