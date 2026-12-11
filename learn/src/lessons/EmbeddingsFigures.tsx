import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Frame, Join, Key, Lines, Panel, Shares, Tap, Wire, Words, type Tone } from '../figures';
import { Choice } from '../stage';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2);

// ---- The embedding table, used at both ends -----------------------------------------------

/** One matrix drawn once: a token id selects a row on the way in, and the final vector meets every row on the way out. */
export function TableUsedTwice({ rows, width, blocks }: { rows: number; width: number; blocks: number }) {
  const rules = Array.from({ length: 13 }, (_, i) => 50 + i * 12);
  return (
    <Figure
      title="One matrix, used going in and coming out"
      label={`A diagram of the embedding table, a matrix of ${n(rows)} rows of ${n(width)} numbers. Going in, a token id selects one row, and that row starts the stream. Coming out, the output layer takes the dot product of the final vector with every row, which gives ${n(rows)} scores.`}
    >
      <Panel>
        <Diagram
          width={660}
          height={236}
          label={`A token id, from 0 to ${n(rows - 1)}, selects one row of the matrix. The row, ${n(width)} numbers, goes through the ${blocks} blocks and the final norm. The final vector, ${n(width)} numbers, comes back to the same matrix, and one dot product per row gives ${n(rows)} scores, one per token.`}
        >
          <Words x={314} y={16} anchor="middle" strong>one matrix: {n(rows)} rows of {n(width)} numbers</Words>
          <Box x={239} y={30} w={150} h={176} tone="orange" r={6} />
          {rules.map(y => <path key={y} d={`M239 ${y}H389`} fill="none" stroke="var(--stage)" strokeOpacity={0.5} />)}
          <Box x={239} y={62} w={150} h={12} tone="orange" lit r={2} />
          <Words x={314} y={226} anchor="middle">one set of numbers for both jobs</Words>

          <Words x={8} y={64} strong>a token id</Words>
          <Words x={8} y={79}>0 to {n(rows - 1)}</Words>
          <Wire d="M92 68H235" />
          <Words x={164} y={58} anchor="middle" strong>Embedding</Words>
          <Words x={164} y={86} anchor="middle">looks up one row</Words>

          <Wire d="M389 68H630V94" />
          <Words x={399} y={58} strong>the token’s row</Words>
          <Words x={399} y={86}>{n(width)} numbers, the start of the stream</Words>
          <Box x={532} y={98} w={120} h={40} dim name={`${blocks} blocks`} sub="then the final norm" />
          <Wire d="M630 138V168H393" />
          <Words x={399} y={158} strong>the final vector</Words>
          <Words x={399} y={186}>{n(width)} numbers</Words>

          <Wire d="M239 168H100" />
          <Words x={166} y={158} anchor="middle" strong>Output layer</Words>
          <Words x={166} y={186} anchor="middle">a dot product per row</Words>
          <Words x={8} y={164} strong>{n(rows)} scores</Words>
          <Words x={8} y={179}>one per token</Words>
        </Diagram>
      </Panel>
    </Figure>
  );
}

// ---- Where the parameters sit ---------------------------------------------------------------

/** The model's parameters as parts of one whole. */
export function ParameterBudget({ total, parts }: { total: number; parts: { name: string; count: number; tone: Tone }[] }) {
  return (
    <Figure
      title={`Where the ${(total / 1e6).toFixed(1)} million parameters sit`}
      label={`One bar cut into the parts of the model by their number of parameters: ${parts.map(p => `${p.name}, ${n(p.count)}`).join('; ')}.`}
    >
      <Panel>
        <Shares parts={parts.map(p => ({ name: p.name, value: p.count, tone: p.tone }))} format={v => (v >= 1e5 ? `${(v / 1e6).toFixed(1)} million` : n(v))} />
      </Panel>
    </Figure>
  );
}

// ---- How long the rows are ------------------------------------------------------------------

interface FrequencyBand { ranks: [number, number]; occurrences: [number, number]; length: number }

/** The length of the embedding rows after training, against the length every row starts with. */
export function RowLengths({ bands, singled, before }: { bands: FrequencyBand[]; singled: { name: string; length: number }[]; before: number }) {
  const longest = Math.max(before, ...bands.map(b => b.length), ...singled.map(s => s.length));
  return (
    <Figure
      title="How long the embedding rows are, against where they started"
      label={`Two bar charts of row lengths. The first has the average length in ${bands.length} bands of tokens ranked by frequency. The second has ${singled.map(s => s.name).join(', ')}. Every bar is read against the length of a row before training, ${f2(before)}.`}
      note="A row’s length is the square root of the sum of its squared entries."
    >
      <Panel title="Average row length, tokens ranked from the most to the least frequent in the sample">
        <Bars
          names="18rem"
          domain={[0, longest]}
          format={f2}
          rows={bands.map(b => ({ name: `ranks ${n(b.ranks[0])} to ${n(b.ranks[1])}`, detail: `${n(b.occurrences[0])} to ${n(b.occurrences[1])} times`, value: b.length, against: before, tone: 'orange' }))}
        />
      </Panel>
      <Panel title="Single rows, and the averages of two groups of tokens">
        <Bars names="18rem" domain={[0, longest]} format={f2} rows={singled.map(s => ({ name: s.name, value: s.length, against: before, tone: 'orange' }))} />
        <Key items={[{ name: 'in the released model', tone: 'orange' }, { name: `any row before training, ${f2(before)}`, mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

// ---- One block ------------------------------------------------------------------------------

/** One block as the code runs it: the stream goes straight through, and each sub-layer reads a copy through its own norm and adds its result. */
export function BlockDrawing({ width, blocks }: { width: number; blocks: number }) {
  return (
    <Figure
      title="One block: two additions to the stream"
      label="A diagram of one block. The stream passes straight through it. A copy of the stream goes through a norm and then attention, and the result is added to the stream. A second copy, taken after that addition, goes through another norm and then the feed-forward layer, and that result is added too."
    >
      <Panel>
        <Diagram
          width={660}
          height={214}
          label={`The stream, ${n(width)} numbers per position, runs from left to right. A copy is taken, normalised by RMSNorm and read by attention, and attention's update is added to the stream. A copy of the sum is taken, normalised by a second RMSNorm and read by the feed-forward layer, and its update is added. The model has ${blocks} such blocks.`}
        >
          <Frame x={24} y={18} w={604} h={186} name={`one block of ${blocks}`} />
          <Words x={64} y={42}>the stream, {n(width)} numbers per position</Words>
          <Wire d="M4 56H294" />
          <Tap x={52} y={56} />
          <Wire d="M52 56V150H70" />
          <Words x={59} y={100}>a copy</Words>
          <Box x={74} y={128} w={64} h={44} name="norm" sub="RMSNorm" />
          <Wire d="M138 150H154" />
          <Box x={158} y={128} w={136} h={44} tone="blue" name="Attention" sub="reads other positions" />
          <Wire d="M294 150H306V68" />
          <Words x={300} y={108} anchor="end">update</Words>
          <Join x={306} y={56} />

          <Wire d="M316 56H586" />
          <Tap x={344} y={56} />
          <Wire d="M344 56V150H362" />
          <Words x={351} y={100}>a copy</Words>
          <Box x={366} y={128} w={64} h={44} name="norm" sub="RMSNorm" />
          <Wire d="M430 150H446" />
          <Box x={450} y={128} w={136} h={44} tone="aqua" name="Feed-forward" sub="each position alone" />
          <Wire d="M586 150H598V68" />
          <Words x={592} y={108} anchor="end">update</Words>
          <Join x={598} y={56} />
          <Wire d="M608 56H654" />
        </Diagram>
      </Panel>
    </Figure>
  );
}

// ---- The stream through the depth -----------------------------------------------------------

export interface BlockOnTheStream { block: number; streamOnEntry: number; attentionAdds: number; feedForwardAdds: number; attentionCosine: number; feedForwardCosine: number }

/** The size of the stream after every block, beside the size of what each sub-layer added. */
export function StreamByDepth({ blocks, streamAtTheEnd }: { blocks: BlockOnTheStream[]; streamAtTheEnd: number }) {
  // The stream a block finds on entry is the stream as the block before it left it.
  const stream = [...blocks.map(b => ({ x: b.block - 1, y: b.streamOnEntry })), { x: blocks.length, y: streamAtTheEnd }];
  const largest = Math.max(streamAtTheEnd, ...blocks.flatMap(b => [b.streamOnEntry, b.attentionAdds, b.feedForwardAdds]));
  return (
    <Figure
      title="The size of the stream after each block, and of what each block adds"
      label="A line chart against depth of the size of the residual stream after each block, and of the updates that attention and the feed-forward layer of each block add to it."
      note="Each value is a root mean square over every position except the first of each text, and over all dimensions."
    >
      <Panel>
        <Lines
          x={{ title: 'Block (0 is the embedding, before any block)', domain: [0, blocks.length], ticks: stream.map(p => p.x) }}
          y={{ title: 'Root mean square', domain: [0, largest * 1.07], format: v => (v > 0 && v < 0.1 ? v.toFixed(3) : f2(v)) }}
          series={[
            { name: 'The stream after the block', tone: 'orange', points: stream },
            { name: 'What the block’s attention adds', tone: 'blue', points: blocks.map(b => ({ x: b.block, y: b.attentionAdds })) },
            { name: 'What the block’s feed-forward layer adds', tone: 'aqua', points: blocks.map(b => ({ x: b.block, y: b.feedForwardAdds })) },
          ]}
        />
      </Panel>
    </Figure>
  );
}

/** The direction of each update against the stream it is added to. */
export function UpdateDirections({ blocks }: { blocks: BlockOnTheStream[] }) {
  return (
    <Figure
      title="Which way each update points"
      label="A line chart against depth of the cosine between each update and the stream it is added to, for attention and for the feed-forward layer of every block."
      note="A cosine of 1 points along the stream, 0 is perpendicular to it and −1 points against it. Each value is an average over the same positions."
    >
      <Panel>
        <Lines
          x={{ title: 'Block', ticks: blocks.map(b => b.block) }}
          y={{ title: 'Cosine between an update and the stream it is added to' }}
          series={[
            { name: 'Attention’s update', tone: 'blue', points: blocks.map(b => ({ x: b.block, y: b.attentionCosine })) },
            { name: 'The feed-forward layer’s update', tone: 'aqua', points: blocks.map(b => ({ x: b.block, y: b.feedForwardCosine })) },
          ]}
          levels={[{ value: 0, name: 'Perpendicular to the stream' }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The norm -------------------------------------------------------------------------------

/** RMSNorm as its two lines of code compute it: one number divides the vector, then one learned gain per entry multiplies it. */
export function RmsNormDrawing({ width, eps, rmsAfterDividing }: { width: number; eps: number; rmsAfterDividing: number }) {
  return (
    <Figure
      title="Inside RMSNorm"
      label={`A diagram of RMSNorm. The mean of the squares of the vector's ${n(width)} entries, plus a small ε, gives one number. The vector is multiplied by one over the square root of that number, and then by a learned gain of ${n(width)} numbers.`}
    >
      <Panel>
        <Diagram
          width={640}
          height={170}
          label={`The input x, ${n(width)} numbers, goes two ways. One way squares the entries and averages them, adds ε = ${eps.toExponential(0)} and takes one over the square root, which is one number. The other way is multiplied by that number, which brings its root mean square to ${f2(rmsAfterDividing)}, and then by the gain g, ${n(width)} learned numbers, one per entry.`}
        >
          <Words x={8} y={60} strong>x</Words>
          <Words x={8} y={75}>{n(width)} numbers</Words>
          <Wire d="M90 64H324" />
          <Tap x={120} y={64} />
          <Wire d="M120 64V134H132" />
          <Box x={136} y={112} w={124} h={44} name="mean of squares" sub={`over the ${n(width)} entries`} />
          <Wire d="M260 134H272" />
          <Box x={276} y={112} w={120} h={44} name="+ ε, then 1 / √" sub={`ε = 10${raised(Math.round(Math.log10(eps)))}`} />
          <Wire d="M336 112V76" />
          <Words x={344} y={98}>one number</Words>
          <Join x={336} y={64} sign="×" />
          <Wire d="M346 64H468" />
          <Words x={407} y={54} anchor="middle">RMS {f2(rmsAfterDividing)}</Words>
          <Box x={416} y={112} w={128} h={44} name="gain g" sub={`${n(width)} learned numbers`} />
          <Wire d="M480 112V76" />
          <Words x={488} y={98}>one per entry</Words>
          <Join x={480} y={64} sign="×" />
          <Wire d="M490 64H552" />
          <Words x={560} y={60} strong>output</Words>
          <Words x={560} y={75}>{n(width)} numbers</Words>
        </Diagram>
      </Panel>
    </Figure>
  );
}

/** The share of a hidden vector's squared size that is its mean, block by block, against what chance gives. */
export function MeanShareByBlock({ shares, width }: { shares: number[]; width: number }) {
  return (
    <Figure
      title="How much of a hidden vector is its mean"
      label={`A bar chart of the share of a hidden vector's squared size that is accounted for by its mean, on entry to each of the ${shares.length} blocks, beside the share that chance gives, 1 in ${n(width)}.`}
    >
      <Panel title="Share of the squared size that is the mean, for the stream on entry to each block">
        <Bars names="5rem" format={v => pct(v, 2)} rows={shares.map((share, i) => ({ name: `block ${i + 1}`, value: share, against: 1 / width, tone: 'orange' }))} />
        <Key items={[{ name: 'measured, averaged over the positions', tone: 'orange' }, { name: `what chance gives, 1/${n(width)} = ${pct(1 / width, 2)}`, mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

const RAISED = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const raised = (power: number) => `${power < 0 ? '⁻' : ''}${[...String(Math.abs(power))].map(c => RAISED[Number(c)]).join('')}`;
const tenTo = (v: number) => { const [digits, power] = v.toExponential(1).split('e'); return `${digits} × 10${raised(Number(power))}`; };
const changeWritten = (v: number) => (v < 0.01 ? tenTo(v) : f2(v));
const powerOfTen = (v: number) => {
  const power = Math.round(Math.log10(v));
  return power % 2 === 0 ? '' : power === 1 ? '10' : power === -1 ? '0.1' : `10${raised(power)}`;
};

/** How far the output of a norm moves when its input is scaled or shifted. */
export function NormInvariance({ scaled, shifted }: { scaled: { name: string; change: number }[]; shifted: { name: string; change: number; tone: Tone }[] }) {
  const chart = (rows: { name: string; change: number; tone?: Tone }[]) => (
    <Dots
      log
      names="7rem"
      domain={[1e-7, 10]}
      axis="largest change in any entry of the output"
      format={changeWritten}
      formatTick={powerOfTen}
      rows={rows.map(r => ({ name: r.name, value: r.change, tone: r.tone ?? 'blue' }))}
    />
  );
  return (
    <Figure
      title="How far the output moves when the input is changed"
      label={`Two dot charts on one logarithmic axis of the largest change in a norm's output. In the first the input of RMSNorm is multiplied by a number: ${scaled.map(s => `${s.name} gives ${changeWritten(s.change)}`).join(', ')}. In the second, 3 is added to every entry: ${shifted.map(s => `${s.name} gives ${changeWritten(s.change)}`).join(', ')}.`}
      note="The axis is logarithmic: each grid line is ten times the one before it."
    >
      <Panel title="RMSNorm, the input multiplied by a number">{chart(scaled)}</Panel>
      <Panel title="3 added to every entry of the input">
        {chart(shifted)}
        <Key items={[{ name: 'RMSNorm, the model’s own layer', tone: 'blue', mark: 'dot' }, { name: 'LayerNorm', tone: 'soft', mark: 'dot' }]} />
      </Panel>
    </Figure>
  );
}

/** The average gain each norm learned, block by block, with the final norm beside them. */
export function NormGains({ beforeAttention, beforeFeedForward, final, width }: { beforeAttention: number[]; beforeFeedForward: number[]; final: number; width: number }) {
  const byBlock = (gains: number[]) => gains.map((gain, i) => ({ x: i + 1, y: gain }));
  return (
    <Figure
      title="The gains the norms learned"
      label={`A line chart against depth of the average learned gain of the norm before attention and of the norm before the feed-forward layer in each block, beside the average gain of the final norm, ${f2(final)}, and the value every gain starts at, 1.`}
      note={`Each point is the average of one norm’s ${n(width)} gains.`}
    >
      <Panel>
        <Lines
          x={{ title: 'Block', ticks: beforeAttention.map((_, i) => i + 1) }}
          y={{ title: 'Average gain', format: f2 }}
          series={[
            { name: 'The norm before attention', tone: 'blue', points: byBlock(beforeAttention) },
            { name: 'The norm before the feed-forward layer', tone: 'aqua', points: byBlock(beforeFeedForward) },
          ]}
          levels={[{ value: final, name: 'The final norm, before the output layer' }, { value: 1, name: 'Every gain before training' }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The logit lens -------------------------------------------------------------------------

/** The lens as wiring: the final norm and the output layer, applied to the stream at a depth the reader chooses. */
export function LensDrawing({ blocks }: { blocks: number }) {
  const [depth, setDepth] = useState(Math.floor(blocks / 2));
  const pitch = 336 / blocks;
  const tap = depth === 0 ? 97 : 104 + depth * pitch - 5;
  const read = depth === 0 ? 'the embedding, before any block' : `the stream after block ${depth}`;
  return (
    <Figure
      title="The logit lens: the output layer, pointed at an earlier depth"
      label="A diagram of the logit lens. The model's own path runs from the embedding through every block to the final norm and the output layer. The lens takes the stream at an earlier depth and applies the same final norm and output layer to it. The depth can be changed."
    >
      <Controls>
        <Choice legend="Read the stream after" options={[{ value: 0, label: 'the embedding' }, ...Array.from({ length: blocks }, (_, i) => ({ value: i + 1, label: `block ${i + 1}` }))]} value={depth} onChange={setDepth} />
      </Controls>
      <Panel>
        <Diagram
          width={660}
          height={212}
          label={`The stream runs from the embedding through blocks 1 to ${blocks}, then through the final norm and the output layer, which gives the model's prediction. The lens reads ${read} and applies the same final norm and output layer to it.`}
        >
          <Words x={267} y={22} anchor="middle">blocks 1 to {blocks}</Words>
          <Wire d="M90 50H446" />
          <Box x={8} y={32} w={82} h={36} name="embedding" />
          {Array.from({ length: blocks }, (_, i) => <Box key={i} x={104 + i * pitch} y={32} w={pitch - 10} h={36} r={6} name={String(i + 1)} />)}
          <Box x={450} y={32} w={80} h={36} name="final norm" />
          <Wire d="M530 50H542" />
          <Box x={546} y={32} w={106} h={36} name="output layer" />
          <Wire d="M599 68V90" />
          <Words x={652} y={104} anchor="end" strong>the model’s prediction</Words>

          <Tap x={tap} y={50} />
          <Wire dashed d={`M${tap} 50V150H446`} />
          <Words x={depth <= 3 ? tap + 8 : tap - 8} y={104} anchor={depth <= 3 ? 'start' : 'end'}>{read}</Words>
          <Box x={450} y={132} w={80} h={36} look="outline" name="final norm" />
          <Wire dashed d="M530 150H542" />
          <Box x={546} y={132} w={106} h={36} look="outline" name="output layer" />
          <Wire dashed d="M599 168V186" />
          <Words x={652} y={200} anchor="end" strong>the lens at this depth</Words>
        </Diagram>
        <Key items={[{ name: 'the model’s own path', tone: 'soft', mark: 'line' }, { name: 'the lens: the same final norm and output layer, applied early', tone: 'soft', mark: 'dashed' }]} />
      </Panel>
    </Figure>
  );
}

interface LensAtADepth { afterBlock: number; agrees: number; logProbability: number; fell: number | null }

/** The lens at every position of the measured texts: how often it agrees with the final choice, and how probable it finds that choice. */
export function LensByDepth({ positions, depths }: { positions: number; depths: LensAtADepth[] }) {
  const last = depths[depths.length - 1].afterBlock;
  const depth = { title: 'Stream read after block (0 is the embedding)', domain: [0, last] as [number, number], ticks: depths.map(d => d.afterBlock) };
  const minus = (v: number) => v.toFixed(1).replace('-', '−');
  const atTheEmbedding = depths.find(d => d.afterBlock === 0);
  return (
    <Figure
      title={`The lens at all ${n(positions)} positions, by depth`}
      label="Two line charts against the depth at which the stream is read. The first has the share of positions where the lens already agrees with the model's final choice, and the share where a block lowered the log-probability of that choice. The second has the average log-probability of the final choice."
      note="The final choice is the token the whole model ranks first at a position."
    >
      <Panel title="How often the lens agrees with the final choice, and how often a block lowered it">
        <Lines
          height={200}
          x={depth}
          y={{ title: `Share of the ${n(positions)} positions`, domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: v => pct(v) }}
          series={[
            { name: 'The lens already agrees with the final choice', tone: 'orange', points: depths.map(d => ({ x: d.afterBlock, y: d.agrees })) },
            { name: 'This block lowered the final choice’s log-probability', tone: 'soft', points: depths.flatMap(d => (d.fell === null ? [] : [{ x: d.afterBlock, y: d.fell }])) },
          ]}
        />
      </Panel>
      <Panel title="Average log-probability of the final choice" total={atTheEmbedding ? `${minus(atTheEmbedding.logProbability)} at the embedding, below the plotted range` : undefined}>
        <Lines
          height={200}
          x={depth}
          y={{ title: 'Natural logarithm of the probability, averaged over the positions', format: minus }}
          series={[{ name: 'The final choice, as the lens reads it', tone: 'orange', points: depths.filter(d => d.afterBlock > 0).map(d => ({ x: d.afterBlock, y: d.logProbability })) }]}
        />
      </Panel>
    </Figure>
  );
}
