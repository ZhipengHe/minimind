import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Frame, Heat, Join, Key, Lines, Panel, Tap, Wire, Words, type Mark, type Tone } from '../figures';
import { Choice } from '../stage';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const megabytes = (bytes: number) => `${(bytes / 1e6).toFixed(bytes < 1e7 ? 2 : 0)} MB`;

/** The colour of a run: one blue from light to full for the adapters in order of rank, orange for the run that trains every weight. */
export const rankTone = (place: number): Tone => (`ramp${Math.min(4, place + 1)}` as Tone);

// ---- One layer with an adapter beside it ------------------------------------------------

/** The layer of the paper's formula, drawn: the frozen matrix, and A and B beside it at a rank the reader chooses. */
export function AdapterDrawing({ size }: { size: number }) {
  const [rank, setRank] = useState(16);
  const side = 84;
  const thin = Math.max(2, (rank / size) * side);
  const matrix = size * size, pair = 2 * rank * size;
  return (
    <Figure
      title="One layer with an adapter beside it"
      label="A diagram of a linear layer with a LoRA adapter. The input goes through the frozen matrix and, beside it, through A and then B, and the two results are added. The rank can be changed."
      note="A and B are drawn to the scale of the matrix, except that neither is drawn thinner than 2 px."
    >
      <Controls>
        <Choice legend="Rank r" options={[1, 4, 16, 64, size / 2, size].map(r => ({ value: r, label: n(r) }))} value={rank} onChange={setRank} />
      </Controls>
      <Panel>
        <Diagram width={660} height={284} label={`The input x, ${n(size)} numbers, goes two ways. One way is the frozen matrix of ${n(size)} by ${n(size)}. The other is A, ${n(rank)} by ${n(size)}, then B, ${n(size)} by ${n(rank)}, then a fixed scale. The two results are added to give the output.`}>
          <Words x={8} y={121} strong>x</Words>
          <Words x={8} y={137}>{n(size)} numbers</Words>
          <Wire d="M88 125H112" arrow={false} />
          <Tap x={112} y={125} />
          <Wire d="M112 125V62H236" />
          <Box x={240} y={20} w={side} h={side} look="outline" name="W₀" sub={`${n(size)} × ${n(size)}`} />
          <Wire d="M324 62H520V113" />
          <Wire d="M112 125V196H176" />
          <Box x={180} y={196 - thin / 2} w={side} h={thin} tone="blue" r={Math.min(6, thin / 2)} />
          <Words x={222} y={196 + thin / 2 + 17} anchor="middle" strong>A</Words>
          <Words x={222} y={196 + thin / 2 + 32} anchor="middle">{n(rank)} × {n(size)}</Words>
          <Wire d="M264 196H326" />
          <Words x={295} y={187} anchor="middle">{n(rank)} {rank === 1 ? 'number' : 'numbers'}</Words>
          <Box x={330} y={196 - side / 2} w={thin} h={side} tone="blue" r={Math.min(6, thin / 2)} />
          <Words x={330 + thin / 2} y={255} anchor="middle" strong>B</Words>
          <Words x={330 + thin / 2} y={270} anchor="middle">{n(size)} × {n(rank)}</Words>
          <Wire d={`M${330 + thin} 196H520V137`} />
          <Words x={474} y={187} anchor="middle">times α / r</Words>
          <Join x={520} y={125} />
          <Wire d="M530 125H570" />
          <Words x={578} y={121} strong>h</Words>
          <Words x={578} y={137}>{n(size)} numbers</Words>
        </Diagram>
        <Key items={[{ name: 'kept as it is, never trained', mark: 'outline' }, { name: 'trained', tone: 'blue' }]} />
      </Panel>
      <Panel title="Numbers each holds">
        <Bars
          names="15rem"
          domain={[0, 2 * matrix]}
          format={n}
          rows={[
            { name: 'The matrix W₀', value: matrix, tone: 'soft' },
            { name: 'A and B together', detail: `${pct(pair / matrix, pair / matrix < 0.1 ? 2 : 0)} of the matrix`, value: pair, tone: 'blue' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Which matrices get an adapter ------------------------------------------------------

const PART: Record<string, string> = { q_proj: 'Attention', k_proj: 'Attention', v_proj: 'Attention', o_proj: 'Attention', gate_proj: 'Feed-forward', down_proj: 'Feed-forward', up_proj: 'Feed-forward', lm_head: 'Output layer' };

interface Kind { layer: string; shape: number[]; count: number; gets_an_adapter: boolean }

/** Every kind of linear layer in the model, drawn to one scale, with the square ones marked. */
export function MatrixShapes({ kinds, rank, modelWeights, adapterWeights }: { kinds: Kind[]; rank: number; modelWeights: number; adapterWeights: number }) {
  const unit = 34 / 768, top = 44, tallest = 150;
  let x = 18;
  const placed = kinds.map((k, i) => {
    const w = k.shape[1] * unit, full = k.shape[0] * unit, h = Math.min(full, tallest);
    const first = i === 0 || PART[kinds[i - 1].layer] !== PART[k.layer];
    if (first && i > 0) x += 16;
    const at = x;
    x += w + 30;
    return { ...k, x: at, w, h, cut: full > tallest, first };
  });
  const repeated = placed.filter(k => k.count > 1);
  const frameEnd = repeated[repeated.length - 1].x + repeated[repeated.length - 1].w + 12;
  return (
    <Figure
      title="Every kind of linear layer, and which get an adapter"
      label={`A diagram of the model's linear layers drawn to scale by the shape of their matrices. ${kinds.filter(k => k.gets_an_adapter).map(k => k.layer).join(' and ')} are square and get an adapter. The others are not square and get none.`}
      note={`Each matrix is drawn to one scale, as tall as its outputs and as wide as its inputs.${placed.some(k => k.cut) ? ' The output layer is drawn cut short.' : ''}`}
    >
      <Panel>
        <Diagram width={x + 26} height={236} label="The shapes of the matrices">
          <Frame x={6} y={22} w={frameEnd - 6} h={206} name={`in each of the ${repeated[0].count} blocks`} />
          {placed.map(k => (
            <g key={k.layer}>
              {k.first && <Words x={k.x} y={14} strong>{PART[k.layer]}</Words>}
              <Words x={k.x + k.w / 2} y={37} anchor="middle">{k.layer}</Words>
              <Box x={k.x} y={top} w={k.w} h={k.h} r={3} look={k.gets_an_adapter ? 'solid' : 'outline'} tone={k.gets_an_adapter ? 'blue' : undefined} />
              {k.cut && <path d={`M${k.x - 3} ${top + k.h - 30}L${k.x + k.w + 3} ${top + k.h - 40}V${top + k.h - 32}L${k.x - 3} ${top + k.h - 22}Z`} fill="var(--stage)" />}
              <Words x={k.x + k.w / 2} y={top + k.h + 15} anchor="middle">{n(k.shape[0])} × {n(k.shape[1])}</Words>
            </g>
          ))}
        </Diagram>
        <Key items={[{ name: 'square: gets an adapter', tone: 'blue' }, { name: 'not square: gets none', mark: 'outline' }]} />
      </Panel>
      <Panel title="Numbers that learn">
        <Bars
          names="15rem"
          format={n}
          rows={[
            { name: 'Full fine-tuning', detail: 'every weight', value: modelWeights, tone: 'soft' },
            { name: `Adapters at rank ${rank}`, detail: `${pct(adapterWeights / (modelWeights + adapterWeights), 2)} of the two together`, value: adapterWeights, tone: 'blue' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The runs at their last step --------------------------------------------------------

export interface EndOfRun { name: string; detail: string; tone: Tone; changes: { value: number; error: number }[] }

/** Every run's change in loss at its last saved step, on each of the three sets of text. */
export function RunsAtTheEnd({ sets, runs }: { sets: { name: string; startingLoss: number }[]; runs: EndOfRun[] }) {
  return (
    <Figure
      title="Each run’s last saved weights, against the released chat model"
      label={`Three dot charts, one for each set of text: ${sets.map(s => s.name).join(', ')}. Each shows the change in loss of every run with its standard error.`}
      note="The dashed line is the released chat model, and a dot left of it is a lower loss. The line through a dot is one standard error either side, over the texts."
    >
      {sets.map((set, i) => (
        <Panel key={set.name} title={set.name} total={`starting loss ${set.startingLoss.toFixed(3)}`}>
          <Dots
            names="13rem"
            axis="change in loss per text"
            format={v => signed(v)}
            formatError={e => e.toFixed(3)}
            formatTick={v => (v === 0 ? '0' : signed(v, 2))}
            reference={{ value: 0 }}
            rows={runs.map(r => ({ name: r.name, detail: i === 0 ? r.detail : undefined, tone: r.tone, value: r.changes[i].value, error: r.changes[i].error }))}
          />
        </Panel>
      ))}
    </Figure>
  );
}

// ---- How full fine-tuning's change is spread --------------------------------------------

interface SpectrumLayer { layer: string; shape: number[]; gets_an_adapter: boolean; relative_change: number; share_of_all_change: number; energy_in_top_directions: number[]; random_matrix_of_the_same_shape: number[] }

/** Where the change of full fine-tuning went, and how much of each matrix's change lies in its largest directions. */
export function ChangeBySpectrum({ directions, layers }: { directions: number[]; layers: SpectrumLayer[] }) {
  const [kept, setKept] = useState(directions.includes(16) ? 16 : directions[0]);
  const at = directions.indexOf(kept);
  const tone = (l: SpectrumLayer): Tone => (l.gets_an_adapter ? 'blue' : 'soft');
  const name = (l: SpectrumLayer) => <code>{l.layer}</code>;
  return (
    <Figure
      title="What full fine-tuning changed, by kind of matrix"
      label="Two bar charts over the kinds of matrix in the model: the share of all the change that each kind holds, and the share of each kind's change that lies in its largest directions, beside the same share for a matrix of random numbers."
      note="Shares are of the squared change, and the second chart averages over the matrices of a kind. “Of its size” compares lengths."
    >
      <Panel title="Share of all the change, with each kind’s change against its own size">
        <Bars names="15rem" format={v => pct(v, 1)} domain={[0, 1]} rows={layers.map(l => ({ name: name(l), detail: `${pct(l.relative_change, 2)} of its size`, value: l.share_of_all_change, tone: tone(l) }))} />
      </Panel>
      <Controls>
        <Choice legend="Largest directions counted" options={directions.map(k => ({ value: k, label: String(k) }))} value={kept} onChange={setKept} />
      </Controls>
      <Panel title={`Share of a matrix’s change in its top ${kept} ${kept === 1 ? 'direction' : 'directions'}`}>
        <Bars
          names="15rem"
          format={v => pct(v, 1)}
          domain={[0, 1]}
          rows={layers.map(l => ({ name: name(l), detail: `random ${pct(l.random_matrix_of_the_same_shape[at], 1)}`, value: l.energy_in_top_directions[at], against: l.random_matrix_of_the_same_shape[at], tone: tone(l) }))}
        />
        <Key items={[{ name: 'gets an adapter', tone: 'blue' }, { name: 'gets none', tone: 'soft' }, { name: 'a matrix of random numbers of that shape', mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

// ---- Throwing directions away -----------------------------------------------------------

interface Point { kept: number | null; change: number; error: number }

/** The gain that is left when full fine-tuning's change is cut to its top directions, beside the adapters trained at those ranks. */
export function CutsAndAdapters({ cuts, adapters, adaptedOnly, all }: { cuts: Point[]; adapters: Point[]; adaptedOnly: Point; all: number }) {
  const x = (p: Point) => p.kept ?? all;
  return (
    <Figure
      title="Change in loss on the held-back medical questions"
      label="A line chart of the change in loss against the number of directions kept, on a logarithmic axis: full fine-tuning's change cut to its top directions, and the adapters trained at ranks 1 to 64."
      note="Lower is better. A cut keeps that many directions in every matrix of the model; an adapter has that many in two kinds of matrix. The short lines through the points are one standard error either side. The list under the chart starts at each line’s own last point: all directions for the cuts, the highest rank for the adapters."
    >
      <Panel>
        <Lines
          x={{ title: 'Directions kept, or rank', log: true, domain: [1, all], ticks: [...cuts.map(x)], format: v => (v === all ? 'all' : n(v)) }}
          y={{ title: 'Change in loss per question, against the released chat model', format: v => (v === 0 ? '0' : signed(v, 3)), formatError: e => e.toFixed(3), domain: [Math.min(...cuts.map(c => c.change)) * 1.08, 0] }}
          series={[
            { name: 'Full fine-tuning’s change, cut to its top directions', tone: 'orange', points: cuts.map(c => ({ x: x(c), y: c.change, error: c.error })) },
            { name: 'Adapter trained at that rank', tone: 'blue', points: adapters.map(a => ({ x: x(a), y: a.change, error: a.error })) },
          ]}
          levels={[{ value: adaptedOnly.change, name: 'All of full fine-tuning’s change, in the adapted matrices only' }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- What the adapters did with their rank ----------------------------------------------

interface Adapter { rank: number; energy_in_the_top_direction: number; relative_change: number; size_against_the_full_run: number; overlap_with_the_full_run: number; overlap_by_chance: number }

/** Three measures of each adapter's change BA, by rank. */
export function AdaptersByRank({ adapters }: { adapters: Adapter[] }) {
  const rows = (value: (a: Adapter) => number, more: (a: Adapter) => Partial<Mark> = () => ({})): Mark[] =>
    adapters.map((a, i) => ({ name: `rank ${a.rank}`, value: value(a), tone: rankTone(i), ...more(a) }));
  return (
    <Figure
      title="What each adapter did with its rank"
      label="Three bar charts over the adapters of rank 1, 4, 16 and 64: the share of an adapter's change in its largest direction, the size of its change against full fine-tuning's change to the same matrices, and its overlap with full fine-tuning's top directions beside the overlap of random directions."
    >
      <Panel title="Share of its change in its single largest direction">
        <Bars names="5rem" domain={[0, 1]} format={v => pct(v, 1)} rows={rows(a => a.energy_in_the_top_direction)} />
      </Panel>
      <Panel title="Size of its change, in multiples of full fine-tuning’s change to the same matrices">
        <Bars names="13rem" format={v => `${v.toFixed(2)} times`} rows={rows(a => a.size_against_the_full_run, a => ({ against: 1, detail: `${pct(a.relative_change, 2)} of the matrix` }))} />
        <Key items={[{ name: 'the size of full fine-tuning’s change', mark: 'tick' }]} />
      </Panel>
      <Panel title="Share of its r output directions inside full fine-tuning’s top r">
        <Bars names="5rem" domain={[0, 1]} format={v => pct(v, 1)} rows={rows(a => a.overlap_with_the_full_run, a => ({ against: a.overlap_by_chance }))} />
        <Key items={[{ name: 'directions chosen at random', mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

interface Sides { rank: number; output_side: number; input_side: number; output_side_inside_the_top_64: number; input_side_inside_the_top_64: number; by_chance: number; by_chance_inside_the_top_64: number }

/** The overlap measured on both sides of the matrix, against the top r and against one fixed line. */
export function OverlapBySide({ fixed, adapters }: { fixed: number; adapters: Sides[] }) {
  return (
    <Figure
      title="How far an adapter’s directions lie inside full fine-tuning’s"
      label={`A grid of shares for the adapters of each rank: the output and input directions inside full fine-tuning's top r directions and inside its top ${fixed}, each beside the share that random directions would have.`}
      note="A bluer cell is a larger share."
    >
      <Panel title="Inside the top r">
        <Heat
          corner="Adapter"
          names="5rem"
          domain={[0, 0.6]}
          rows={adapters.map(a => `rank ${a.rank}`)}
          columns={['Output directions', 'Input directions', 'By chance']}
          values={adapters.map(a => [a.output_side, a.input_side, a.by_chance])}
          format={v => pct(v, 1)}
        />
      </Panel>
      <Panel title={`Inside the top ${fixed}`}>
        <Heat
          corner="Adapter"
          names="5rem"
          domain={[0, 0.6]}
          rows={adapters.map(a => `rank ${a.rank}`)}
          columns={['Output directions', 'Input directions', 'By chance']}
          values={adapters.map(a => [a.output_side_inside_the_top_64, a.input_side_inside_the_top_64, a.by_chance_inside_the_top_64])}
          format={v => pct(v, 1)}
        />
      </Panel>
    </Figure>
  );
}

// ---- The files --------------------------------------------------------------------------

/** The size of what each way of saving writes. */
export function FileSizes({ adapter, model, merged, rank }: { adapter: number; model: number; merged: number; rank: number }) {
  return (
    <Figure title="What is written to disk" label="A bar chart of three file sizes: the adapter file, the whole model, and the model with the adapter merged in.">
      <Panel>
        <Bars
          names="15rem"
          format={megabytes}
          rows={[
            { name: 'The adapter file', detail: `rank ${rank}`, value: adapter, tone: 'blue' },
            { name: 'The whole model', value: model, tone: 'soft' },
            { name: 'The model with the adapter merged in', value: merged, tone: 'soft' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The identity adapters --------------------------------------------------------------

export interface WriterRow { name: string; trainedOnIt: boolean; identityLoss: number; changes: (number | null)[] }

/** Each set of weights on the identity file, and what it did to the loss on the three other sets of text. */
export function IdentityAndTheRest({ writers, start, sets, marked }: { writers: WriterRow[]; start: number; sets: string[]; marked: string }) {
  const others = writers.filter(w => w.changes.some(c => c !== null));
  return (
    <Figure
      title="Seven sets of weights: the identity file, and everything else"
      label="A dot chart of the loss on the identity file for each set of weights, and a grid of each one's change in loss on the held-back medical questions, general conversations and pretraining text."
      note={`In the grid, orange is a lower loss than the released chat model’s and blue a higher one. ${marked}`}
    >
      <Panel title="Loss on the identity file">
        <Dots
          names="18rem"
          axis="loss per conversation"
          format={v => v.toFixed(2)}
          reference={{ value: start, name: 'the released chat model' }}
          rows={writers.map(w => ({ name: w.name, value: w.identityLoss, tone: w.trainedOnIt ? 'blue' : 'soft' }))}
        />
        <Key items={[{ name: 'trained on the identity file', tone: 'blue', mark: 'dot' }, { name: 'not trained on it', tone: 'soft', mark: 'dot' }]} />
      </Panel>
      <Panel title="Change in loss on other text, against the released chat model">
        <Heat signed corner="Weights" names="18rem" rows={others.map(w => w.name)} columns={sets} values={others.map(w => w.changes)} format={v => signed(v)} />
      </Panel>
    </Figure>
  );
}
