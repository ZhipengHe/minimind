import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Frame, Heat, Join, Key, Lines, Panel, Shares, Tap, Wire, Words, type Tone } from '../figures';
import { Choice } from '../stage';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2).replace('-', '−');
const f3 = (v: number) => v.toFixed(3).replace('-', '−');
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const power = (v: number) => v.toExponential(1).replace('-', '−');

/** The colour of a saved set of weights: the untrained model, a save of the second run, or a save of the first. */
const saveTone = (save: { step: number; from_the_second_run: boolean }): Tone => (save.step === 0 ? 'soft' : save.from_the_second_run ? 'aqua' : 'blue');
const SAVES_KEY = [
  { name: 'saved by the first run', tone: 'blue' as Tone, mark: 'dot' as const },
  { name: 'saved by the second run', tone: 'aqua' as Tone, mark: 'dot' as const },
  { name: 'the untrained model', tone: 'soft' as Tone, mark: 'dot' as const },
];

// ---- One step of the loop ---------------------------------------------------------------

/** What one pass of the trainer's loop does with a batch, and the part that runs only when a group of batches is complete. */
export function StepDrawing({ texts, window, accumulation, clip }: { texts: number; window: number; accumulation: number; clip: number }) {
  const [place, setPlace] = useState<'earlier' | 'last'>('last');
  const off = place === 'earlier';
  return (
    <Figure
      title="One step of the loop"
      label={`A diagram of one training step. A batch of ${texts} texts goes through the forward pass, the loss is divided by ${accumulation}, and the backward pass adds its gradient to the stored gradient. On the last step of a group the stored gradient is clipped, AdamW moves the weights at the learning rate of that step, and the store is emptied. The place of the step in its group can be changed.`}
    >
      <Controls>
        <Choice legend={`This step, in its group of ${accumulation}, is`} options={[{ value: 'earlier', label: 'not the last' }, { value: 'last', label: 'the last' }]} value={place} onChange={setPlace} />
      </Controls>
      <Panel>
        <Diagram
          width={656}
          height={292}
          label={`One batch, ${texts} texts of ${window} tokens each, goes into the forward pass, which computes in 16-bit arithmetic from weights kept in 32 bits. The loss plus aux_loss is divided by ${accumulation} and the backward pass adds its gradient to the stored gradient. ${off ? 'On this step the learning rate is set and nothing else happens.' : `On this step the stored gradient is clipped to a length of at most ${clip}, AdamW moves the weights at the learning rate the schedule gives for this step, and the store is emptied.`}`}
        >
          <Box x={10} y={34} w={112} h={44} name="one batch" sub={`${texts} texts`} />
          <Words x={66} y={93} anchor="middle">{window} tokens each</Words>
          <Wire d="M122 56H135" />
          <Box x={138} y={34} w={112} h={44} name="forward pass" sub="16-bit arithmetic" />
          <Wire d="M250 56H263" />
          <Box x={266} y={34} w={112} h={44} name="loss" sub="+ aux_loss" />
          <Words x={322} y={93} anchor="middle">aux_loss is zero</Words>
          <Words x={322} y={107} anchor="middle">for the dense model</Words>
          <Wire d="M378 56H391" />
          <Box x={394} y={34} w={112} h={44} name="backward pass" sub={`on loss ÷ ${accumulation}`} />
          <Wire d="M506 56H566V98" />
          <Join x={566} y={110} />
          <Wire d="M566 120V146" />
          <Box x={522} y={150} w={124} h={44} name="stored gradient" sub="sum of the group" />
          <Wire d="M622 150V110H578" />

          <Frame x={258} y={118} w={254} h={90} />
          <Words x={268} y={135}>only on the last step of a group</Words>
          <Wire d="M522 172H509" dim={off} />
          <Box x={394} y={150} w={112} h={44} name="clip" sub={`length at most ${clip}`} dim={off} />
          <Wire d="M394 172H381" dim={off} />
          <Box x={266} y={150} w={112} h={44} name="AdamW step" sub="moves the weights" dim={off} />
          <Wire d="M266 172H253" dim={off} />
          <Box x={138} y={150} w={112} h={44} tone="blue" name="weights" sub="kept in 32 bits" />
          <Wire d="M194 150V82" />

          <Box x={266} y={238} w={112} h={44} name="learning rate" sub="from the schedule" />
          <Wire d="M322 238V198" dim={off} />
          <Words x={388} y={256}>set at every step,</Words>
          <Words x={388} y={271}>used only at an update</Words>
          <g opacity={off ? 0.4 : undefined}>
            <Words x={584} y={211} anchor="middle">emptied after</Words>
            <Words x={584} y={225} anchor="middle">the update</Words>
          </g>
        </Diagram>
        <Key items={[{ name: 'the weights, the only thing trained', tone: 'blue' }]} />
      </Panel>
    </Figure>
  );
}

// ---- What AdamW does with one weight's gradient -----------------------------------------

/** One update of one weight: the two running averages, their ratio, the learning rate, and the decay beside them. */
export function OptimizerDrawing({ keepsOfGradient, keepsOfSquare, decay, epsilon }: { keepsOfGradient: number; keepsOfSquare: number; decay: number; epsilon: number }) {
  const [factor, setFactor] = useState(1);
  const rest = (keeps: number) => Number((1 - keeps).toPrecision(3));
  return (
    <Figure
      title="One update of one weight"
      label="A diagram of AdamW for one weight. The gradient goes into a running average of the gradient and a running average of its square. The first is divided by the square root of the second, the ratio is multiplied by the learning rate, and the result is subtracted from the weight, which is also multiplied by a decay factor. Every gradient can be multiplied by 10 or 100, which leaves the ratio as it was."
      note={`ε is ${epsilon.toExponential(0).replace('-', '−')}. The ratio keeps its value only while √v is large beside ε.`}
    >
      <Controls>
        <Choice legend="Every gradient of this weight, multiplied by" options={[1, 10, 100].map(k => ({ value: k, label: n(k) }))} value={factor} onChange={setFactor} />
      </Controls>
      <Panel>
        <Diagram
          width={660}
          height={228}
          label={`The gradient g of one weight goes into m, which becomes ${keepsOfGradient} m plus ${rest(keepsOfGradient)} g, and into v, which becomes ${keepsOfSquare} v plus ${rest(keepsOfSquare)} g squared. m is divided by the square root of v plus ε, the ratio is multiplied by the learning rate of this step, and the product is subtracted from the weight. The weight is also multiplied by 1 minus ${decay} times the learning rate.${factor > 1 ? ` With every gradient ${n(factor)} times as large, m is ${n(factor)} times as large, v is ${n(factor * factor)} times as large, and the ratio is unchanged.` : ''}`}
        >
          <Words x={8} y={122} strong>g</Words>
          <Words x={8} y={140}>one weight’s</Words>
          <Words x={8} y={154}>gradient</Words>
          <Wire d="M22 118H104" arrow={false} />
          <Tap x={104} y={118} />
          <Wire d="M104 118V58H136" />
          <Wire d="M104 118V178H136" />

          <Box x={140} y={36} w={176} h={44} name="m, the average of g" sub={`${keepsOfGradient} m + ${rest(keepsOfGradient)} g`} />
          <Box x={140} y={156} w={176} h={44} name="v, the average of g²" sub={`${keepsOfSquare} v + ${rest(keepsOfSquare)} g²`} />
          {factor > 1 && (
            <>
              <Words x={228} y={96} anchor="middle" strong>{n(factor)} times as large</Words>
              <Words x={228} y={216} anchor="middle" strong>{n(factor * factor)} times as large</Words>
            </>
          )}
          <Wire d="M316 58H392V92" />
          <Wire d="M316 178H392V144" />
          <Box x={322} y={96} w={140} h={44} name="m ÷ (√v + ε)" sub={factor > 1 ? 'unchanged' : 'both corrected first'} lit={factor > 1} />

          <Words x={494} y={62} anchor="middle">learning rate</Words>
          <Words x={494} y={76} anchor="middle">of this step</Words>
          <Wire d="M494 84V106" />
          <Wire d="M462 118H482" />
          <Join x={494} y={118} sign="×" />
          <Wire d="M504 118H530" />
          <Box x={534} y={96} w={106} h={44} tone="blue" name="weight" sub="step subtracted" />
          <Words x={587} y={160} anchor="middle">also multiplied by</Words>
          <Words x={587} y={174} anchor="middle">1 − {decay} × the rate</Words>
        </Diagram>
        <Key items={[{ name: 'the weight being trained', tone: 'blue' }]} />
      </Panel>
    </Figure>
  );
}

// ---- The first update, measured ---------------------------------------------------------

interface FirstUpdateMeasured {
  epsilon: number; weights: number; gradient_size_before_the_clip: number; median_gradient_after_the_clip: number;
  median_move_in_learning_rates: number; share_within_5_percent_of_the_learning_rate: number; share_moved_less_than_half: number; share_not_moved: number;
}

/** The trainer's first update: the gradient before and after the clip, how far the weights moved, and how small a gradient has to be for ε to matter. */
export function FirstUpdate({ update, clip }: { update: FirstUpdateMeasured; clip: number }) {
  const within = update.share_within_5_percent_of_the_learning_rate, under = update.share_moved_less_than_half;
  return (
    <Figure
      title="The first update"
      label={`Three charts of the trainer's first update: the length of the accumulated gradient before and after the clip, the shares of the ${n(update.weights)} weights by how far they moved in learning rates, and the median size of one weight's gradient beside ε on a logarithmic axis.`}
    >
      <Panel title="Length of the accumulated gradient">
        <Bars
          names="11rem"
          format={f2}
          rows={[
            { name: 'Before the clip', value: update.gradient_size_before_the_clip, tone: 'blue' },
            { name: 'After the clip', value: Math.min(update.gradient_size_before_the_clip, clip), tone: 'blue' },
          ]}
        />
      </Panel>
      <Panel title={`How far each of the ${n(update.weights)} weights moved`} total={`median ${f3(update.median_move_in_learning_rates)} learning rates`}>
        <Shares
          format={v => pct(v, 2)}
          parts={[
            { name: 'by the learning rate, to within 5%', value: within, tone: 'ramp4' },
            { name: 'by at least half of it, but not within 5%', value: 1 - within - under, tone: 'ramp2' },
            { name: `by less than half of it (${pct(update.share_not_moved, 2)} did not move at all)`, value: under, tone: 'ramp1' },
          ]}
        />
      </Panel>
      <Panel title="Size of one weight’s gradient, beside ε">
        <Dots
          names="17rem"
          log
          axis="size of the gradient, on a logarithmic axis"
          format={power}
          formatTick={v => `1e${Math.round(Math.log10(v))}`.replace('-', '−')}
          rows={[
            { name: 'Median gradient after the clip', value: update.median_gradient_after_the_clip, tone: 'blue' },
            { name: 'A gradient of 19 ε', detail: 'moves a weight by 95% of the rate', value: 19 * update.epsilon, tone: 'soft' },
            { name: 'ε', value: update.epsilon, tone: 'soft' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The first logged losses ------------------------------------------------------------

/** The loss logged at each of the first steps, which falls only where an update has been made. */
export function FirstSteps({ steps, losses, group }: { steps: number[]; losses: number[]; group: number }) {
  return (
    <Figure
      title="The second run’s first logged losses"
      label={`A line chart of the loss the trainer logged at each of the first ${steps.length} steps of the second run. The loss stays level for ${group} steps and drops after each update.`}
    >
      <Panel>
        <Lines
          height={200}
          x={{ title: 'Step', ticks: steps.filter(s => s === 1 || s % group === 0) }}
          y={{ title: 'Logged loss of the step’s batch, nats per token' }}
          series={[{ name: 'Logged loss', tone: 'aqua', points: steps.map((s, i) => ({ x: s, y: losses[i] })) }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Every save on the same later texts -------------------------------------------------

interface SavedWeights {
  step: number; updates_so_far: number; from_the_second_run: boolean; logged_loss: number | null;
  loss_on_late_texts: number; loss_on_late_texts_standard_error: number;
}

/** The loss of each saved set of weights on one fixed set of later texts, beside the loss the trainer logged at that step. */
export function SavesOnLaterTexts({ saves }: { saves: SavedWeights[] }) {
  return (
    <Figure
      title="Every saved set of weights on the same later texts"
      label={`A dot chart of the loss of ${saves.length} saved sets of weights on the same later texts, from the untrained model to the end of the run, each beside the loss the trainer logged at that step.`}
      note="± is one standard error over the texts."
    >
      <Panel>
        <Dots
          names="16rem"
          axis="loss, nats per token"
          format={f3}
          rows={saves.map(s => ({
            name: `step ${n(s.step)}`,
            detail: s.logged_loss === null ? 'untrained' : `${n(s.updates_so_far)} updates, logged ${f3(s.logged_loss)}`,
            value: s.loss_on_late_texts,
            error: s.loss_on_late_texts_standard_error,
            against: s.logged_loss ?? undefined,
            tone: saveTone(s),
          }))}
        />
        <Key items={[...SAVES_KEY, { name: 'the loss the trainer logged at that step', mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

// ---- Three ways to take context away ----------------------------------------------------

const DRAWN_TOKENS = 20;
/** A fixed order for the shuffled row: every number from 1 to 19 once. */
const SHUFFLED = [7, 15, 3, 11, 19, 1, 9, 17, 5, 13, 2, 10, 18, 6, 14, 4, 12, 16, 8];

/** The context of one target as the model reads it whole, and as each of the three tests changes it. */
export function ContextDrawing({ cuts }: { cuts: number[] }) {
  const drawable = cuts.filter(k => k < DRAWN_TOKENS), left = cuts.filter(k => k >= DRAWN_TOKENS);
  const [kept, setKept] = useState(drawable.includes(4) ? 4 : drawable[0]);
  const earlier = DRAWN_TOKENS - kept;
  const cell = 24, pitch = 26, gap = 4, start = 10, first = start + pitch + gap;
  const lastFrom = first + earlier * pitch + gap, target = first + DRAWN_TOKENS * pitch + 2 * gap;
  const numbers = Array.from({ length: DRAWN_TOKENS }, (_, i) => i + 1);
  const keptInWords = kept === 1 ? `token ${DRAWN_TOKENS}` : `tokens ${earlier + 1} to ${DRAWN_TOKENS}`;
  // each row has its name on a line of its own, and the first row has the names of its two parts under it
  const rows = [
    { name: 'Everything before', y: 22 },
    { name: 'Earlier tokens dropped', y: 92 },
    { name: 'Earlier tokens replaced', y: 148 },
    { name: 'Earlier tokens shuffled', y: 204 },
  ];
  const token = (x: number, y: number, name?: string | number, tone: Tone = 'blue') => <Box key={`${x}-${y}`} x={x} y={y} w={cell} h={cell} r={3} tone={tone} name={name === undefined ? undefined : String(name)} />;
  return (
    <Figure
      title="One target, and four contexts to predict it from"
      label={`A diagram of a text of ${DRAWN_TOKENS} tokens before a target token, drawn four times: whole, with the tokens before the last ${kept} dropped, with them replaced by tokens of another text, and with them put in a random order. The number of tokens kept in place can be changed.`}
      note={`The text is drawn with ${DRAWN_TOKENS} tokens before the target${left.length > 0 ? `, which leaves no room to draw the last ${left.join(' or ')} kept` : ''}.`}
    >
      <Controls>
        <Choice legend="Tokens kept before the target" options={drawable.map(k => ({ value: k, label: `the last ${k}` }))} value={kept} onChange={setKept} />
      </Controls>
      <Panel>
        <Diagram
          width={600}
          height={236}
          label={`Everything before: the start marker, tokens 1 to ${DRAWN_TOKENS} in order, then the target. Dropped: the start marker, ${keptInWords}, then the target. Replaced: the start marker, ${earlier} tokens of another text, ${keptInWords}, then the target. Shuffled: the start marker, tokens 1 to ${earlier} in a random order, ${keptInWords} in place, then the target.`}
        >
          <Words x={first} y={rows[0].y + cell + 14}>earlier tokens</Words>
          <Words x={target - 2 * gap} y={rows[0].y + cell + 14} anchor="end">the last {kept}</Words>
          {rows.map((row, r) => (
            <g key={row.name}>
              <Words x={start} y={row.y - 8} strong>{row.name}</Words>
              {token(start, row.y, undefined, 'soft')}
              {r !== 1 && numbers.slice(0, earlier).map((v, i) => token(first + i * pitch, row.y, r === 0 ? v : r === 3 ? SHUFFLED.filter(s => s <= earlier)[i] : undefined, r === 2 ? 'orange' : 'blue'))}
              {numbers.slice(earlier).map((v, i) => token((r === 1 ? first : lastFrom) + i * pitch, row.y, v))}
              <Box x={r === 1 ? first + kept * pitch + gap : target} y={row.y} w={cell} h={cell} r={3} look="outline" name="?" />
            </g>
          ))}
        </Diagram>
        <Key items={[{ name: 'start marker', tone: 'soft' }, { name: 'the text’s own tokens, numbered in order', tone: 'blue' }, { name: 'tokens of another text', tone: 'orange' }, { name: 'the target', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

// ---- What each of the three tests costs, save by save -----------------------------------

type Way = 'with_start_marker' | 'earlier_tokens_from_another_text' | 'earlier_tokens_shuffled';
interface ContextOfASave { step: number; context: { whole: number } & Record<Way, Record<string, number>> }

/** For every save, the loss with context taken away minus the loss with everything before, by how much was kept. */
export function ContextCosts({ saves, cuts }: { saves: ContextOfASave[]; cuts: number[] }) {
  const ways: { way: Way; title: string; kept: number[] }[] = [
    { way: 'with_start_marker', title: 'Earlier tokens dropped', kept: cuts },
    { way: 'earlier_tokens_from_another_text', title: 'Earlier tokens replaced', kept: cuts },
    // the shuffled test has one more column: nothing kept in place but the start marker
    { way: 'earlier_tokens_shuffled', title: 'Earlier tokens shuffled', kept: [0, ...cuts] },
  ];
  const cost = (s: ContextOfASave, way: Way, k: number) => s.context[way][String(k)] - s.context.whole;
  const largest = Math.max(...ways.flatMap(w => saves.flatMap(s => w.kept.map(k => cost(s, w.way, k)))));
  return (
    <Figure
      title="What taking context away costs, save by save"
      label={`Three grids, one for each test: earlier tokens dropped, replaced, and shuffled. Each has a row for every one of ${saves.length} saves and a column for every amount of context kept, and a cell holds the loss with that context minus the loss with everything before.`}
      note="A cell is the loss with that context minus the loss with everything before, in nats per target token. A bluer cell is a larger cost."
    >
      {ways.map(w => (
        <Panel key={w.way} title={w.title}>
          <Heat
            corner="Kept"
            names="6.5rem"
            domain={[0, largest]}
            rows={saves.map(s => `step ${n(s.step)}`)}
            columns={w.kept.map(k => (k === 0 ? 'None in order' : `Last ${k}`))}
            values={saves.map(s => w.kept.map(k => cost(s, w.way, k)))}
            format={v => (Math.abs(v) < 0.005 ? '0.00' : f2(v))}
          />
        </Panel>
      ))}
    </Figure>
  );
}

/** One token of context: a table of pairs of tokens against the trained model with its context taken away. */
export function OneTokenOfContext({ countTable, dropped, replaced }: { countTable: number; dropped: number; replaced: number }) {
  return (
    <Figure
      title="One token of context: a count table beside the final weights"
      label="A bar chart of the loss on the same targets from one token of context: a table of which token follows which, and this run's final weights with the earlier tokens dropped and with them replaced."
    >
      <Panel title="Loss on the same targets, nats per token">
        <Bars
          names="17rem"
          format={f2}
          rows={[
            { name: 'Table of which token follows which', value: countTable, tone: 'soft' },
            { name: 'Final weights, earlier tokens dropped', value: dropped, tone: 'blue' },
            { name: 'Final weights, earlier tokens replaced', value: replaced, tone: 'blue' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The trace of one use, group by group -----------------------------------------------

export interface AgedTexts {
  name: string;
  /** The share of these texts' gradient that the optimizer has applied, or null when it has applied all of it. */
  applied: number | null;
  /** One entry per snapshot: the loss against texts not yet used, and its standard error. */
  traces: { value: number; error: number }[];
}

/** For each group of texts by how long ago the run used them: the loss against unused texts at each snapshot, and how much of their gradient has been applied. */
export function TraceByAge({ steps, groups }: { steps: number[]; groups: AgedTexts[] }) {
  const errors = new Map(groups.flatMap(g => g.traces.map(t => [t.value, t.error] as [number, number])));
  return (
    <Figure
      title="The trace, group by group"
      label={`A grid of the loss on texts used a given number of steps before a snapshot, against texts not yet used, for the snapshots of steps ${steps.map(n).join(', ')}, and a bar chart of the share of each group's gradient that the optimizer has applied.`}
      note="In the grid, orange is a lower loss than on the texts not yet used, and a deeper orange a lower one."
    >
      <Panel title="Loss against texts not yet used, nats per token, mean ± standard error">
        <Heat
          signed
          corner="Texts used"
          names="11rem"
          rows={groups.map(g => g.name)}
          columns={steps.map(s => `Snapshot of step ${n(s)}`)}
          values={groups.map(g => g.traces.map(t => t.value))}
          format={v => `${signed(v)} ± ${f3(errors.get(v) ?? 0)}`}
        />
      </Panel>
      <Panel title="Share of their gradient applied so far">
        <Bars
          names="11rem"
          domain={[0, 1]}
          format={v => pct(v)}
          rows={groups.map(g => ({ name: g.name, value: g.applied ?? 1, shown: g.applied === null ? 'all' : undefined, tone: 'soft' }))}
        />
      </Panel>
    </Figure>
  );
}

// ---- The length of the gradient, save by save -------------------------------------------

interface GradientsOfASave { step: number; from_the_second_run: boolean; update_gradient_sizes?: number[] }

/** The lengths of the accumulated gradients measured at each save, against the clip's threshold. */
export function GradientLengths({ saves, clip }: { saves: GradientsOfASave[]; clip: number }) {
  const measured = saves.filter((s): s is GradientsOfASave & { update_gradient_sizes: number[] } => s.update_gradient_sizes !== undefined);
  const longest = Math.max(...measured.flatMap(s => s.update_gradient_sizes));
  return (
    <Figure
      title="The length of the accumulated gradient, save by save"
      label={`A dot chart of the lengths of the accumulated gradients measured at ${measured.length} saves, the longest and the shortest at each, against the clip's threshold of ${clip}.`}
      note="A dot is the longest of the gradients measured at a save, and the printed range runs from the shortest to the longest."
    >
      <Panel>
        <Dots
          names="13rem"
          axis="length of the accumulated gradient"
          domain={[0, Math.ceil(longest)]}
          format={f2}
          formatTick={v => String(v)}
          reference={{ value: clip, name: `the clip’s threshold, ${clip}` }}
          rows={measured.map(s => {
            const sizes = s.update_gradient_sizes, above = sizes.filter(v => v > clip).length;
            return {
              name: `step ${n(s.step)}`,
              detail: above > 0 ? `${above} of ${sizes.length} above ${clip}` : undefined,
              value: Math.max(...sizes),
              against: Math.min(...sizes),
              shown: `${f2(Math.min(...sizes))} to ${f2(Math.max(...sizes))}`,
              tone: saveTone(s),
            };
          })}
        />
        <Key items={[...SAVES_KEY, { name: 'the shortest gradient measured at that save', mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

// ---- What a save writes and a resume reads ----------------------------------------------

/** The three files of a save, what each holds, and which of them a resumed run reads back. */
export function SaveDrawing() {
  const [doing, setDoing] = useState<'saving' | 'resuming'>('saving');
  const saving = doing === 'saving';
  const across = (y: number) => (saving ? `M186 ${y}H396` : `M400 ${y}H190`);
  return (
    <Figure
      title="What a save writes, and what a resume reads back"
      label="A diagram of the trainer's state and its three files. A save writes the weights rounded to 16 bits twice, to out and to checkpoints, and writes the weights in 32 bits, AdamW's two averages, the epoch and the step to the resume file. A resume reads the resume file back. The stored gradient is in no file. The direction can be changed."
    >
      <Controls>
        <Choice legend="The trainer is" options={[{ value: 'saving', label: 'saving' }, { value: 'resuming', label: 'resuming' }]} value={doing} onChange={setDoing} />
      </Controls>
      <Panel>
        <Diagram
          width={660}
          height={408}
          label={saving
            ? 'The weights, kept in 32 bits, are rounded to 16 bits and written to a file in out and again to a file in checkpoints. The same weights in 32 bits, AdamW’s two averages, the epoch, the step and the scaler’s state are written to the resume file in checkpoints. The stored gradient goes into no file.'
            : 'The resume file gives back the weights in 32 bits, AdamW’s two averages, the epoch, the step and the scaler’s state. The two files of 16-bit weights are not read. The stored gradient starts empty, the same shuffle is made again, the batches already used are skipped, and the learning rate is recomputed from the step.'}
        >
          <Words x={520} y={13} anchor="middle">what every later stage loads</Words>
          <Box x={400} y={20} w={240} h={44} tone="blue" name="weights in 16 bits" sub="in out/" dim={!saving} />
          <Box x={400} y={78} w={240} h={44} tone="blue" name="the same again" sub="in checkpoints/" dim={!saving} />
          {saving && (
            <>
              <Tap x={240} y={182} />
              <Wire d="M240 182V42H396" />
              <Tap x={240} y={100} />
              <Wire d="M240 100H396" />
              <Words x={250} y={75}>rounded to 16 bits</Words>
            </>
          )}

          <Words x={10} y={150}>in the running trainer</Words>
          <Box x={10} y={160} w={176} h={44} tone="blue" name="weights" sub="32-bit" />
          <Box x={10} y={214} w={176} h={44} name="AdamW’s two averages" sub="for every weight" />
          <Box x={10} y={268} w={176} h={44} name="epoch and step" sub="and the scaler’s state" />
          <Box x={10} y={336} w={176} h={44} look="dashed" name="stored gradient" sub={saving ? 'not saved' : 'starts empty'} />

          <Frame x={388} y={146} w={264} h={202} name="the resume file, in checkpoints/" />
          <Box x={400} y={160} w={240} h={44} tone="blue" name="weights" sub="32-bit, as trained" />
          <Box x={400} y={214} w={240} h={44} name="AdamW’s two averages" />
          <Box x={400} y={268} w={240} h={44} name="epoch and step" sub="and the scaler’s state" />
          <Wire d={across(182)} />
          <Wire d={across(236)} />
          <Wire d={across(290)} />

          {saving ? <Words x={400} y={368}>the stored gradient goes into no file</Words> : (
            <>
              <Words x={400} y={368}>the same shuffle is made again,</Words>
              <Words x={400} y={383}>the batches already used are skipped,</Words>
              <Words x={400} y={398}>and the learning rate is recomputed</Words>
            </>
          )}
        </Diagram>
        <Key items={[{ name: 'the model’s weights', tone: 'blue' }]} />
      </Panel>
    </Figure>
  );
}

// ---- The final weights, as trained and as saved -----------------------------------------

interface RoundingMeasured {
  texts: number; loss_full_precision: number; loss_half_precision: number; mean_difference: number; difference_standard_error: number;
  largest_weight_difference: number; largest_weight: number;
}

/** What rounding the final weights to 16 bits changes: the loss, the difference text by text, and the weights themselves. */
export function RoundedWeights({ rounding }: { rounding: RoundingMeasured }) {
  return (
    <Figure
      title="The final weights, as trained and as saved"
      label={`Three charts: the loss of the final weights in 32 bits and rounded to 16 bits on the same ${n(rounding.texts)} texts, the mean difference between the two per text with its standard error, and the largest change to any one weight beside the largest weight.`}
      note="± is one standard error over the texts."
    >
      <Panel title={`Loss on the same ${n(rounding.texts)} texts, nats per token`}>
        <Bars
          names="11rem"
          format={v => v.toFixed(5)}
          rows={[
            { name: 'As trained, 32-bit', value: rounding.loss_full_precision, tone: 'blue' },
            { name: 'As saved, 16-bit', value: rounding.loss_half_precision, tone: 'blue' },
          ]}
        />
      </Panel>
      <Panel title="Difference per text, as saved minus as trained">
        <Dots
          names="11rem"
          axis="millionths of a nat per token"
          format={v => v.toFixed(1).replace('-', '−')}
          reference={{ value: 0, name: 'no difference' }}
          rows={[{ name: 'Mean over the texts', value: rounding.mean_difference * 1e6, error: rounding.difference_standard_error * 1e6, tone: 'blue' }]}
        />
      </Panel>
      <Panel title="The weights themselves">
        <Bars
          names="15rem"
          format={v => (v < 0.01 ? power(v) : f2(v))}
          rows={[
            { name: 'Largest weight, without its sign', value: rounding.largest_weight, tone: 'soft' },
            { name: 'Largest change to any one weight', value: rounding.largest_weight_difference, tone: 'blue' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Beside the released weights --------------------------------------------------------

export interface ScoredWeights { name: string; tone: Tone; onLaterTexts: number; error: number; fromOneToken: number; fromEverything: number }

/** This run's final weights and two released files on the same texts and targets. */
export function BesideReleased({ weights, cut }: { weights: ScoredWeights[]; cut: number }) {
  const top = Math.max(...weights.flatMap(w => [w.onLaterTexts + w.error, w.fromOneToken, w.fromEverything]));
  const rows = (value: (w: ScoredWeights) => number, error?: (w: ScoredWeights) => number) => weights.map(w => ({ name: w.name, tone: w.tone, value: value(w), error: error?.(w) }));
  return (
    <Figure
      title="This run’s final weights beside two released files"
      label={`Three bar charts over this run's final weights and two released files: the loss on the later texts, the loss on the targets from the previous ${cut} token alone, and the loss on the targets from everything before.`}
      note="± is one standard error over the texts."
    >
      <Panel title="Loss on the later texts, nats per token">
        <Bars names="16rem" domain={[0, top]} format={f3} rows={rows(w => w.onLaterTexts, w => w.error)} />
      </Panel>
      <Panel title={`Loss on the targets from the previous ${cut} token alone, nats per token`}>
        <Bars names="16rem" domain={[0, top]} format={f2} rows={rows(w => w.fromOneToken)} />
      </Panel>
      <Panel title="Loss on the targets from everything before, nats per token">
        <Bars names="16rem" domain={[0, top]} format={f2} rows={rows(w => w.fromEverything)} />
      </Panel>
    </Figure>
  );
}
