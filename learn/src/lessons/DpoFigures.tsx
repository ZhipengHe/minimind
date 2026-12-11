import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Frame, Key, Lines, Panel, Shares, Tap, Wire, Words, type Mark, type Series, type Tone } from '../figures';
import { Choice } from '../stage';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const RAISED = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const raised = (power: number) => `${power < 0 ? '⁻' : ''}${[...String(Math.abs(power))].map(c => RAISED[Number(c)]).join('')}`;
/** A small number as a multiple of a power of ten, an ordinary one to three decimals. */
const sci = (v: number) => {
  if (v === 0) return '0';
  if (Math.abs(v) >= 0.01) return v.toFixed(3);
  const [digits, power] = v.toExponential(1).split('e');
  return `${digits} × 10${raised(Number(power))}`;
};
/** A value without the zeros that end it, for the ticks of a formula's curve. */
const short = (v: number) => String(Number(v.toFixed(3))).replace('-', '−');
const powerOfTen = (v: number) => (v >= 0.01 ? String(v) : `10${raised(Math.round(Math.log10(v)))}`);
/** Names every second power of ten, so the ticks of a long logarithmic axis do not run into each other on a phone. */
const everyOtherPower = (v: number) => (Math.round(Math.log10(v)) % 2 === 0 ? powerOfTen(v) : '');

/** The colour of a run: one blue from light to full for the learning rates in rising order. */
export const rateTone = (place: number): Tone => (`ramp${Math.min(4, place + 1)}` as Tone);
// The chosen reply is aqua and the rejected reply orange in every figure of the lesson. Blue is the
// policy and whatever is read from its 32-bit weights. The quiet grey is a 16-bit reading of the
// same thing (the forward pass, the saved file) and the spacing of a number type.
const CHOSEN: Tone = 'aqua', REJECTED: Tone = 'orange';

// ---- One pair through two models ---------------------------------------------------------

/** Where one path is subtracted from another: the kit's joining circle with a minus sign in it. */
function Difference({ x, y }: { x: number; y: number }) {
  return (
    <g className="fig-join">
      <circle className="fig-join__shape" cx={x} cy={y} r={10} />
      <path className="fig-join__sign" d={`M${x - 5} ${y}H${x + 5}`} />
    </g>
  );
}

/** What dpo_loss computes for one pair: four summed log-probabilities, two gaps, their difference u, and the loss on u. */
export function PairThroughTwoModels({ beta, pairsInABatch }: { beta: number; pairsInABatch: number }) {
  return (
    <Figure
      title="One pair through the policy and the reference"
      label="A diagram of the loss for one pair of replies. The same two sequences go through the policy, which is trained, and through the reference, which is a fixed copy, and the loss is computed from the four log-probabilities that come out."
      note="At each minus sign the lower input is subtracted from the upper one."
    >
      <Panel>
        <Diagram
          width={660}
          height={250}
          label="The question with the chosen reply and the question with the rejected reply both go through the policy and through the reference. Each model gives one log-probability for each reply, summed over the reply's tokens. In each model the rejected reply's is subtracted from the chosen reply's: that is the policy's gap and the reference's gap. The reference's gap is subtracted from the policy's gap, which gives u. The loss of the pair is minus the logarithm of the sigmoid of beta times u."
        >
          <Frame x={6} y={84} w={150} h={112} name="one pair" />
          <Box x={12} y={98} w={68} h={24} r={4} look="outline" name="question" />
          <Box x={82} y={98} w={68} h={24} r={4} tone={CHOSEN} name="chosen" />
          <Box x={12} y={132} w={68} h={24} r={4} look="outline" name="question" />
          <Box x={82} y={132} w={68} h={24} r={4} tone={REJECTED} name="rejected" />
          <Words x={8} y={216}>{`${n(pairsInABatch)} pairs in a batch,`}</Words>
          <Words x={8} y={231}>{`${n(2 * pairsInABatch)} sequences`}</Words>

          <Wire d="M156 140H172" arrow={false} />
          <Tap x={172} y={140} />
          <Wire d="M172 140V70H184" />
          <Wire d="M172 140V210H184" />
          <Box x={188} y={44} w={92} h={52} tone="blue" name="Policy" sub="trained" />
          <Box x={188} y={184} w={92} h={52} look="outline" name="Reference" sub="fixed copy" />

          <Words x={300} y={18}>a reply’s log-probability, summed over its tokens</Words>
          <Wire d="M280 60H290V48H296" />
          <Wire d="M280 80H290V92H296" />
          <Box x={300} y={36} w={72} h={24} r={4} tone={CHOSEN} name="chosen" />
          <Box x={300} y={80} w={72} h={24} r={4} tone={REJECTED} name="rejected" />
          <Wire d="M280 200H290V188H296" />
          <Wire d="M280 220H290V232H296" />
          <Box x={300} y={176} w={72} h={24} r={4} tone={CHOSEN} name="chosen" />
          <Box x={300} y={220} w={72} h={24} r={4} tone={REJECTED} name="rejected" />

          <Wire d="M372 48H398V58" />
          <Wire d="M372 92H398V82" />
          <Difference x={398} y={70} />
          <Wire d="M372 188H398V198" />
          <Wire d="M372 232H398V222" />
          <Difference x={398} y={210} />
          <Words x={466} y={60} anchor="middle" strong>policy’s gap</Words>
          <Words x={466} y={88} anchor="middle">chosen − rejected</Words>
          <Words x={466} y={200} anchor="middle" strong>reference’s gap</Words>
          <Words x={466} y={228} anchor="middle">chosen − rejected</Words>

          <Wire d="M408 70H524V128" />
          <Wire d="M408 210H524V152" />
          <Difference x={524} y={140} />
          <Wire d="M534 140H566" />
          <Words x={550} y={130} anchor="middle" strong>u</Words>
          <Box x={570} y={116} w={86} h={48} name="−log σ(βu)" sub={`β = ${beta}`} />
          <Wire d="M613 164V186" />
          <Words x={656} y={204} anchor="end" strong>loss of the pair</Words>
          <Words x={656} y={219} anchor="end">mean over the batch</Words>
        </Diagram>
        <Key
          items={[
            { name: 'trained', tone: 'blue' },
            { name: 'kept fixed, or read without being summed', mark: 'outline' },
            { name: 'the chosen reply', tone: CHOSEN },
            { name: 'the rejected reply', tone: REJECTED },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The loss as a function of the gap's move --------------------------------------------

/** The formula of dpo_loss drawn against u, with the weight a pair gets in the gradient under it. */
export function LossOfTheGap({ beta, log2 }: { beta: number; log2: number }) {
  const [times, setTimes] = useState(1);
  const b = Number((beta * times).toPrecision(6));
  const us = Array.from({ length: 121 }, (_, k) => (k - 60) / 2);
  const loss = (u: number) => Math.log1p(Math.exp(-b * u));
  const weight = (u: number) => 1 / (1 + Math.exp(b * u));
  const x = { title: 'Move of the gap, u, in nats', ticks: [-30, -20, -10, 0, 10, 20, 30], format: (v: number) => (v === 0 ? '0' : signed(v, Number.isInteger(v) ? 0 : 1)) };
  return (
    <Figure
      title="The loss of one pair, against the move of its gap"
      label="Two line charts against the move of the gap u, from 30 nats the wrong way to 30 nats the right way. The loss of a pair is the logarithm of 2 at u = 0, falls towards 0 as u grows and rises without limit as u goes negative. The weight of the pair in the gradient is one half at u = 0, falls towards 0 as u grows and rises towards 1 as u goes negative."
    >
      <Controls>
        <Choice legend="β" options={[{ value: 0.1, label: 'default ÷ 10' }, { value: 1, label: `default, ${beta}` }, { value: 10, label: 'default × 10' }]} value={times} onChange={setTimes} />
      </Controls>
      <Panel title={`Loss of one pair, −log σ(βu), at β = ${b}`}>
        <Lines
          height={200}
          x={x}
          y={{ title: 'Loss of the pair', domain: [0, loss(us[0]) * 1.06], format: short }}
          series={[{ name: 'Loss of a pair whose gap has moved by u', tone: 'blue', points: us.map(u => ({ x: u, y: loss(u) })) }]}
          levels={[{ value: log2, name: 'the loss at u = 0, the logarithm of 2' }]}
        />
      </Panel>
      <Panel title={`Weight of the pair in the gradient, σ(−βu), at β = ${b}`}>
        <Lines
          height={160}
          x={x}
          y={{ title: 'Weight of the pair', domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: short }}
          series={[{ name: 'Weight of a pair whose gap has moved by u', tone: 'blue', points: us.map(u => ({ x: u, y: weight(u) })) }]}
          levels={[{ value: weight(0), name: 'the weight at u = 0' }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- What the reference already prefers --------------------------------------------------

interface BeforeTuning {
  pairs: number; chosen_tokens_mean: number; rejected_tokens_mean: number; chosen_tokens_median: number; rejected_tokens_median: number;
  share_where_the_chosen_reply_is_longer: number; chosen_sum: number; rejected_sum: number; share_where_the_chosen_reply_has_the_higher_sum: number;
  chosen_per_token: number; rejected_per_token: number; share_where_the_chosen_reply_is_higher_per_token: number;
  weight_a_loss_on_the_raw_gap_would_give?: { pairs_where_the_chosen_reply_is_longer: number; pairs_where_it_is_shorter: number; mean_where_the_chosen_reply_is_longer: number; mean_where_it_is_shorter: number };
}

/** The released chat model's scores of the two replies of the held-back pairs, before any tuning. */
export function ReferencePrefers({ before: b }: { before: BeforeTuning }) {
  const both = (chosen: number, rejected: number, more: [Partial<Mark>, Partial<Mark>] = [{}, {}]): Mark[] => [
    { name: 'Chosen reply', value: chosen, tone: CHOSEN, ...more[0] },
    { name: 'Rejected reply', value: rejected, tone: REJECTED, ...more[1] },
  ];
  const below = (digits: number) => (v: number) => v.toFixed(digits).replace('-', '−');
  const raw = b.weight_a_loss_on_the_raw_gap_would_give;
  return (
    <Figure
      title="The released chat model on the held-back pairs, before any tuning"
      label={`Bar charts over the ${n(b.pairs)} held-back pairs: the mean number of tokens, the mean summed log-probability and the mean log-probability per token of the chosen and of the rejected reply, and the share of pairs in which the chosen reply is ahead on each of the three.`}
    >
      <Panel title="Tokens in a reply, mean">
        <Bars names="11rem" format={v => v.toFixed(1)} rows={both(b.chosen_tokens_mean, b.rejected_tokens_mean, [{ detail: `median ${n(b.chosen_tokens_median)}` }, { detail: `median ${n(b.rejected_tokens_median)}` }])} />
      </Panel>
      <Panel title="Summed log-probability of a reply, mean, in nats">
        <Bars names="11rem" format={below(1)} rows={both(b.chosen_sum, b.rejected_sum)} />
      </Panel>
      <Panel title="Log-probability per token, mean, in nats">
        <Bars names="11rem" format={below(3)} rows={both(b.chosen_per_token, b.rejected_per_token)} />
      </Panel>
      <Panel title={`Share of the ${n(b.pairs)} pairs in which the chosen reply is ahead`}>
        <Bars
          names="17rem"
          domain={[0, 1]}
          format={v => pct(v)}
          rows={[
            { name: 'It is the longer reply', value: b.share_where_the_chosen_reply_is_longer, against: 0.5, tone: CHOSEN },
            { name: 'Its summed log-probability is higher', value: b.share_where_the_chosen_reply_has_the_higher_sum, against: 0.5, tone: CHOSEN },
            { name: 'Its log-probability per token is higher', value: b.share_where_the_chosen_reply_is_higher_per_token, against: 0.5, tone: CHOSEN },
          ]}
        />
        <Key items={[{ name: 'half of the pairs', mark: 'tick' }]} />
      </Panel>
      {raw && (
        <Panel title="Weight a loss on the raw gap would give a pair, mean">
          <Bars
            names="17rem"
            domain={[0, 1]}
            format={v => v.toFixed(3)}
            rows={[
              { name: 'Chosen reply is the shorter one', detail: `${n(raw.pairs_where_it_is_shorter)} pairs`, value: raw.mean_where_it_is_shorter },
              { name: 'Chosen reply is the longer one', detail: `${n(raw.pairs_where_the_chosen_reply_is_longer)} pairs`, value: raw.mean_where_the_chosen_reply_is_longer },
            ]}
          />
        </Panel>
      )}
    </Figure>
  );
}

// ---- The learning rate over the run -------------------------------------------------------

/** The schedule every trainer of the repository calls, get_lr in trainer/trainer_utils.py: a cosine from the starting rate down to a tenth of it. */
const rateAt = (step: number, steps: number, start: number) => start * (0.1 + 0.45 * (1 + Math.cos((Math.PI * step) / steps)));

/** The rate the optimizer is given at every step of one epoch, with its sum over the run. */
export function RateOverTheRun({ rate, steps, summed }: { rate: number; steps: number; summed: number }) {
  const every = 50;
  const drawn = [1, ...Array.from({ length: Math.floor((steps - 1) / every) }, (_, k) => (k + 1) * every), steps];
  const thousand = 10 ** Math.floor(Math.log10(steps));
  const named = [1, ...Array.from({ length: Math.floor((steps * 0.9) / thousand) }, (_, k) => (k + 1) * thousand), steps];
  return (
    <Figure
      title="The learning rate over the default run"
      label={`A line chart of the learning rate against the step, over the ${n(steps)} steps of one epoch. It starts at ${sci(rate)} with no warm-up and falls along a cosine to a tenth of that.`}
    >
      <Panel title="Rate given to the optimizer at each step" total={`summed over the run: ${sci(summed)}`}>
        <Lines
          height={180}
          x={{ title: 'Step', ticks: named }}
          y={{ title: 'Learning rate', domain: [0, rate * 1.06], format: sci }}
          series={[{ name: 'Learning rate', tone: 'blue', points: drawn.map(step => ({ x: step, y: rateAt(step, steps, rate) })) }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Three sets of numbers, and where each is rounded -------------------------------------

interface Grid {
  median_size_of_a_weight: number; median_spacing_in_32_bit: number; median_spacing_in_16_bit: number; median_spacing_in_the_16_bit_forward_pass: number;
  summed_learning_rates_of_the_default_run: number; share_a_step_of_the_default_rate_cannot_move: number; share_a_step_of_a_tenth_of_it_cannot_move: number;
  share_a_step_of_a_hundredth_of_it_cannot_move: number; share_exactly_between_two_values_of_the_16_bit_forward_pass: number;
}

/**
 * The numbers one run keeps its weights in, and the three places where they are rounded. The types
 * are the trainer's: init_model loads the float16 file into a float32 model, the forward pass runs
 * under autocast with the default --dtype bfloat16, and the weights are saved with .half().
 */
export function RoundingPlaces({ grid, rate }: { grid: Grid; rate: number }) {
  const sizes: Mark[] = [
    { name: 'Neighbouring float32 values', value: grid.median_spacing_in_32_bit, tone: 'soft' },
    { name: 'The default learning rate', value: rate, tone: 'blue' },
    { name: 'Neighbouring float16 values', value: grid.median_spacing_in_16_bit, tone: 'soft' },
    { name: 'Neighbouring bfloat16 values', value: grid.median_spacing_in_the_16_bit_forward_pass, tone: 'soft' },
    { name: 'The run’s learning rates, summed', value: grid.summed_learning_rates_of_the_default_run, tone: 'blue' },
  ];
  return (
    <Figure
      title="The numbers a run keeps its weights in, and where they are rounded"
      label="A diagram of the weights in one run. The starting file, in float16, is loaded into float32 weights in memory. At every step those are rounded to bfloat16 for the forward pass, and the update that comes back is rounded to a float32 value. The weights are rounded to float16 again when they are saved. Under it, a dot chart of how far apart neighbouring values of each type are around the median weight, beside the learning rate and the sum of the run's learning rates."
    >
      <Panel>
        <Diagram width={640} height={212} label="Starting file, float16 with 11 binary digits, loaded into the weights in memory, float32 with 24 binary digits. From there, rounded at every step for the forward pass, bfloat16 with 8 binary digits, whose gradient gives an update that is rounded to float32. And from the weights in memory, rounded into the saved file, float16 with 11 binary digits.">
          <Box x={8} y={24} w={164} h={52} look="outline" name="Starting file" sub="float16, 11 binary digits" />
          <Wire d="M172 50H234" />
          <Words x={203} y={40} anchor="middle">loaded</Words>
          <Box x={238} y={24} w={164} h={52} tone="blue" name="Weights in memory" sub="float32, 24 binary digits" />
          <Wire d="M402 50H464" />
          <Words x={433} y={40} anchor="middle" strong>rounded</Words>
          <Box x={468} y={24} w={164} h={52} look="outline" name="Saved file" sub="float16, 11 binary digits" />
          <Wire d="M290 76V146" />
          <Words x={282} y={106} anchor="end" strong>rounded</Words>
          <Words x={282} y={121} anchor="end">at every step</Words>
          <Wire d="M350 150V80" />
          <Words x={358} y={106}>gradient, then the update,</Words>
          <Words x={358} y={121} strong>rounded to float32</Words>
          <Box x={238} y={150} w={164} h={52} name="Forward pass" sub="bfloat16, 8 binary digits" />
        </Diagram>
        <Key items={[{ name: 'what the optimizer updates', tone: 'blue' }, { name: 'a file on disk', mark: 'outline' }]} />
      </Panel>
      <Panel title={`Around the median weight, ${grid.median_size_of_a_weight.toFixed(3)}`}>
        <Dots
          names="14rem"
          log
          axis="difference between two values of a weight, on a logarithmic axis"
          format={sci}
          formatTick={everyOtherPower}
          rows={sizes.sort((a, b) => a.value - b.value)}
        />
        <Key items={[{ name: 'how far apart the values of a type are', tone: 'soft', mark: 'dot' }, { name: 'about how far a step, or the whole run, can move a weight', tone: 'blue', mark: 'dot' }]} />
      </Panel>
    </Figure>
  );
}

/** The share of the weights for which one step is under half the spacing of their 32-bit values. */
export function StepsTooSmall({ grid }: { grid: Grid }) {
  return (
    <Figure
      title="Steps too small to move a 32-bit weight"
      label="A bar chart of the share of the weights that one step cannot move in 32 bits, for a step of the default rate, of a tenth of it and of a hundredth of it."
      note="A step cannot move a weight when it is under half the distance to the weight’s neighbouring 32-bit value."
    >
      <Panel title="Share of the weights that one step of this size cannot move">
        <Bars
          names="11rem"
          domain={[0, 1]}
          format={v => pct(v, v < 0.1 ? 2 : 0)}
          rows={[
            { name: 'The default rate', value: grid.share_a_step_of_the_default_rate_cannot_move },
            { name: 'A tenth of it', value: grid.share_a_step_of_a_tenth_of_it_cannot_move },
            { name: 'A hundredth of it', value: grid.share_a_step_of_a_hundredth_of_it_cannot_move },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- A weight halfway between two values of the forward pass ------------------------------

/** One weight on the float16 marks between two bfloat16 values, the push of one update, and the value the forward pass then computes with. */
export function HalfwayWeight({ grid, rate }: { grid: Grid; rate: number }) {
  const [start, setStart] = useState<'halfway' | 'quarter'>('halfway');
  const [push, setPush] = useState<'up' | 'down'>('up');
  const coarse = grid.median_spacing_in_the_16_bit_forward_pass, fine = grid.median_spacing_in_16_bit;
  const marks = Math.round(coarse / fine);
  const low = 110, high = 510, line = 150, seen = 52;
  const from = low + ((high - low) * (start === 'halfway' ? marks / 2 : Math.round(marks / 4))) / marks;
  const to = from + (push === 'up' ? 24 : -24);
  // The weight drawn is one that the forward pass rounds down while it sits exactly halfway.
  const after = to > (low + high) / 2 ? high : low;
  const jumps = after !== low;
  return (
    <Figure
      title="One weight between two values of the forward pass"
      label="A diagram of a number line with two neighbouring bfloat16 values and the float16 values between them. A weight that starts exactly halfway is pushed by one update. Pushed up, the forward pass rounds it to the upper value, a jump of a whole bfloat16 step. Pushed down, or starting anywhere else, the forward pass computes with the same value as before."
      note={`Drawn around the median weight, ${grid.median_size_of_a_weight.toFixed(3)}, for a halfway weight that the forward pass rounds down at the start. The update is drawn far longer than to scale.`}
    >
      <Controls>
        <Choice legend="The weight starts" options={[{ value: 'halfway', label: 'halfway between the two' }, { value: 'quarter', label: 'a quarter of the way up' }]} value={start} onChange={setStart} />
        <Choice legend="The update pushes it" options={[{ value: 'up', label: 'up' }, { value: 'down', label: 'down' }]} value={push} onChange={setPush} />
      </Controls>
      <Panel>
        <Diagram
          width={620}
          height={228}
          label={`Two bfloat16 values ${sci(coarse)} apart, with ${marks - 1} float16 values between them. The weight starts ${start === 'halfway' ? 'exactly halfway' : 'a quarter of the way up'} and an update of ${sci(rate)} pushes it ${push}. ${jumps ? `The forward pass now rounds it to the upper value: a jump of ${sci(coarse)}.` : 'The forward pass rounds it to the lower value, as before.'}`}
        >
          <Words x={8} y={18} strong>The forward pass computes with the nearest bfloat16 value</Words>
          {jumps ? (
            <>
              <Words x={low} y={37} anchor="middle">before</Words>
              <Words x={high} y={37} anchor="middle">after</Words>
              <Words x={(low + high) / 2} y={42} anchor="middle" strong>{`a jump of ${sci(coarse)}, ${n(Math.round(coarse / rate))} times the update`}</Words>
              <Wire d={`M${low + 11} ${seen}H${high - 10}`} />
            </>
          ) : <Words x={low + 16} y={seen + 4}>the same value as before and after</Words>}
          <circle cx={low} cy={seen} r={7} style={{ fill: 'none', stroke: 'var(--paper)', strokeWidth: 1.5 }} />
          <circle cx={after} cy={seen} r={4} style={{ fill: 'var(--paper)' }} />
          <Wire d={`M${to} ${line - 9}L${after} ${seen + 10}`} dashed />

          <Wire d={`M40 ${line}H580`} arrow={false} />
          {Array.from({ length: marks + 1 }, (_, k) => {
            const at = low + ((high - low) * k) / marks, reach = k === 0 || k === marks ? 18 : 7;
            return <Wire key={k} d={`M${at} ${line - reach}V${line + reach}`} arrow={false} />;
          })}
          <Wire d={`M${from + (push === 'up' ? 6 : -6)} ${line}H${to}`} tone="blue" />
          <circle cx={from} cy={line} r={5} style={{ fill: 'var(--stage)', stroke: 'var(--blue)', strokeWidth: 2 }} />
          <Words x={from} y={183} anchor="middle">{`the weight, pushed ${push} by ${sci(rate)}`}</Words>
          <Words x={low} y={201} anchor="middle">a bfloat16 value</Words>
          <Words x={high} y={201} anchor="middle">the next one</Words>
          <Words x={(low + high) / 2} y={219} anchor="middle">{`the short marks are float16 values, ${sci(fine)} apart`}</Words>
        </Diagram>
      </Panel>
      <Panel title="Starting weights that sit exactly halfway between two bfloat16 values">
        <Bars names="13rem" domain={[0, 1]} format={v => pct(v, 1)} rows={[{ name: 'Share of the weights', value: grid.share_exactly_between_two_values_of_the_16_bit_forward_pass, against: 1 / marks }]} />
        <Key items={[{ name: `one float16 value in ${marks}`, mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

// ---- The first steps of a default run -----------------------------------------------------

interface FirstStep {
  step: number; loss_the_trainer_would_log: number; the_same_loss_in_32_bit: number;
  same_batch_after_the_update_as_the_trainer_computes_it: number; same_batch_after_the_update_in_32_bit: number;
  held_out_batch_as_the_trainer_computes_it: number; held_out_batch_in_32_bit: number;
  share_of_weights_changed_so_far: number; share_changed_as_the_16_bit_forward_pass_sees_them: number;
}

/** Three losses around every update, each as the trainer computes it and in 32 bits, and the share of the weights that have changed. */
export function FirstSteps({ steps, log2 }: { steps: FirstStep[]; log2: number }) {
  const both = (trainer: (s: FirstStep) => number, exact: (s: FirstStep) => number, names = ['As the trainer computes it', 'In 32 bits']): Series[] => [
    { name: names[0], tone: 'soft', points: steps.map(s => ({ x: s.step, y: trainer(s) })) },
    { name: names[1], tone: 'blue', points: steps.map(s => ({ x: s.step, y: exact(s) })) },
  ];
  const losses = steps.flatMap(s => [s.loss_the_trainer_would_log, s.the_same_loss_in_32_bit, s.same_batch_after_the_update_as_the_trainer_computes_it, s.same_batch_after_the_update_in_32_bit, s.held_out_batch_as_the_trainer_computes_it, s.held_out_batch_in_32_bit]);
  const x = { title: 'Step', ticks: steps.map(s => s.step).filter(step => step === 1 || step % 5 === 0) };
  const y = { title: 'Loss', domain: [0, Math.max(...losses, log2) * 1.06] as [number, number], format: (v: number) => (v !== 0 && Math.abs(v) < 0.001 ? sci(v) : String(Number(v.toFixed(4)))) };
  const level = [{ value: log2, name: 'the logarithm of 2' }];
  return (
    <Figure
      title={`The first ${steps.length} steps: three losses, each computed two ways`}
      label={`Four line charts against the step, over the first ${steps.length} steps. Three are losses, each as the trainer computes it and in 32 bits: of the batch before its update, of the same batch after it, and of one held-back batch. The fourth is the share of the weights changed since the start, in 32 bits and as the 16-bit forward pass sees them.`}
      note="The three charts of losses share one scale."
    >
      <Panel title="The batch, before its update: the loss the trainer logs">
        <Lines height={170} x={x} y={y} levels={level} series={both(s => s.loss_the_trainer_would_log, s => s.the_same_loss_in_32_bit)} />
      </Panel>
      <Panel title="The same batch, after its update">
        <Lines height={170} x={x} y={y} levels={level} series={both(s => s.same_batch_after_the_update_as_the_trainer_computes_it, s => s.same_batch_after_the_update_in_32_bit)} />
      </Panel>
      <Panel title="A held-back batch, after the update">
        <Lines height={170} x={x} y={y} levels={level} series={both(s => s.held_out_batch_as_the_trainer_computes_it, s => s.held_out_batch_in_32_bit)} />
      </Panel>
      <Panel title="Weights changed since the start">
        <Lines
          height={150}
          x={x}
          y={{ title: 'Share of the weights', domain: [0, 1], ticks: [0, 0.5, 1], format: v => pct(v, 1) }}
          series={both(s => s.share_changed_as_the_16_bit_forward_pass_sees_them, s => s.share_of_weights_changed_so_far, ['As the 16-bit forward pass sees them', 'In 32 bits'])}
        />
      </Panel>
    </Figure>
  );
}

// ---- The default run at its end -----------------------------------------------------------

interface Preference {
  logit: number; logit_standard_error: number; share_of_pairs_with_a_positive_logit: number; share_of_pairs_with_a_negative_logit: number; loss: number;
  chosen_change: number; chosen_change_standard_error: number; rejected_change: number; rejected_change_standard_error: number;
}
interface Cost { reference_loss: number; loss_change: number; loss_change_standard_error: number; distance_from_the_reference: number }
interface EndOfRun { held_out_pairs: Preference; training_pairs: Preference; conversations?: Cost }
interface RunAtItsEnd {
  learning_rate: number; times_the_default_rate: number; summed_learning_rates: number;
  from_the_trainer_s_own_weights?: EndOfRun; snapshots: { held_out_pairs: Preference }[];
  mean_move_of_a_weight?: number; share_of_weights_unchanged_in_32_bit?: number; share_of_stored_values_unchanged?: number;
}

interface DefaultRunProps {
  run: RunAtItsEnd;
  /** How many training pairs and conversations were scored, and whether those pairs are a random sample of the training file. */
  trainingPairs: number;
  sampled: boolean;
  conversations: number;
  log2: number;
  /** How far apart the values of the saved file are around the median weight. */
  fileSpacing: number;
}

/** What one epoch at the default rate changed: the gap and the two replies behind it, the loss, the cost on conversations and the move of the weights. */
export function DefaultRunAtItsEnd({ run, trainingPairs, sampled, conversations, log2, fileSpacing }: DefaultRunProps) {
  const own = run.from_the_trainer_s_own_weights;
  if (!own) return null;
  const h = own.held_out_pairs, t = own.training_pairs, c = own.conversations, saved = run.snapshots[run.snapshots.length - 1]?.held_out_pairs;
  const still = 1 - h.share_of_pairs_with_a_positive_logit - h.share_of_pairs_with_a_negative_logit;
  const kept: Mark[] = [
    ...(run.share_of_weights_unchanged_in_32_bit === undefined ? [] : [{ name: 'The trainer’s 32-bit weights', value: run.share_of_weights_unchanged_in_32_bit }]),
    ...(run.share_of_stored_values_unchanged === undefined ? [] : [{ name: 'The saved 16-bit file', value: run.share_of_stored_values_unchanged }]),
  ];
  return (
    <Figure
      title="The default run at its end"
      label="Charts of what one epoch at the default rate changed: the mean move of the gap and of the two replies' log-probabilities, the share of held-back pairs whose gap moved each way, the loss on held-back pairs, the change on fine-tuning conversations, the mean move of a weight, and the share of values that did not change."
      note={`The chosen and the rejected reply are scored on the held-back pairs, and the gap on training pairs on ${sampled ? 'a random sample of ' : ''}${n(trainingPairs)} of them. A line through a dot is one standard error either side.`}
    >
      <Panel title="Mean change on a pair, in nats: the gap u, and the two log-probabilities behind it">
        <Dots
          names="12rem"
          axis="nats per pair"
          format={v => signed(v)}
          formatError={e => e.toFixed(3)}
          formatTick={v => (v === 0 ? '0' : signed(v, 0))}
          reference={{ value: 0, name: 'no change' }}
          rows={[
            { name: 'Gap, held-back pairs', value: h.logit, error: h.logit_standard_error, tone: 'blue' },
            { name: 'Gap, training pairs', value: t.logit, error: t.logit_standard_error, tone: 'blue' },
            ...(saved ? [{ name: 'Gap, in the saved file', value: saved.logit, error: saved.logit_standard_error, tone: 'soft' as Tone }] : []),
            { name: 'Chosen reply', value: h.chosen_change, error: h.chosen_change_standard_error, tone: CHOSEN },
            { name: 'Rejected reply', value: h.rejected_change, error: h.rejected_change_standard_error, tone: REJECTED },
          ]}
        />
        <Key
          items={[
            { name: 'the gap, from the trainer’s 32-bit weights', tone: 'blue', mark: 'dot' },
            ...(saved ? [{ name: 'the gap on held-back pairs, from the saved 16-bit file', tone: 'soft' as Tone, mark: 'dot' as const }] : []),
            { name: 'the chosen reply', tone: CHOSEN, mark: 'dot' },
            { name: 'the rejected reply', tone: REJECTED, mark: 'dot' },
          ]}
        />
      </Panel>
      <Panel title="Held-back pairs, by the way their gap moved">
        <Shares
          format={v => pct(v, 1)}
          parts={[
            { name: 'towards the chosen reply', value: h.share_of_pairs_with_a_positive_logit, tone: CHOSEN },
            { name: 'towards the rejected reply', value: h.share_of_pairs_with_a_negative_logit, tone: REJECTED },
            ...(still > 1e-9 ? [{ name: 'not at all', value: still, tone: 'soft' as Tone }] : []),
          ]}
        />
      </Panel>
      <Panel title="The loss on held-back pairs, in 32 bits">
        <Bars names="12rem" format={v => v.toFixed(4)} rows={[{ name: 'Held-back pairs', value: h.loss, against: log2 }]} />
        <Key items={[{ name: `the logarithm of 2, ${log2.toFixed(4)}`, mark: 'tick' }]} />
      </Panel>
      {c && (
        <Panel title={`On ${n(conversations)} fine-tuning conversations, in nats per token`} total={`the reference’s loss is ${c.reference_loss.toFixed(3)}`}>
          <Dots
            names="12rem"
            axis="nats per token"
            format={v => signed(v, 4)}
            formatError={e => e.toFixed(4)}
            formatTick={v => (v === 0 ? '0' : v.toFixed(4))}
            reference={{ value: 0, name: 'the reference' }}
            rows={[
              { name: 'Change of the loss', value: c.loss_change, error: c.loss_change_standard_error },
              { name: 'Distance from the reference', value: c.distance_from_the_reference, shown: sci(c.distance_from_the_reference) },
            ]}
          />
        </Panel>
      )}
      {run.mean_move_of_a_weight !== undefined && (
        <Panel title="How far the run moved a weight" total={`${pct(run.mean_move_of_a_weight / run.summed_learning_rates, 1)} of the summed learning rates`}>
          <Dots
            names="14rem"
            log
            axis="difference between two values of a weight, on a logarithmic axis"
            format={sci}
            formatTick={powerOfTen}
            rows={[
              { name: 'Mean move of a weight', value: run.mean_move_of_a_weight, tone: 'blue' as Tone },
              { name: 'Neighbouring float16 values', value: fileSpacing, tone: 'soft' as Tone },
              { name: 'The run’s learning rates, summed', value: run.summed_learning_rates, tone: 'blue' as Tone },
            ].sort((a, b) => a.value - b.value)}
          />
          <Key items={[{ name: 'the run', tone: 'blue', mark: 'dot' }, { name: 'how far apart the values of the saved file are, around the median weight', tone: 'soft', mark: 'dot' }]} />
        </Panel>
      )}
      {kept.length > 0 && (
        <Panel title="Share of values exactly where they started">
          <Bars names="14rem" domain={[0, 1]} format={v => pct(v, 1)} rows={kept} />
        </Panel>
      )}
    </Figure>
  );
}

// ---- The end of each run, by learning rate ------------------------------------------------

const rateName = (r: RunAtItsEnd): { name: string; detail: string } => ({ name: r.times_the_default_rate === 1 ? 'Default rate' : `${n(r.times_the_default_rate)} times`, detail: sci(r.learning_rate) });

/** Every run's gain on the pairs and its cost on ordinary conversations, by learning rate. */
export function RunsAtEachRate({ runs, log2 }: { runs: RunAtItsEnd[]; log2: number }) {
  const ended = runs.filter(r => r.from_the_trainer_s_own_weights);
  const rows = (value: (e: EndOfRun, r: RunAtItsEnd) => number, error?: (e: EndOfRun) => number): Mark[] =>
    ended.map((r, i) => ({ ...rateName(r), value: value(r.from_the_trainer_s_own_weights!, r), error: error?.(r.from_the_trainer_s_own_weights!), tone: rateTone(i) }));
  const gaps = ended.flatMap(r => { const e = r.from_the_trainer_s_own_weights!; return [e.held_out_pairs.logit + e.held_out_pairs.logit_standard_error, e.training_pairs.logit + e.training_pairs.logit_standard_error, e.held_out_pairs.logit - e.held_out_pairs.logit_standard_error]; });
  const reach: [number, number] = [Math.min(-0.04 * Math.max(...gaps), ...gaps.map(g => g * 1.05)), Math.max(...gaps) * 1.05];
  const costed = ended.every(r => r.from_the_trainer_s_own_weights!.conversations);
  const cost = (e: EndOfRun) => e.conversations!;
  // A logarithmic axis needs every value, and the low end of every line through one, above zero.
  const rising = costed && ended.every(r => { const c = cost(r.from_the_trainer_s_own_weights!); return c.loss_change - c.loss_change_standard_error > 0 && c.distance_from_the_reference > 0; });
  const perToken = (): [number, number] => {
    const all = ended.flatMap(r => { const c = cost(r.from_the_trainer_s_own_weights!); return [c.loss_change - c.loss_change_standard_error, c.loss_change + c.loss_change_standard_error, c.distance_from_the_reference]; });
    return [10 ** Math.floor(Math.log10(Math.min(...all))), 10 ** Math.ceil(Math.log10(Math.max(...all)))];
  };
  const moved = ended.every(r => r.mean_move_of_a_weight !== undefined);
  const gapChart = (title: string, pick: (e: EndOfRun) => Preference) => (
    <Panel title={title}>
      <Dots
        names="10rem"
        axis="nats per pair"
        domain={reach}
        format={v => signed(v)}
        formatError={e => e.toFixed(3)}
        formatTick={v => (v === 0 ? '0' : signed(v, 0))}
        reference={{ value: 0, name: 'no move' }}
        rows={rows(e => pick(e).logit, e => pick(e).logit_standard_error)}
      />
    </Panel>
  );
  return (
    <Figure
      title="The end of each run, by learning rate"
      label="Charts over the runs at each learning rate: the move of the gap on held-back pairs and on training pairs, the share of held-back pairs whose gap moved towards the chosen reply, the loss on held-back pairs, the change of the loss on fine-tuning conversations, the distance from the reference, and the mean move of a weight as a share of the summed learning rates."
      note="A line through a dot is one standard error either side. The two charts of the gap share one scale, and so do the two charts on fine-tuning conversations."
    >
      {gapChart('Move of the gap, u, on held-back pairs, in nats', e => e.held_out_pairs)}
      {gapChart('Move of the gap, u, on training pairs, in nats', e => e.training_pairs)}
      <Panel title="Held-back pairs whose gap moved towards the chosen reply">
        <Bars names="10rem" domain={[0, 1]} format={v => pct(v, 1)} rows={rows(e => e.held_out_pairs.share_of_pairs_with_a_positive_logit)} />
      </Panel>
      <Panel title="Loss on held-back pairs">
        <Dots names="10rem" log axis="loss, on a logarithmic axis" format={v => v.toFixed(3)} formatTick={powerOfTen} reference={{ value: log2, name: `the logarithm of 2, ${log2.toFixed(3)}, where the loss starts` }} rows={rows(e => e.held_out_pairs.loss)} />
      </Panel>
      {costed && (
        <>
          <Panel title={`Loss on fine-tuning conversations, change from the reference’s ${cost(ended[0].from_the_trainer_s_own_weights!).reference_loss.toFixed(3)}`}>
            <Dots
              names="10rem"
              log={rising}
              domain={rising ? perToken() : undefined}
              axis={`nats per token${rising ? ', on a logarithmic axis' : ''}`}
              format={v => signed(v, 4)}
              formatError={e => e.toFixed(4)}
              formatTick={rising ? everyOtherPower : undefined}
              rows={rows(e => cost(e).loss_change, e => cost(e).loss_change_standard_error)}
            />
          </Panel>
          <Panel title="Distance from the reference on those conversations">
            <Dots names="10rem" log={rising} domain={rising ? perToken() : undefined} axis={`nats per token${rising ? ', on a logarithmic axis' : ''}`} format={sci} formatTick={rising ? everyOtherPower : undefined} rows={rows(e => cost(e).distance_from_the_reference)} />
          </Panel>
        </>
      )}
      {moved && (
        <Panel title="Mean move of a weight, as a share of the run’s summed learning rates">
          <Bars names="10rem" format={v => pct(v, 1)} rows={rows((_, r) => r.mean_move_of_a_weight! / r.summed_learning_rates)} />
        </Panel>
      )}
    </Figure>
  );
}

/** At each learning rate, the change of the chosen and of the rejected reply's log-probability on held-back pairs. */
export function RepliesBehindEachGap({ runs }: { runs: RunAtItsEnd[] }) {
  const ended = runs.filter(r => r.from_the_trainer_s_own_weights);
  return (
    <Figure
      title="The two log-probabilities behind each gap, on held-back pairs"
      label="One dot chart for each learning rate: the mean change of the chosen reply's and of the rejected reply's log-probability on held-back pairs, against no change."
      note="The dashed line is no change, and a dot left of it is a reply that became less probable. A line through a dot is one standard error either side. Each rate has its own scale."
    >
      {ended.map(r => {
        const h = r.from_the_trainer_s_own_weights!.held_out_pairs, name = rateName(r);
        return (
          <Panel key={r.learning_rate} title={`${name.name}, ${name.detail}`} total={`gap ${signed(h.logit, 2)} nats`}>
            <Dots
              names="9rem"
              axis="change in log-probability, nats per pair"
              format={v => signed(v, 2)}
              formatError={e => e.toFixed(2)}
              formatTick={v => (v === 0 ? '0' : signed(v, Math.abs(v) < 1 ? 1 : 0))}
              reference={{ value: 0 }}
              rows={[
                { name: 'Chosen reply', value: h.chosen_change, error: h.chosen_change_standard_error, tone: CHOSEN },
                { name: 'Rejected reply', value: h.rejected_change, error: h.rejected_change_standard_error, tone: REJECTED },
              ]}
            />
          </Panel>
        );
      })}
    </Figure>
  );
}
