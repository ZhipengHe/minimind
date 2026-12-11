import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Frame, Heat, Join, Key, Lines, Panel, Tap, Wire, Words, type Mark, type Tone } from '../figures';
import { Choice } from '../stage';
import { gloss, visible } from './FeedForwardDemos';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
/** A share to one decimal, without a zero that ends it, so that the round values of an axis stay short. */
const share = (v: number) => `${Number((v * 100).toFixed(1))}%`;
const f2 = (v: number) => v.toFixed(2);
const signed = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

// What the colours stand for in this lesson.
// In the drawings of a layer, blue is a part that reads the stream (a row of the first matrix,
// gate_proj, up_proj, the router) and aqua a part that writes to it (a column of the second matrix,
// down_proj). In the two drawings of the losses, a wire is coloured by the loss whose gradient
// travels back along it: blue for the task loss, orange for the balance loss, dashed grey for none.
// In the charts, blue is the model measured as it runs on real tokens, aqua the same measurement
// widened (activations of either sign, all positions with padding, a token sent to another expert),
// orange a negative activation, the balance loss or a layer taken away, and the quiet grey a control
// or a value to compare with (a shuffled pairing, an even split, a guess).

const BLOCK = { title: 'Block' };
const upTo = (values: number[]): [number, number] => [0, Math.max(...values) * 1.08];
const shares = (title: string) => ({ title, domain: [0, 1] as [number, number], ticks: [0, 0.5, 1], format: share });

// ---- One unit of the two-matrix layer ----------------------------------------------------

/** The classic layer read one unit at a time: a row of the first matrix reads, a column of the second writes. */
export function UnitAsDetectorAndWriter() {
  return (
    <Figure
      title="One unit: a detector joined to what it writes"
      label="A diagram of the two-matrix feed-forward layer with one unit in each row. A unit reads the stream with its row of the first matrix, the result is clipped at zero, and the unit's column of the second matrix is added to the output that many times. The writes of all the units are summed."
    >
      <Panel>
        <Diagram width={660} height={240} label="The stream x goes to every unit. Unit i multiplies x by its row k of the first matrix, clips the result at zero to get one number, its activation a, and writes a times v, its column of the second matrix. The writes of all the units are added to give the output of the layer.">
          <Frame x={96} y={8} w={444} h={226} name="the same in every unit of the layer" />
          <Words x={8} y={108} strong>x</Words>
          <Words x={8} y={124}>the stream</Words>
          <Wire d="M72 112H84" arrow={false} />
          <Tap x={84} y={112} />
          {[40, 112, 184].map(y => {
            const own = y === 112;
            return (
              <g key={y}>
                <Wire d={own ? 'M84 112H100' : `M84 112V${y}H100`} dim={!own} />
                <Box x={104} y={y - 20} w={120} h={40} tone="blue" dim={!own} name={own ? 'kᵢ · x' : undefined} sub={own ? 'a row of W₁' : undefined} />
                <Wire d={`M224 ${y}H248`} dim={!own} />
                <Box x={252} y={y - 20} w={90} h={40} dim={!own} name={own ? 'max(0, ·)' : undefined} sub={own ? 'ReLU' : undefined} />
                <Wire d={`M342 ${y}H408`} dim={!own} />
                <Box x={412} y={y - 20} w={120} h={40} tone="aqua" dim={!own} name={own ? 'aᵢ × vᵢ' : undefined} sub={own ? 'a column of W₂' : undefined} />
                <Wire d={own ? 'M532 112H556' : `M532 ${y}H570V${y < 112 ? 98 : 126}`} dim={!own} />
              </g>
            );
          })}
          <Words x={375} y={105} anchor="middle" strong>aᵢ</Words>
          <Words x={375} y={128} anchor="middle">one number</Words>
          <Join x={570} y={112} />
          <Wire d="M580 112H598" />
          <Words x={604} y={108} strong>FFN(x)</Words>
          <Words x={604} y={124}>the sum</Words>
        </Diagram>
        <Key items={[{ name: 'reads the stream', tone: 'blue' }, { name: 'writes to the stream', tone: 'aqua' }]} />
      </Panel>
    </Figure>
  );
}

// ---- The gated layer ---------------------------------------------------------------------

/** The forward line of FeedForward, drawn: two readings of the stream, one through SiLU, multiplied unit by unit and written back. */
export function GatedLayerDrawing({ stream, inner }: { stream: number; inner: number }) {
  return (
    <Figure
      title="The gated feed-forward layer"
      note="x is the stream after the block’s second norm."
      label={`A diagram of the gated feed-forward layer. The stream of ${n(stream)} numbers is read twice, by gate_proj and by up_proj, each giving ${n(inner)} numbers. The first reading goes through SiLU, the two are multiplied unit by unit, and down_proj takes the product back to ${n(stream)} numbers.`}
    >
      <Panel>
        <Diagram width={660} height={224} label={`x, ${n(stream)} numbers, goes two ways. One way is gate_proj, from ${n(stream)} to ${n(inner)} numbers, then SiLU. The other is up_proj, from ${n(stream)} to ${n(inner)} numbers. The two results are multiplied unit by unit to give ${n(inner)} activations, and down_proj takes those to the ${n(stream)} numbers the layer returns.`}>
          <Words x={8} y={111} strong>x</Words>
          <Words x={8} y={127}>{n(stream)} numbers</Words>
          <Wire d="M78 115H90" arrow={false} />
          <Tap x={90} y={115} />
          <Wire d="M90 115V56H106" />
          <Words x={170} y={23} anchor="middle">first reading</Words>
          <Box x={110} y={32} w={120} h={48} tone="blue" name="gate_proj" sub={`${n(stream)} to ${n(inner)}`} />
          <Wire d="M230 56H258" />
          <Box x={262} y={36} w={70} h={40} name="SiLU" />
          <Wire d="M332 56H400V103" />
          <Wire d="M90 115V174H106" />
          <Box x={110} y={150} w={120} h={48} tone="blue" name="up_proj" sub={`${n(stream)} to ${n(inner)}`} />
          <Words x={170} y={214} anchor="middle">second reading</Words>
          <Wire d="M230 174H400V127" />
          <Words x={315} y={166} anchor="middle">{n(inner)} numbers</Words>
          <Join x={400} y={115} sign="×" />
          <Wire d="M410 115H506" />
          <Words x={458} y={106} anchor="middle" strong>activations</Words>
          <Words x={458} y={131} anchor="middle">{n(inner)} numbers</Words>
          <Box x={510} y={91} w={120} h={48} tone="aqua" name="down_proj" sub={`${n(inner)} to ${n(stream)}`} />
          <Wire d="M570 139V166" />
          <Words x={570} y={184} anchor="middle" strong>FFN(x)</Words>
          <Words x={570} y={200} anchor="middle">{n(stream)} numbers</Words>
        </Diagram>
        <Key items={[{ name: 'reads the stream', tone: 'blue' }, { name: 'writes to the stream', tone: 'aqua' }]} />
      </Panel>
    </Figure>
  );
}

interface Shape { classic_width: number; classic_parameters: number; matched_width: number; matched_parameters: number; intermediate_size: number; parameters: number; hidden_size: number }

/** The classic layer, a gated layer matched to it, and the gated layer of this repository, by inner width and by parameters. */
export function WidthsCompared({ shape }: { shape: Shape }) {
  const layers = [
    { name: 'Classic', matrices: 2, width: shape.classic_width, parameters: shape.classic_parameters, tone: 'soft' as Tone },
    { name: 'Gated, matched to it', matrices: 3, width: shape.matched_width, parameters: shape.matched_parameters, tone: 'soft' as Tone },
    { name: 'Gated, as built here', matrices: 3, width: shape.intermediate_size, parameters: shape.parameters, tone: 'blue' as Tone },
  ];
  return (
    <Figure
      title={`Three feed-forward layers on a stream of ${n(shape.hidden_size)} numbers`}
      label="Two bar charts over three feed-forward layers, the classic one with two matrices, a gated one matched to it and the gated one built here: the inner width of each, and its number of parameters."
    >
      <Panel title="Inner width, in units">
        <Bars names="16rem" format={n} rows={layers.map(l => ({ name: l.name, detail: `${l.matrices} matrices`, value: l.width, tone: l.tone }))} />
      </Panel>
      <Panel title="Parameters">
        <Bars names="16rem" format={n} rows={layers.map(l => ({ name: l.name, value: l.parameters, tone: l.tone }))} />
      </Panel>
    </Figure>
  );
}

// ---- Inside the layer, block by block ----------------------------------------------------

interface GateRow {
  layer: number; gate_below_zero: number; gate_activation_mean: number; negative_share: number;
  top_tenth_share: number; hidden_rms: number; gate_up_correlation: number; energy_at_positive_first_reading: number;
}
const byBlock = <T extends { layer: number }>(rows: T[], value: (row: T) => number) => rows.map(r => ({ x: r.layer, y: value(r) }));
/** The lowest and the highest value of a line over the blocks, in words, with the block of each. */
const extremes = <T extends { layer: number }>(rows: T[], value: (row: T) => number, format: (v: number) => string) => {
  const low = rows.reduce((a, b) => (value(b) < value(a) ? b : a)), high = rows.reduce((a, b) => (value(b) > value(a) ? b : a));
  return `${format(value(low))} in block ${low.layer} to ${format(value(high))} in block ${high.layer}`;
};

/** What the two readings of a unit look like in every block. */
export function ReadingsByBlock({ gate }: { gate: GateRow[] }) {
  return (
    <Figure
      title="The two readings of a unit, block by block"
      label="Three line charts against the block: the share of units whose first reading is below zero, the mean of the first reading after SiLU, and the average size of the correlation between a unit's two readings."
    >
      <Panel title="Units whose first reading is below zero" total={extremes(gate, g => g.gate_below_zero, v => pct(v))}>
        <Lines height={150} x={BLOCK} y={shares('Share of the pairs of unit and position')} series={[{ name: 'First reading below zero', tone: 'blue', points: byBlock(gate, g => g.gate_below_zero) }]} />
      </Panel>
      <Panel title="Mean of SiLU(first reading)">
        <Lines height={150} x={BLOCK} y={{ title: 'Mean over units and positions', domain: upTo(gate.map(g => g.gate_activation_mean)), format: f2 }} series={[{ name: 'Mean of SiLU(first reading)', tone: 'blue', points: byBlock(gate, g => g.gate_activation_mean) }]} />
      </Panel>
      <Panel title="Correlation between a unit’s two readings, average size across units">
        <Lines height={130} x={BLOCK} y={{ title: 'Size of the correlation, from 0 to 1', domain: [0, 1], ticks: [0, 0.5, 1], format: f2 }} series={[{ name: 'Average size of the correlation', tone: 'blue', points: byBlock(gate, g => g.gate_up_correlation) }]} />
      </Panel>
    </Figure>
  );
}

/** How concentrated and how large the activations of a layer are, in every block. */
export function ActivationsByBlock({ gate }: { gate: GateRow[] }) {
  return (
    <Figure
      title="The activations of a layer, block by block"
      label="Two line charts against the block: the share of the squared activation that the strongest tenth of the units carry at a position, and the root mean square of the activations."
    >
      <Panel title="Squared activation in the strongest tenth of the units" total={extremes(gate, g => g.top_tenth_share, v => pct(v))}>
        <Lines height={150} x={BLOCK} y={shares('Share of the squared activation at a position, mean')} series={[{ name: 'Strongest tenth of the units', tone: 'blue', points: byBlock(gate, g => g.top_tenth_share) }]} />
      </Panel>
      <Panel title="RMS of the activations">
        <Lines height={150} x={BLOCK} y={{ title: 'Root mean square over units and positions', domain: upTo(gate.map(g => g.hidden_rms)), format: f2 }} series={[{ name: 'RMS of the activations', tone: 'blue', points: byBlock(gate, g => g.hidden_rms) }]} />
      </Panel>
    </Figure>
  );
}

/** Which sign carries the squared activation, and where the first reading stands when it is carried. */
export function SignOfTheActivation({ gate }: { gate: GateRow[] }) {
  return (
    <Figure
      title="Where the squared activation sits, block by block"
      label="A line chart against the block of two shares of the squared activation inside a feed-forward layer: the share carried by units whose activation is negative, and the share that sits where the first reading is positive."
    >
      <Panel>
        <Lines
          height={190}
          x={BLOCK}
          y={shares('Share of the squared activation')}
          series={[
            { name: 'Carried by units whose activation is negative', tone: 'orange', points: byBlock(gate, g => g.negative_share) },
            { name: 'Where the first reading is positive', tone: 'blue', points: byBlock(gate, g => g.energy_at_positive_first_reading) },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Units as detectors that write -------------------------------------------------------

/** The agreement test for one unit: the tokens its write raises, against the token that followed where it fires hardest. */
export function AgreementTestDrawing({ positions, raised }: { positions: number; raised: number }) {
  return (
    <Figure
      title="The test, for one unit"
      label={`A diagram of the agreement test for one unit. Its column of down_proj is scaled by the final norm's gains and scored by the output matrix, and the ${raised} tokens with the highest scores are the tokens it raises. Separately, the ${positions} positions where its activation is largest are kept, with the token that came next at each. The test asks whether that token is among the raised ones.`}
    >
      <Panel>
        <Diagram width={660} height={240} label={`Above: the unit's column of down_proj, times the final norm's gains, through the output matrix, gives a score for every token, and the ${raised} highest are kept. Below: of the unit's activation at every position, the ${positions} largest are kept, with the token that came next at each. In the middle the two are compared, and the agreement rate is the share of kept positions, over all units, at which the next token is among the raised ones.`}>
          <Words x={8} y={16} strong>What the unit writes</Words>
          <Box x={8} y={26} w={140} h={48} tone="aqua" name="down_proj column" sub="the unit’s own" />
          <Wire d="M148 50H168" />
          <Box x={172} y={26} w={120} h={48} name="final norm" sub="times its gains" />
          <Wire d="M292 50H312" />
          <Box x={316} y={26} w={124} h={48} name="output matrix" sub="a score per token" />
          <Wire d="M440 50H468" />
          <Box x={472} y={26} w={180} h={48} name={`${raised} highest scores`} sub="the tokens the unit raises" />

          <Wire d="M562 74V100" />
          <Wire d="M562 180V154" />
          <Box x={492} y={104} w={140} h={46} lit name="is it among them?" />
          <Wire d="M492 127H424" />
          <Words x={416} y={123} anchor="end" strong>agreement rate</Words>
          <Words x={416} y={139} anchor="end">share of the kept positions, over all units</Words>

          <Words x={8} y={170} strong>Where the unit fires</Words>
          <Box x={8} y={180} w={140} h={48} name="its activation" sub="at every position" />
          <Wire d="M148 204H168" />
          <Box x={172} y={180} w={120} h={48} name={`${positions} largest`} sub="positions kept" />
          <Wire d="M292 204H468" />
          <Words x={380} y={195} anchor="middle">at each of them</Words>
          <Box x={472} y={180} w={180} h={48} name="the next token" sub="what really followed" />
        </Diagram>
        <Key items={[{ name: 'writes to the stream', tone: 'aqua' }]} />
      </Panel>
    </Figure>
  );
}

interface MemoryRow {
  layer: number; next_is_top_promoted: number; next_in_promoted: number;
  shuffled_next_is_top_promoted: number; shuffled_next_in_promoted: number;
  either_sign_next_is_top_promoted: number; either_sign_next_in_promoted: number;
  either_sign_shuffled_next_is_top_promoted: number; either_sign_shuffled_next_in_promoted: number;
  either_sign_by_sign: Record<'positive' | 'negative', { kept_activations: number; next_is_top_promoted: number }>;
}

/** The agreement rate of every block, beside the shuffled control. */
export function AgreementByBlock({ layers, positions, raised, shuffles }: { layers: MemoryRow[]; positions: number; raised: number; shuffles: number }) {
  const chart = (own: (m: MemoryRow) => number, shuffled: (m: MemoryRow) => number) => (
    <Lines
      height={180}
      x={BLOCK}
      y={{ title: `Share of each unit’s ${positions} strongest positions`, domain: upTo(layers.map(own)), format: v => pct(v, 2) }}
      series={[
        { name: 'Each unit with its own raised tokens', tone: 'blue', points: byBlock(layers, own) },
        { name: 'Shuffled: with another unit’s raised tokens', tone: 'soft', dashed: true, points: byBlock(layers, shuffled) },
      ]}
    />
  );
  return (
    <Figure
      title="How often the next token is one the unit raises"
      label={`Two line charts against the block: the share of a unit's strongest positions at which the real next token is the unit's most raised token, and the share at which it is among its ${raised} most raised, each beside the same share with the pairing shuffled.`}
      note={`The dashed line is the mean of ${shuffles} shuffles.`}
    >
      <Panel title="The next token is the unit’s most raised token">
        {chart(m => m.next_is_top_promoted, m => m.shuffled_next_is_top_promoted)}
      </Panel>
      <Panel title={`The next token is among the unit’s ${raised} most raised`}>
        {chart(m => m.next_in_promoted, m => m.shuffled_next_in_promoted)}
      </Panel>
    </Figure>
  );
}

/** One block's test repeated on each unit's largest activations of either sign, and that test divided by sign. */
export function EitherSign({ block, raised }: { block: MemoryRow; raised: number }) {
  const sign = block.either_sign_by_sign;
  const rows = (positive: number, positiveControl: number, either: number, eitherControl: number): Mark[] => [
    { name: 'Most positive activations only', value: positive, against: positiveControl, tone: 'blue' },
    { name: 'Largest activations of either sign', value: either, against: eitherControl, tone: 'aqua' },
  ];
  const bySign = (['positive', 'negative'] as const).map(k => ({
    name: `${capital(k)} ones`,
    detail: `${n(sign[k].kept_activations)} kept`,
    value: sign[k].next_is_top_promoted,
    // The standard error of a share counted over that many activations.
    error: Math.sqrt((sign[k].next_is_top_promoted * (1 - sign[k].next_is_top_promoted)) / sign[k].kept_activations),
    tone: (k === 'positive' ? 'blue' : 'orange') as Tone,
  }));
  return (
    <Figure
      title={`Block ${block.layer}: a unit’s largest activations of either sign`}
      label={`Bar charts for block ${block.layer} of the share of kept positions at which the next token is the unit's most raised token, and among its ${raised} most raised, for the most positive activations only and for the largest activations of either sign, each beside its shuffled control. A dot chart divides the activations of either sign into the positive and the negative ones.`}
      note="In the last chart the line through a dot is one standard error either side."
    >
      <Panel title="The next token is the most raised one">
        <Bars names="16rem" format={v => pct(v, 2)} rows={rows(block.next_is_top_promoted, block.shuffled_next_is_top_promoted, block.either_sign_next_is_top_promoted, block.either_sign_shuffled_next_is_top_promoted)} />
        <Key items={[{ name: 'the shuffled control', mark: 'tick' }]} />
      </Panel>
      <Panel title={`The next token is among the ${raised} most raised`}>
        <Bars names="16rem" format={v => pct(v, 2)} rows={rows(block.next_in_promoted, block.shuffled_next_in_promoted, block.either_sign_next_in_promoted, block.either_sign_shuffled_next_in_promoted)} />
        <Key items={[{ name: 'the shuffled control', mark: 'tick' }]} />
      </Panel>
      <Panel title="The activations of either sign, divided by their sign: the next token is the most raised one">
        <Dots names="13rem" axis="share of the kept activations" format={v => pct(v, 2)} formatTick={v => pct(v, 1)} rows={bySign} />
      </Panel>
    </Figure>
  );
}

// ---- The mixture of experts --------------------------------------------------------------

/** MOEFeedForward's forward pass for one token: the router's probabilities, the largest picked, and the one expert that runs. */
export function MixtureDrawing({ experts, stream, inner }: { experts: number; stream: number; inner: number }) {
  const [chosen, setChosen] = useState(Math.min(2, experts - 1));
  const centre = (k: number) => 116 + 48 * k;
  const middle = (centre(0) + centre(experts - 1)) / 2;
  const foot = centre(experts - 1) + 20;
  return (
    <Figure
      title="One token through the mixture of experts"
      note="x is the stream after the block’s second norm."
      label={`A diagram of the mixture of experts for one token. The router turns the stream into ${experts} probabilities and the largest is picked. Only the expert it names runs on the token, and its output is multiplied by a weight of exactly 1. The other experts do not run. Which expert is picked can be changed.`}
    >
      <Controls>
        <Choice legend="The largest probability is for" options={Array.from({ length: experts }, (_, k) => ({ value: k, label: `expert ${k + 1}` }))} value={chosen} onChange={setChosen} />
      </Controls>
      <Panel>
        <Diagram width={660} height={foot + 32} label={`x, ${n(stream)} numbers, goes to the router, a linear map from ${n(stream)} numbers to ${experts}, then a softmax, which gives ${experts} probabilities. The largest is picked, here that of expert ${chosen + 1}. The same x goes to expert ${chosen + 1}, a feed-forward layer from ${n(stream)} to ${n(inner)} to ${n(stream)} numbers, and to no other expert. Its output is multiplied by a weight of exactly 1 and is the output of the layer.`}>
          <Words x={8} y={146} strong>x</Words>
          <Words x={8} y={162}>{n(stream)} numbers</Words>
          <Wire d="M78 150H90" arrow={false} />
          <Tap x={90} y={150} />
          <Wire d="M90 150V44H110" />
          <Box x={114} y={20} w={110} h={48} tone="blue" name="router" sub={`${n(stream)} to ${experts}`} />
          <Wire d="M224 44H250" />
          <Box x={254} y={24} w={84} h={40} name="softmax" />
          <Wire d="M338 44H436" />
          <Words x={387} y={34} anchor="middle">{experts} probabilities</Words>
          <Box x={440} y={24} w={160} h={40} name="pick the largest" />
          <Wire d="M456 64V82" dashed />
          <Words x={448} y={79} anchor="end">which one runs</Words>
          <Wire d={`M534 64V${middle - 14}`} />
          <Words x={542} y={112}>times a weight,</Words>
          <Words x={542} y={128} strong>exactly 1</Words>

          <Wire d="M90 150H270" arrow={false} />
          <Tap x={270} y={150} />
          <Frame x={306} y={86} w={168} h={foot - 62} name="only the chosen one runs" />
          {Array.from({ length: experts }, (_, k) => {
            const own = k === chosen, y = centre(k);
            return (
              <g key={k}>
                <Wire d={`M270 150V${y}H316`} arrow={own} dashed={!own} dim={!own} />
                <Box x={320} y={y - 20} w={140} h={40} look={own ? 'solid' : 'dashed'} lit={own} dim={!own} name={`expert ${k + 1}`} sub={own ? `${n(stream)} to ${n(inner)} to ${n(stream)}` : 'not run'} />
                {own && <Wire d={`M460 ${y}H494V${middle}H520`} />}
              </g>
            );
          })}
          <Join x={534} y={middle} sign="×" />
          <Wire d={`M544 ${middle}H576`} />
          <Words x={582} y={middle - 4} strong>output</Words>
          <Words x={582} y={middle + 12}>{n(stream)} numbers</Words>
        </Diagram>
        <Key items={[{ name: 'reads the stream to choose', tone: 'blue' }, { name: 'the expert that runs for this token', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

interface Sizes { experts: number; parameters: number; dense_parameters: number; feed_forward_parameters_per_block: number; router_parameters_per_block: number; one_expert_parameters: number }

/** What the mixture holds, beside the dense model and beside what one token runs. */
export function MixtureCost({ sizes }: { sizes: Sizes }) {
  return (
    <Figure
      title="What the mixture holds, and what a token runs"
      label="Two bar charts of parameter counts: the dense model beside the mixture-of-experts model, and, inside one block of the mixture, all the experts with the router beside the one expert a token runs and the router alone."
    >
      <Panel title="Parameters of the whole model">
        <Bars
          names="14rem"
          format={n}
          rows={[
            { name: 'Dense model', value: sizes.dense_parameters, tone: 'soft' },
            { name: 'MoE model', detail: `${(sizes.parameters / sizes.dense_parameters).toFixed(1)} times as many`, value: sizes.parameters, tone: 'blue' },
          ]}
        />
      </Panel>
      <Panel title="Parameters of the feed-forward part of one block of the mixture">
        <Bars
          names="14rem"
          format={n}
          rows={[
            { name: `All ${sizes.experts} experts and the router`, value: sizes.feed_forward_parameters_per_block, tone: 'blue' },
            { name: 'The one expert a token runs', value: sizes.one_expert_parameters, tone: 'blue' },
            { name: 'The router', value: sizes.router_parameters_per_block, tone: 'blue' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

interface RouteRow {
  layer: number; load: number[]; mean_probability: number[]; top_probability_mean: number; balance_term: number;
  same_token_same_expert: number; same_token_same_expert_if_shuffled: number;
}
const blockNames = (rows: { layer: number }[]) => rows.map(r => `Block ${r.layer}`);
const expertNames = (count: number) => Array.from({ length: count }, (_, e) => `Expert ${e + 1}`);
const SEPARATE = 'The expert numbers of one block have nothing to do with those of another.';

/** How each block's router shares the tokens out, and how sure it is of its choice. */
export function RouterByBlock({ routing, experts }: { routing: RouteRow[]; experts: number }) {
  return (
    <Figure
      title="The router’s choices, block by block"
      label="A grid of the share of the sample's tokens that each expert of each block receives, and a line chart against the block of the mean probability the router gives the expert it chooses."
      note={`A bluer cell is a larger share. ${SEPARATE}`}
    >
      <Panel title="Share of the tokens each expert receives">
        <Heat names="5rem" rows={blockNames(routing)} columns={expertNames(experts)} values={routing.map(r => r.load)} format={v => pct(v)} />
      </Panel>
      <Panel title="Probability the router gives the expert it chooses">
        <Lines
          height={170}
          x={BLOCK}
          y={{ title: 'Mean over the tokens', domain: [0, 1], ticks: [0, 0.5, 1], format: share }}
          series={[{ name: 'Probability of the chosen expert', tone: 'blue', points: byBlock(routing, r => r.top_probability_mean) }]}
          levels={[{ value: 1 / experts, name: `${experts} equal probabilities` }]}
        />
      </Panel>
    </Figure>
  );
}

/** The token test: how many occurrences of a frequent token go to that token's usual expert. */
export function SameTokenSameExpert({ routing, test }: { routing: RouteRow[]; test: { minimum_occurrences: number; tokens: number; shuffles: number } }) {
  return (
    <Figure
      title="Same token, same expert"
      label={`A line chart against the block of the share of the occurrences of a frequent token that go to the expert that token most often goes to, beside the same share with the choices dealt out at random among the positions.`}
      note={`Counted over the ${n(test.tokens)} tokens that occur at least ${test.minimum_occurrences} times. The dashed line is the mean of ${test.shuffles} shuffles. As the router chose, the share runs from ${extremes(routing, r => r.same_token_same_expert, v => pct(v))}; shuffled, from ${extremes(routing, r => r.same_token_same_expert_if_shuffled, v => pct(v))}.`}
    >
      <Panel title="Occurrences of a token that go to its usual expert">
        <Lines
          height={190}
          x={BLOCK}
          y={shares('Share of the occurrences')}
          series={[
            { name: 'As the router chose', tone: 'blue', points: byBlock(routing, r => r.same_token_same_expert) },
            { name: 'Shuffled: the choices dealt out at random', tone: 'soft', dashed: true, points: byBlock(routing, r => r.same_token_same_expert_if_shuffled) },
          ]}
        />
      </Panel>
    </Figure>
  );
}

interface Tracked { group: string; piece: string; expert: number; share: number }

/** Three small groups of tokens in two blocks: the expert each token usually goes to, and how often it goes there. */
export function TrackedTokens({ blocks }: { blocks: { layer: number; tracked_tokens: Tracked[] }[] }) {
  const groups = [...new Set(blocks[0].tracked_tokens.map(t => t.group))];
  const tone = (place: number): Tone => (place === 0 ? 'ramp2' : 'ramp4');
  return (
    <Figure
      title={`Tokens followed by name through ${blocks.map(b => `block ${b.layer}`).join(' and ')}`}
      label={`Bar charts for ${groups.join(', ')}: for each token and each of the two blocks, the share of the token's occurrences that go to the expert it usually goes to in that block, with that expert named.`}
      note={SEPARATE}
    >
      {groups.map((group, g) => {
        const used = blocks.map(b => new Set(b.tracked_tokens.filter(t => t.group === group).map(t => t.expert)).size);
        const rows: Mark[] = blocks[0].tracked_tokens.filter(t => t.group === group).flatMap(t => blocks.flatMap((b, i) => {
          const now = b.tracked_tokens.find(x => x.piece === t.piece);
          const english = gloss(t.piece);
          return now ? [{ name: <>{visible(t.piece)}{english && <span>{english}</span>}</>, detail: `block ${b.layer}, expert ${now.expert}`, value: now.share, tone: tone(i) }] : [];
        }));
        return (
          <Panel key={group} title={capital(group)} total={blocks.map((b, i) => `${used[i]} ${used[i] === 1 ? 'expert' : 'experts'} in block ${b.layer}`).join(', ')}>
            <Bars names="15rem" domain={[0, 1]} format={v => pct(v)} rows={rows} />
            {g === groups.length - 1 && <Key items={blocks.map((b, i) => ({ name: `block ${b.layer}`, tone: tone(i) }))} />}
          </Panel>
        );
      })}
    </Figure>
  );
}

// ---- The balance loss --------------------------------------------------------------------

/** The balance loss of one block: the hard counts f and the mean probabilities P, multiplied expert by expert and summed. */
export function BalanceLossDrawing({ experts, coefficient, blocks }: { experts: number; coefficient: number; blocks: number }) {
  return (
    <Figure
      title="The balance loss of one block"
      label={`A diagram of the balance loss. From the router's probabilities at every position of a batch come two things for each expert: f, the share of positions sent to it, counted from the hard choices, and P, its mean probability. The two are multiplied expert by expert, summed, and multiplied by the number of experts, ${experts}, and by the coefficient, ${coefficient}. A gradient travels back through P and not through f.`}
    >
      <Panel>
        <Diagram width={660} height={240} label={`The probabilities, ${experts} at each position of one batch, go two ways. One way they are turned into hard choices and counted: f, the share of positions sent to each expert, used as fixed weights. The other way they are averaged as they are: P, the mean probability of each expert. f and P are multiplied for each expert, the products are summed and multiplied by N, which is ${experts}, and by alpha, which is ${coefficient}. That is the balance loss of one block. The losses of the ${blocks} blocks are summed and added to the task loss.`}>
          <Words x={68} y={80} anchor="middle">one batch</Words>
          <Box x={8} y={88} w={120} h={48} name="probabilities" sub={`${experts} at each position`} />
          <Wire d="M128 112H144" arrow={false} tone="orange" />
          <Tap x={144} y={112} />
          <Wire d="M144 112V48H160" dashed />
          <Words x={234} y={15} anchor="middle">counts of the hard choices</Words>
          <Box x={164} y={24} w={140} h={48} look="outline" name="f" sub="share of positions sent" />
          <Wire d="M304 48H352V98" dashed />
          <Wire d="M144 112V176H160" tone="orange" />
          <Box x={164} y={152} w={140} h={48} name="P" sub="mean probability" />
          <Words x={234} y={217} anchor="middle">the probabilities, averaged</Words>
          <Wire d="M304 176H352V126" tone="orange" />
          <Join x={352} y={112} sign="×" />
          <Words x={338} y={108} anchor="end" strong>fᵢ × Pᵢ</Words>
          <Words x={338} y={124} anchor="end">for each expert</Words>
          <Wire d="M362 112H404" tone="orange" />
          <Box x={408} y={88} w={124} h={48} name="sum × N × α" sub={`N = ${experts}, α = ${coefficient}`} />
          <Wire d="M470 136V166" tone="orange" />
          <Box x={400} y={170} w={140} h={48} tone="orange" name="balance loss" sub="of one block" />
          <Wire d="M540 194H556" tone="orange" />
          <Words x={562} y={183}>summed over</Words>
          <Words x={562} y={198}>the {blocks} blocks,</Words>
          <Words x={562} y={213}>added to the</Words>
          <Words x={562} y={228}>task loss</Words>
        </Diagram>
        <Key
          items={[
            { name: 'the balance loss’s gradient travels back along it', tone: 'orange', mark: 'line' },
            { name: 'no gradient travels back along it', tone: 'soft', mark: 'dashed' },
            { name: 'used as fixed weights', mark: 'outline' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

/** f beside P for the experts of one block, and the balance term of every block. */
export function BalanceByBlock({ routing }: { routing: RouteRow[] }) {
  const [layer, setLayer] = useState(routing[0].layer);
  const block = routing.find(r => r.layer === layer) ?? routing[0];
  const top = Math.max(...routing.flatMap(r => [...r.load, ...r.mean_probability]));
  return (
    <Figure
      title="The two sides of the balance term, and the term in every block"
      label="A bar chart for one block, which can be changed, of f, the share of the tokens sent to each expert, with P, the mean probability the router gave that expert, marked on each bar. Under it, a line chart of the balance term against the block, beside the value an even split gives."
      note={SEPARATE}
    >
      <Controls>
        <Choice legend="Block" options={routing.map(r => ({ value: r.layer, label: String(r.layer) }))} value={layer} onChange={setLayer} />
      </Controls>
      <Panel title={`Block ${block.layer}: f and P of each expert`} total={`balance term ${f2(block.balance_term)}`}>
        <Bars
          names="11rem"
          domain={[0, top]}
          format={v => pct(v, 1)}
          rows={block.load.map((f, e) => ({ name: `Expert ${e + 1}`, detail: `P ${pct(block.mean_probability[e], 1)}`, value: f, against: block.mean_probability[e], tone: 'blue' as Tone }))}
        />
        <Key items={[{ name: 'f, the share of the tokens sent to the expert', tone: 'blue' }, { name: 'P, the mean probability the router gave it', mark: 'tick' }]} />
      </Panel>
      <Panel title="Balance term of each block, N · Σ f·P">
        <Lines
          height={170}
          x={BLOCK}
          y={{ title: 'Balance term, before the coefficient α', format: f2 }}
          series={[{ name: 'Balance term', tone: 'blue', points: byBlock(routing, r => r.balance_term) }]}
          levels={[{ value: 1, name: 'An even split' }]}
        />
      </Panel>
    </Figure>
  );
}

interface Training { balance_loss: number; task_loss: number; balance_loss_if_even: number; balance_loss_if_one_expert: number }

/** The balance loss the model reports in training mode, between the two values it could take at the extremes. */
export function BalanceInTraining({ training }: { training: Training }) {
  return (
    <Figure
      title="The balance loss the model reports in training mode"
      label="A bar chart of the balance loss summed over the blocks: as the model reports it, beside the value a perfectly even split would give and the value a collapse onto one expert would give."
    >
      <Panel title="Balance loss, summed over the blocks" total={`task loss on the same conversations ${f2(training.task_loss)}`}>
        <Bars
          names="15rem"
          format={v => v.toFixed(4)}
          rows={[
            { name: 'A perfectly even split', value: training.balance_loss_if_even, tone: 'soft' },
            { name: 'As the model reports it', value: training.balance_loss, tone: 'orange' },
            { name: 'A collapse onto one expert', value: training.balance_loss_if_one_expert, tone: 'soft' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

interface PaddedRow { layer: number; load_real_tokens: number[]; load_padding: number[]; balance_term_real_tokens: number; balance_term_all_positions: number }

/** Conversations padded to the window: where the real tokens and the padding go, and the balance term with and without the padding. */
export function PaddedRouting({ layers, tokensEach }: { layers: PaddedRow[]; tokensEach: number }) {
  const experts = layers[0].load_real_tokens.length;
  const top = Math.max(...layers.flatMap(r => [...r.load_real_tokens, ...r.load_padding]));
  return (
    <Figure
      title={`Conversations padded to ${n(tokensEach)} tokens`}
      label="Two grids of the share that each expert of each block receives, one of the real tokens and one of the padding, and a line chart against the block of the balance term over the real tokens alone and over all positions."
      note={`A bluer cell is a larger share, on one scale for both grids. ${SEPARATE}`}
    >
      <Panel title="Share of the real tokens each expert receives">
        <Heat names="5rem" domain={[0, top]} rows={blockNames(layers)} columns={expertNames(experts)} values={layers.map(r => r.load_real_tokens)} format={v => pct(v)} />
      </Panel>
      <Panel title="Share of the padding each expert receives">
        <Heat names="5rem" domain={[0, top]} rows={blockNames(layers)} columns={expertNames(experts)} values={layers.map(r => r.load_padding)} format={v => pct(v)} />
      </Panel>
      <Panel title="Balance term of each block, N · Σ f·P" total={`lower with padding counted in ${layers.filter(r => r.balance_term_all_positions < r.balance_term_real_tokens).length} of the ${layers.length} blocks`}>
        <Lines
          height={180}
          x={BLOCK}
          y={{ title: 'Balance term, before the coefficient α', format: f2 }}
          series={[
            { name: 'Over the real tokens alone', tone: 'blue', points: byBlock(layers, r => r.balance_term_real_tokens) },
            { name: 'Over all positions, padding included', tone: 'aqua', points: byBlock(layers, r => r.balance_term_all_positions) },
          ]}
          levels={[{ value: 1, name: 'An even split' }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- How the router learns ---------------------------------------------------------------

/** The paths of MOEFeedForward for one expert per token, each coloured by the loss whose gradient travels back along it. */
export function RouterGradientPaths() {
  return (
    <Figure
      title="Which loss reaches the router, and along which path"
      note="x is the stream after the block’s second norm. The balance losses of later blocks depend on what this block writes to the stream, so their gradient comes back along the blue paths, together with the task loss’s."
      label="A diagram of the mixture layer with one expert per token. The router and its softmax run twice with the same weights. The first pass, on the stream as it is, gives the hard choice of expert and the probabilities of the balance loss. The second pass, on a detached copy of the stream, gives the weight on the chosen expert's output, whose value is exactly 1. The task loss's gradient travels back through the weight to the router and stops at the detached copy, and travels back through the chosen expert into the stream. The balance loss's gradient travels back through the first pass into the stream."
    >
      <Panel>
        <Diagram width={660} height={296} label="x, the stream, goes three ways. First, to the router and softmax on the stream as it is: its probabilities go to the balance loss, and its hard choice says which expert runs. Second, to the chosen expert, whose output is multiplied by a weight and goes on to the task loss at the end of the model. Third, through a detach, which makes a copy that no gradient passes, to the router and softmax again with the same weights: from its probability p the weight p minus p plus 1 is formed, exactly 1.">
          <Words x={8} y={144} strong>x</Words>
          <Words x={8} y={160}>the stream</Words>
          <Wire d="M72 148H84" arrow={false} />
          <Tap x={84} y={148} />

          <Wire d="M84 148V48H146" tone="orange" />
          <Box x={150} y={24} w={140} h={48} name="router, softmax" sub="on the stream as it is" />
          <Wire d="M290 48H496" tone="orange" />
          <Words x={393} y={38} anchor="middle">probabilities of every position</Words>
          <Box x={500} y={24} w={140} h={48} tone="orange" name="balance loss" sub="of this block" />
          <Wire d="M220 72V120" dashed />
          <Words x={228} y={101}>which expert runs</Words>

          <Wire d="M84 148H146" tone="blue" />
          <Box x={150} y={124} w={140} h={48} name="chosen expert" />
          <Wire d="M290 148H431" tone="blue" />
          <Join x={445} y={148} sign="×" />
          <Wire d="M455 148H496" tone="blue" />
          <Box x={500} y={124} w={140} h={48} tone="blue" name="task loss" sub="at the end of the model" />

          <Wire d="M84 148V248H106" dashed />
          <Box x={110} y={228} w={70} h={40} look="outline" name="detach" />
          <Words x={200} y={286} anchor="end">a copy: no gradient past it</Words>
          <Wire d="M180 248H206" tone="blue" />
          <Box x={210} y={224} w={140} h={48} name="router, softmax" sub="the same weights again" />
          <Wire d="M350 248H376" tone="blue" />
          <Box x={380} y={224} w={130} h={48} name="p − p + 1" sub="the weight: exactly 1" />
          <Wire d="M445 224V162" tone="blue" />
        </Diagram>
        <Key
          items={[
            { name: 'the task loss’s gradient travels back along it', tone: 'blue', mark: 'line' },
            { name: 'the gradient of this block’s balance loss travels back along it', tone: 'orange', mark: 'line' },
            { name: 'no gradient travels back along it', tone: 'soft', mark: 'dashed' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

interface Spread { mean: number; lowest: number; highest: number }
interface RouterGradients {
  router_gradient_from_task_loss: number; router_gradient_from_balance_loss: number;
  over_batches: { batches: number; ratio_lowest: number; ratio_highest: number; ratio_of_the_averaged_gradients: number; cosine_between_batches_task: Spread; cosine_between_batches_balance: Spread };
}

/** The two gradients that reach the first block's router: their sizes on one batch, their ratio over several, and how far each keeps its direction. */
export function RouterGradientSizes({ training }: { training: RouterGradients }) {
  const b = training.over_batches;
  const spread = (name: string, s: Spread, tone: Tone): Mark[] => [
    { name: `${name}, lowest pair`, value: s.lowest, tone },
    { name: `${name}, mean`, value: s.mean, tone },
    { name: `${name}, highest pair`, value: s.highest, tone },
  ];
  return (
    <Figure
      title="The two gradients on the first block’s router"
      label={`Three dot charts: the size of the gradient that the task loss and the balance loss send to the first block's router on one batch, the ratio of the two over ${b.batches} batches, and the cosine between the gradients of two batches for each loss.`}
    >
      <Panel title="Size of the gradient on one batch">
        <Dots
          names="9rem"
          log
          axis="size of the gradient, on a logarithmic axis"
          format={String}
          rows={[
            { name: 'Task loss', value: training.router_gradient_from_task_loss, shown: training.router_gradient_from_task_loss.toFixed(3), tone: 'blue' },
            { name: 'Balance loss', value: training.router_gradient_from_balance_loss, shown: training.router_gradient_from_balance_loss.toFixed(5), tone: 'orange' },
          ]}
        />
      </Panel>
      <Panel title={`Task-loss gradient over balance-loss gradient, on ${b.batches} batches`}>
        <Dots
          names="16rem"
          log
          axis="ratio of the two sizes, on a logarithmic axis"
          format={v => `${n(Math.round(v))} times`}
          formatTick={n}
          rows={[
            { name: 'Batch with the lowest ratio', value: b.ratio_lowest, tone: 'soft' },
            { name: 'The two gradients averaged over the batches', value: b.ratio_of_the_averaged_gradients, tone: 'soft' },
            { name: 'Batch with the highest ratio', value: b.ratio_highest, tone: 'soft' },
          ]}
        />
      </Panel>
      <Panel title="Cosine between the gradients of two batches">
        <Dots
          names="16rem"
          domain={[-1, 1]}
          axis="cosine"
          format={v => signed(v)}
          formatTick={v => (v === 0 ? '0' : signed(v, Number.isInteger(v) ? 0 : 1))}
          reference={{ value: 0, name: 'no shared direction' }}
          rows={[...spread('Task loss', b.cosine_between_batches_task, 'blue'), ...spread('Balance loss', b.cosine_between_batches_balance, 'orange')]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Overruling the router ---------------------------------------------------------------

interface Overrides {
  as_routed: number; second_choice_everywhere: number; third_choice_everywhere: number; last_choice_everywhere: number; another_expert_everywhere: number;
  output_removed_everywhere: number; output_averaged_everywhere: number;
  second_choice_in_one_block: number[]; third_choice_in_one_block: number[]; last_choice_in_one_block: number[]; another_expert_in_one_block: number[];
  output_removed_in_one_block: number[]; output_averaged_in_one_block: number[];
  loss_from_token_frequencies_alone: number; loss_of_a_uniform_guess: number;
}

/** The loss with the router overruled, or the layer taken away, in every block at once. */
export function OverruledEverywhere({ overrides: o }: { overrides: Overrides }) {
  return (
    <Figure
      title="The router overruled in every block at once"
      label="A bar chart of the loss on the replies: as the router decides, with every token of every block sent to its router's second choice, third choice, last choice or an expert drawn from the other three, with every block's feed-forward output set to zero or replaced by its average, and for two guessers that ignore the context."
    >
      <Panel title="Loss on the replies">
        <Bars
          names="17rem"
          format={f2}
          rows={[
            { name: 'As the router decides', value: o.as_routed, tone: 'blue' },
            { name: 'Second choice', value: o.second_choice_everywhere, tone: 'aqua' },
            { name: 'Third choice', value: o.third_choice_everywhere, tone: 'aqua' },
            { name: 'Last choice', value: o.last_choice_everywhere, tone: 'aqua' },
            { name: 'One of the other three, drawn', value: o.another_expert_everywhere, tone: 'aqua' },
            { name: 'Output set to zero', value: o.output_removed_everywhere, tone: 'orange' },
            { name: 'Output replaced by its average', value: o.output_averaged_everywhere, tone: 'orange' },
            { name: 'Guess from token frequencies alone', value: o.loss_from_token_frequencies_alone, tone: 'soft' },
            { name: 'Uniform guess over the vocabulary', value: o.loss_of_a_uniform_guess, tone: 'soft' },
          ]}
        />
        <Key
          items={[
            { name: 'as routed', tone: 'blue' },
            { name: 'every token sent to another expert', tone: 'aqua' },
            { name: 'the layer taken away', tone: 'orange' },
            { name: 'a guesser that ignores the context', tone: 'soft' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

/** The same changes made in one block only, for each block. */
export function OverruledInOneBlock({ overrides: o }: { overrides: Overrides }) {
  const blocks = o.second_choice_in_one_block.map((_, i) => `Block ${i + 1}`);
  const wrong = [o.second_choice_in_one_block, o.third_choice_in_one_block, o.last_choice_in_one_block, o.another_expert_in_one_block];
  const none = [o.output_removed_in_one_block, o.output_averaged_in_one_block];
  const ends: [number, number] = [o.as_routed, Math.max(...wrong.flat(), ...none.flat())];
  const grid = (columns: number[][]) => blocks.map((_, i) => columns.map(c => c[i]));
  return (
    <Figure
      title="The router overruled in one block only"
      label="Two grids of the loss on the replies, with one row for each block in which the change is made. In the first, every token of that block is sent to its router's second choice, third choice, last choice, or an expert drawn from the other three. In the second, that block's feed-forward output is set to zero or replaced by its average."
      note={`A bluer cell is a higher loss, on one scale for both grids. A cell with no colour would be at the loss as the router decides, ${f2(o.as_routed)}.`}
    >
      <Panel title="Every token of the block sent to another expert">
        <Heat names="5rem" domain={ends} rows={blocks} columns={['Second choice', 'Third choice', 'Last choice', 'One of the other three, drawn']} values={grid(wrong)} format={f2} />
      </Panel>
      <Panel title="The block’s feed-forward layer taken away">
        <Heat names="5rem" domain={ends} rows={blocks} columns={['Output set to zero', 'Output replaced by its average']} values={grid(none)} format={f2} />
      </Panel>
    </Figure>
  );
}

interface Paired { conversations: number; mean_difference: number; standard_error: number; conversations_where_mixture_is_lower: number }

/** The two released fine-tuned models on the same replies. */
export function MixtureAgainstDense({ denseLoss, loss, paired }: { denseLoss: number; loss: number; paired: Paired }) {
  return (
    <Figure
      title="The mixture against the dense model, on the same replies"
      label="A bar chart of the loss of the dense fine-tuned model and of the mixture-of-experts model on the same replies, and a dot chart of the mean difference between the two, conversation by conversation, with its standard error."
      note="The line through the dot is one standard error either side."
    >
      <Panel title="Loss on the replies">
        <Bars names="17rem" format={v => v.toFixed(3)} rows={[{ name: 'Dense fine-tuned model', value: denseLoss, tone: 'soft' }, { name: 'MoE model', value: loss, tone: 'blue' }]} />
      </Panel>
      <Panel title="Loss of the MoE model minus that of the dense model, per conversation">
        <Dots
          names="17rem"
          axis="difference in loss"
          format={v => signed(v, 3)}
          formatError={e => e.toFixed(3)}
          formatTick={v => (v === 0 ? '0' : signed(v))}
          reference={{ value: 0, name: 'no difference' }}
          rows={[{ name: `Mean of ${paired.conversations} conversations`, detail: `lower in ${paired.conversations_where_mixture_is_lower}`, value: paired.mean_difference, error: paired.standard_error, tone: 'blue' }]}
        />
      </Panel>
    </Figure>
  );
}
