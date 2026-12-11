import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Frame, Heat, Key, Lines, Panel, Tap, Wire, Words, type Mark, type Series, type Tone } from '../figures';
import { Choice } from '../stage';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const RAISED = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const raised = (power: number) => `${power < 0 ? '⁻' : ''}${[...String(Math.abs(power))].map(c => RAISED[Number(c)]).join('')}`;
/** A small number as one digit times a power of ten. */
const sci = (v: number) => {
  if (v === 0) return '0';
  const [digit, power] = v.toExponential(0).split('e');
  return `${digit} × 10${raised(Number(power))}`;
};
const powerOfTen = (v: number) => `10${raised(Math.round(Math.log10(v)))}`;
/** A count of tokens to three digits, in thousands (K) or millions (M) when it is that large. */
const tokens = (v: number) => v.toLocaleString('en', { notation: 'compact', maximumSignificantDigits: 3 });

// In every drawing of the lesson a query is blue, a key orange and a value aqua.
const QUERY: Tone = 'blue', KEY: Tone = 'orange', VALUE: Tone = 'aqua';
const VECTORS = [{ name: 'queries', tone: QUERY }, { name: 'keys', tone: KEY }, { name: 'values', tone: VALUE }];
// In the charts of the last section blue is the released model as trained, orange the same model
// with the stretch switched on, and aqua the same model with the rotation of some pairs changed.
export const AS_TRAINED: Tone = 'blue', STRETCHED: Tone = 'orange', SOME_PAIRS: Tone = 'aqua';

// ---- One attention layer ----------------------------------------------------------------

/** The path through Attention.forward: three projections, heads, scores, mask, softmax, the weighted sum and the projection back. */
export function AttentionPath({ hidden, heads, keyHeads, headDim }: { hidden: number; heads: number; keyHeads: number; headDim: number }) {
  const wide = heads * headDim, narrow = keyHeads * headDim;
  return (
    <Figure
      title="One attention layer, from the stream and back to it"
      label="A diagram of one attention layer. The stream is projected three ways, into queries, keys and values, and each is cut into heads. Queries and keys are normed and rotated, then compared to give scores. The scores are masked and passed through a softmax, the resulting weights average the values, and one more projection turns the result into the update that is added to the stream."
    >
      <Panel>
        <Diagram
          width={660}
          height={292}
          label={`The stream after its norm, ${n(hidden)} numbers per position, goes through q_proj to ${n(wide)} numbers cut into ${heads} heads of ${headDim}, and through k_proj and v_proj to ${n(narrow)} numbers each, cut into ${keyHeads} heads of ${headDim}. Queries and keys pass a norm and then the rotation. Scores are the dot products of queries and keys divided by the square root of d, one for every pair of positions in each of the ${heads} heads. The causal mask removes later positions, the softmax turns each row into weights that sum to 1, and the weights take a weighted sum of the values. The ${heads} heads side by side are ${n(wide)} numbers, which o_proj maps to the update of ${n(hidden)} numbers per position.`}
        >
          <Words x={8} y={62} strong>the stream</Words>
          <Words x={8} y={78}>after its norm,</Words>
          <Words x={8} y={93}>{n(hidden)} numbers</Words>
          <Words x={8} y={108}>per position</Words>
          <Wire d="M8 125H120" arrow={false} />
          <Tap x={120} y={125} />
          <Wire d="M120 125V52H136" tone={QUERY} />
          <Wire d="M120 125H136" tone={KEY} />
          <Wire d="M120 125V206H136" tone={VALUE} />
          <Box x={140} y={32} w={86} h={40} tone={QUERY} name="q_proj" sub={`${n(hidden)} → ${n(wide)}`} />
          <Box x={140} y={105} w={86} h={40} tone={KEY} name="k_proj" sub={`${n(hidden)} → ${n(narrow)}`} />
          <Box x={140} y={186} w={86} h={40} tone={VALUE} name="v_proj" sub={`${n(hidden)} → ${n(narrow)}`} />

          <Words x={271} y={44} anchor="middle">{heads} heads × {headDim}</Words>
          <Wire d="M226 52H316" tone={QUERY} />
          <Words x={271} y={117} anchor="middle">{keyHeads} heads × {headDim}</Words>
          <Wire d="M226 125H316" tone={KEY} />
          <Box x={320} y={32} w={96} h={113} name="RMSNorm" sub="then rotation" />
          <Wire d="M416 52H440" tone={QUERY} />
          <Wire d="M416 125H440" tone={KEY} />
          <Box x={444} y={32} w={84} h={113} name="scores" sub="q · k ÷ √d" />
          <Words x={590} y={163} anchor="end">positions × positions, in each of the {heads} heads</Words>

          <Wire d="M528 52H548" />
          <Box x={552} y={32} w={100} h={40} name="causal mask" sub="nothing later" />
          <Wire d="M602 72V92" />
          <Box x={552} y={96} w={100} h={40} name="softmax" sub="rows sum to 1" />
          <Wire d="M602 136V182" />
          <Words x={610} y={163}>weights</Words>

          <Words x={271} y={198} anchor="middle">{keyHeads} heads × {headDim}</Words>
          <Wire d="M226 206H548" tone={VALUE} />
          <Box x={552} y={186} w={100} h={40} name="weighted sum" sub="of the values" />
          <Wire d="M602 226V262H434" />
          <Words x={518} y={254} anchor="middle">{heads} heads side by side</Words>
          <Box x={340} y={242} w={90} h={40} name="o_proj" sub={`${n(wide)} → ${n(hidden)}`} />
          <Wire d="M340 262H262" />
          <Words x={254} y={251} anchor="end" strong>the update</Words>
          <Words x={254} y={267} anchor="end">added to the stream,</Words>
          <Words x={254} y={282} anchor="end">{n(hidden)} numbers per position</Words>
        </Diagram>
        <Key items={VECTORS} />
      </Panel>
    </Figure>
  );
}

// ---- Query heads over sets of keys and values -------------------------------------------

interface Sharing { hidden: number; layers: number; heads: number; keyHeads: number; headDim: number; weightsAsBuilt: number; weightsUnshared: number; cacheAsBuilt: number; cacheUnshared: number }

/** Which query heads read which keys and values, at a number of sets the reader chooses, with what each choice costs in weights and in cache. */
export function HeadsOverKeys({ hidden, layers, heads, keyHeads, headDim, weightsAsBuilt, weightsUnshared, cacheAsBuilt, cacheUnshared }: Sharing) {
  const [sets, setSets] = useState(keyHeads);
  const choices = Array.from({ length: heads }, (_, i) => i + 1).filter(k => heads % k === 0);
  const each = heads / sets;
  const step = 68, left = 96, box = 60;
  // The four projections of Attention.__init__: q_proj and o_proj are full width, k_proj and v_proj have one slice of head_dim per set.
  const weights = (k: number) => (k === keyHeads ? weightsAsBuilt : k === heads ? weightsUnshared : 2 * hidden * heads * headDim + 2 * hidden * k * headDim);
  const cache = (k: number) => (k === keyHeads ? cacheAsBuilt : k === heads ? cacheUnshared : layers * 2 * k * headDim);
  const rows = (value: (k: number) => number): Mark[] =>
    choices.map(k => ({ name: `${k} ${k === 1 ? 'set' : 'sets'}`, detail: k === keyHeads ? 'as built' : k === heads ? 'one for each query head' : undefined, value: value(k), tone: 'soft' }));
  const reading = sets === heads ? 'each query head reads keys and values of its own' : sets === 1 ? `all ${heads} query heads read one set of keys and values` : `each set of keys and values is read by ${each} query heads`;
  return (
    <Figure
      title="Query heads, and the keys and values they read"
      label={`A diagram of the ${heads} query heads of one attention layer above the sets of keys and values they read, with two bar charts: the weights in the layer's four projections and the numbers the cache holds for each token, for each number of sets. The number of sets can be changed.`}
    >
      <Controls>
        <Choice legend="Sets of keys and values" options={choices.map(k => ({ value: k, label: String(k) }))} value={sets} onChange={setSets} />
      </Controls>
      <Panel>
        <Diagram width={640} height={208} label={`${heads} query heads of ${headDim} numbers, and ${sets} ${sets === 1 ? 'set' : 'sets'} of keys and values of ${headDim} numbers: ${reading}.`}>
          <Words x={8} y={42} strong>queries</Words>
          <Words x={8} y={57}>{heads} heads × {headDim}</Words>
          <Words x={8} y={124} strong>keys</Words>
          <Words x={8} y={139}>{sets} {sets === 1 ? 'head' : 'heads'} × {headDim}</Words>
          <Words x={8} y={160} strong>values</Words>
          <Words x={8} y={175}>{sets} {sets === 1 ? 'head' : 'heads'} × {headDim}</Words>
          {Array.from({ length: heads }, (_, i) => (
            <g key={i}>
              <Box x={left + i * step} y={30} w={box} h={30} tone={QUERY} name={`head ${i + 1}`} />
              <Wire d={`M${left + i * step + box / 2} 108V64`} />
            </g>
          ))}
          {Array.from({ length: sets }, (_, s) => (
            <g key={s}>
              <Box x={left + s * each * step} y={112} w={each * step - (step - box)} h={28} tone={KEY} name={`set ${s + 1}`} />
              <Box x={left + s * each * step} y={146} w={each * step - (step - box)} h={28} tone={VALUE} name={`set ${s + 1}`} />
            </g>
          ))}
          <Words x={left + (heads * step - (step - box)) / 2} y={196} anchor="middle">{reading}</Words>
        </Diagram>
        <Key items={VECTORS} />
      </Panel>
      <Panel title="Weights in the four projections of one block">
        <Bars names="14rem" format={n} rows={rows(weights)} />
      </Panel>
      <Panel title={`Numbers the cache holds for each token of context, in all ${layers} blocks`}>
        <Bars names="14rem" format={n} rows={rows(cache)} />
      </Panel>
    </Figure>
  );
}

// ---- A query and a key before they are compared -----------------------------------------

/** What Attention.forward does to one head's query and key before the dot product, and that it does neither to the value. */
export function BeforeTheScore({ headDim }: { headDim: number }) {
  return (
    <Figure
      title="A query and a key on their way to a score"
      label="A diagram of one head. The query passes its norm and then the rotation, the key passes its own norm and the same rotation, and the dot product of the two divided by the square root of d is the score. The value passes neither a norm nor the rotation and goes straight to the weighted sum."
    >
      <Panel>
        <Diagram
          width={660}
          height={232}
          label={`A query of ${headDim} numbers goes through q_norm, which rescales it to RMS 1 and multiplies it by ${headDim} gains, then through the rotation by its position. A key of ${headDim} numbers goes through k_norm and the rotation in the same way. Their dot product divided by the square root of d is the score of one pair of positions. A value of ${headDim} numbers has no norm and no rotation. After the mask and the softmax, the scores weight the sum of the values.`}
        >
          <Words x={8} y={46} strong>query</Words>
          <Words x={8} y={62}>{headDim} numbers</Words>
          <Wire d="M84 50H100" tone={QUERY} />
          <Box x={104} y={30} w={140} h={40} tone={QUERY} name="q_norm" sub={`RMS 1, then ${headDim} gains`} />
          <Wire d="M244 50H258" tone={QUERY} />
          <Box x={262} y={30} w={140} h={40} tone={QUERY} name="rotation" sub="by its position" />
          <Wire d="M402 50H430" tone={QUERY} />

          <Words x={8} y={116} strong>key</Words>
          <Words x={8} y={132}>{headDim} numbers</Words>
          <Wire d="M84 120H100" tone={KEY} />
          <Box x={104} y={100} w={140} h={40} tone={KEY} name="k_norm" sub={`RMS 1, then ${headDim} gains`} />
          <Wire d="M244 120H258" tone={KEY} />
          <Box x={262} y={100} w={140} h={40} tone={KEY} name="rotation" sub="by its position" />
          <Wire d="M402 120H430" tone={KEY} />

          <Box x={434} y={30} w={104} h={110} name="dot product" sub="÷ √d" />
          <Wire d="M538 85H566" />
          <Words x={572} y={81} strong>score</Words>
          <Words x={572} y={97}>one per pair</Words>
          <Words x={572} y={112}>of positions</Words>

          <Words x={8} y={196} strong>value</Words>
          <Words x={8} y={212}>{headDim} numbers</Words>
          <Words x={258} y={192} anchor="middle">no norm, no rotation</Words>
          <Wire d="M84 200H430" tone={VALUE} />
          <Wire d="M486 140V176" />
          <Words x={494} y={162}>mask, softmax</Words>
          <Box x={434} y={180} w={104} h={40} name="weighted sum" sub="of the values" />
        </Diagram>
        <Key items={VECTORS} />
      </Panel>
    </Figure>
  );
}

// ---- One pair, turned -------------------------------------------------------------------

/** How this code pairs the numbers of a head, and one pair as a point in the plane at four positions in a row. */
export function PairTurned({ pairs, speed }: { pairs: number; speed: number }) {
  const cell = 240 / pairs, shown = Math.floor(pairs * 0.63);
  const at = 20 + shown * cell;
  const cx = 472, cy = 128, R = 86, start = 0.35;
  const point = (angle: number, r: number) => ({ x: cx + r * Math.cos(angle), y: cy - r * Math.sin(angle) });
  const xy = (p: { x: number; y: number }) => `${p.x.toFixed(1)} ${p.y.toFixed(1)}`;
  const hands = [0, 1, 2, 3].map(m => {
    const angle = start + m * speed;
    return { m, tip: point(angle, R), name: point(angle, R + 14), anchor: (Math.cos(angle) > 0.1 ? 'start' : 'end') as 'start' | 'end' };
  });
  const theta = point(start + speed / 2, 44);
  return (
    <Figure
      title="One pair of numbers, turned by its position"
      label={`A diagram in two parts. On the left, the ${2 * pairs} numbers of one head, with entry i and entry i plus ${pairs} marked as one pair. On the right, that pair as a point in the plane at positions 0, 1, 2 and 3: each position turns it by the same angle and leaves it at the same distance from the centre.`}
    >
      <Panel>
        <Diagram
          width={640}
          height={256}
          label={`The ${2 * pairs} numbers of a query or a key in one head are ${pairs} pairs: entry i, called a, with entry i plus ${pairs}, called b. Read as a point in the plane, the pair is turned by the angle theta once for every position, so at position m it has turned by m times theta. The point is drawn turning at the speed of pair 1, the fastest: ${speed.toFixed(2)} radian per token.`}
        >
          <Words x={20} y={22} strong>the {2 * pairs} numbers of a query or a key, in one head</Words>
          <Words x={20} y={46}>entries 1 to {pairs}</Words>
          <Box x={20} y={52} w={240} h={16} r={3} look="outline" />
          <Words x={20} y={104}>entries {pairs + 1} to {2 * pairs}</Words>
          <Box x={20} y={110} w={240} h={16} r={3} look="outline" />
          <Box x={at} y={52} w={cell} h={16} r={1} tone="blue" />
          <Box x={at} y={110} w={cell} h={16} r={1} tone="blue" />
          <Wire d={`M${at + cell / 2} 68V110`} arrow={false} tone="blue" />
          <Words x={at + cell / 2} y={44} anchor="middle" strong>a</Words>
          <Words x={at + cell / 2} y={142} anchor="middle" strong>b</Words>
          <Words x={at + cell / 2 + 10} y={93}>one pair</Words>
          <Words x={20} y={170}>entry i is paired with entry i + {pairs},</Words>
          <Words x={20} y={186}>which makes {pairs} pairs, each with its own speed θ</Words>
          <Words x={20} y={214}>the point is drawn at the speed of pair 1,</Words>
          <Words x={20} y={230}>the fastest: θ = {speed.toFixed(2)} radian per token</Words>
          <Words x={320} y={81} anchor="middle">as a point</Words>
          <Wire d="M270 89H372" />

          <circle className="fig-frame" cx={cx} cy={cy} r={R} />
          <Wire d={`M${cx - 96} ${cy}H${cx + 96}`} arrow={false} dim />
          <Wire d={`M${cx} ${cy + 96}V${cy - 96}`} arrow={false} dim />
          <Words x={cx + 102} y={cy + 4}>a</Words>
          <Words x={cx - 6} y={cy - 98} anchor="end">b</Words>
          <Wire d={`M${xy(point(start, 30))}A30 30 0 0 0 ${xy(point(start + speed, 30))}`} arrow={false} />
          <Words x={theta.x} y={theta.y + 4} anchor="middle" strong>θ</Words>
          {hands.map(h => (
            <g key={h.m}>
              <Wire d={`M${cx} ${cy}L${xy(h.tip)}`} tone={`ramp${h.m + 1}` as Tone} />
              <Words x={h.name.x} y={h.name.y + 4} anchor={h.anchor}>position {h.m}</Words>
            </g>
          ))}
          <Words x={cx} y={246} anchor="middle">at position m the pair has turned by m × θ</Words>
        </Diagram>
      </Panel>
    </Figure>
  );
}

/** The number of tokens each rotation pair needs for one full turn, beside the lengths the model works at. */
export function TurnPeriods({ wavelength, lengths }: { wavelength: number[]; lengths: { name: string; value: number }[] }) {
  const last = wavelength.length;
  return (
    <Figure
      title="Tokens each rotation pair needs for one full turn"
      label={`A line chart on a logarithmic axis of the number of tokens in one full turn, for each of the ${last} rotation pairs, with horizontal lines at ${lengths.map(l => l.name).join(', ')}.`}
      note="The upright scale is logarithmic: each step up is ten times as many tokens. A pair whose point lies under a dashed line completes a full turn within that length."
    >
      <Panel>
        <Lines
          x={{ title: 'Rotation pair, from the fastest', ticks: [1, ...[0.25, 0.5, 0.75, 1].map(share => Math.round(last * share))], format: v => String(v) }}
          y={{ title: 'Tokens in one full turn', log: true, format: tokens }}
          series={[{ name: 'One full turn of the pair', tone: 'blue', points: wavelength.map((w, i) => ({ x: i + 1, y: w })) }]}
          levels={lengths}
        />
      </Panel>
    </Figure>
  );
}

// ---- The cache --------------------------------------------------------------------------

/** One block at one step of writing with the cache on: what the newest token computes, what is appended and kept, and what is used once. */
export function CacheOfOneBlock({ layers, keyHeads, headDim }: { layers: number; keyHeads: number; headDim: number }) {
  const shape = `positions × ${keyHeads} heads × ${headDim}`;
  return (
    <Figure
      title="One block, one new token, with the cache on"
      label="A diagram of one block while one token is written with the cache on. The newest token gives a query, a key and a value. The key and the value are appended to the keys and values kept from earlier steps. The query is compared with every key, and the resulting weights take a weighted sum of every value."
    >
      <Panel>
        <Diagram
          width={660}
          height={288}
          label={`The newest token, one position, gives a query, a key and a value. The key is appended to every key so far and the value to every value so far: two tensors of ${shape}, kept in each of the ${layers} blocks for the next step. Keys are kept already rotated. The query is used in this step only: it is compared with each key to give scores, and the weights from the scores take the weighted sum of the values, which o_proj turns into the newest position's update.`}
        >
          <Words x={8} y={98} strong>the newest token</Words>
          <Words x={8} y={113}>1 position</Words>
          <Wire d="M8 125H136" arrow={false} />
          <Tap x={136} y={125} />
          <Wire d="M136 125V42H146" tone={QUERY} />
          <Wire d="M136 125H146" tone={KEY} />
          <Wire d="M136 125V210H146" tone={VALUE} />
          <Box x={150} y={24} w={76} h={36} tone={QUERY} name="query" />
          <Box x={150} y={107} w={76} h={36} tone={KEY} name="key" />
          <Box x={150} y={192} w={76} h={36} tone={VALUE} name="value" />

          <Frame x={306} y={93} w={226} h={164} name={`kept, in each of the ${layers} blocks`} />
          <Words x={270} y={117} anchor="middle">appended</Words>
          <Wire d="M226 125H314" tone={KEY} />
          <Box x={318} y={105} w={202} h={40} look="outline" tone={KEY} name="every key so far" sub={shape} />
          <Words x={419} y={166} anchor="middle">keys are kept already rotated</Words>
          <Words x={270} y={202} anchor="middle">appended</Words>
          <Wire d="M226 210H314" tone={VALUE} />
          <Box x={318} y={190} w={202} h={40} look="outline" tone={VALUE} name="every value so far" sub={shape} />

          <Words x={390} y={34} anchor="middle">used in this step only, not kept</Words>
          <Wire d="M226 42H544" tone={QUERY} />
          <Box x={548} y={22} w={108} h={40} name="scores" sub="query · each key" />
          <Wire d="M520 125H576V66" tone={KEY} />
          <Wire d="M628 62V186" />
          <Words x={620} y={160} anchor="end">weights</Words>
          <Wire d="M520 210H544" tone={VALUE} />
          <Box x={548} y={190} w={108} h={40} name="weighted sum" sub="of the values" />
          <Wire d="M602 230V256" />
          <Words x={652} y={274} anchor="end" strong>through o_proj: the newest position’s update</Words>
        </Diagram>
        <Key items={[...VECTORS, { name: 'kept from one step to the next', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

// ---- The norm on queries and keys -------------------------------------------------------

/** The spread of the first block's scores in an untrained model, as the code computes them and with the two norms skipped. */
export function UntrainedSpread({ withNorms, withoutNorms }: { withNorms: number; withoutNorms: number }) {
  return (
    <Figure title="Untrained model, block 1: spread of the attention scores" label="A bar chart of the standard deviation of the attention scores in the first block of an untrained model, with the query and key norms and with the norms skipped.">
      <Panel title="Standard deviation of the scores">
        <Bars
          names="15rem"
          format={v => v.toFixed(2)}
          rows={[
            { name: 'With the query and key norms', value: withNorms },
            { name: 'With the norms skipped', value: withoutNorms },
          ]}
        />
      </Panel>
    </Figure>
  );
}

export interface BlockScores { block: number; queryGain: number; keyGain: number; spread: number; spreadAtUnitGains: number; largestScore: number; largestWeight: number }

/** The gains of the two norms and three measures of the scores, in every block of the trained model. */
export function TrainedScoresByBlock({ blocks, headDim, limit, untrainedSpread }: { blocks: BlockScores[]; headDim: number; limit: number; untrainedSpread: number }) {
  const names = blocks.map(b => `Block ${b.block}`);
  return (
    <Figure
      title="Trained model: gains and attention scores, block by block"
      label="Four charts over the blocks of the trained model: the average gain of the query norm and of the key norm, the standard deviation of the scores as trained and with every gain set to 1, the largest score beside the limit that unit gains would set, and the average largest weight in a row."
      note={`In the two grids a bluer cell is a larger value. A cell with no colour is at the value before training: a gain of 1, a standard deviation of ${untrainedSpread.toFixed(2)}.`}
    >
      <Panel title={`Average of a norm’s ${headDim} gains`}>
        <Heat corner="Trained model" names="5rem" rows={names} columns={['Query norm', 'Key norm']} values={blocks.map(b => [b.queryGain, b.keyGain])} domain={[1, Math.max(...blocks.flatMap(b => [b.queryGain, b.keyGain]))]} format={v => v.toFixed(2)} />
      </Panel>
      <Panel title="Standard deviation of the scores">
        <Heat corner="Trained model" names="5rem" rows={names} columns={['As trained', 'Every gain set to 1']} values={blocks.map(b => [b.spread, b.spreadAtUnitGains])} domain={[untrainedSpread, Math.max(...blocks.map(b => b.spread))]} format={v => v.toFixed(2)} />
      </Panel>
      <Panel title="Largest score">
        <Bars names="5rem" format={v => v.toFixed(1)} rows={blocks.map((b, i) => ({ name: names[i], value: b.largestScore, against: limit }))} />
        <Key items={[{ name: `the limit with every gain at 1, ${limit.toFixed(1)}`, mark: 'tick' }]} />
      </Panel>
      <Panel title="Average largest weight in a row">
        <Bars names="5rem" domain={[0, 1]} format={v => pct(v)} rows={blocks.map((b, i) => ({ name: names[i], value: b.largestWeight }))} />
      </Panel>
    </Figure>
  );
}

// ---- The rotation, checked --------------------------------------------------------------

interface Moved { table: number; exactAngles: number }

/** The four numerical checks of the rotation, on a logarithmic axis, with the two that were repeated with angles computed in 64 bits. */
export function RotationChecks({ trials, lengthChange, smallMove, largeMove, small, large, speeds }: { trials: number; lengthChange: number; smallMove: number; largeMove: number; small: Moved; large: Moved; speeds: number }) {
  // A change of exactly zero has no place on a logarithmic axis: it is drawn at the smallest 64-bit step and printed as 0.
  const row = (name: string, value: number, tone: Tone, detail?: string): Mark => ({ name, detail, value: Math.max(value, Number.EPSILON), shown: sci(value), tone });
  return (
    <Figure
      title="The rotation, checked with the repository’s own function"
      label="A dot chart on a logarithmic axis of the largest change found by four checks: the length of a rotated vector, the score when both tokens move later by up to a small number of positions and by a large number, and the speeds in the table against the formula. The two checks with moved tokens are also shown with the angles computed in 64 bits."
      note={`The first five rows are each the largest change over ${n(trials)} random trials. The last row is the largest relative difference over the pairs.`}
    >
      <Panel title="Largest change found by each check">
        <Dots
          log
          names="16rem"
          axis="largest change, on a logarithmic scale"
          format={sci}
          formatTick={powerOfTen}
          rows={[
            row('Length of a rotated vector', lengthChange, 'blue'),
            row(`Score, both tokens up to ${n(smallMove)} later`, small.table, 'blue'),
            row('The same, angles in 64 bits', small.exactAngles, 'soft'),
            row(`Score, both tokens ${n(largeMove)} later`, large.table, 'blue'),
            row('The same, angles in 64 bits', large.exactAngles, 'soft'),
            row('Speeds against the formula', speeds, 'blue', 'relative'),
          ]}
        />
        <Key items={[{ name: 'the model’s table, built from 32-bit angles', tone: 'blue', mark: 'dot' }, { name: 'angles computed in 64 bits', tone: 'soft', mark: 'dot' }]} />
      </Panel>
    </Figure>
  );
}

// ---- Heads that look at the start marker ------------------------------------------------

export interface StartMarkerHead { block: number; head: number; toStartMarker: number; removed: number; withoutStartPart: number; withoutTextPart: number }

/** What the loss does when a head that looks at the start marker writes nothing, all but the start marker's part, or only that part. */
export function StartMarkerParts({ heads }: { heads: StartMarkerHead[] }) {
  const all = heads.flatMap(h => [h.removed, h.withoutStartPart, h.withoutTextPart]);
  return (
    <Figure
      title="Loss added when the head writes"
      label={`Bar charts for ${heads.map(h => `head ${h.head} of block ${h.block}`).join(' and ')}: the loss added when the head writes nothing at all, everything except the part read from the start marker, and only the part read from the start marker.`}
    >
      {heads.map(h => (
        <Panel key={`${h.block}-${h.head}`} title={`Block ${h.block}, head ${h.head}`} total={`${pct(h.toStartMarker)} of its attention on the start marker`}>
          <Bars
            names="14rem"
            domain={[Math.min(0, ...all), Math.max(...all)]}
            format={v => v.toFixed(3).replace('-', '−')}
            rows={[
              { name: 'nothing at all', value: h.removed },
              { name: 'all but the start marker’s part', value: h.withoutStartPart },
              { name: 'only the start marker’s part', value: h.withoutTextPart },
            ]}
          />
        </Panel>
      ))}
    </Figure>
  );
}

// ---- The end of the training window -----------------------------------------------------

export interface EdgeCurve { name: string; tone: Tone; dashed?: boolean; from: number; curve: number[]; firstAboveHalf: number | null; peak: number; elsewhere: number }

/** The first position at which the end marker is more likely than not, beside a row's name. */
const firstAbove = (position: number | null) => (position === null ? 'at no position' : `position ${n(position)}`);

/** The probability of the end marker at each position, for each model, with each curve's peak and its level away from the peak. */
export function EndMarkerByPosition({ models, texts, tokensEach }: { models: EdgeCurve[]; texts: number; tokensEach: number }) {
  const from = models[0].from, to = from + models[0].curve.length - 1;
  const crossings = [...new Set(models.flatMap(m => (m.firstAboveHalf === null ? [] : [m.firstAboveHalf])))].filter(p => p > from && p < to);
  return (
    <Figure
      title="Probability that the end marker comes next, by position"
      label={`A line chart of the probability of the end marker at positions ${from} to ${to}, for ${models.map(m => m.name).join(', ')}, with two bar charts: each one's highest probability at any position and its average probability at every other position.`}
      note={`Averaged over ${texts} texts of ${tokensEach} tokens, none of which ends anywhere near these positions. The positions named under the chart, between its two ends, are the first at which a model gives the end marker more than one half.`}
    >
      <Panel>
        <Lines
          x={{ title: 'Position in the text', ticks: [from, ...crossings, to].sort((a, b) => a - b), format: v => String(v) }}
          y={{ title: 'Probability of the end marker', domain: [0, 1], format: v => v.toFixed(2) }}
          series={models.map(m => ({ name: m.name, tone: m.tone, dashed: m.dashed, points: m.curve.map((p, i) => ({ x: m.from + i, y: p })) }))}
        />
      </Panel>
      <Panel title="Highest probability at any position, and the first position where the end marker is more likely than not">
        <Bars names="18rem" domain={[0, 1]} format={v => v.toFixed(2)} rows={models.map(m => ({ name: m.name, detail: firstAbove(m.firstAboveHalf), value: m.peak, tone: m.tone }))} />
      </Panel>
      <Panel title="Average probability at every other position">
        <Bars names="18rem" format={v => v.toFixed(3)} rows={models.map(m => ({ name: m.name, value: m.elsewhere, tone: m.tone }))} />
      </Panel>
    </Figure>
  );
}

// ---- A repeated passage -----------------------------------------------------------------

export interface CopyLosses { name: string; tone: Tone; dashed?: boolean; losses: number[] }
interface Passage { passages: number; passageTokens: number; edgeCopy: number }

const byCopy = (runs: CopyLosses[]): Series[] => runs.map(r => ({ name: r.name, tone: r.tone, dashed: r.dashed, points: r.losses.map((loss, i) => ({ x: i + 1, y: loss })) }));
const copyTicks = (copies: number, edgeCopy: number) => [...new Set([1, edgeCopy, ...[0.5, 0.75, 1].map(share => Math.round(copies * share))])].sort((a, b) => a - b);
const copiesNote = ({ passages, passageTokens, edgeCopy }: Passage) =>
  `Each point is the mean loss over one copy, averaged over ${passages} passages of ${passageTokens} tokens. Copy 1 is positions 1 to ${n(passageTokens)}, copy 2 positions ${n(passageTokens + 1)} to ${n(2 * passageTokens)}, and so on: copy ${edgeCopy} holds the position where training texts ended.`;

function CopyLines({ runs, edgeCopy }: { runs: CopyLosses[]; edgeCopy: number }) {
  const copies = runs[0].losses.length;
  return (
    <Lines
      x={{ title: 'Copy of the passage', ticks: copyTicks(copies, edgeCopy), format: v => String(v) }}
      y={{ title: 'Loss per token', domain: [0, Math.max(...runs.flatMap(r => r.losses)) * 1.06], format: v => v.toFixed(2) }}
      series={byCopy(runs)}
    />
  );
}

/** The loss on each copy of a repeated passage, for the model as trained and with the stretch switched on. */
export function LossByCopy({ runs, passage }: { runs: CopyLosses[]; passage: Passage }) {
  return (
    <Figure title="Loss on each copy of a repeated passage" label={`A line chart of the loss on each of the ${runs[0].losses.length} copies of a repeated passage: ${runs.map(r => r.name).join(', ')}.`} note={copiesNote(passage)}>
      <Panel><CopyLines runs={runs} edgeCopy={passage.edgeCopy} /></Panel>
    </Figure>
  );
}

/** The flag as a whole: the repeated passage and ordinary short text, with the stretch off and on. */
export function StretchOffAndOn({ runs, passage, ordinary }: { runs: CopyLosses[]; passage: Passage; ordinary: { texts: number; lastPosition: number; losses: number[] } }) {
  return (
    <Figure
      title="The same weights with the stretch off and on"
      label="A line chart of the loss on each copy of a repeated passage, and a dot chart of the loss on ordinary short text, for the model as trained and with the stretch switched on."
      note={copiesNote(passage)}
    >
      <Panel title="Loss on each copy of a repeated passage"><CopyLines runs={runs} edgeCopy={passage.edgeCopy} /></Panel>
      <Panel title={`Loss on ordinary text, positions 1 to ${ordinary.lastPosition}`} total={`${ordinary.texts} texts`}>
        <Dots names="12rem" axis="loss per token" format={v => v.toFixed(3)} rows={runs.map((r, i) => ({ name: r.name, value: ordinary.losses[i], tone: r.tone }))} />
      </Panel>
    </Figure>
  );
}

// ---- The rotation of some pairs changed -------------------------------------------------

export interface PairTestRow { name: string; tone: Tone; lossInsideWindow: number; lossOnOrdinaryText: number; endMarkerFrom: number | null; endMarkerPeak: number }

const changed = [{ name: 'the released model as trained', tone: AS_TRAINED }, { name: 'the rotation of some pairs changed', tone: SOME_PAIRS }];

/** What the loss does when groups of pairs are not rotated at all. */
export function PairsStopped({ rows }: { rows: PairTestRow[] }) {
  return (
    <Figure title="Pairs that are not rotated at all" label={`Two bar charts of the loss inside the training window and on ordinary text, for ${rows.map(r => r.name).join(', ')}.`}>
      <Panel title="Loss inside the training window">
        <Bars names="16rem" format={v => v.toFixed(3)} rows={rows.map(r => ({ name: r.name, value: r.lossInsideWindow, tone: r.tone }))} />
      </Panel>
      <Panel title="Loss on ordinary text">
        <Bars names="16rem" format={v => v.toFixed(3)} rows={rows.map(r => ({ name: r.name, value: r.lossOnOrdinaryText, tone: r.tone }))} />
        <Key items={changed} />
      </Panel>
    </Figure>
  );
}

/** Where the end marker first becomes likely when the table is moved or the pairs are slowed. */
export function EndOfWindowCue({ rows }: { rows: PairTestRow[] }) {
  return (
    <Figure title="Where the end marker becomes likely" label={`A bar chart of the first position at which the end marker is more likely than not, for ${rows.map(r => r.name).join(', ')}.`}>
      <Panel title="First position where the end marker is more likely than not">
        <Bars names="16rem" format={n} rows={rows.map(r => ({ name: r.name, value: r.endMarkerFrom ?? 0, shown: r.endMarkerFrom === null ? 'none' : undefined, tone: r.tone }))} />
        <Key items={changed} />
      </Panel>
    </Figure>
  );
}

/** The stretch, the partly slowed pairs alone and the fully slowed pairs alone, on ordinary text, on the end-of-window cue and on the repeated passage. */
export function StretchTakenApart({ rows, runs, passage }: { rows: PairTestRow[]; runs: CopyLosses[]; passage: Passage }) {
  return (
    <Figure
      title="The stretch, one group of pairs at a time"
      label="Three charts for the model as trained, with only the partly slowed pairs changed, with only the fully slowed pairs changed and with the whole stretch: the loss on ordinary text, the highest probability of the end marker from position 200 on, and the loss on each copy of the repeated passage. The third chart adds a run with the slowest pairs stopped instead of slowed."
      note={copiesNote(passage)}
    >
      <Panel title="Loss on ordinary text">
        <Dots names="18rem" axis="loss per token" format={v => v.toFixed(3)} rows={rows.map(r => ({ name: r.name, value: r.lossOnOrdinaryText, tone: r.tone }))} />
      </Panel>
      <Panel title="Highest probability of the end marker from position 200 on, and the first position where it is more likely than not">
        <Bars names="18rem" domain={[0, 1]} format={v => v.toFixed(2)} rows={rows.map(r => ({ name: r.name, detail: firstAbove(r.endMarkerFrom), value: r.endMarkerPeak, tone: r.tone }))} />
        <Key items={[changed[0], { name: 'one group of pairs changed', tone: SOME_PAIRS }, { name: 'the whole stretch', tone: STRETCHED }]} />
      </Panel>
      <Panel title="Loss on each copy of the repeated passage"><CopyLines runs={runs} edgeCopy={passage.edgeCopy} /></Panel>
    </Figure>
  );
}
