import { useMemo, useState, type ReactNode } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Heat, Key, Lines, Panel, Shares, Wire, Words, roundValues, type Tone } from '../figures';
import { Choice } from '../stage';
import { nextTokenDistribution, type BenchPosition, type DefaultSet } from './DecodingDemos';
import { visible } from './FeedForwardDemos';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2).replace('-', '−');
/** A share as a chart writes it on an axis and in its list: one decimal, none on a whole percent. */
const share = (v: number) => pct(v, Math.abs(v * 100 - Math.round(v * 100)) < 1e-9 ? 0 : 1);
const signed = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const perplexity = (loss: number) => Math.exp(loss).toLocaleString('en', { maximumSignificantDigits: 3 });
const counted = (count: number) => (count === 0 ? 'no tokens' : count === 1 ? '1 token' : `${n(count)} tokens`);
const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
/** The end of the reply so far, from the start of a word, short enough for one line of a figure. */
const ending = (reply: string) => {
  const line = reply.replace(/\s*\n\s*/g, ' ↵ ');
  return line.length > 44 ? `… ${line.slice(-44).replace(/^\S*\s+/, '')}` : line;
};
/** A share of the probability, which may be too small to print as a number. */
const smallShare = (v: number) => (v > 0 && v < 0.0005 ? 'less than 0.1%' : pct(v, 1));

/** Who wrote a reply. The fine-tuning file is drawn in the quiet colour, greedy decoding in orange, every setting that draws at random in blue. */
export type Writer = 'reference' | 'greedy' | 'sampled';
const WRITER_TONE: Record<Writer, Tone> = { reference: 'soft', greedy: 'orange', sampled: 'blue' };
const WRITER_KEY: { name: string; tone: Tone }[] = [
  { name: 'stored in the fine-tuning file', tone: 'soft' },
  { name: 'greedy decoding', tone: 'orange' },
  { name: 'sampled, with the defaults of the function or script named', tone: 'blue' },
];

// ---- The loop ---------------------------------------------------------------------------

interface SignatureDefaults { temperature: number; top_p: number; top_k: number; repetition_penalty: number; max_new_tokens: number }

/** One pass of generate(), drawn: the model's scores, the steps between them and one token, and the way back. */
export function GenerationLoop({ defaults, scores, endMarker }: { defaults: SignatureDefaults; scores: number; endMarker: string }) {
  const [mode, setMode] = useState<'sample' | 'greedy'>('sample');
  const sampling = mode === 'sample';
  const penaltyOff = defaults.repetition_penalty === 1;
  const skipped = 'skipped: do_sample is False';
  const steps: { name: string; sub: string; skip?: boolean; off?: boolean }[] = [
    { name: 'Temperature', sub: sampling ? `every score ÷ ${defaults.temperature}` : skipped, skip: !sampling },
    { name: 'Repetition penalty', sub: penaltyOff ? '1.0 by default, which is off' : `${defaults.repetition_penalty} by default`, off: penaltyOff },
    { name: 'Top-k', sub: sampling ? `keep the ${defaults.top_k} largest` : skipped, skip: !sampling },
    { name: 'Top-p', sub: sampling ? `keep the leading group past ${defaults.top_p}` : skipped, skip: !sampling },
    sampling ? { name: 'Draw', sub: 'softmax, then torch.multinomial' } : { name: 'Take the largest', sub: 'torch.argmax' },
  ];
  const top = (i: number) => 78 + 54 * i;
  return (
    <Figure
      title="One pass of the loop in generate()"
      label="A diagram of the loop in generate(). The sequence so far goes through the model. The scores at the last position pass through the temperature, the repetition penalty, top-k and top-p, and one token is chosen from what is left. The token is appended to the sequence and the loop runs again, until the end marker has been drawn or the cap on new tokens is reached. A control switches between sampling and greedy decoding."
      note="The numbers in the steps are the defaults in the signature of generate()."
    >
      <Controls>
        <Choice<'sample' | 'greedy'> legend="do_sample" options={[{ value: 'sample', label: 'True: draw at random' }, { value: 'greedy', label: 'False: greedy' }]} value={mode} onChange={setMode} />
      </Controls>
      <Panel>
        <Diagram
          width={660}
          height={346}
          label={`The sequence so far, the prompt and every token written, goes through the model. The first pass reads the whole prompt and later passes read only the newest token. The model gives ${n(scores)} scores at the last position. ${sampling
            ? `They are divided by the temperature, the repetition penalty is applied, the ${defaults.top_k} largest are kept, the leading group whose probability passes ${defaults.top_p} is kept, and one token is drawn.`
            : 'The repetition penalty is applied and the largest score is taken. The temperature, top-k and top-p are skipped.'} The token is appended to the sequence. The loop stops once every reply in the batch has drawn the end marker, or after ${n(defaults.max_new_tokens)} passes. Otherwise the next pass begins.`}
        >
          <Box x={16} y={20} w={184} h={44} look="outline" name="The sequence so far" sub="prompt + tokens written" />
          <Wire d="M200 42H236" />
          <Box x={240} y={20} w={120} h={44} name="The model" sub="one pass" />
          <Words x={300} y={84} anchor="middle">pass 1 reads the whole prompt,</Words>
          <Words x={300} y={99} anchor="middle">later passes read one token:</Words>
          <Words x={300} y={114} anchor="middle">lesson 4’s cache holds the rest</Words>
          <Wire d="M360 42H534V74" />
          <Words x={372} y={33} strong>{n(scores)} scores</Words>
          <Words x={372} y={58}>at the last position</Words>

          {steps.map((s, i) => (
            <g key={i}>
              {i > 0 && <Wire d={`M534 ${top(i) - 18}V${top(i) - 4}`} />}
              <Box x={424} y={top(i)} w={220} h={36} tone="blue" look={s.off ? 'dashed' : 'solid'} dim={s.skip} name={s.name} sub={s.sub} />
            </g>
          ))}

          <Wire d={`M424 ${top(4) + 18}H108V198`} />
          <Words x={266} y={top(4) + 10} anchor="middle" strong>next_token</Words>
          <Words x={266} y={top(4) + 33} anchor="middle">one token id</Words>
          <Box x={16} y={150} w={184} h={44} name="Append it" sub="input_ids grows by one" />
          <Wire d="M108 150V68" />
          <Words x={116} y={104}>otherwise,</Words>
          <Words x={116} y={119}>the next pass</Words>
          <Wire d="M200 172H236" dashed />
          <Box x={240} y={150} w={120} h={44} name="Stop" />
          <Words x={300} y={212} anchor="middle">once every reply in the batch</Words>
          <Words x={300} y={227} anchor="middle">has drawn {endMarker},</Words>
          <Words x={300} y={242} anchor="middle">or after {n(defaults.max_new_tokens)} passes</Words>
        </Diagram>
        <Key items={[{ name: 'the data the loop reads and extends', mark: 'outline' }, { name: 'a step between the scores and the token', tone: 'blue' }]} />
      </Panel>
    </Figure>
  );
}

// ---- Temperature on real scores ---------------------------------------------------------

/** The softmax of a place's scores at one temperature: the probability of its most probable token and the uncertainty left, in bits. */
function softened(logits: number[], temperature: number) {
  let largest = -Infinity;
  for (const v of logits) if (v > largest) largest = v;
  const weights = logits.map(v => Math.exp((v - largest) / temperature));
  const total = weights.reduce((a, b) => a + b, 0);
  let bits = 0;
  for (const w of weights) if (w > 0) bits -= (w / total) * Math.log2(w / total);
  return { top: 1 / total, bits };
}

const PLACE_TONES: Tone[] = ['ramp4', 'ramp2', 'ramp1'];

/** What dividing by the temperature does to the scores at the three places of the sampler bench, from near zero to two. */
export function TemperatureOnThreePlaces({ places, vocabulary }: { places: { entropy_bits: number; logits: number[] }[]; vocabulary: number }) {
  const temperatures = useMemo(() => Array.from({ length: 20 }, (_, k) => (k + 1) / 10), []);
  const curves = useMemo(() => places.map(p => temperatures.map(t => ({ t, ...softened(p.logits, t) }))), [places, temperatures]);
  const x = { title: 'Temperature', ticks: [0.1, 0.5, 1, 1.5, 2], format: (v: number) => String(v) };
  const series = (value: (c: { top: number; bits: number }) => number) =>
    curves.map((curve, i) => ({ name: `The place with ${places[i].entropy_bits.toFixed(1)} bits of uncertainty at temperature 1`, tone: PLACE_TONES[i % PLACE_TONES.length], points: curve.map(c => ({ x: c.t, y: value(c) })) }));
  const flat = Math.log2(vocabulary);
  return (
    <Figure
      title="The temperature on the model’s scores at three places in two replies"
      label="Two line charts against the temperature, from 0.1 to 2, for three places in two greedy replies: the probability of the most probable token, which goes to 100% as the temperature goes to zero, and the uncertainty in bits, which rises with the temperature towards the value of equal chances for every token."
      note="Each line is one place in a greedy reply, the three of the figure “From scores to one token” further down. The page divides the model’s scores at that place by the temperature and takes the softmax."
    >
      <Panel>
        <Lines
          height={190}
          x={x}
          y={{ title: 'Probability of the most probable token', domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: share }}
          series={series(c => c.top)}
        />
      </Panel>
      <Panel>
        <Lines
          height={190}
          x={x}
          y={{ title: 'Uncertainty about the next token, in bits', domain: [0, flat * 1.05], format: v => v.toFixed(v === Math.round(v) ? 0 : 2) }}
          series={series(c => c.bits)}
          levels={[{ value: flat, name: `Equal chances for all ${n(vocabulary)} tokens` }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Top-k, then top-p, as running totals -----------------------------------------------

interface Stretch { x: number; w: number; kept: boolean; tokens: number; id?: number }

/**
 * Tokens laid end to end in the order given, each as wide as its probability. A token narrower
 * than 5 units is drawn together with its neighbours of the same fate, as one stretch.
 */
function stretches(ids: number[], p: ArrayLike<number>, kept: (id: number) => boolean, from: number, width: number): Stretch[] {
  const out: Stretch[] = [];
  let x = from;
  for (const id of ids) {
    const w = p[id] * width, stays = kept(id), last = out[out.length - 1];
    if (w >= 5) out.push({ x, w, kept: stays, tokens: 1, id });
    else if (last && last.id === undefined && last.kept === stays) { last.w += w; last.tokens += 1; }
    else out.push({ x, w, kept: stays, tokens: 1 });
    x += w;
  }
  return out;
}

/** The two cuts of generate() at one place of the sampler bench: every token's probability end to end, after the temperature, after top-k and after top-p. */
export function CutsAsRunningTotals({ places, vocabulary, defaults }: { places: BenchPosition[]; vocabulary: string[]; defaults: DefaultSet }) {
  const [at, setAt] = useState(0);
  const place = places[at];
  const { temperature, top_k, top_p } = defaults;
  const left = 24, width = 612, right = left + width;
  const drawn = useMemo(() => {
    const under = (k: number, p: number) => nextTokenDistribution(place.logits, place.seen, { temperature, top_k: k, top_p: p, penalty: 1 });
    const all = under(0, 1), afterK = under(top_k, 1), afterP = under(top_k, top_p);
    const ranked = (p: Float64Array) => Array.from(p.keys()).filter(i => p[i] > 0).sort((a, b) => p[b] - p[a]);
    const cutByK = ranked(all.p).filter(i => afterK.p[i] === 0);
    return {
      first: stretches(ranked(all.p), all.p, i => afterK.p[i] > 0, left, width),
      second: stretches(ranked(afterK.p), afterK.p, i => afterP.p[i] > 0, left, width),
      third: stretches(ranked(afterP.p), afterP.p, () => true, left, width),
      every: ranked(all.p).length, leftByK: afterK.candidates, leftByP: afterP.candidates,
      cutByK: cutByK.length, shareCutByK: cutByK.reduce((sum, i) => sum + all.p[i], 0),
    };
  }, [place, temperature, top_k, top_p]);
  const bar = (parts: Stretch[], y: number) => parts.filter(s => s.w >= 1.5).map((s, i) => {
    const name = s.id === undefined ? undefined : visible(vocabulary[s.id]);
    return <Box key={i} x={s.x + 0.5} y={y} w={s.w - 1} h={28} r={2} tone={s.kept ? 'blue' : undefined} look={s.kept ? 'solid' : 'outline'} name={name !== undefined && name.length * 7.5 + 10 <= s.w ? name : undefined} />;
  });
  const line = left + top_p * width;
  return (
    <Figure
      title={`Top-k, then top-p, at one place in a reply, with the defaults of ${defaults.where}`}
      label={`A diagram of three bars for one place in a reply. Each bar is all of the probability, with one stretch per token, the most probable first. The first bar has every token after the scores are divided by ${temperature}, and marks those outside the ${top_k} largest as cut by top-k. The second has what top-k leaves, rescaled, with a line where the running total reaches ${top_p}: every token that begins before the line is kept. The third has what top-p leaves, rescaled again.`}
      note="A bar is 100% of the probability, and a token is as wide as its share of it. Tokens too narrow to draw apart are drawn as one stretch."
    >
      <Controls>
        <Choice legend="Place in a reply" options={places.map((p, i) => ({ value: i, label: `${p.entropy_bits.toFixed(1)} bits of uncertainty` }))} value={at} onChange={setAt} />
      </Controls>
      <Panel>
        <p>The reply so far ends “{ending(place.reply_so_far)}”. Greedy decoding takes <code>{visible(place.greedy_next)}</code> next.</p>
        <Diagram
          width={660}
          height={236}
          label={`After the temperature, ${counted(drawn.every)} have a probability. Top-k cuts ${counted(drawn.cutByK)}, which hold ${smallShare(drawn.shareCutByK)} of the probability, and leaves ${counted(drawn.leftByK)}. Top-p then leaves ${counted(drawn.leftByP)} to draw from.`}
        >
          <Words x={left} y={18} strong>Every score ÷ {temperature}, then the softmax: {counted(drawn.every)}, most probable first</Words>
          {bar(drawn.first, 26)}
          <Words x={right} y={70} anchor="end">cut by top-k: {counted(drawn.cutByK)} outside the {top_k} largest, with {smallShare(drawn.shareCutByK)} of the probability</Words>

          <Words x={left} y={100} strong>What top-k leaves, rescaled to 100%: {counted(drawn.leftByK)}</Words>
          {bar(drawn.second, 108)}
          <path className="fig-wire" d={`M${line} 102V142`} style={{ stroke: 'var(--paper)' }} />
          <Words x={line > right - 70 ? line - 6 : line + 6} y={100} anchor={line > right - 70 ? 'end' : 'start'}>total = {top_p}</Words>
          <Words x={left} y={156}>kept: every token that begins before the running total passes {top_p}</Words>
          <Words x={right} y={156} anchor="end">cut by top-p: {counted(drawn.leftByK - drawn.leftByP)}</Words>

          <Words x={left} y={188} strong>What top-p leaves, rescaled again: {counted(drawn.leftByP)} to draw from</Words>
          {bar(drawn.third, 196)}
        </Diagram>
        <Key items={[{ name: 'can still be drawn', tone: 'blue' }, { name: 'cut: its probability becomes zero', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

// ---- The repetition penalty on real scores ----------------------------------------------

/** The penalty of generate() on one score: a positive score is divided and a negative one multiplied, so both go down. */
const penalised = (score: number, penalty: number) => (score > 0 ? score / penalty : score * penalty);

/** Every token already in the sequence at one place of a greedy reply, with its score before and after the penalty. */
export function PenaltyOnScores({ place, promptTokens, vocabulary, endMarker, penalties }: { place: BenchPosition; promptTokens: number[]; vocabulary: string[]; endMarker: number; penalties: number[] }) {
  const [penalty, setPenalty] = useState(penalties.includes(1.2) ? 1.2 : penalties[0]);
  const strongest = Math.max(...penalties);
  const inPrompt = new Set(promptTokens), inSequence = new Set(place.seen);
  const seen = place.seen.map(id => ({ id, before: place.logits[id], fromPrompt: inPrompt.has(id) })).sort((a, b) => b.before - a.before);
  const untouched = place.logits.reduce((best, v, id) => (!inSequence.has(id) && v > place.logits[best] ? id : best), place.logits.findIndex((_, id) => !inSequence.has(id)));
  const low = Math.min(...seen.map(s => penalised(s.before, strongest))), high = Math.max(place.logits[untouched], ...seen.map(s => s.before));
  const ends: [number, number] = [low - (high - low) * 0.04, high + (high - low) * 0.04];
  const from = 156, to = 634, above = 50, below = 150;
  const x = (v: number) => from + ((v - ends[0]) / (ends[1] - ends[0])) * (to - from);
  const word = seen.find(s => s.fromPrompt && !/^<.*>$/.test(vocabulary[s.id]) && vocabulary[s.id].trim() !== '');
  const wanted = [untouched, endMarker, word?.id, seen[0].id, seen[seen.length - 1].id].filter((id): id is number => id !== undefined && (id === untouched || inSequence.has(id)));
  const named: number[] = [];
  for (const id of wanted) if (named.every(other => Math.abs(x(place.logits[id]) - x(place.logits[other])) >= 72)) named.push(id);
  const name = (id: number) => (id === endMarker ? 'end marker' : /^<.*>$/.test(vocabulary[id]) ? vocabulary[id] : visible(vocabulary[id]));
  return (
    <Figure
      title="The penalty on the model’s scores at one place in a greedy reply"
      status={`${n(seen.length)} different tokens in the sequence`}
      label={`A diagram of two score axes, one above the other. Every token already in the sequence has a line from its score as the model gives it, above, to its score after the penalty, below. Scores above zero move towards zero and scores below zero move away from it, so every line leans to the left. The most probable token that is not yet in the sequence keeps its score. The penalty can be changed.`}
      note="The scores are the model’s own, which is what the penalty acts on in greedy mode. When sampling, they are divided by the temperature first."
    >
      <Controls>
        <Choice legend="Repetition penalty" options={penalties.map(p => ({ value: p, label: String(p) }))} value={penalty} onChange={setPenalty} />
      </Controls>
      <Panel>
        <p>The question is “{place.question}” and the reply so far ends “{ending(place.reply_so_far)}”.</p>
        <Diagram
          width={660}
          height={200}
          label={`At a penalty of ${penalty}: ${named.map(id => `${name(id)} goes from ${f2(place.logits[id])} to ${f2(inSequence.has(id) ? penalised(place.logits[id], penalty) : place.logits[id])}`).join(', ')}.`}
        >
          {roundValues(ends[0], ends[1]).map(t => (
            <g key={t.value}>
              <path d={`M${x(t.value)} ${above}V${below}`} style={{ fill: 'none', stroke: t.value === 0 ? 'var(--soft)' : 'var(--rule)', strokeDasharray: t.value === 0 ? '2 4' : undefined }} />
              <Words x={x(t.value)} y={192} anchor="middle">{t.name}</Words>
            </g>
          ))}
          <Words x={8} y={above + 4} strong>The model’s score</Words>
          <Words x={8} y={below + 4} strong>After the penalty</Words>
          <Words x={8} y={192}>score</Words>
          <Wire d={`M${from} ${above}H${to}`} arrow={false} />
          <Wire d={`M${from} ${below}H${to}`} arrow={false} />
          {seen.map(s => <Wire key={s.id} d={`M${x(s.before)} ${above}L${x(penalised(s.before, penalty))} ${below}`} arrow={false} tone={s.fromPrompt ? 'aqua' : 'blue'} dim={!named.includes(s.id)} />)}
          <Wire d={`M${x(place.logits[untouched])} ${above}V${below}`} arrow={false} dashed />
          {named.map(id => {
            const before = place.logits[id], after = inSequence.has(id) ? penalised(before, penalty) : before;
            return (
              <g key={id}>
                <Words x={x(before)} y={18} anchor="middle" strong>{name(id)}</Words>
                <Words x={x(before)} y={33} anchor="middle">{f2(before)}</Words>
                <circle cx={x(before)} cy={above} r={3} style={{ fill: 'var(--paper)' }} />
                <circle cx={x(after)} cy={below} r={3} style={{ fill: 'var(--paper)' }} />
                <Words x={x(after)} y={below + 18} anchor="middle" strong>{f2(after)}</Words>
              </g>
            );
          })}
        </Diagram>
        <Key items={[{ name: 'a token of the prompt', tone: 'aqua', mark: 'line' }, { name: 'a token of the reply so far', tone: 'blue', mark: 'line' }, { name: 'not in the sequence yet: its score stays', tone: 'soft', mark: 'dashed' }]} />
      </Panel>
    </Figure>
  );
}

// ---- Replies by who wrote them ----------------------------------------------------------

export interface Written { name: ReactNode; writer: Writer; loss: number; repeated: number; inBoth: number | null }

/** The reference replies, the greedy replies and the replies sampled with each set of defaults, on three measures. */
export function RepliesByWriter({ questions, sequence, rows }: { questions: number; sequence: number; rows: Written[] }) {
  const tone = (r: Written) => WRITER_TONE[r.writer];
  return (
    <Figure
      title={`Replies to the same ${questions} questions, by who wrote them`}
      label={`Three bar charts over the reference replies, the greedy replies and the replies sampled with each set of defaults: the model's loss per token on the reply, the share of a reply's ${sequence}-token sequences that occurred earlier in it, and the share of the distinct sequences of two replies to one question that are in both.`}
      note="Greedy decoding and the fine-tuning file give one reply to a question, so they have no row in the last panel."
    >
      <Panel title="Loss per token under the model itself, in nats">
        <Bars names="18rem" format={f2} rows={rows.map(r => ({ name: r.name, detail: `perplexity ${perplexity(r.loss)}`, value: r.loss, tone: tone(r) }))} />
        <Key items={WRITER_KEY} />
      </Panel>
      <Panel title={`Share of a reply’s ${sequence}-token sequences that occurred earlier in it`}>
        <Bars names="18rem" format={v => pct(v, 1)} rows={rows.map(r => ({ name: r.name, value: r.repeated, tone: tone(r) }))} />
      </Panel>
      <Panel title={`Share of the distinct ${sequence}-token sequences of two replies to one question that are in both`}>
        <Bars names="18rem" format={v => pct(v, 1)} rows={rows.flatMap(r => (r.inBoth === null ? [] : [{ name: r.name, value: r.inBoth, tone: tone(r) }]))} />
      </Panel>
    </Figure>
  );
}

// ---- Replies at each setting of one number ----------------------------------------------

export interface AtASetting { value: number; loss: number; repeated: number; inBoth: number | null }
type Measure = 'loss' | 'repeated' | 'inBoth';

const measureTitle = (measure: Measure, sequence: number) => ({
  loss: 'Loss per token under the model itself, in nats',
  repeated: `Share of a reply’s ${sequence}-token sequences that occurred earlier in it`,
  inBoth: `Share of the distinct ${sequence}-token sequences of two replies to one question that are in both`,
}[measure]);
const measureFormat = (measure: Measure) => (measure === 'loss' ? f2 : share);
const measured = (s: AtASetting, measure: Measure) => s[measure] ?? 0;
/** A vertical axis from zero that holds every value given. */
const fromZero = (values: number[]): [number, number] => [0, Math.max(...values) * 1.07];

/** The three measures against the temperature, with top-k and top-p off. */
export function RepliesByTemperature({ sequence, settings, reference }: { sequence: number; settings: AtASetting[]; reference: { loss: number; repeated: number } }) {
  const chart = (measure: Measure, level?: number) => (
    <Panel>
      <Lines
        height={170}
        x={{ title: 'Temperature', ticks: settings.map(s => s.value), format: v => String(v) }}
        y={{ title: measureTitle(measure, sequence), format: measureFormat(measure), domain: fromZero([...settings.map(s => measured(s, measure)), ...(level === undefined ? [] : [level])]) }}
        series={[{ name: 'Replies sampled at that temperature', tone: 'blue', points: settings.map(s => ({ x: s.value, y: measured(s, measure) })) }]}
        levels={level === undefined ? [] : [{ value: level, name: 'The reference replies' }]}
      />
    </Panel>
  );
  return (
    <Figure
      title="Replies sampled at each temperature, with nothing cut"
      label={`Three line charts against the temperature, from ${settings[0].value} to ${settings[settings.length - 1].value}: the model's loss per token on the replies, the share of a reply's ${sequence}-token sequences that occurred earlier in it, and the share of the distinct sequences of two replies to one question that are in both. The first two have a level for the reference replies.`}
    >
      {chart('loss', reference.loss)}
      {chart('repeated', reference.repeated)}
      {chart('inBoth')}
    </Figure>
  );
}

/** One measure at a time against top-p alone and against top-k alone, on one vertical scale. */
export function RepliesByEachRule({ sequence, vocabulary, byTopP, byTopK, reference }: { sequence: number; vocabulary: number; byTopP: AtASetting[]; byTopK: AtASetting[]; reference: { loss: number; repeated: number } }) {
  const [measure, setMeasure] = useState<Measure>('loss');
  const level = measure === 'loss' ? reference.loss : measure === 'repeated' ? reference.repeated : undefined;
  const levels = level === undefined ? [] : [{ value: level, name: 'The reference replies' }];
  const y = { title: measureTitle(measure, sequence), format: measureFormat(measure), domain: fromZero([...[...byTopP, ...byTopK].map(s => measured(s, measure)), ...(level === undefined ? [] : [level])]) };
  /** Top-k 0 is off, which keeps every token: it is drawn at the size of the vocabulary. */
  const k = (s: AtASetting) => (s.value === 0 ? vocabulary : s.value);
  return (
    <Figure
      title="Each rule alone, at temperature 1"
      label={`Two line charts of one measure of the replies, on the same vertical scale: against top-p with top-k off, and against top-k with top-p off, on a logarithmic axis. The measure can be changed between the loss per token, the share of repeated ${sequence}-token sequences, and the share of sequences found in both of two replies.`}
      note="The two charts share one vertical scale. The last point of each line is plain sampling, with both rules off."
    >
      <Controls>
        <Choice<Measure> legend="Measure" options={[{ value: 'loss', label: 'Loss per token' }, { value: 'repeated', label: 'Repeated sequences' }, { value: 'inBoth', label: 'In both of two replies' }]} value={measure} onChange={setMeasure} />
      </Controls>
      <Panel title="Top-p alone, with top-k off">
        <Lines
          height={170}
          x={{ title: 'Top-p, where 1 is off', ticks: byTopP.map(s => s.value), format: v => String(v) }}
          y={y}
          series={[{ name: 'Replies sampled with that top-p', tone: 'blue', points: byTopP.map(s => ({ x: s.value, y: measured(s, measure) })) }]}
          levels={levels}
        />
      </Panel>
      <Panel title="Top-k alone, with top-p off">
        <Lines
          height={170}
          x={{ title: 'Top-k, on a logarithmic axis', log: true, ticks: byTopK.map(k), format: v => (v === vocabulary ? 'off' : n(v)) }}
          y={y}
          series={[{ name: 'Replies sampled with that top-k', tone: 'blue', points: byTopK.map(s => ({ x: k(s), y: measured(s, measure) })) }]}
          levels={levels}
        />
      </Panel>
    </Figure>
  );
}

// ---- One forced token -------------------------------------------------------------------

/** The model's uncertainty over the tokens after one forced token, against a forced token from the most probable ones. */
export function AfterAForcedToken({ continued, likely, others }: { continued: number; likely: { name: string; entropy: number }; others: { name: string; entropy: number; change: number; error: number }[] }) {
  return (
    <Figure
      title={`The model’s uncertainty over the ${continued} tokens after one forced token`}
      label={`A dot chart of the change in the model's uncertainty over the ${continued} tokens that follow a forced token, for a forced token ${others.map(o => o.name).join(' and for one ')}, each against a forced token that is ${likely.name}.`}
      note="After each name: the uncertainty over what follows, in nats per token. The line through a dot is one standard error either side, over the questions."
    >
      <Panel title="The forced token is">
        <Dots
          names="18rem"
          axis="change in the uncertainty over what follows, in nats per token"
          format={v => signed(v)}
          formatError={e => e.toFixed(2)}
          formatTick={v => (v === 0 ? '0' : signed(v))}
          reference={{ value: 0, name: `a forced token that is ${likely.name}, ${f2(likely.entropy)} nats` }}
          rows={others.map(o => ({ name: capital(o.name), detail: `${f2(o.entropy)} nats`, value: o.change, error: o.error, tone: 'blue' }))}
        />
      </Panel>
    </Figure>
  );
}

// ---- What the distributions look like ---------------------------------------------------

interface AlongReplies { positions: number; entropy_bits: number; top_probability: number; top_probability_above_0_9: number; mass_outside_top_50: number }

/** The model's distributions along the reference replies and along its own, on four measures. */
export function DistributionsAlongReplies({ reference, own }: { reference: AlongReplies; own: AlongReplies }) {
  const both = (value: (a: AlongReplies) => number, withPositions = false) => [
    { name: 'The reference replies', detail: withPositions ? `${n(reference.positions)} positions` : undefined, value: value(reference), tone: 'soft' as Tone },
    { name: 'The model’s own replies', detail: withPositions ? `${n(own.positions)} positions` : undefined, value: value(own), tone: 'blue' as Tone },
  ];
  return (
    <Figure
      title="The model’s distributions along two kinds of reply"
      label="Four bar charts, each with one bar for the positions of the reference replies and one for the positions of the model's own replies: the uncertainty in bits, the probability of the most probable token, the share of positions where that token has more than 90%, and the probability outside the 50 most probable tokens."
    >
      <Panel title="Uncertainty about the next token, averaged over the positions, in bits">
        <Bars names="17rem" format={v => v.toFixed(2)} rows={both(a => a.entropy_bits, true)} />
      </Panel>
      <Panel title="Probability of the most probable token, averaged over the positions">
        <Bars names="17rem" domain={[0, 1]} format={v => pct(v)} rows={both(a => a.top_probability)} />
      </Panel>
      <Panel title="Share of positions where the most probable token has more than 90%">
        <Bars names="17rem" domain={[0, 1]} format={v => pct(v)} rows={both(a => a.top_probability_above_0_9)} />
      </Panel>
      <Panel title="Probability outside the 50 most probable tokens, averaged over the positions">
        <Bars names="17rem" format={v => pct(v, 1)} rows={both(a => a.mass_outside_top_50)} />
      </Panel>
    </Figure>
  );
}

export interface CandidateSet extends DefaultSet {
  median_size: number; size_at_90_percent: number; largest_size: number; one_candidate: number; token_outside_candidates: number;
  same_as_top_p_alone_only: number; same_as_top_k_alone_only: number; same_as_either: number; same_as_neither: number;
}

/** What each set of defaults leaves to draw from at the positions of the reference replies. */
export function CandidatesLeft({ sets }: { sets: CandidateSet[] }) {
  const name = (s: CandidateSet) => <code>{s.where.replace('scripts/', '').replace('model.', '')}</code>;
  const first = sets[0];
  const decides: { name: string; value: number; tone: Tone }[] = [
    { name: 'what top-p alone would leave', value: first.same_as_top_p_alone_only, tone: 'blue' },
    { name: 'what top-k alone would leave', value: first.same_as_top_k_alone_only, tone: 'aqua' },
    { name: 'what either rule alone would leave', value: first.same_as_either, tone: 'soft' },
    { name: 'fewer than either rule alone would leave', value: first.same_as_neither, tone: 'orange' },
  ];
  return (
    <Figure
      title="The candidates each set of defaults leaves, at the positions of the reference replies"
      label={`For the defaults of ${sets.map(s => s.where).join(', ')}: a grid of the number of candidates at the median position, at nine positions in ten and at the largest, a bar chart of the share of positions with exactly one candidate, a bar that splits the positions by which rule decides the candidates, and a bar chart of the share of positions where the reference reply's next token is not a candidate.`}
      note="After each name in the second panel: its temperature, top-k and top-p. In the grid, a bluer cell is a larger number."
    >
      <Panel title="Number of candidates at a position">
        <Heat
          corner="Defaults of"
          names="12rem"
          domain={[0, Math.max(...sets.map(s => s.top_k))]}
          rows={sets.map(name)}
          columns={['Median position', '9 positions in 10 have at most', 'Largest anywhere']}
          values={sets.map(s => [s.median_size, s.size_at_90_percent, s.largest_size])}
          format={n}
        />
      </Panel>
      <Panel title="Share of positions with exactly one candidate">
        <Bars names="17rem" domain={[0, 1]} format={v => pct(v)} rows={sets.map(s => ({ name: name(s), detail: `${s.temperature}, ${s.top_k}, ${s.top_p}`, value: s.one_candidate }))} />
      </Panel>
      <Panel title={`Positions under the defaults of ${first.where}, by what the candidates are`}>
        <Shares format={v => pct(v)} parts={decides.filter(part => part.value > 0)} />
      </Panel>
      <Panel title="Share of positions where the reference reply’s next token is not a candidate">
        <Bars names="17rem" format={v => pct(v, 1)} rows={sets.map(s => ({ name: name(s), value: s.token_outside_candidates }))} />
      </Panel>
    </Figure>
  );
}

// ---- The penalty on the replies ---------------------------------------------------------

export interface PenaltyRun { name: string; writer: Writer; points: { penalty: number; loss: number; repeated: number; ended: number; endedWithTheEndMarkerSpared?: number }[] }

const penaltyAxis = (runs: PenaltyRun[]) => ({ title: 'Repetition penalty, where 1.0 is off', ticks: [...new Set(runs.flatMap(r => r.points.map(p => p.penalty)))].sort((a, b) => a - b), format: (v: number) => (v === 1 ? '1.0' : String(v)) });

/** The loss and the repeated share of greedy and sampled replies at each penalty. */
export function RepliesByPenalty({ sequence, runs }: { sequence: number; runs: PenaltyRun[] }) {
  const chart = (measure: 'loss' | 'repeated') => (
    <Panel>
      <Lines
        height={170}
        x={penaltyAxis(runs)}
        y={{ title: measureTitle(measure, sequence), format: measureFormat(measure), domain: fromZero(runs.flatMap(r => r.points.map(p => p[measure]))) }}
        series={runs.map(r => ({ name: r.name, tone: WRITER_TONE[r.writer], points: r.points.map(p => ({ x: p.penalty, y: p[measure] })) }))}
      />
    </Panel>
  );
  return (
    <Figure
      title="Replies at each repetition penalty: loss and repetition"
      label={`Two line charts against the repetition penalty, each with one line for greedy decoding and one for sampling: the model's loss per token on the replies, which rises with the penalty, and the share of a reply's ${sequence}-token sequences that occurred earlier in it, which falls.`}
    >
      {chart('loss')}
      {chart('repeated')}
    </Figure>
  );
}

/** The share of replies that end below the cap at each penalty, and the same with the end marker spared. */
export function StoppingByPenalty({ cap, runs }: { cap: number; runs: PenaltyRun[] }) {
  return (
    <Figure
      title={`Replies that end within ${cap} tokens, at each repetition penalty`}
      label={`A line chart of the share of replies that end within ${cap} tokens against the repetition penalty, for greedy decoding and for sampling, each with a second, dashed line for the same run with the end marker spared.`}
      note="A dashed line is the same run with the end marker’s score left as the model gave it. It starts at the first penalty above 1.0, because at 1.0 nothing is penalised."
    >
      <Panel>
        <Lines
          height={200}
          x={penaltyAxis(runs)}
          y={{ title: 'Share of replies that end, on the questions with a short reference reply', domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: v => pct(v) }}
          series={runs.flatMap(r => [
            { name: r.name, tone: WRITER_TONE[r.writer], points: r.points.map(p => ({ x: p.penalty, y: p.ended })) },
            { name: `${r.name}, end marker spared`, tone: WRITER_TONE[r.writer], dashed: true, points: r.points.flatMap(p => (p.endedWithTheEndMarkerSpared === undefined ? [] : [{ x: p.penalty, y: p.endedWithTheEndMarkerSpared }])) },
          ])}
        />
      </Panel>
    </Figure>
  );
}

// ---- Stopping ---------------------------------------------------------------------------

export interface StoppingRow { name: ReactNode; writer: Writer; replies: number; ended: number; medianLength: number }

/** Whether a reply ends below the cap, and how long it is, under each way of choosing. */
export function StoppingBySetting({ cap, referenceMedian, rows }: { cap: number; referenceMedian: number; rows: StoppingRow[] }) {
  return (
    <Figure
      title="Replies to the questions with a short reference reply, with no penalty"
      label={`Two bar charts over greedy decoding and the random settings: the share of replies that end before the cap of ${cap} tokens, and the median length of a reply in tokens, beside the median length of the reference replies.`}
    >
      <Panel title={`Share of replies that end before the cap of ${cap} tokens`}>
        <Bars names="16rem" domain={[0, 1]} format={v => pct(v)} rows={rows.map(r => ({ name: r.name, detail: `${n(r.replies)} replies`, value: r.ended, tone: WRITER_TONE[r.writer] }))} />
        <Key items={[{ name: 'greedy decoding', tone: 'orange' }, { name: 'sampled', tone: 'blue' }]} />
      </Panel>
      <Panel title="Median length of a reply, in tokens">
        <Bars names="16rem" format={n} rows={rows.map(r => ({ name: r.name, value: r.medianLength, against: referenceMedian, tone: WRITER_TONE[r.writer] }))} />
        <Key items={[{ name: `the reference replies to these questions, ${n(referenceMedian)} tokens`, mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}
