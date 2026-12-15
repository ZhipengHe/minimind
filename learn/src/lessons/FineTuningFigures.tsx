import { useState, type ReactNode } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Heat, Key, Lines, Panel, Shares, Wire, Words, type Mark, type Series, type Tone } from '../figures';
import { Choice } from '../stage';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
// A value that rounds to zero is printed without a sign.
const signed = (v: number, digits = 3) => { const t = Math.abs(v).toFixed(digits); return Number(t) === 0 ? t : `${v < 0 ? '−' : '+'}${t}`; };
const ordinal = (v: number) => `${n(v)}${v % 100 >= 11 && v % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][v % 10] ?? 'th'}`;
const RAISED = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const powerOfTen = (v: number) => { const power = Math.round(Math.log10(v)); return power === 0 ? '1' : power === 1 ? '10' : `10${power < 0 ? '⁻' : ''}${[...String(Math.abs(power))].map(c => RAISED[Number(c)]).join('')}`; };
/** A loss in nats: two decimals, or four when two would print it as zero. */
const loss = (v: number) => (v < 0.01 ? v.toFixed(4) : v.toFixed(2));
/** A step of the run. Whole thousands are written short, so that the marks of an axis fit a phone. */
const stepName = (v: number) => (v >= 1000 && v % 1000 === 0 ? `${v / 1000}k` : n(v));
/** The same for the head of a narrow column, where the last step of a run is rounded to a tenth of a thousand. */
const stepInShort = (v: number) => (v < 1000 ? String(v) : `${Number((v / 1000).toFixed(1))}k`);
const rowOfStep = (step: number) => (step === 0 ? 'before fine-tuning' : `step ${n(step)}`);

/**
 * A logarithmic axis of steps on which each mark doubles the one before, from the first saved
 * snapshot to the first doubling past the last one. Step 0 has no place on it.
 */
const axisOfSteps = (steps: number[]) => {
  const first = Math.min(...steps.filter(s => s > 0)), last = Math.max(...steps);
  const ticks: number[] = [];
  for (let v = first; v < 2 * last; v *= 2) ticks.push(v);
  return { title: 'Step', log: true, domain: [first, ticks[ticks.length - 1]] as [number, number], ticks, format: stepName };
};

// The colours of this lesson. In every figure that splits the tokens of a conversation by kind,
// blue is the text of a reply, aqua is written reasoning and orange is the graded markers and
// tags (the end marker, the line break after it, the thinking tags and the tool call tags). The
// quiet grey, or an outline, is what the labels never grade. In a figure that is not about kinds
// of token, blue is this run's measurement and the quiet grey is what it is read against:
// pretraining, the plain form of a reply, the released weights, a control. The chart of the
// weights by depth has its own two colours, blue for attention and aqua for the feed-forward
// layers. The loss before fine-tuning is an upright tick or a dashed level wherever it is drawn.
const KIND_TONE: Record<string, Tone> = { 'reply text': 'blue', 'written reasoning': 'aqua' };
const toneOfKind = (kind: string): Tone => (kind.startsWith('not graded') ? 'soft' : KIND_TONE[kind] ?? 'orange');
/** A kind of token as a row of a chart: without the words that the key gives, and with a capital. */
const nameOfKind = (kind: string) => { const name = kind.replace(/^not graded: /, ''); return name[0].toUpperCase() + name.slice(1); };
const KEY_OF_KINDS = [
  { name: 'reply text', tone: 'blue' as Tone },
  { name: 'written reasoning', tone: 'aqua' as Tone },
  { name: 'graded markers and tags', tone: 'orange' as Tone },
];

// ---- The two stages -------------------------------------------------------------------------

export interface StageSettings { texts: number; window: number; batchesPerUpdate: number; rate: number; updates: number }

/** One stage as a row of the drawing: where the weights start, one batch, the model, the loss, the optimizer, and the update that closes the loop. */
function StageRow({ y, start, startSub, lit, unit, graded, settings }: { y: number; start: string; startSub: string; lit: boolean; unit: string; graded: string; settings: StageSettings }) {
  const middle = y + 25;
  return (
    <>
      <Box x={8} y={y} w={140} h={50} look="outline" lit={lit} name={start} sub={startSub} />
      <Wire d={`M148 ${middle}H158`} />
      <Box x={162} y={y} w={128} h={50} name={`${n(settings.texts)} ${unit}`} sub={`${n(settings.window)} tokens each`} />
      <Wire d={`M290 ${middle}H300`} />
      <Box x={304} y={y} w={88} h={50} tone="blue" name="The model" sub="every weight" />
      <Wire d={`M392 ${middle}H402`} />
      <Box x={406} y={y} w={140} h={50} name="Loss" sub={graded} />
      <Wire d={`M546 ${middle}H556`} />
      <Box x={560} y={y} w={92} h={50} name="A new AdamW" />
      <Wire d={`M606 ${y}V${y - 14}H348V${y - 4}`} />
      <Words x={477} y={y - 21} anchor="middle">updates every weight, at a rate that starts at {settings.rate}</Words>
      <Words x={162} y={y + 68}>{n(settings.texts * settings.window)} token positions</Words>
      <Words x={652} y={y + 68} anchor="end">{settings.batchesPerUpdate === 1 ? 'an update at every batch' : `an update every ${settings.batchesPerUpdate} batches`}</Words>
      <Words x={652} y={y + 83} anchor="end">{n(settings.updates)} updates in one epoch</Words>
    </>
  );
}

/** The loop that both trainers run, drawn once for each stage with that stage's defaults. */
export function TwoStages({ pretraining, fineTuning }: { pretraining: StageSettings; fineTuning: StageSettings }) {
  return (
    <Figure
      title="One loop, run at two stages"
      label="A diagram of the training loop at two stages. In pretraining the weights start as random numbers and the batches are plain text. In fine-tuning the weights start as the saved result of pretraining and the batches are conversations, graded only on the assistant's turns. Batch, window, learning rate and the number of batches per update differ."
    >
      <Panel>
        <Diagram
          width={660}
          height={304}
          label={`Pretraining: random numbers, then batches of ${n(pretraining.texts)} texts of ${n(pretraining.window)} tokens through the model, a loss on every token, and a new AdamW at a rate that starts at ${pretraining.rate} and updates every weight once for every ${pretraining.batchesPerUpdate} batches, ${n(pretraining.updates)} times in one epoch. Its weights are saved as 16-bit numbers. Fine-tuning reads them back, then runs batches of ${n(fineTuning.texts)} conversations of ${n(fineTuning.window)} tokens through the same model, with a loss on the assistant's turns only and a new AdamW at a rate that starts at ${fineTuning.rate}, ${n(fineTuning.updates)} updates in one epoch.`}
        >
          <Words x={8} y={16} strong>Pretraining, lesson 7</Words>
          <StageRow y={44} start="Random numbers" startSub="no file is loaded" lit={false} unit="texts" graded="on every token" settings={pretraining} />
          <Wire d="M348 94V142H74V206" />
          <Words x={86} y={157}>saved as 16-bit numbers, and read back when fine-tuning starts</Words>
          <Words x={86} y={182} strong>Fine-tuning, this lesson</Words>
          <StageRow y={210} start="Pretrained weights" startSub="read from the file" lit unit="conversations" graded="assistant’s turns only" settings={fineTuning} />
        </Diagram>
        <Key items={[{ name: 'trained', tone: 'blue' }, { name: 'what the weights are before the first step', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

/** What the lower rate and the larger number of updates come to: the three numbers behind the scale of how far a weight can travel. */
export function RatesAddedUp({ pretraining, fineTuning }: { pretraining: { rate: number; updates: number; sum: number }; fineTuning: { rate: number; updates: number; sum: number } }) {
  const rows = (value: (s: { rate: number; updates: number; sum: number }) => number): Mark[] => [
    { name: 'Pretraining', value: value(pretraining), tone: 'soft' },
    { name: 'Fine-tuning', value: value(fineTuning), tone: 'blue' },
  ];
  return (
    <Figure
      title="One epoch of each stage, as the course ran them"
      label="Three bar charts that compare pretraining with fine-tuning: the starting learning rate, the number of updates in one epoch, and the learning rates added up over those updates."
    >
      <Panel title="Starting learning rate">
        <Bars names="8rem" format={String} rows={rows(s => s.rate)} />
      </Panel>
      <Panel title="Updates in one epoch">
        <Bars names="8rem" format={n} rows={rows(s => s.updates)} />
      </Panel>
      <Panel title="Learning rates added up over the epoch">
        <Bars names="8rem" format={f2} rows={rows(s => s.sum)} />
      </Panel>
    </Figure>
  );
}

// ---- One conversation as the trainer sees it ------------------------------------------------

type Run = 'reply' | 'reasoning' | 'marker' | 'ungraded' | 'awaited';
const RUN_TONE: Record<string, Tone> = { reply: 'blue', reasoning: 'aqua', marker: 'orange' };

/** A run of tokens in a rendered conversation: a box coloured by what the run is, holding the text the template writes (… where the text differs by conversation), named underneath. */
function TokenRun({ x, y, w, run, text, lines }: { x: number; y: number; w: number; run: Run; text: string; lines: string[] }) {
  return (
    <>
      {run === 'ungraded' || run === 'awaited'
        ? <Box x={x} y={y} w={w} h={26} r={4} look={run === 'ungraded' ? 'outline' : 'dashed'} />
        : <Box x={x} y={y} w={w} h={26} r={4} tone={RUN_TONE[run]} />}
      <Words x={x + w / 2} y={y + 17.5} anchor="middle" strong>{text}</Words>
      {lines.map((line, i) => <Words key={i} x={x + w / 2} y={y + 41 + 14 * i} anchor="middle">{line}</Words>)}
    </>
  );
}

type Opening = 'nothing' | 'empty block' | 'reasoning';
const ASSISTANT_TURN: Record<Opening, { x: number; w: number; run: Run; text: string; name: string }[]> = {
  nothing: [
    { x: 182, w: 270, run: 'reply', text: '…', name: 'reply text' },
    { x: 456, w: 72, run: 'marker', text: '<|im_end|>', name: 'end marker' },
    { x: 532, w: 64, run: 'marker', text: '↵', name: 'line break' },
  ],
  'empty block': [
    { x: 182, w: 120, run: 'marker', text: '<think></think>', name: 'empty thinking block' },
    { x: 306, w: 146, run: 'reply', text: '…', name: 'reply text' },
    { x: 456, w: 72, run: 'marker', text: '<|im_end|>', name: 'end marker' },
    { x: 532, w: 64, run: 'marker', text: '↵', name: 'line break' },
  ],
  reasoning: [
    { x: 182, w: 74, run: 'marker', text: '<think>', name: 'thinking tag' },
    { x: 260, w: 100, run: 'reasoning', text: '…', name: 'written reasoning' },
    { x: 364, w: 74, run: 'marker', text: '</think>', name: 'thinking tag' },
    { x: 442, w: 72, run: 'reply', text: '…', name: 'reply text' },
    { x: 518, w: 72, run: 'marker', text: '<|im_end|>', name: 'end marker' },
    { x: 594, w: 58, run: 'marker', text: '↵', name: 'line break' },
  ],
};
const TURN_IN_WORDS: Record<Opening, string> = {
  nothing: 'the reply text, the end marker and the line break after it',
  'empty block': 'an empty pair of thinking tags, the reply text, the end marker and the line break after it',
  reasoning: 'the opening thinking tag, the written reasoning, the closing thinking tag, the reply text, the end marker and the line break after it',
};

/** One conversation of a question and an answer as the chat template renders it, with the places the labels grade. */
export function ConversationAsTrained() {
  const [opening, setOpening] = useState<Opening>('nothing');
  const turn = ASSISTANT_TURN[opening];
  const end = turn[turn.length - 1].x + turn[turn.length - 1].w;
  return (
    <Figure
      title="One conversation as the trainer reads it"
      label="A diagram of a conversation of one question and one answer after the chat template has rendered it, as runs of tokens. Everything up to the assistant's role name is not graded. Everything the assistant's turn holds after its role name is graded. What stands before the reply can be changed."
      note="A box is a run of tokens and is not drawn to its length. ↵ is a line break and … is text that differs from one conversation to the next. A thinking tag is counted with the line breaks that the template writes after it, which the boxes leave out."
    >
      <Controls>
        <Choice<Opening>
          legend="Before the reply"
          options={[{ value: 'nothing', label: 'nothing' }, { value: 'empty block', label: 'an empty thinking block' }, { value: 'reasoning', label: 'written reasoning' }]}
          value={opening}
          onChange={setOpening}
        />
      </Controls>
      <Panel>
        <Diagram
          width={660}
          height={214}
          label={`The user's turn is a start marker, the role name, what the user asked, an end marker and a line break. None of it is graded. The assistant's turn opens with a start marker and the role name, which are not graded. After them come ${TURN_IN_WORDS[opening]}. All of that is graded.`}
        >
          <Words x={8} y={18} strong>The user’s turn</Words>
          <TokenRun x={8} y={28} w={86} run="ungraded" text="<|im_start|>" lines={['start marker']} />
          <TokenRun x={98} y={28} w={80} run="ungraded" text="user ↵" lines={['role name']} />
          <TokenRun x={182} y={28} w={270} run="ungraded" text="…" lines={['what the user asked']} />
          <TokenRun x={456} y={28} w={72} run="ungraded" text="<|im_end|>" lines={['end marker']} />
          <TokenRun x={532} y={28} w={64} run="ungraded" text="↵" lines={['line break']} />
          <Wire d="M8 80H596" arrow={false} />
          <Words x={8} y={95}>not graded: the label of every place is −100</Words>

          <Words x={8} y={130} strong>The assistant’s turn</Words>
          <TokenRun x={8} y={140} w={86} run="ungraded" text="<|im_start|>" lines={['start marker']} />
          <TokenRun x={98} y={140} w={80} run="ungraded" text="assistant ↵" lines={['role name']} />
          {turn.map(t => <TokenRun key={t.x} x={t.x} y={140} w={t.w} run={t.run} text={t.text} lines={[t.name]} />)}
          <Wire d="M8 192H178" arrow={false} />
          <Words x={8} y={207}>not graded</Words>
          <Wire d={`M182 192H${end}`} arrow={false} tone="blue" />
          <Words x={182} y={207}>graded: the label of a place is the token that stands there</Words>
        </Diagram>
        <Key items={[...KEY_OF_KINDS, { name: 'never graded', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

// ---- What the data adds ---------------------------------------------------------------------

export interface ShapeOfTheData {
  cut_at_the_window: number; longer_than_the_pretraining_window?: number; a_second_question_from_the_user?: number;
  one_question_answered_through_a_tool_call?: number; more_than_one_exchange: number; system_turn: number; tools: number;
  empty_thinking_block: number; written_reasoning_in_some_turn?: number; written_reasoning: number;
}

/** The share of the sampled conversations that has each thing a pretraining text never had. */
export function ConversationsByShape({ shape, conversations, window, pretrainingWindow }: { shape: ShapeOfTheData; conversations: number; window: number; pretrainingWindow: number }) {
  const rows: Mark[] = [
    { name: `Longer than ${n(window)} tokens`, detail: 'cut at the window', value: shape.cut_at_the_window },
    ...(shape.longer_than_the_pretraining_window !== undefined ? [{ name: `Longer than pretraining’s ${n(pretrainingWindow)} tokens`, value: shape.longer_than_the_pretraining_window }] : []),
    ...(shape.a_second_question_from_the_user !== undefined && shape.one_question_answered_through_a_tool_call !== undefined
      ? [
        { name: 'A second question from the user', value: shape.a_second_question_from_the_user },
        { name: 'A question answered through a tool call', detail: 'two assistant turns', value: shape.one_question_answered_through_a_tool_call },
      ]
      : [{ name: 'More than three turns', value: shape.more_than_one_exchange }]),
    ...(shape.system_turn === shape.tools
      ? [{ name: 'A system turn that declares tools', value: shape.system_turn }]
      : [{ name: 'A system turn of its own', value: shape.system_turn }, { name: 'Tools the assistant may call', value: shape.tools }]),
    { name: 'An empty thinking block', detail: 'before at least one reply', value: shape.empty_thinking_block },
    shape.written_reasoning_in_some_turn !== undefined
      ? { name: 'Written reasoning', detail: 'in at least one reply', value: shape.written_reasoning_in_some_turn }
      : { name: 'Written reasoning', detail: 'in every reply', value: shape.written_reasoning },
  ];
  return (
    <Figure
      title={`What ${n(conversations)} sampled conversations hold`}
      label={`A bar chart of the share of ${n(conversations)} sampled conversations that has each of these: a length over the window, a length over pretraining's window, a second question, a tool call, a system turn, an empty thinking block, written reasoning.`}
    >
      <Panel title="Share of the conversations in the sample">
        <Bars names="18rem" domain={[0, 1]} format={v => pct(v, 1)} rows={rows} />
      </Panel>
    </Figure>
  );
}

/** How many of the searched openings stand in the pretraining file word for word, beside the control. */
export function QuestionsInThePretrainingFile({ characters, found, searched, controlFound, control }: { characters: number; found: number; searched: number; controlFound: number; control: number }) {
  return (
    <Figure
      title="Searched for in the pretraining file, word for word"
      label={`A bar chart of two shares: the openings of the first questions of held-back conversations that were found in the pretraining file, ${n(found)} of ${n(searched)}, and the control pieces cut from the pretraining file that were found, ${n(controlFound)} of ${n(control)}.`}
    >
      <Panel title="Share that was found">
        <Bars
          names="18rem"
          domain={[0, 1]}
          format={v => pct(v, 1)}
          rows={[
            { name: `First ${characters} characters of a held-back conversation’s first question`, detail: `${n(found)} of ${n(searched)}`, value: found / searched, tone: 'blue' },
            { name: `Control: ${characters} characters of a pretraining text`, detail: `${n(controlFound)} of ${n(control)}`, value: controlFound / control, tone: 'soft' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Before the first step ------------------------------------------------------------------

/** The window of pretraining laid inside the window of fine-tuning, to one scale. */
export function WindowOfPretraining({ pretrainingWindow, window, longer, gradedBefore, gradedFrom }: { pretrainingWindow: number; window: number; longer: number; gradedBefore: number; gradedFrom: number }) {
  const left = 20, unit = 620 / window, edge = left + pretrainingWindow * unit;
  return (
    <Figure
      title="The window of pretraining inside the window of fine-tuning"
      label={`A diagram of two windows to one scale. A pretraining text holds at most ${n(pretrainingWindow)} tokens, and a long one has its end marker at the ${ordinal(pretrainingWindow)} place. A conversation in fine-tuning holds up to ${n(window)} tokens. Below it, a bar chart of the share of conversations that are longer than pretraining's window and the share of graded tokens that stand at the ${ordinal(pretrainingWindow)} place or later.`}
      note="Both windows are drawn to one scale, except the end marker, which is one token and is drawn wider."
    >
      <Panel>
        <Diagram width={660} height={162} label={`Places 1 to ${n(pretrainingWindow)} held pretraining text. Places ${n(pretrainingWindow + 1)} to ${n(window)} held no token of any pretraining text, and a conversation in fine-tuning fills them.`}>
          <Words x={left} y={18} strong>A pretraining text, cut to its window</Words>
          <Box x={left} y={28} w={edge - left - 12} h={26} r={4} name={`at most ${n(pretrainingWindow)} tokens`} />
          <Box x={edge - 10} y={28} w={10} h={26} r={3} tone="orange" />
          <Box x={edge + 2} y={28} w={left + 620 - edge - 2} h={26} r={4} look="dashed" name="no token of any pretraining text" />
          <Words x={edge - 2} y={69} anchor="end">its end marker, at the {ordinal(pretrainingWindow)} place</Words>
          <Words x={left} y={104} strong>A conversation in fine-tuning</Words>
          <Box x={left} y={114} w={edge - left} h={26} r={4} name={`places 1 to ${n(pretrainingWindow)}`} />
          <Box x={edge + 2} y={114} w={left + 620 - edge - 2} h={26} r={4} lit name={`places ${n(pretrainingWindow + 1)} to ${n(window)}`} />
          <Wire d={`M${edge + 1} 22V146`} arrow={false} dashed />
          <Words x={left} y={156}>place 1</Words>
          <Words x={edge + 1} y={156} anchor="middle">{n(pretrainingWindow)}</Words>
          <Words x={left + 620} y={156} anchor="end">{n(window)}</Words>
        </Diagram>
      </Panel>
      <Panel title="Share in the conversations scored below">
        <Bars
          names="18rem"
          domain={[0, 1]}
          format={v => pct(v, 1)}
          rows={[
            { name: `Conversations longer than ${n(pretrainingWindow)} tokens`, value: longer },
            { name: `Graded tokens at the ${ordinal(pretrainingWindow)} place or later`, value: gradedFrom / (gradedBefore + gradedFrom) },
          ]}
        />
      </Panel>
    </Figure>
  );
}

/** The held-back conversations by kind of token: how many tokens of each, and what each costs the pretrained model. */
export function KindsBeforeFineTuning({ kinds, tokens, losses, vocabulary, conversations }: { kinds: string[]; tokens: Record<string, number>; losses: Record<string, number | null>; vocabulary: number; conversations: number }) {
  const graded = kinds.filter(k => !k.startsWith('not graded'));
  const count = (which: (kind: string) => boolean) => graded.filter(which).reduce((sum, k) => sum + (tokens[k] ?? 0), 0);
  const even = Math.log(vocabulary);
  return (
    <Figure
      title={`The ${n(conversations)} held-back conversations, by kind of token`}
      label="A bar cut into the shares of the graded tokens that are reply text, written reasoning, and markers and tags, and a bar chart of the loss per token of each kind before fine-tuning, beside the loss of an even guess over the vocabulary."
    >
      <Panel title="The graded tokens" total={n(count(() => true))}>
        <Shares
          format={v => `${n(v)} tokens`}
          parts={[
            { name: 'reply text', value: count(k => toneOfKind(k) === 'blue'), tone: 'blue' },
            { name: 'written reasoning', value: count(k => toneOfKind(k) === 'aqua'), tone: 'aqua' },
            { name: 'markers and tags', value: count(k => toneOfKind(k) === 'orange'), tone: 'orange' },
          ]}
        />
      </Panel>
      <Panel title="Loss before fine-tuning, in nats per token">
        <Bars
          names="18rem"
          format={f2}
          rows={kinds.filter(k => losses[k] != null).map(k => ({ name: nameOfKind(k), detail: `${n(tokens[k] ?? 0)} tokens`, value: losses[k] ?? 0, against: even, tone: toneOfKind(k) }))}
        />
        <Key items={[...KEY_OF_KINDS, { name: 'never graded', tone: 'soft' }, { name: `an even guess over the ${n(vocabulary)} tokens of the vocabulary, ${f2(even)}`, mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

export interface LossAtAPlace { place: number; loss: number }

/** A loss against the place of the token, around the places where the pretrained model expects a text to end. */
export function LossByPlace({ title, label, note, places, series, vocabulary, marked }: { title: string; label: string; note?: ReactNode; places: string; series: { name: string; tone: Tone; dashed?: boolean; points: LossAtAPlace[] }[]; vocabulary: number; marked: number }) {
  const all = [...new Set(series.flatMap(s => s.points.map(p => p.place)))].sort((a, b) => a - b);
  return (
    <Figure title={title} label={label} note={note}>
      <Panel>
        <Lines
          height={220}
          x={{ title: places, ticks: all.filter(p => (p - marked) % 2 === 0), format: n }}
          y={{ title: 'Loss, in nats per token', format: f2 }}
          series={series.map(s => ({ name: s.name, tone: s.tone, dashed: s.dashed, points: s.points.map(p => ({ x: p.place, y: p.loss })) }))}
          levels={[{ value: Math.log(vocabulary), name: `An even guess over the ${n(vocabulary)} tokens of the vocabulary` }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The run --------------------------------------------------------------------------------

export interface ScoredSnapshot { step: number; loss: number; error: number; rate: number; seen: boolean }

/** The graded loss of every snapshot on the held-back conversations, with the learning rate the run had reached. */
export function HeldBackLossByStep({ before, snapshots, startingRate }: { before: ScoredSnapshot; snapshots: ScoredSnapshot[]; startingRate: number }) {
  const fresh = snapshots.filter(s => !s.seen), seen = snapshots.filter(s => s.seen);
  const x = axisOfSteps(snapshots.map(s => s.step));
  const point = (s: ScoredSnapshot) => ({ x: s.step, y: s.loss, error: s.error });
  const series: Series[] = [
    { name: 'Snapshots that had not trained on these conversations', tone: 'blue', points: fresh.map(point) },
    ...(seen.length ? [{ name: 'A snapshot that has trained on them once', tone: 'soft' as Tone, points: seen.map(point) }] : []),
  ];
  return (
    <Figure
      title="Every saved snapshot on the same held-back conversations"
      label="Two line charts against the step on a logarithmic axis: the graded loss per conversation of every snapshot with its standard error, and the learning rate at that step as a share of the starting rate."
      note="The step axis is logarithmic, so each mark doubles the one before and step 0 has no place on it. The short lines through the points are one standard error either side, over the conversations. The grey point that no line reaches is the snapshot that has trained on these conversations once."
    >
      <Panel title="Graded loss per conversation, in nats per token" total={`${f3(before.loss)} ± ${f3(before.error)} before fine-tuning`}>
        <Lines height={220} x={x} y={{ title: 'Graded loss per conversation', format: f3 }} series={series} />
      </Panel>
      <Panel title={`Learning rate, as a share of the starting rate of ${startingRate}`}>
        <Lines
          height={130}
          x={x}
          y={{ title: 'Share of the starting rate', domain: [0, 1.05], ticks: [0, 0.5, 1], format: v => pct(v, Number.isInteger(v * 2) ? 0 : 1) }}
          series={[{ name: 'Learning rate at the step of the snapshot', tone: 'soft', points: snapshots.map(s => ({ x: s.step, y: s.rate / startingRate })) }]}
        />
      </Panel>
    </Figure>
  );
}

export interface Stretch { from: number; to: number; change: number; error: number; seen: boolean }

/** What each stretch between two saved snapshots did to the graded loss, measured on the same conversations. */
export function ChangeByStretch({ first, stretches }: { first: Stretch; stretches: Stretch[] }) {
  const doubling = (s: Stretch) => s.to === 2 * s.from;
  const doublings = stretches.filter(doubling);
  return (
    <Figure
      title="What each stretch of the run did to the graded loss"
      label={`A dot chart of the change in graded loss per conversation between each saved snapshot and the one before it, with its standard error.${doublings.length ? ` ${doublings.length} of the stretches, between step ${n(doublings[0].from)} and step ${n(doublings[doublings.length - 1].to)}, each double the number of steps.` : ''}`}
      note="Each change is measured on the same conversations. The line through a dot is one standard error either side."
    >
      <Panel title="Change from the snapshot before" total={`${signed(first.change)} ± ${f3(first.error)} from step ${n(first.from)} to step ${n(first.to)}`}>
        <Dots
          names="12rem"
          axis="change in graded loss per conversation, in nats per token"
          format={v => signed(v)}
          formatError={f3}
          formatTick={v => signed(v, 2)}
          rows={stretches.map(s => ({
            name: `${n(s.from)} to ${n(s.to)}`,
            detail: doubling(s) ? undefined : `${f2(Math.log2(s.to / s.from))} of a doubling`,
            value: s.change,
            error: s.error,
            tone: doubling(s) && !s.seen ? 'blue' : 'soft',
          }))}
        />
        <Key items={[
          { name: 'a doubling of the steps', tone: 'blue', mark: 'dot' },
          ...(stretches.some(s => !doubling(s) || s.seen) ? [{ name: 'less than a doubling, ending in a snapshot that has trained on these conversations once', tone: 'soft' as Tone, mark: 'dot' as const }] : []),
        ]} />
      </Panel>
    </Figure>
  );
}

export interface LossesAtAStep { step: number; byKind: Record<string, number | null>; byPart?: Record<string, number | null> }

/** The loss of each graded kind of token at two steps of the run, each beside its loss before fine-tuning, and how much of a kind's fall came early. */
export function KindsAtTwoSteps({ kinds, parts, before, early, late, vocabulary }: { kinds: string[]; parts: string[]; before: LossesAtAStep; early: LossesAtAStep; late: LossesAtAStep; vocabulary: number }) {
  const graded = kinds.filter(k => !k.startsWith('not graded'));
  const split = parts.filter(p => before.byPart?.[p] != null && early.byPart?.[p] != null && late.byPart?.[p] != null);
  const rowsAt = (at: LossesAtAStep): Mark[] => [
    ...graded.filter(k => at.byKind[k] != null && before.byKind[k] != null).map(k => ({ name: nameOfKind(k), value: at.byKind[k] ?? 0, against: before.byKind[k] ?? 0, tone: toneOfKind(k) })),
    ...split.map(p => ({ name: nameOfKind(p), value: at.byPart?.[p] ?? 0, against: before.byPart?.[p] ?? 0, tone: 'orange' as Tone })),
  ];
  const every = [early, late].flatMap(rowsAt).flatMap(r => [r.value, r.against ?? r.value]).filter(v => v > 0);
  const domain: [number, number] = [10 ** Math.floor(Math.log10(Math.min(...every))), 10 ** Math.ceil(Math.log10(Math.max(...every)))];
  const made = (k: string) => ((before.byKind[k] ?? 0) - (early.byKind[k] ?? 0)) / ((before.byKind[k] ?? 0) - (late.byKind[k] ?? 0));
  return (
    <Figure
      title="The graded kinds of token, early and late in the run"
      label={`Two dot charts on a logarithmic axis, at step ${n(early.step)} and at step ${n(late.step)}: the loss per token of each graded kind of token, beside its loss before fine-tuning. Then a bar chart of the share of each kind's whole fall that it had made by step ${n(early.step)}.`}
      note={`Both axes are logarithmic: each mark is ten times the one before. The dashed line is an even guess over the vocabulary, ${f2(Math.log(vocabulary))} nats.${split.length ? ` The last ${split.length === 3 ? 'three' : split.length} rows of a chart split the thinking tags into their parts.` : ''}`}
    >
      {[early, late].map((at, i) => (
        <Panel key={at.step} title={`Loss per token at step ${n(at.step)}`}>
          <Dots names="15rem" log domain={domain} axis="loss, in nats per token" format={loss} formatTick={powerOfTen} reference={{ value: Math.log(vocabulary) }} rows={rowsAt(at)} />
          {i === 0 && <Key items={[...KEY_OF_KINDS.map(k => ({ ...k, mark: 'dot' as const })), { name: 'the loss before fine-tuning', mark: 'tick' }]} />}
        </Panel>
      ))}
      <Panel title={`Share of a kind’s fall from step 0 to step ${n(late.step)} that it had made by step ${n(early.step)}`}>
        <Bars names="15rem" domain={[0, 1]} format={v => pct(v)} rows={graded.filter(k => before.byKind[k] != null).map(k => ({ name: nameOfKind(k), value: made(k), tone: toneOfKind(k) }))} />
      </Panel>
    </Figure>
  );
}

/** The fall of the graded loss per token over the run, cut into the parts that each kind of token contributed. */
export function FallOfTheLossByKind({ kinds, tokens, before, late }: { kinds: string[]; tokens: Record<string, number>; before: LossesAtAStep; late: LossesAtAStep }) {
  const graded = kinds.filter(k => !k.startsWith('not graded'));
  const all = graded.reduce((sum, k) => sum + (tokens[k] ?? 0), 0);
  // The graded loss per token is a mean over tokens, so its fall is the sum over kinds of a kind's fall times its share of the tokens.
  const part = (tone: Tone) => graded.filter(k => toneOfKind(k) === tone).reduce((sum, k) => sum + (tokens[k] ?? 0) * ((before.byKind[k] ?? 0) - (late.byKind[k] ?? 0)), 0) / all;
  const parts = [
    { name: 'reply text', value: part('blue'), tone: 'blue' as Tone },
    { name: 'written reasoning', value: part('aqua'), tone: 'aqua' as Tone },
    { name: 'markers and tags', value: part('orange'), tone: 'orange' as Tone },
  ];
  return (
    <Figure
      title={`Whose fall the graded loss per token shows, from step 0 to step ${n(late.step)}`}
      label="A bar cut into the parts of the fall of the graded loss per token that are due to reply text, to written reasoning, and to the markers and tags."
      note="A kind’s part is its own fall in loss times its share of the graded tokens."
    >
      <Panel title="Fall of the graded loss per token" total={`${f3(parts.reduce((sum, p) => sum + p.value, 0))} nats`}>
        <Shares format={v => `${f3(v)} nats`} parts={parts} />
      </Panel>
    </Figure>
  );
}

// ---- One reply in two forms -----------------------------------------------------------------

/** A conversation of one question and one answer written twice: through the chat template, and as a pretraining text joins a question to its answer. */
export function ReplyInTwoForms() {
  return (
    <Figure
      title="One reply, read in two forms"
      label="A diagram of one conversation written in two forms. Through the chat template, turn markers and role names stand around the question and before the reply. As plain text, a start marker is followed by the question and then directly by the same reply tokens."
      note="A box is a run of tokens and is not drawn to its length. ↵ is a line break and … is text that differs from one conversation to the next."
    >
      <Panel>
        <Diagram width={660} height={176} label="Through the chat template: a start marker and a role name, what the user asked, an end marker, a line break, a second start marker and role name, the reply, an end marker and a line break. As plain text: one start marker, what the user asked, and the same reply tokens. The reply is scored in both.">
          <Words x={8} y={18} strong>Through the chat template</Words>
          <TokenRun x={8} y={28} w={130} run="ungraded" text="<|im_start|>user ↵" lines={['start marker,', 'role name']} />
          <TokenRun x={142} y={28} w={60} run="ungraded" text="…" lines={['what the user asked']} />
          <TokenRun x={206} y={28} w={244} run="ungraded" text="<|im_end|> ↵ <|im_start|>assistant ↵" lines={['end marker, line break,', 'start marker, role name']} />
          <TokenRun x={454} y={28} w={106} run="reply" text="…" lines={['the reply']} />
          <TokenRun x={564} y={28} w={90} run="marker" text="<|im_end|> ↵" lines={['end marker,', 'line break']} />
          <Words x={8} y={118} strong>As plain text, the way a pretraining text joins a question to its answer</Words>
          <TokenRun x={8} y={128} w={86} run="ungraded" text="<|im_start|>" lines={['start marker']} />
          <TokenRun x={98} y={128} w={106} run="ungraded" text="…" lines={['what the user asked']} />
          <TokenRun x={208} y={128} w={140} run="reply" text="…" lines={['the same reply tokens']} />
          <Words x={372} y={139}>earlier in the text than above,</Words>
          <Words x={372} y={154}>by the tokens of the markers and role names</Words>
        </Diagram>
        <Key items={[{ name: 'the reply text, scored in both forms', tone: 'blue' }, { name: 'graded in training, not compared here', tone: 'orange' }, { name: 'never graded', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

export interface Gap { value: number; error: number }
export interface TwoFormsAtAStep { step: number; seen: boolean; template: number; plain: number; all: Gap; inside?: Gap; past?: Gap }

/** The same replies through the template and after the plain question, at every snapshot: the two losses, and their difference on all reply tokens and on two parts of the reply. */
export function TemplateAgainstPlainText({ before, snapshots, conversations, inside, past }: { before: TwoFormsAtAStep; snapshots: TwoFormsAtAStep[]; conversations: number; inside?: { place: string; conversations: number }; past?: { place: string; conversations: number } }) {
  const all = [before, ...snapshots];
  const fresh = snapshots.filter(s => !s.seen), seen = snapshots.filter(s => s.seen);
  const rows = (gap: (s: TwoFormsAtAStep) => Gap | undefined): Mark[] =>
    all.flatMap(s => { const g = gap(s); return g ? [{ name: rowOfStep(s.step), detail: s.seen ? 'trained on these once' : undefined, value: g.value, error: g.error, tone: 'blue' as Tone }] : []; });
  const dots = (gap: (s: TwoFormsAtAStep) => Gap | undefined) => (
    <Dots names="9rem" axis="template minus plain text, in nats per reply token" format={v => signed(v)} formatError={f3} formatTick={v => (v === 0 ? '0' : signed(v, 2))} reference={{ value: 0 }} rows={rows(gap)} />
  );
  return (
    <Figure
      title="The same replies through the template and after the plain question"
      label="A line chart of the loss per reply token in the two forms against the step, and dot charts of the difference between the two forms at every snapshot, with its standard error: on every reply token, and on the reply tokens before and past the places where a pretraining text ended."
      note="In the line chart a point that no line reaches is a snapshot that has trained on these conversations once. In the dot charts the dashed line is no difference between the two forms. A dot left of it is a reply that the template makes easier to predict than the plain question does. The line through a dot is one standard error either side, over the conversations."
    >
      <Panel title="Loss per reply token" total={`before fine-tuning ${f3(before.template)} through the template, ${f3(before.plain)} as plain text`}>
        <Lines
          height={200}
          x={axisOfSteps(snapshots.map(s => s.step))}
          y={{ title: 'Loss, in nats per reply token', format: f3 }}
          series={[
            { name: 'The reply, through the template', tone: 'blue', points: fresh.map(s => ({ x: s.step, y: s.template })) },
            { name: 'The same reply, after the question as plain text', tone: 'soft', dashed: true, points: fresh.map(s => ({ x: s.step, y: s.plain })) },
            ...(seen.length ? [
              { name: 'Through the template, at a snapshot that has trained on these conversations once', tone: 'blue' as Tone, points: seen.map(s => ({ x: s.step, y: s.template })) },
              { name: 'As plain text, at that snapshot', tone: 'soft' as Tone, points: seen.map(s => ({ x: s.step, y: s.plain })) },
            ] : []),
          ]}
        />
      </Panel>
      <Panel title="Template minus plain text, on every reply token" total={`${n(conversations)} conversations`}>{dots(s => s.all)}</Panel>
      {inside && <Panel title={`On reply tokens before the ${inside.place} token in both forms`} total={`${n(inside.conversations)} conversations`}>{dots(s => s.inside)}</Panel>}
      {past && <Panel title={`On reply tokens past the ${past.place} token in both forms`} total={`${n(past.conversations)} conversations`}>{dots(s => s.past)}</Panel>}
    </Figure>
  );
}

export interface GapAtADepth { from: number; to: number | null; before: Gap; late: Gap }

/** The template's effect on a reply by how far into the reply a token stands, before fine-tuning and late in the run. */
export function TemplateByDepthIntoTheReply({ depths, step }: { depths: GapAtADepth[]; step: number }) {
  const name = (d: GapAtADepth) => (d.to === null ? `From the ${ordinal(d.from)} on` : `Tokens ${n(d.from)} to ${n(d.to)}`);
  const reach = Math.max(...depths.flatMap(d => [Math.abs(d.before.value) + d.before.error, Math.abs(d.late.value) + d.late.error]));
  const bars = (gap: (d: GapAtADepth) => Gap) => (
    <Bars names="11rem" domain={[-reach, reach]} format={v => signed(v)} formatError={f3} rows={depths.map(d => ({ name: name(d), value: gap(d).value, error: gap(d).error, tone: 'blue' as Tone }))} />
  );
  return (
    <Figure
      title="Template minus plain text, by how far into its reply a token stands"
      label={`Two bar charts of the difference in loss between the template form and the plain form, by the rank of a token in its reply, in ${depths.length} stretches from the first token of the reply on: before fine-tuning and at step ${n(step)}.`}
      note="In nats per reply token, with the places where a pretraining text ended left out. A bar to the left is a reply that the template makes easier to predict. The line through the end of a bar is one standard error either side."
    >
      <Panel title="Before fine-tuning">{bars(d => d.before)}</Panel>
      <Panel title={`At step ${n(step)}`}>{bars(d => d.late)}</Panel>
    </Figure>
  );
}

// ---- What it costs elsewhere ----------------------------------------------------------------

export interface PretrainingTextAtAStep { step: number; change: number; error: number; recentChange: number; recentError: number }

/** The loss on pretraining text at every snapshot, as a change against the pretrained model. */
export function PretrainingTextByStep({ snapshots, texts, startingLoss, recentStartingLoss }: { snapshots: PretrainingTextAtAStep[]; texts: number; startingLoss: number; recentStartingLoss: number }) {
  return (
    <Figure
      title="The loss on pretraining text through the run"
      label={`A line chart against the step on a logarithmic axis: the change in loss on ${n(texts)} texts from the middle of pretraining and on the ${n(texts)} texts pretraining used last, each against the pretrained model, with its standard error.`}
      note="A rise is a higher loss than the pretrained model’s. The short lines through the points are one standard error either side, over the texts."
    >
      <Panel title="Change in loss per text, against the pretrained model" total={`before fine-tuning ${f3(startingLoss)} nats per token on the texts from the middle, ${f3(recentStartingLoss)} on the texts used last`}>
        <Lines
          height={220}
          x={axisOfSteps(snapshots.map(s => s.step))}
          y={{ title: 'Change in loss, in nats per token', format: v => signed(v), formatError: f3 }}
          series={[
            { name: `${n(texts)} texts from the middle of pretraining`, tone: 'blue', points: snapshots.map(s => ({ x: s.step, y: s.change, error: s.error })) },
            { name: `The ${n(texts)} texts pretraining used last`, tone: 'soft', dashed: true, points: snapshots.map(s => ({ x: s.step, y: s.recentChange, error: s.recentError })) },
          ]}
          levels={[{ value: 0, name: 'The pretrained model' }]}
        />
      </Panel>
    </Figure>
  );
}

export interface UngradedCourse { name: string; before: number; changes: number[] }

/** The loss on what the labels never grade, at every snapshot, as a change against the pretrained model. */
export function UngradedTextByStep({ steps, text, markers }: { steps: number[]; text: UngradedCourse[]; markers: UngradedCourse }) {
  const grid = (courses: UngradedCourse[]) => (
    <Heat signed corner="Step" names="13rem" columns={steps.map(stepInShort)} rows={courses.map(c => `${c.name}, ${f2(c.before)} before`)} values={courses.map(c => c.changes)} format={v => signed(v, 2)} />
  );
  return (
    <Figure
      title="What is never graded, through the run"
      label="Two grids of the change in loss per token against the pretrained model at every snapshot: one for the text of the turns that are not graded, one for the turn markers and role names that are not graded."
      note={`Each cell is the loss at that step minus the loss before fine-tuning, in nats per token. Orange is a lower loss and blue a higher one, and each grid has its own depth of colour. The last column is step ${n(steps[steps.length - 1])}, a snapshot that has trained once on the conversations these losses are measured on.`}
    >
      <Panel title="Text of the turns that are not graded">{grid(text)}</Panel>
      <Panel title="Turn markers and role names that are not graded">{grid([markers])}</Panel>
    </Figure>
  );
}

// ---- How far the weights moved --------------------------------------------------------------

export interface MoveAtAStep { step: number; sum: number; move: number; unchanged: number; cosine: number | null }

/** The mean move of a weight against the learning rates added up, and two measures of the saved snapshots that say what kind of path the weights took. */
export function MoveOfTheWeights({ snapshots }: { snapshots: MoveAtAStep[] }) {
  const sums = snapshots.map(s => s.sum);
  const ticks: number[] = [];
  for (let v = Number(Math.min(...sums).toPrecision(1)); v < 2 * Math.max(...sums); v *= 2) ticks.push(Number(v.toPrecision(2)));
  const turned = snapshots.filter(s => s.cosine !== null);
  return (
    <Figure
      title="How far the weights moved from where the run started"
      label="A line chart on two logarithmic axes of the mean move of a weight against the learning rates added up, beside the line a weight would follow if every update had the same sign. Then two bar charts over the snapshots: the share of stored values that are unchanged, and the cosine of the move in one stretch with the move in the stretch before."
      note="In the first chart both axes are logarithmic, and a point of the blue line is one saved snapshot, from the first to the last."
    >
      <Panel title="Mean move of a weight, against the learning rates added up so far">
        <Lines
          height={230}
          x={{ title: 'Learning rates added up', log: true, domain: [ticks[0], ticks[ticks.length - 1]], ticks, format: v => String(Number(v.toPrecision(3))) }}
          y={{ title: 'Move of a weight', log: true, format: v => (Number.isInteger(Number(Math.log10(v).toFixed(9))) ? powerOfTen(v) : String(Number(v.toPrecision(2)))) }}
          series={[
            { name: 'Mean move of a weight', tone: 'blue', points: snapshots.map(s => ({ x: s.sum, y: s.move })) },
            { name: 'A weight whose every update had the same sign', tone: 'soft', dashed: true, points: snapshots.map(s => ({ x: s.sum, y: s.sum })) },
          ]}
        />
      </Panel>
      <Panel title="Stored values that are what they were before the run">
        <Bars names="7rem" format={v => pct(v, 1)} rows={snapshots.map(s => ({ name: rowOfStep(s.step), value: s.unchanged }))} />
      </Panel>
      {turned.length > 1 && (
        <Panel title="Cosine of the move since the snapshot before with the move before that">
          <Bars names="7rem" domain={[0, 1]} format={f2} rows={turned.map(s => ({ name: rowOfStep(s.step), value: s.cosine ?? 0 }))} />
        </Panel>
      )}
    </Figure>
  );
}

/** The relative change of every group of weights, with the groups inside the blocks drawn against the depth of the block. */
export function ChangeByDepth({ step, groups }: { step: number; groups: Record<string, number> }) {
  const inBlocks = Object.entries(groups).flatMap(([name, value]) => { const m = /^block (\d+), (.+)$/.exec(name); return m ? [{ block: Number(m[1]), part: m[2], value }] : []; });
  const others = Object.entries(groups).filter(([name]) => !/^block \d+, /.test(name)).sort((a, b) => b[1] - a[1]);
  const kinds = [...new Set(inBlocks.map(g => g.part))];
  const low = Math.min(...inBlocks.map(g => g.value));
  // A group that changed far less than any block would flatten the curves if it were a level of the chart, so it is printed beside the heading.
  const apart = others.filter(([, v]) => v < low / 2), levels = others.filter(([, v]) => v >= low / 2);
  return (
    <Figure
      title={`How much each group of weights changed by step ${n(step)}`}
      label={`A line chart of the relative change of the attention weights and of the feed-forward weights of each block, against the number of the block from the first to the last${levels.length ? `, with a level for the ${levels.map(([name]) => name).join(' and the ')}` : ''}.`}
      note="The relative change of a group is the length of its difference from the starting weights, divided by the length it started with."
    >
      <Panel title="Relative change" total={apart.map(([name, v]) => `${name} ${pct(v, 2)}`).join(', ') || undefined}>
        <Lines
          height={220}
          x={{ title: 'Block, from the input side to the output side', format: v => String(v) }}
          y={{ title: 'Relative change', format: v => pct(v, 2) }}
          series={kinds.map((part, i) => ({ name: `${part[0].toUpperCase()}${part.slice(1)}`, tone: (i === 0 ? 'blue' : 'aqua') as Tone, points: inBlocks.filter(g => g.part === part).sort((a, b) => a.block - b.block).map(g => ({ x: g.block, y: g.value })) }))}
          levels={levels.map(([name, v]) => ({ value: v, name: `${name[0].toUpperCase()}${name.slice(1)}` }))}
        />
      </Panel>
    </Figure>
  );
}

// ---- The empty thinking block ---------------------------------------------------------------

/** What stands between the assistant's role name and the reply: at inference, and in the two forms a conversation takes in training. */
export function BeforeAReply({ kept }: { kept: number }) {
  return (
    <Figure
      title="What stands before a reply, at inference and in training"
      label={`A diagram of three renderings of an assistant turn without written reasoning. At inference with thinking switched off, an empty thinking block stands between the role name and the reply. In training the dataset class keeps that block ${pct(kept)} of the times such a conversation is drawn and removes it the other ${pct(1 - kept)}.`}
      note="A box is a run of tokens and is not drawn to its length. ↵ is a line break and … is text that differs from one conversation to the next. The boxes leave out the line breaks that the template writes inside and after an empty thinking block."
    >
      <Panel>
        <Diagram width={660} height={246} label="At inference: start marker, role name, an empty thinking block, then the reply the model writes. In training with the block kept: start marker, role name, the empty thinking block, the reply text, end marker, line break. In training with the block removed: start marker, role name, the reply text, end marker, line break.">
          <Words x={8} y={18} strong>At inference, with thinking switched off</Words>
          <TokenRun x={8} y={28} w={86} run="ungraded" text="<|im_start|>" lines={['start marker']} />
          <TokenRun x={98} y={28} w={80} run="ungraded" text="assistant ↵" lines={['role name']} />
          <TokenRun x={182} y={28} w={120} run="marker" text="<think></think>" lines={['empty thinking block']} />
          <TokenRun x={306} y={28} w={240} run="awaited" text="…" lines={['the reply, which the model writes']} />

          <Words x={8} y={102} strong>In training, {pct(kept)} of the times a conversation with an empty block is drawn</Words>
          <TokenRun x={8} y={112} w={86} run="ungraded" text="<|im_start|>" lines={['start marker']} />
          <TokenRun x={98} y={112} w={80} run="ungraded" text="assistant ↵" lines={['role name']} />
          <TokenRun x={182} y={112} w={120} run="marker" text="<think></think>" lines={['empty thinking block']} />
          <TokenRun x={306} y={112} w={200} run="reply" text="…" lines={['reply text']} />
          <TokenRun x={510} y={112} w={72} run="marker" text="<|im_end|>" lines={['end marker']} />
          <TokenRun x={586} y={112} w={64} run="marker" text="↵" lines={['line break']} />

          <Words x={8} y={186} strong>In training, the other {pct(1 - kept)}: the block is removed</Words>
          <TokenRun x={8} y={196} w={86} run="ungraded" text="<|im_start|>" lines={['start marker']} />
          <TokenRun x={98} y={196} w={80} run="ungraded" text="assistant ↵" lines={['role name']} />
          <TokenRun x={182} y={196} w={200} run="reply" text="…" lines={['reply text']} />
          <TokenRun x={386} y={196} w={72} run="marker" text="<|im_end|>" lines={['end marker']} />
          <TokenRun x={462} y={196} w={64} run="marker" text="↵" lines={['line break']} />
        </Diagram>
        <Key items={[{ name: 'reply text', tone: 'blue' }, { name: 'markers and tags that training grades', tone: 'orange' }, { name: 'never graded', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

/** The cost of an empty thinking block in front of a reply, at every snapshot of the run. */
export function EmptyBlockByStep({ before, snapshots, conversations }: { before: Gap; snapshots: { step: number; seen: boolean; gap: Gap }[]; conversations: number }) {
  return (
    <Figure
      title="The same replies with the empty thinking block kept and removed"
      label={`A dot chart of the difference in loss on the reply text between the block kept and the block removed, at every snapshot of the run, with its standard error, over ${n(conversations)} conversations.`}
      note="The dashed line is no difference. A dot right of it is a reply that costs more with the block in front of it. The line through a dot is one standard error either side, over the conversations."
    >
      <Panel title="Kept minus removed, per conversation" total={`${signed(before.value)} ± ${f3(before.error)} before fine-tuning`}>
        <Dots
          names="7rem"
          axis="kept minus removed, in nats per token of reply text"
          format={v => signed(v, 4)}
          formatError={e => e.toFixed(4)}
          formatTick={v => (v === 0 ? '0' : signed(v, 3))}
          reference={{ value: 0 }}
          rows={snapshots.map(s => ({ name: rowOfStep(s.step), detail: s.seen ? 'trained on these once' : undefined, value: s.gap.value, error: s.gap.error }))}
        />
      </Panel>
    </Figure>
  );
}

// ---- Beside the released weights ------------------------------------------------------------

export interface ScoredWeights { name: string; detail?: string; tone: Tone; scores: number[] }

/** This run's weights and the released ones on the same conversations and texts, one panel for each thing that was scored. */
export function BesideTheReleasedWeights({ scored, weights }: { scored: string[]; weights: ScoredWeights[] }) {
  return (
    <Figure
      title="This run and the released chat model, on the same conversations and texts"
      label={`Bar charts of the loss of ${weights.length} sets of weights, one chart for each of: ${scored.join(', ')}.`}
      note="Every bar is a loss in nats per token. The snapshot at the last step has trained once on the conversations of every chart but the one on pretraining text."
    >
      {scored.map((what, i) => (
        <Panel key={what} title={what}>
          <Bars names="14rem" format={f3} rows={weights.map(w => ({ name: w.name, detail: i === 0 ? w.detail : undefined, value: w.scores[i], tone: w.tone }))} />
          {i === 0 && <Key items={[{ name: 'trained in this lesson', tone: 'blue' }, { name: 'released by the repository’s author', tone: 'soft' }]} />}
        </Panel>
      ))}
    </Figure>
  );
}
