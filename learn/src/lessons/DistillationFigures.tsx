import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Join, Key, Lines, Panel, Shares, Tap, Wire, Words, type Tone } from '../figures';
import { Choice } from '../stage';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f3 = (v: number) => v.toFixed(3);
const f4 = (v: number) => v.toFixed(4);
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const signedTick = (v: number) => (v === 0 ? '0' : signed(v, 2));
const millions = (v: number) => `${(v / 1e6).toFixed(1)} million`;

// ---- How settled the teacher is -----------------------------------------------------------

interface OutsideAtATemperature { temperature: number; onAverage: number; atThePositionDrawn: number }

/** The probability the teacher leaves for all but its most probable tokens, on average and at the one position the lesson draws. */
export function OutsideTheMostProbable({ counted, positions, temperatures }: { counted: number; positions: number; temperatures: OutsideAtATemperature[] }) {
  return (
    <Figure
      title={`Probability the teacher puts outside its ${counted} most probable tokens`}
      label={`A bar chart of the share of probability the teacher puts outside its ${counted} most probable tokens at temperatures ${temperatures.map(t => t.temperature).join(', ')}, averaged over ${n(positions)} graded positions, beside the same share at the position drawn above.`}
    >
      <Panel>
        <Bars
          names="9rem"
          domain={[0, 1]}
          format={v => pct(v, 1)}
          rows={temperatures.map(t => ({ name: `temperature ${t.temperature}`, value: t.onAverage, against: t.atThePositionDrawn, tone: 'orange' }))}
        />
        <Key items={[{ name: `averaged over ${n(positions)} graded positions`, tone: 'orange' }, { name: 'at the position drawn above', mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

// ---- From one batch to one loss -----------------------------------------------------------

const mixInWords = (alpha: number) => (alpha === 1 ? 'the labels alone' : alpha === 0 ? 'the teacher alone' : alpha === 0.5 ? 'half each' : `labels weighted ${alpha}`);

/** What the trainer computes on one batch: two models, two losses, and the weight that mixes them. */
export function LossDrawing({ weights, usual, temperature }: { weights: number[]; usual: number; temperature: number }) {
  const [alpha, setAlpha] = useState(usual);
  const rest = Number((1 - alpha).toFixed(4));
  return (
    <Figure
      title="From one batch to one loss"
      label="A diagram of the distillation loss. The teacher and the student read the same tokens. The teacher is kept fixed and the student is trained. The teacher loss compares their two distributions after both sets of scores are divided by the temperature, the label loss compares the student's scores as they are with the labels, and a weight mixes the two. The weight can be changed."
    >
      <Controls>
        <Choice legend="Weight of the labels, α" options={weights.map(a => ({ value: a, label: `${a}, ${mixInWords(a)}` }))} value={alpha} onChange={setAlpha} />
      </Controls>
      <Panel>
        <Diagram
          width={660}
          height={308}
          label={`The tokens of one batch go to the teacher and to the student. The teacher's scores are divided by the temperature T and passed through a softmax, which gives the soft target. The student's scores are divided by the same T and passed through a log-softmax. The teacher loss is T squared times the divergence between the two, and is weighted by ${rest}. The student's same scores, not divided, go with the labels into a cross-entropy, the label loss, weighted by ${alpha}. The two weighted losses are added.`}
        >
          <Words x={8} y={96} strong>tokens</Words>
          <Words x={8} y={111}>one batch</Words>
          <Wire d="M70 100H80" arrow={false} />
          <Tap x={80} y={100} />
          <Wire d="M80 100V44H90" />
          <Wire d="M80 100V150H90" />

          <Box x={94} y={22} w={104} h={44} look="outline" name="Teacher" sub="kept fixed" />
          <Wire d="M198 44H238" />
          <Words x={219} y={36} anchor="middle">scores</Words>
          <Box x={242} y={22} w={132} h={44} name="÷ T, softmax" sub="the soft target" />
          <Wire d="M374 44H466V71" />

          <Words x={308} y={93} anchor="middle">the same T for both,</Words>
          <Words x={308} y={108} anchor="middle">{temperature} by default</Words>

          <Box x={94} y={128} w={104} h={44} tone="blue" name="Student" sub="trained" />
          <Wire d="M198 150H238" />
          <Words x={219} y={142} anchor="middle">scores</Words>
          <Tap x={218} y={150} />
          <Box x={242} y={128} w={132} h={44} name="÷ T, log-softmax" />
          <Wire d="M374 150H466V123" />

          <Box x={400} y={75} w={132} h={44} name="teacher loss" sub="T² × KL divergence" />
          <Words x={466} y={172} anchor="middle">both over the graded</Words>
          <Words x={466} y={186} anchor="middle">positions only</Words>
          <Box x={400} y={214} w={132} h={44} name="label loss" sub="cross-entropy, T = 1" />

          <Wire d="M218 150V236H396" />
          <Words x={308} y={228} anchor="middle">the same scores</Words>
          <Words x={8} y={294} strong>labels</Words>
          <Wire d="M56 290H466V262" />
          <Words x={260} y={282} anchor="middle">the token that came next</Words>

          <g opacity={rest === 0 ? 0.4 : undefined}>
            <Wire d="M532 97H584V157" />
            <Words x={592} y={124}>× (1 − α)</Words>
            <Words x={592} y={139} strong>= {rest}</Words>
          </g>
          <g opacity={alpha === 0 ? 0.4 : undefined}>
            <Wire d="M532 236H584V177" />
            <Words x={592} y={203}>× α</Words>
            <Words x={592} y={218} strong>= {alpha}</Words>
          </g>
          <Join x={584} y={167} />
          <Wire d="M594 167H620" />
          <Words x={626} y={171} strong>loss</Words>
        </Diagram>
        <Key items={[{ name: 'kept fixed: no gradient is kept for it', mark: 'outline' }, { name: 'trained', tone: 'blue' }]} />
      </Panel>
    </Figure>
  );
}

// ---- Who teaches whom ---------------------------------------------------------------------

export interface DrawnModel { name: string; blocks: number; width: number; weights: number; file: string }

/** One teacher and one student, drawn to the scale of their width and depth, with what passes between them in a step. */
export function TeacherAndStudent({ title, teacher, student }: { title: string; teacher: DrawnModel; student: DrawnModel }) {
  const across = 150 / Math.max(teacher.width, student.width), down = 72 / Math.max(teacher.blocks, student.blocks);
  const middle = 222, teacherAt = 76, studentAt = 186;
  const shape = (m: DrawnModel, y: number) => ({ x: middle - (m.width * across) / 2, y: y - (m.blocks * down) / 2, w: m.width * across, h: m.blocks * down });
  const t = shape(teacher, teacherAt), s = shape(student, studentAt);
  const size = (m: DrawnModel) => `${m.blocks} blocks, width ${m.width}`;
  return (
    <Figure
      title={title}
      label={`A diagram of one training step. ${teacher.name} is the teacher, with ${millions(teacher.weights)} weights, and is kept fixed. ${student.name} is the student, with ${millions(student.weights)} weights, and is trained. Both read the same batch of conversations.`}
      note="Each model is drawn as wide as its width and as tall as its number of blocks. The labels enter the loss too, as the drawing of the loss shows."
    >
      <Panel>
        <Diagram
          width={640}
          height={266}
          label={`One batch of conversations goes to the teacher (${teacher.name}, ${size(teacher)}) and to the student (${student.name}, ${size(student)}). Both distributions go into the loss, and the gradient of the loss changes the student's weights only.`}
        >
          <Words x={8} y={127} strong>one batch</Words>
          <Words x={8} y={142}>of conversations</Words>
          <Wire d="M114 131H126" arrow={false} />
          <Tap x={126} y={131} />
          <Wire d={`M126 131V${teacherAt}H${t.x - 4}`} />
          <Wire d={`M126 131V${studentAt}H${s.x - 4}`} />

          <Words x={middle} y={14} anchor="middle" strong>{teacher.name}</Words>
          <Words x={middle} y={29} anchor="middle">{size(teacher)}</Words>
          <Box {...t} look="outline" name="Teacher" />
          <Wire d={`M${t.x + t.w} ${teacherAt}H545V105`} />
          <Words x={421} y={teacherAt - 8} anchor="middle">the teacher’s distribution</Words>

          <Box {...s} tone="blue" name="Student" />
          <Words x={middle} y={s.y + s.h + 18} anchor="middle" strong>{student.name}</Words>
          <Words x={middle} y={s.y + s.h + 33} anchor="middle">{size(student)}</Words>
          <Wire d={`M${s.x + s.w} ${studentAt - 8}H545V157`} />
          <Words x={421} y={studentAt - 16} anchor="middle">the student’s distribution</Words>

          <Box x={490} y={109} w={110} h={44} name="loss" />
          <Wire d={`M600 131H624V${studentAt + 8}H${s.x + s.w + 4}`} dashed tone="blue" />
          <Words x={460} y={studentAt + 24} anchor="middle">gradient: only the student’s weights change</Words>
        </Diagram>
        <Key items={[{ name: 'kept fixed', mark: 'outline' }, { name: 'trained', tone: 'blue' }]} />
      </Panel>
      <Panel title="Weights">
        <Bars
          names="17rem"
          format={millions}
          rows={[
            { name: 'Teacher', detail: teacher.file, value: teacher.weights, tone: 'soft' },
            { name: 'Student', detail: student.file, value: student.weights, tone: 'blue' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Both losses of one batch -------------------------------------------------------------

interface ComputedTwice { asTheTrainerComputesIt: number; in32Bits: number }

/** The two losses of one batch by the trainer's code path and in 32 bits, and the teacher loss read as a cross-entropy. */
export function LossesOfOneBatch({ gradedTokens, temperature, labelLoss, teacherLoss, crossEntropy, entropy }: { gradedTokens: number; temperature: number; labelLoss: ComputedTwice; teacherLoss: ComputedTwice; crossEntropy: number; entropy: number }) {
  return (
    <Figure
      title={`Both losses on one batch of ${n(gradedTokens)} graded tokens`}
      label="A bar chart of the label loss and the teacher loss as the trainer computes them, each beside the same loss computed in 32 bits, and a bar that splits the student's cross-entropy against the teacher's softened distribution into the teacher's entropy and the divergence."
    >
      <Panel title="As the trainer computes it, in nats per graded token">
        <Bars
          names="15rem"
          format={f4}
          rows={[
            { name: 'Label loss', detail: `in 32 bits ${f4(labelLoss.in32Bits)}`, value: labelLoss.asTheTrainerComputesIt, against: labelLoss.in32Bits, tone: 'aqua' },
            { name: `Teacher loss, at temperature ${temperature}`, detail: `in 32 bits ${f4(teacherLoss.in32Bits)}`, value: teacherLoss.asTheTrainerComputesIt, against: teacherLoss.in32Bits, tone: 'orange' },
          ]}
        />
        <Key items={[{ name: 'the same loss computed in 32 bits', mark: 'tick' }]} />
      </Panel>
      <Panel title={`The student’s cross-entropy against the teacher’s distribution, both at temperature ${temperature}`} total={`${f4(crossEntropy)} nats per graded token`}>
        <Shares
          format={f4}
          parts={[
            { name: 'the teacher’s entropy', value: entropy, tone: 'soft' },
            { name: 'the divergence of the student from the teacher', value: crossEntropy - entropy, tone: 'orange' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The gradients, by temperature --------------------------------------------------------

interface AtATemperature { temperature: number; teacherLoss: number; withTheFactor: number; withoutTheFactor: number; cosine: number }
export interface GradientsOfAPair { student: string; teacher?: string; labelLoss: number; labelGradient: number; temperatures: AtATemperature[] }

/** The gradient of the teacher loss at several temperatures, without and with the factor T squared, beside the label loss's gradient. */
export function GradientsByTemperature({ pairs }: { pairs: GradientsOfAPair[] }) {
  const [chosen, setChosen] = useState(0);
  const pair = pairs[chosen];
  const along = (value: (r: AtATemperature) => number) => pair.temperatures.map(r => ({ x: r.temperature, y: value(r) }));
  const x = { title: 'Temperature T', log: true, ticks: pair.temperatures.map(r => r.temperature), format: (v: number) => String(v) };
  const atOne = pair.temperatures.find(r => r.temperature === 1);
  const byTheRule = atOne ? along(r => atOne.withoutTheFactor / r.temperature ** 2) : [];
  const bare = [...along(r => r.withoutTheFactor), ...byTheRule].map(p => p.y);
  const ends: [number, number] = [Math.min(...bare) / 1.4, Math.max(...bare) * 1.4];
  const powersOfTen: number[] = [];
  for (let k = Math.ceil(Math.log10(ends[0])); k <= Math.floor(Math.log10(ends[1])); k++) powersOfTen.push(10 ** k);
  const length = (v: number) => (powersOfTen.includes(v) ? String(v) : v.toPrecision(3));
  const loss = (v: number) => (Number.isInteger(v) ? String(v) : f3(v));
  return (
    <Figure
      title="The gradient of each part of the loss, by temperature"
      status={pair.teacher ? `under ${pair.teacher}` : undefined}
      label="Four line charts against the temperature: the length of the gradient of the teacher loss without the factor T squared, beside what a rule of one over T squared would give; the same length with the factor, beside the length of the label loss's gradient; the cosine between the two gradients; and the teacher loss beside the label loss."
      note={`Every length is over all the student’s weights. The temperature axis is logarithmic in each chart, and in the first chart the length axis is too${atOne ? ', so a length that falls as 1/T² lies on the dashed straight line' : ''}.`}
    >
      {pairs.length > 1 && (
        <Controls>
          <Choice legend="Student" options={pairs.map((p, i) => ({ value: i, label: p.student }))} value={chosen} onChange={setChosen} />
        </Controls>
      )}
      <Panel title="Without the factor T²">
        <Lines
          height={200}
          x={x}
          y={{ title: 'Length of the gradient of the teacher loss', log: true, domain: ends, ticks: powersOfTen, format: length }}
          series={[
            { name: 'Measured', tone: 'orange', points: along(r => r.withoutTheFactor) },
            ...(atOne ? [{ name: 'The length at temperature 1, divided by T²', tone: 'soft' as Tone, dashed: true, points: byTheRule }] : []),
          ]}
        />
      </Panel>
      <Panel title="With the factor T², as it stands in the loss">
        <Lines
          height={170}
          x={x}
          y={{ title: 'Length of the gradient' }}
          series={[{ name: 'Gradient of the teacher loss', tone: 'orange', points: along(r => r.withTheFactor) }]}
          levels={[{ value: pair.labelGradient, name: 'Gradient of the label loss, which has no temperature' }]}
        />
      </Panel>
      <Panel title="Whether the two parts pull the weights the same way">
        <Lines
          height={170}
          x={x}
          y={{ title: 'Cosine between the gradient of the teacher loss and that of the label loss' }}
          series={[{ name: 'Cosine', tone: 'orange', points: along(r => r.cosine) }]}
          levels={[{ value: 0, name: 'Unrelated directions' }]}
        />
      </Panel>
      <Panel title="The two losses">
        <Lines
          height={170}
          x={x}
          y={{ title: 'Loss in nats per graded token', format: loss }}
          series={[{ name: 'Teacher loss, with the factor T²', tone: 'orange', points: along(r => r.teacherLoss) }]}
          levels={[{ value: pair.labelLoss, name: 'Label loss, which has no temperature' }]}
        />
      </Panel>
    </Figure>
  );
}

// ---- The released pair --------------------------------------------------------------------

interface PairOnATextSet { name: string; studentLoss: number; teacherLoss: number; teacherMinusStudent: number; error: number; sameTopToken: number; distance: number }

/** The default teacher against the default student on each set of text, before any training here. */
export function ReleasedPair({ sets }: { sets: PairOnATextSet[] }) {
  return (
    <Figure
      title="The default teacher against the default student"
      label="A dot chart of the teacher's loss minus the student's on each set of text, with its standard error, and two bar charts: the share of positions where the two models have the same most probable token, and the distance between their distributions."
      note="Each ± is one standard error, over the conversations. Its line through the dot is hidden where it is shorter than the dot. A share or a distance is taken inside each conversation and then averaged over the conversations."
    >
      <Panel title="The teacher’s loss on the labels, minus the student’s">
        <Dots
          names="13rem"
          axis="difference in loss per conversation"
          format={v => signed(v)}
          formatError={f3}
          formatTick={signedTick}
          reference={{ value: 0, name: 'no difference' }}
          rows={sets.map(s => ({ name: s.name, detail: `student ${f3(s.studentLoss)}, teacher ${f3(s.teacherLoss)}`, value: s.teacherMinusStudent, error: s.error }))}
        />
      </Panel>
      <Panel title="Graded positions where their most probable token is the same">
        <Bars names="13rem" domain={[0, 1]} format={v => pct(v, 1)} rows={sets.map(s => ({ name: s.name, value: s.sameTopToken }))} />
      </Panel>
      <Panel title="Distance between them, in nats per graded token">
        <Bars names="13rem" format={f3} rows={sets.map(s => ({ name: s.name, value: s.distance }))} />
      </Panel>
    </Figure>
  );
}

// ---- The small students at their last step ------------------------------------------------

export interface SmallStudent {
  name: string; tone: Tone; loss: number; lossError: number;
  /** The mean difference in loss from the student trained on the labels alone, conversation by conversation. Absent for that student itself. */
  againstTheLabelsAlone: { mean: number; se: number } | null;
  distance: number; sameTopToken: number;
}

/** Every small student's last saved weights: its loss against the labels-alone student's, and how close it is to the teacher. */
export function SmallStudentsAtTheEnd({ teacherLoss, students }: { teacherLoss: number; students: SmallStudent[] }) {
  return (
    <Figure
      title="Each small student’s last saved weights"
      label="Three dot charts over the small students: the loss on the labels as a difference from the student trained on the labels alone, with its standard error; the distance from the teacher; and the share of positions with the same most probable token as the teacher."
      note="In the first chart the dashed line is the student trained on the labels alone, and a dot left of it is a lower loss. Each ± is one standard error, over the conversations. Its line through the dot is hidden where it is shorter than the dot. A share or a distance is taken inside each conversation and then averaged over the conversations."
    >
      <Panel title="Loss on the labels, against the student trained on the labels alone" total={`the teacher’s own loss ${f3(teacherLoss)}`}>
        <Dots
          names="13rem"
          axis="difference in loss per conversation"
          format={v => signed(v)}
          formatError={f3}
          formatTick={signedTick}
          reference={{ value: 0 }}
          rows={students.map(s => ({
            name: s.name,
            detail: `loss ${f3(s.loss)} ± ${f3(s.lossError)}`,
            tone: s.tone,
            value: s.againstTheLabelsAlone?.mean ?? 0,
            error: s.againstTheLabelsAlone?.se,
            shown: s.againstTheLabelsAlone ? undefined : '0',
          }))}
        />
      </Panel>
      <Panel title="Distance from the teacher at temperature 1">
        <Dots names="13rem" axis="divergence in nats per graded token" format={f3} rows={students.map(s => ({ name: s.name, tone: s.tone, value: s.distance }))} />
      </Panel>
      <Panel title="Same most probable token as the teacher">
        <Dots names="13rem" axis="share of graded positions" format={v => pct(v, 1)} formatTick={v => pct(v)} rows={students.map(s => ({ name: s.name, tone: s.tone, value: s.sameTopToken }))} />
      </Panel>
    </Figure>
  );
}

// ---- The default run ----------------------------------------------------------------------

interface ChangeOnATextSet {
  name: string; lossBefore: number; lossChange: number; lossChangeError: number; teacherMinusStudentBefore: number;
  distanceBefore: number; distanceChange: number; distanceChangeError: number; sameTopTokenBefore: number; sameTopTokenAfter: number;
}

/** What the default run did to the dense model on each set of text, against the same model before the run. */
export function DefaultRunChanges({ sets }: { sets: ChangeOnATextSet[] }) {
  return (
    <Figure
      title="The dense model after the default run, against itself before"
      label="Two dot charts of the change the default run made on each set of text, in the loss on the labels and in the distance from the teacher, each with its standard error, and a bar chart of the share of positions with the same most probable token as the teacher after the run, beside the share before."
      note="A dashed line is the dense model before the run. Each ± is one standard error, over the conversations. Its line through the dot is hidden where it is shorter than the dot. A share or a distance is taken inside each conversation and then averaged over the conversations."
    >
      <Panel title="Change in loss on the labels">
        <Dots
          names="13rem"
          axis="change in loss per conversation"
          format={v => signed(v, 4)}
          formatError={f4}
          formatTick={signedTick}
          reference={{ value: 0 }}
          rows={sets.map(s => ({ name: s.name, detail: `before ${f3(s.lossBefore)}`, value: s.lossChange, error: s.lossChangeError, against: s.teacherMinusStudentBefore }))}
        />
        <Key items={[{ name: 'where the teacher’s loss lies', mark: 'tick' }]} />
      </Panel>
      <Panel title="Change in distance from the teacher">
        <Dots
          names="13rem"
          axis="change in nats per graded token"
          format={v => signed(v, 4)}
          formatError={f4}
          formatTick={signedTick}
          reference={{ value: 0 }}
          rows={sets.map(s => ({ name: s.name, detail: `before ${f3(s.distanceBefore)}`, value: s.distanceChange, error: s.distanceChangeError }))}
        />
      </Panel>
      <Panel title="Graded positions with the same most probable token as the teacher, after the run">
        <Bars
          names="13rem"
          domain={[0, 1]}
          format={v => pct(v, 1)}
          rows={sets.map(s => ({ name: s.name, detail: `before ${pct(s.sameTopTokenBefore, 1)}`, value: s.sameTopTokenAfter, against: s.sameTopTokenBefore }))}
        />
        <Key items={[{ name: 'before the run', mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}
