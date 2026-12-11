import { useState, type ReactNode } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Frame, Heat, Join, Key, Lines, Panel, Tap, Wire, Words, type Tone } from '../figures';
import { Choice } from '../stage';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
/** A share written in percent without its sign, for a chart whose heading gives the unit. */
const points = (v: number, digits = 1) => (v * 100).toFixed(digits);
const signed = (v: number, digits = 1) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const signedCount = (v: number) => `${v < 0 ? '−' : '+'}${n(Math.abs(v))}`;
const minus = (v: number, digits = 1) => v.toFixed(digits).replace('-', '−');
const RAISED = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const powerOfTen = (v: number) => {
  const power = Math.round(Math.log10(v));
  return power >= 0 ? n(10 ** power) : `10⁻${[...String(-power)].map(c => RAISED[Number(c)]).join('')}`;
};

// One colour for each set of weights in the half of the lesson that scores them: blue is the
// released chat model, aqua the same model with the exam adapter merged in, orange the model before
// fine-tuning, and the quiet grey whatever is quoted or never looks at a question (the README's
// figure, the answer key, a blind pick). In the half about the server one reply is sorted into
// fields: orange is the thought, blue the answer, aqua a tool call.
export const RELEASED: Tone = 'blue', WITH_ADAPTER: Tone = 'aqua', BEFORE_FINE_TUNING: Tone = 'orange', QUOTED: Tone = 'soft';
const THOUGHT: Tone = 'orange', ANSWER: Tone = 'blue', TOOL_CALL: Tone = 'aqua';

// ---- The path of one request ------------------------------------------------------------

/** What `chat_completions` does with one request, step by step, with the lesson that read each step. */
export function RequestPath() {
  const steps = [
    { name: 'The chat template', sub: 'the messages become one string', lesson: 'lesson 2', flow: ['one string of text, ending where', 'the assistant’s turn opens'] },
    { name: 'The tokenizer', sub: 'text to token ids', lesson: 'lesson 1', flow: ['the token ids of the prompt'] },
    { name: 'The generation loop', sub: 'one pass of the model for each new token', lesson: 'lesson 6', flow: ['new token ids, one at a time'] },
    { name: 'The tokenizer, the other way', sub: 'token ids to pieces of text', lesson: 'lesson 1', flow: ['a line for each piece as it is ready,', 'or one JSON object at the end'] },
  ];
  const first = 98, pitch = 90, h = 46, last = first + steps.length * pitch;
  return (
    <Figure
      title="The path of one request, and the lessons it passes through"
      label="A diagram of one request to the server. A client program sends a list of messages as JSON. Inside the server the chat template turns the messages into one string, the tokenizer turns the string into token ids, the generation loop adds new token ids one at a time, and the tokenizer turns those back into pieces of text. The text goes back to the client as one line for each piece, or as one JSON object at the end."
    >
      <Panel>
        <Diagram width={660} height={last + h + 8} label="From top to bottom: the client program, then the four steps inside the server (the chat template, the tokenizer, the generation loop, the tokenizer the other way), then the client program again. Between the steps the drawing names what is handed on.">
          <Frame x={96} y={first - 10} w={552} h={steps.length * pitch - 26} name="scripts/serve_openai_api.py" />
          <Box x={190} y={8} w={260} h={h} look="outline" name="A client program" sub="sends one HTTP request" />
          <Wire d={`M320 ${8 + h}V${first - 4}`} />
          <Words x={334} y={66} strong>POST /v1/chat/completions</Words>
          <Words x={334} y={81}>JSON: a list of messages, and settings</Words>
          {steps.map((s, i) => {
            const y = first + i * pitch;
            return (
              <g key={s.name}>
                <Box x={190} y={y} w={260} h={h} name={s.name} sub={s.sub} tone={i === 2 ? RELEASED : undefined} />
                <Words x={176} y={y + h / 2 + 4} anchor="end">{s.lesson}</Words>
                <Wire d={`M320 ${y + h}V${y + pitch - 4}`} />
                {s.flow.map((line, k) => <Words key={line} x={334} y={y + h + (s.flow.length === 1 ? 26 : 20) + 14 * k}>{line}</Words>)}
              </g>
            );
          })}
          <Box x={190} y={last} w={260} h={h} look="outline" name="The client program" sub="reads the reply" />
        </Diagram>
        <Key items={[{ name: 'the client, outside the server', mark: 'outline' }, { name: 'the model at work', tone: RELEASED }]} />
      </Panel>
    </Figure>
  );
}

// ---- Eight prompts, four seeds ----------------------------------------------------------

/** How many tokens two sampled replies to one prompt have in common before they part. */
export function RepliesInCommon({ prompts, replies }: { prompts: { name: ReactNode; mean: number; most: number }[]; replies: number }) {
  const pairs = (replies * (replies - 1)) / 2;
  return (
    <Figure
      title="How long two sampled replies to one prompt stay the same"
      label={`A bar chart with one row for each of the ${prompts.length} prompts: the number of tokens that two sampled replies to the prompt share at the start, as the mean of the ${pairs} pairs of the ${replies} replies, with the pair that shares the most marked.`}
    >
      <Panel title={`Tokens two replies share at the start: the mean of the ${pairs} pairs of ${replies} replies, and the most`}>
        <Bars names="17rem" format={v => v.toFixed(1)} rows={prompts.map(p => ({ name: p.name, value: p.mean, against: p.most, shown: `${p.mean.toFixed(1)}, most ${p.most}`, tone: RELEASED }))} />
        <Key items={[{ name: 'the pair that shares the most', mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

// ---- How one question is scored ---------------------------------------------------------

/** The scorer's arithmetic for one question: a forward pass for each candidate, the log-probabilities of the candidate's tokens summed, the highest sum compared with the key. */
export function ScoringDrawing() {
  const tokens = ['token 1', 'token 2', '…', 'token T'];
  return (
    <Figure
      title="How one question is scored"
      label="A diagram of the scoring of one multiple-choice question. For each candidate answer the model reads the question followed by the candidate. The log-probabilities of the candidate's tokens, each given all the text before it, are summed to the candidate's score. The candidate with the highest score is the model's pick, and the question counts as right when the answer key names the same candidate."
    >
      <Panel>
        <Diagram width={640} height={364} label="Inside a frame that repeats once for each candidate: the question in its wrapper, read as context, then the candidate's tokens, each of which gets a log-probability. A plus sign sums them to the candidate's score. Below the frame: the highest score is the pick, and the pick is right if the answer key agrees.">
          <Frame x={4} y={4} w={548} h={282} name="once for each candidate of the question" />
          <Words x={12} y={22}>read as context, not scored</Words>
          <Words x={256} y={22}>one candidate, scored token by token</Words>
          <Box x={12} y={30} w={236} h={40} look="outline" name="The question, in its wrapper" />
          {tokens.map((t, i) => <Box key={t} x={256 + 72 * i} y={30} w={68} h={40} r={6} tone={RELEASED} name={t} />)}
          {[0, 1, 3].map(i => <Wire key={i} d={`M${290 + 72 * i} 70V96`} />)}
          <Box x={256} y={100} w={284} h={44} name="log-probability of each token" sub="given the question and the tokens before it" />
          <Wire d="M398 144V160" arrow={false} />
          <Join x={398} y={172} />
          <Words x={381} y={176} anchor="end">summed over the T tokens</Words>
          <Wire d="M398 182V204" />
          <Box x={298} y={208} w={200} h={44} lit name="The candidate’s score" sub="a sum of negative numbers" />
          <Wire d="M298 230H130V308" />
          <Box x={12} y={312} w={250} h={44} name="The highest score is the pick" sub="nothing is generated or sampled" />
          <Wire d="M262 334H326" />
          <Box x={330} y={312} w={298} h={44} lit name="Right if the answer key agrees" sub="accuracy: the share of questions answered right" />
        </Diagram>
        <Key items={[{ name: 'read, not scored', mark: 'outline' }, { name: 'scored', tone: RELEASED }]} />
      </Panel>
    </Figure>
  );
}

// ---- One count of a test, made three times ----------------------------------------------

export interface CountOfATest { name: string; detail: string; accuracy: number; error: number; tone: Tone }

/** The accuracy of the released chat model on one test as the README gives it and as two programs count it here. */
export function OneTestThreeCounts({ questions, guessing, version, counts }: { questions: number; guessing: number; version: string; counts: CountOfATest[] }) {
  return (
    <Figure
      title="ARC-Easy, the released chat model: the README’s figure and two counts made here"
      status={`harness version ${version}`}
      label={`A dot chart of the released chat model's accuracy on the ${n(questions)} questions of ARC-Easy, each with its standard error: ${counts.map(c => c.name).join(', ')}. A dashed line marks what guessing scores.`}
      note="The line through a dot is one standard error either side."
    >
      <Panel title={`Accuracy, % of the ${n(questions)} questions`}>
        <Dots
          names="16rem"
          axis="accuracy, %"
          format={v => points(v, 2)}
          formatError={e => points(e)}
          formatTick={v => points(v, 0)}
          reference={{ value: guessing, name: 'what guessing scores' }}
          rows={counts.map(c => ({ name: c.name, detail: c.detail, value: c.accuracy, error: c.error, tone: c.tone }))}
        />
      </Panel>
    </Figure>
  );
}

// ---- What a wrapper puts in front of a candidate ----------------------------------------

const START_TOKEN = '<|im_start|>';

/** The text the model reads before a candidate under each wrapper, as the pieces the wrapper keeps and the pieces it leaves out. */
export function WrapperPieces({ wrappers }: { wrappers: { name: string; read: string; scored: string }[] }) {
  const [at, setAt] = useState(0);
  const w = wrappers[Math.min(at, wrappers.length - 1)];
  const spaced = w.scored.startsWith(' ');
  const pieces = [
    { x: 10, w: 104, name: START_TOKEN, lines: ['the start token'], kept: w.read.startsWith(START_TOKEN) },
    { x: 120, w: 62, name: 'user ↵', lines: ['user turn', 'opens'], kept: w.read.startsWith(`${START_TOKEN}user\n`) },
    { x: 188, w: 104, name: 'Question: …', sub: 'Answer:', lines: ['the task file’s', 'text'], kept: w.read.includes('Question:') },
    { x: 298, w: 156, name: '<|im_end|> ↵', sub: `${START_TOKEN}assistant ↵`, lines: ['the turn ends, the', 'assistant’s turn opens'], kept: w.read.includes(`<|im_end|>\n${START_TOKEN}assistant\n`) },
    { x: 460, w: 74, name: '<think>', sub: '</think>', lines: ['empty thinking', 'block'], kept: w.read.includes('<think>') },
  ];
  const said = (kept: boolean) => pieces.filter(p => p.kept === kept).map(p => p.lines.join(' ')).join(', ');
  return (
    <Figure
      title="What the model reads before a candidate, wrapper by wrapper"
      label="A diagram of the text in front of a candidate answer under one of four wrappers, which can be chosen. The text is drawn as five pieces in order: the start token, the opening of the user turn, the task file's question, the end of the turn with the opening of the assistant's turn, and an empty thinking block. A wrapper keeps some pieces and leaves others out. The candidate follows and is the only part that is scored."
    >
      <Controls>
        <Choice legend="Wrapper" options={wrappers.map((x, i) => ({ value: i, label: x.name }))} value={at} onChange={setAt} />
      </Controls>
      <Panel>
        <Diagram width={660} height={132} label={`${w.name}. Kept: ${said(true)}. Left out: ${said(false) || 'nothing'}. The candidate follows ${spaced ? 'after a space' : 'with no space before it'}.`}>
          <Words x={10} y={16}>read by the model before the candidate</Words>
          <Wire d="M10 24H534" arrow={false} />
          <Words x={540} y={16} strong>scored</Words>
          <Wire d="M540 24H650" arrow={false} />
          {pieces.map(p => (
            <g key={p.name}>
              <Box x={p.x} y={34} w={p.w} h={46} r={6} look={p.kept ? 'outline' : 'dashed'} dim={!p.kept} name={p.name} sub={p.sub} />
              {p.lines.map((line, i) => <Words key={line} x={p.x + p.w / 2} y={98 + 14 * i} anchor="middle">{line}</Words>)}
            </g>
          ))}
          <Box x={540} y={34} w={110} h={46} r={6} tone={RELEASED} name="a candidate" sub={spaced ? 'after a space' : 'no space first'} />
          <Words x={595} y={98} anchor="middle">one of the</Words>
          <Words x={595} y={112} anchor="middle">candidates</Words>
        </Diagram>
        <Key items={[{ name: 'kept by this wrapper, read', mark: 'outline' }, { name: 'left out by this wrapper', mark: 'dashed' }, { name: 'scored', tone: RELEASED }]} />
      </Panel>
    </Figure>
  );
}

export interface AccuracyOfAWrapper { name: string; accuracy: number; error: number }

/** The accuracy under each wrapper for the released chat model and for the released pretrained model, and each wrapper's change against the first as a pair. */
export function AccuracyByWrapper({ questions, guessing, released, before, changes }: {
  questions: number; guessing: number; released: AccuracyOfAWrapper[]; before: AccuracyOfAWrapper[];
  /** The change against the first of the released model's rows, as a share, with the standard error of the pair. */
  changes: { name: string; change: number; error: number }[];
}) {
  const all = [...released, ...before];
  const low = Math.min(guessing, ...all.map(r => r.accuracy - r.error)), high = Math.max(guessing, ...all.map(r => r.accuracy + r.error));
  const pad = (high - low) * 0.08;
  const accuracy = (rows: AccuracyOfAWrapper[], tone: Tone) => (
    <Dots
      names="15rem"
      axis="accuracy, %"
      domain={[low - pad, high + pad]}
      format={v => points(v)}
      formatTick={v => points(v, 0)}
      reference={{ value: guessing }}
      rows={rows.map(r => ({ name: r.name, value: r.accuracy, error: r.error, tone }))}
    />
  );
  return (
    <Figure
      title={`ARC-Easy under each wrapper: accuracy on the same ${n(questions)} questions`}
      label={`Dot charts of the accuracy on ARC-Easy under each wrapper, with standard errors and a line at what guessing scores, for the released chat model${before.length ? ' and for the released pretrained model' : ''}. A last chart gives the change of the released model's accuracy against its first row, in points, with the standard error of the pair.`}
      note={`The line through a dot is one standard error either side${changes.length ? ', in the last chart that of the pair' : ''}. The dashed line is what guessing scores, ${pct(guessing)}${changes.length ? ', and in the last chart no change' : ''}.`}
    >
      <Panel title="The released chat model: accuracy, %">{accuracy(released, RELEASED)}</Panel>
      {before.length > 0 && <Panel title="The released pretrained model: accuracy, %">{accuracy(before, BEFORE_FINE_TUNING)}</Panel>}
      {changes.length > 0 && (
        <Panel title={`The released chat model against its row “${released[0].name}”, question by question`}>
          <Dots
            names="15rem"
            axis="change in accuracy, points"
            format={v => signed(v)}
            formatError={e => e.toFixed(1)}
            formatTick={v => (v === 0 ? '0' : signed(v, 0))}
            reference={{ value: 0 }}
            rows={changes.map(c => ({ name: c.name, value: c.change * 100, error: c.error * 100, tone: RELEASED }))}
          />
        </Panel>
      )}
    </Figure>
  );
}

// ---- Short answers and long ones --------------------------------------------------------

export interface PickingRule {
  name: string;
  /** Whether the rule looks at the question at all. */
  reads: boolean;
  accuracy: number;
  /** The share of its picks that are a shortest candidate and a longest one. Left out where the rule fixes them by definition. */
  shortest?: number;
  longest?: number;
}

/** Each way of picking a candidate: how often it is right, and how often its pick is a shortest or a longest candidate, beside the answer key. */
export function PicksByRule({ rules, blind, answerKey }: { rules: PickingRule[]; blind: { accuracy: number; shortest: number; longest: number }; answerKey: { shortest: number; longest: number } }) {
  const tone = (r: PickingRule): Tone => (r.reads ? RELEASED : QUOTED);
  const most = Math.max(blind.shortest, blind.longest, answerKey.shortest, answerKey.longest, ...rules.flatMap(r => [r.shortest ?? 0, r.longest ?? 0]));
  const lengths = (pick: (r: { shortest?: number; longest?: number }) => number | undefined, ofKey: number) => (
    <Bars
      names="16rem"
      domain={[0, most]}
      format={v => pct(v)}
      rows={[...rules, { name: 'A pick made blind', reads: false, accuracy: blind.accuracy, shortest: blind.shortest, longest: blind.longest }].flatMap(r => {
        const share = pick(r);
        return share === undefined ? [] : [{ name: r.name, value: share, against: ofKey, tone: tone(r) }];
      })}
    />
  );
  return (
    <Figure
      title="Two rules on the same scores, beside rules that never read the question"
      label="Three bar charts. The first gives the accuracy of each rule for picking a candidate, with the accuracy of a blind pick marked. The second and third give the share of each rule's picks that are a shortest candidate and a longest candidate, with the share for the answer key marked."
      note="A rule that always takes the shortest or the longest candidate takes the first of them if several tie."
    >
      <Panel title="Accuracy">
        <Bars names="16rem" format={v => pct(v)} rows={rules.map(r => ({ name: r.name, value: r.accuracy, against: blind.accuracy, tone: tone(r) }))} />
        <Key items={[{ name: 'the released chat model’s scores', tone: RELEASED }, { name: 'never reads the question', tone: QUOTED }, { name: `a pick made blind, ${pct(blind.accuracy)}`, mark: 'tick' }]} />
      </Panel>
      <Panel title="Picks that are a shortest candidate" total={`the answer key ${pct(answerKey.shortest)}`}>
        {lengths(r => r.shortest, answerKey.shortest)}
      </Panel>
      <Panel title="Picks that are a longest candidate" total={`the answer key ${pct(answerKey.longest)}`}>
        {lengths(r => r.longest, answerKey.longest)}
        <Key items={[{ name: 'the answer key', mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

interface CandidatesOfALength { from: number; to: number | null; candidates: number; mean_sum: number; mean_per_token: number }

/** The mean score of the candidates of each length, as the sum and as the sum per token. */
export function ScoresByLength({ groups }: { groups: CandidatesOfALength[] }) {
  const name = (g: CandidatesOfALength) => (g.to === null ? `${g.from} tokens or more` : g.to === g.from ? `${g.from} ${g.from === 1 ? 'token' : 'tokens'}` : `${g.from} to ${g.to} tokens`);
  return (
    <Figure
      title="The score of a candidate, by its number of tokens"
      label="Two bar charts over the candidates grouped by their number of tokens: the mean of their summed log-probabilities, and the mean of the same sums divided by the number of tokens. Every value is below zero, and a longer bar is a lower score."
      note="Every bar runs to the left of zero, so a longer bar is a lower score."
    >
      <Panel title="Mean sum of the log-probabilities, in nats">
        <Bars names="15rem" format={v => minus(v)} rows={groups.map(g => ({ name: name(g), detail: `${n(g.candidates)} candidates`, value: g.mean_sum, tone: RELEASED }))} />
      </Panel>
      <Panel title="Mean of the sum divided by the number of tokens, in nats per token">
        <Bars names="15rem" format={v => minus(v)} rows={groups.map(g => ({ name: name(g), value: g.mean_per_token, tone: RELEASED }))} />
      </Panel>
    </Figure>
  );
}

/** Where in a question's list the model's pick falls, beside the answer key, and where the shortest candidates stand. */
export function PicksByPosition({ positions, answerKey, picks, shortest }: { positions: string[]; answerKey: number[]; picks: number[]; shortest: number[] }) {
  const most = Math.max(...answerKey, ...picks, ...shortest);
  return (
    <Figure
      title="By the position of the candidate in the question’s list"
      label="Two bar charts over the four positions of a candidate. The first gives the share of the questions in which the model's pick, by the highest sum, is at that position, with the share for the answer key marked. The second gives the share of the questions in which the position holds a shortest candidate."
      note="A few questions have three candidates or five. A fifth candidate is left out of these charts."
    >
      <Panel title="Questions in which the model’s pick, by the highest sum, is at this position">
        <Bars names="11rem" domain={[0, most]} format={v => pct(v)} rows={positions.map((p, i) => ({ name: p, detail: `key ${pct(answerKey[i])}`, value: picks[i], against: answerKey[i], tone: RELEASED }))} />
        <Key items={[{ name: 'the answer key', mark: 'tick' }]} />
      </Panel>
      <Panel title="Questions in which this position holds a shortest candidate">
        <Bars names="11rem" domain={[0, most]} format={v => pct(v)} rows={positions.map((p, i) => ({ name: p, value: shortest[i], tone: QUOTED }))} />
      </Panel>
    </Figure>
  );
}

// ---- Two sets of answers to the same questions ------------------------------------------

export interface PairOfAnswers {
  questions: number; both_right: number; only_the_first_right: number; only_the_second_right: number; neither_right: number;
  difference: number; standard_error_as_a_pair: number; standard_error_as_two_separate_tests: number;
}

/** The questions sorted by which of two models answers them right, and the difference in accuracy with its two standard errors. */
export function PairedAnswers({ test, first, second, pair }: { test: string; first: { name: string; tone: Tone }; second: { name: string; tone: Tone }; pair: PairOfAnswers }) {
  return (
    <Figure
      title={`${test}: two models on the same ${n(pair.questions)} questions`}
      label={`A bar chart of the ${n(pair.questions)} questions of ${test} by which of two models answers them right: both, only ${first.name}, only ${second.name}, or neither. A dot chart of the difference in accuracy between the two, drawn twice with its standard error computed in two ways.`}
      note="The line through a dot is one standard error either side, computed in the way the row names. The dashed line is no difference."
    >
      <Panel title="Questions, by which of the two answers them right">
        <Bars
          names="15rem"
          format={n}
          rows={[
            { name: 'Both', value: pair.both_right, tone: QUOTED },
            { name: `Only ${first.name}`, value: pair.only_the_first_right, tone: first.tone },
            { name: `Only ${second.name}`, value: pair.only_the_second_right, tone: second.tone },
            { name: 'Neither', value: pair.neither_right, tone: QUOTED },
          ]}
        />
      </Panel>
      <Panel title={`Accuracy of ${second.name} minus accuracy of ${first.name}, in points`}>
        <Dots
          names="15rem"
          axis="difference in accuracy, points"
          format={v => signed(v)}
          formatError={e => e.toFixed(1)}
          formatTick={v => (v === 0 ? '0' : signed(v, 0))}
          reference={{ value: 0 }}
          rows={[
            { name: 'Standard error as a pair', value: pair.difference * 100, error: pair.standard_error_as_a_pair * 100, tone: second.tone },
            { name: 'By the rule for two separate tests', value: pair.difference * 100, error: pair.standard_error_as_two_separate_tests * 100, tone: QUOTED },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- A test scored on one letter --------------------------------------------------------

export interface AnswersByLetter { name: string; tone: Tone; accuracy: number; error: number; picks: number[] }

/** The accuracy of each model on C-Eval, and how its picks are spread over the four letters beside the answer key. */
export function PicksByLetter({ questions, letters, models, answerKey }: { questions: number; letters: string[]; models: AnswersByLetter[]; answerKey: number[] }) {
  return (
    <Figure
      title="C-Eval: accuracy, and which letter is picked"
      label={`A dot chart of the accuracy on the ${n(questions)} questions of C-Eval (${models.map(m => m.name).join('; ')}), with standard errors and a line at what guessing among ${letters.length} letters scores. A grid of the share of the questions in which each letter is picked, with the share of each letter in the answer key.`}
      note="The line through a dot is one standard error either side. In the grid a bluer cell is a larger share."
    >
      <Panel title={`Accuracy, % of the ${n(questions)} questions`}>
        <Dots
          names="11rem"
          axis="accuracy, %"
          format={v => points(v)}
          formatTick={v => points(v, 0)}
          reference={{ value: 1 / letters.length, name: `what guessing among ${letters.length} letters scores` }}
          rows={models.map(m => ({ name: m.name, value: m.accuracy, error: m.error, tone: m.tone }))}
        />
      </Panel>
      <Panel title="Share of the questions, by letter">
        <Heat
          corner="Letter"
          names="13rem"
          domain={[0, 1]}
          rows={[...models.map(m => `Picked: ${m.name.toLowerCase()}`), 'In the answer key']}
          columns={letters}
          values={[...models.map(m => m.picks), answerKey]}
          format={v => pct(v, 0)}
        />
      </Panel>
    </Figure>
  );
}

// ---- The README's figures as counts -----------------------------------------------------

export interface CountedRuns {
  name: string;
  /** What the README gives for this cell, printed beside the panel's name. */
  quoted: string;
  /** The number of right answers the README's figure implies. */
  readme: number;
  runs: { name: string; right: number; tone: Tone }[];
}

/** Right answers counted by runs of the harness, each beside the count that a figure of the README implies. */
export function CountsAgainstTheReadme({ title, label, names, cells }: { title: string; label: string; names: string; cells: CountedRuns[] }) {
  return (
    <Figure title={title} label={label}>
      {cells.map((c, i) => (
        <Panel key={c.name} title={c.name} total={c.quoted}>
          <Dots
            names={names}
            axis="right answers"
            format={n}
            rows={c.runs.map(r => ({ name: r.name, value: r.right, against: c.readme, tone: r.tone, shown: `${n(r.right)}, ${r.right === c.readme ? 'the same' : signedCount(r.right - c.readme)}` }))}
          />
          {i === cells.length - 1 && <Key items={[{ name: 'the right answers the README’s figure implies', mark: 'tick' }]} />}
        </Panel>
      ))}
    </Figure>
  );
}

/** The number of questions the adapter gains on each test, by the README's two rows and by the runs made here. */
export function GainsOfTheAdapter({ tests }: { tests: { name: string; gains: { name: string; questions: number | null; tone: Tone }[] }[] }) {
  return (
    <Figure
      title="Questions the adapter gains"
      label={`Bar charts, one for each of ${tests.map(t => t.name).join(' and ')}, of the number of right answers of the model with the adapter minus the number of the released model: by the README's two rows, and by the runs made here with and without the template option.`}
    >
      {tests.map(t => (
        <Panel key={t.name} title={`${t.name}: right answers with the adapter minus right answers of the released model`}>
          <Bars names="18rem" format={signedCount} rows={t.gains.flatMap(g => (g.questions === null ? [] : [{ name: g.name, value: g.questions, tone: g.tone }]))} />
        </Panel>
      ))}
    </Figure>
  );
}

// ---- From a weight file to a folder -----------------------------------------------------

interface Converted {
  tensors_in_the_weight_file: number; tensors_the_library_s_class_expects: number; same_names_and_shapes: boolean; class_written_in_the_config: string;
  files: Record<string, number>; weight_file_megabytes: number;
  merged_adapter: { matrices_changed: number; matrices: number; adapter_megabytes: number };
}

/** The files that `save_pretrained` of a model writes. Every other file of the folder is written by the tokenizer's. */
const WRITTEN_WITH_THE_MODEL = ['config.json', 'generation_config.json', 'model.safetensors'];
const size = (bytes: number) => (bytes < 1e3 ? `${bytes} bytes` : bytes < 1e6 ? `${(bytes / 1e3).toFixed(1)} kB` : `${(bytes / 1e6).toFixed(1)} MB`);

/** What `convert_torch2transformers` does: the weight file is loaded into the library's own class, cast to 16 bits and saved, with the tokenizer's files, as one folder. */
export function ConverterDrawing({ weightFile, convert }: { weightFile: string; convert: Converted }) {
  const files = Object.keys(convert.files);
  const model = WRITTEN_WITH_THE_MODEL.filter(f => files.includes(f)), tokenizer = files.filter(f => !WRITTEN_WITH_THE_MODEL.includes(f));
  const m = convert.merged_adapter;
  const folder = 202, tall = 56 + 16 * Math.max(model.length, tokenizer.length) + 14;
  const list = (names: string[], x: number) => names.map((f, i) => (
    <g key={f}>
      <Words x={x} y={folder + 42 + 16 * i}>{f}</Words>
      <Words x={x + 264} y={folder + 42 + 16 * i} anchor="end">{size(convert.files[f])}</Words>
    </g>
  ));
  return (
    <Figure
      title="From a weight file to a folder the library loads"
      label={`A diagram of the converter. The weight file, ${convert.tensors_in_the_weight_file} tensors, is loaded strictly into the library's class ${convert.class_written_in_the_config}, built at MiniMind's sizes. The class is cast to 16-bit values and saved into a folder, and the tokenizer's files are saved beside it. A weight file with an adapter merged in can take the same path.`}
    >
      <Panel>
        <Diagram width={640} height={folder + tall + 8} label={`At the top the weight file ${weightFile}, and beside it, as an alternative, a weight file with an adapter merged in. Either is loaded into the class ${convert.class_written_in_the_config}. Below, the folder with its files: ${files.join(', ')}.`}>
          <Box x={12} y={12} w={260} h={46} look="outline" name={weightFile} sub={`${convert.tensors_in_the_weight_file} tensors, ${convert.weight_file_megabytes.toFixed(1)} MB`} />
          <Box x={320} y={12} w={308} h={46} look="dashed" name="or a file with an adapter merged in" sub={`a ${m.adapter_megabytes.toFixed(1)} MB adapter, added into ${m.matrices_changed} of ${m.matrices} matrices`} />
          <Wire d="M142 58V106" />
          <Wire d="M474 58V80H150" dashed />
          <Tap x={142} y={80} />
          <Words x={156} y={98}>strict load: every name and shape must match</Words>
          <Box x={12} y={110} w={260} h={50} tone={RELEASED} name={convert.class_written_in_the_config} sub="the library’s class at MiniMind’s sizes" />
          <Words x={286} y={132}>it expects {convert.tensors_the_library_s_class_expects} tensors,</Words>
          <Words x={286} y={147}>{convert.same_names_and_shapes ? 'with the same names and shapes' : 'not all of the same name and shape'}</Words>
          <Wire d={`M142 160V${folder - 4}`} />
          <Words x={156} y={184}>cast to 16-bit values, then saved</Words>
          <Box x={478} y={110} w={150} h={50} look="outline" name="The tokenizer" sub="from the folder model/" />
          <Wire d={`M553 160V${folder - 4}`} />
          <Words x={545} y={184} anchor="end">saved beside the weights</Words>
          <Frame x={12} y={folder} w={616} h={tall} name="the folder that other programs load" />
          <Words x={28} y={folder + 22} strong>written with the model</Words>
          {list(model, 28)}
          <Words x={336} y={folder + 22} strong>written with the tokenizer</Words>
          {list(tokenizer, 336)}
        </Diagram>
        <Key items={[{ name: 'read from disk', mark: 'outline' }, { name: 'the class the weights are loaded into', tone: RELEASED }, { name: 'only when an adapter was merged in first', mark: 'dashed' }]} />
      </Panel>
    </Figure>
  );
}

/** Three differences in a logit, on one logarithmic axis: what converting costs, what merging an adapter costs, and what the adapter itself does. */
export function LogitDifferences({ classes, merged, adapter }: { classes: { largest_logit_difference: number; largest_logit: number; positions: number; texts: number }; merged: number; adapter: number }) {
  const written = (v: number) => (v < 0.001 ? v.toFixed(5) : v < 1 ? v.toFixed(3) : v.toFixed(1));
  // The axis runs between even powers of ten, so that both of its ends are among the ticks it names.
  const least = Math.floor(Math.log10(Math.min(classes.largest_logit_difference, merged, adapter))), most = Math.ceil(Math.log10(Math.max(classes.largest_logit_difference, merged, adapter)));
  const ends: [number, number] = [10 ** (least % 2 === 0 ? least : least - 1), 10 ** (most % 2 === 0 ? most : most + 1)];
  return (
    <Figure
      title="How far a logit moves: converting, merging, and the adapter itself"
      label="A dot chart on a logarithmic axis of the largest difference in a logit between three pairs of models: the library's class against the repository's class with the same weights, the model with the adapter merged in against the model with the adapter kept beside its weights, and the model with the adapter against the model without it."
      note={`Every row is over the same ${classes.texts} prompts, ${classes.positions} positions in all.`}
    >
      <Panel title="Largest difference in a logit" total={`the largest size of a logit is ${classes.largest_logit.toFixed(1)}`}>
        <Dots
          names="17rem"
          log
          domain={ends}
          axis="largest difference in a logit, on a logarithmic axis"
          format={written}
          formatTick={v => (Math.round(Math.log10(v)) % 2 === 0 ? powerOfTen(v) : '')}
          rows={[
            { name: 'The library’s class against the repository’s', value: classes.largest_logit_difference, tone: RELEASED },
            { name: 'Adapter merged in against kept beside', value: merged, tone: WITH_ADAPTER },
            { name: 'With the adapter against without it', value: adapter, tone: WITH_ADAPTER },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Two ways back to the client --------------------------------------------------------

/** The two branches of `chat_completions`: generation that runs to its end and is sent as one object, and generation in a thread whose pieces are sent as they are decoded. */
export function WaysBack() {
  const one = [
    { name: 'model.generate', sub: 'runs to its end inside the request' },
    { name: 'Decode the new tokens', sub: 'all of them, to one string' },
    { name: 'parse_response', sub: 'a regular expression over the finished text' },
    { name: 'One JSON object', sub: 'sent when all of that is done' },
  ];
  const stream = [
    { name: 'model.generate', sub: 'runs in a thread of its own' },
    { name: 'The streamer', sub: 'decodes, and queues each piece of text' },
    { name: 'The response reads the queue', sub: 'and sorts each piece into a field' },
    { name: 'One line for each piece', sub: 'data: {…}, then an empty line' },
  ];
  const lane = (steps: { name: string; sub: string }[], x: number) => steps.map((s, i) => (
    <g key={s.name}>
      <Box x={x} y={86 + 70 * i} w={270} h={46} name={s.name} sub={s.sub} tone={i === 0 ? RELEASED : undefined} look={i === steps.length - 1 ? 'outline' : 'solid'} />
      {i < steps.length - 1 && <Wire d={`M${x + 135} ${132 + 70 * i}V${152 + 70 * i}`} />}
    </g>
  ));
  return (
    <Figure
      title="Two ways back to the client"
      label="A diagram of the two branches of the server, chosen by the request's stream field. With stream false, generation runs to its end, all new tokens are decoded to one string, a regular expression sorts the finished text, and one JSON object is sent. With stream true, the default, generation runs in a thread of its own, a streamer decodes the tokens and puts each piece of text on a queue, the response reads the queue and sorts each piece into a field, and one line is sent for each piece."
    >
      <Panel>
        <Diagram width={640} height={350} label="At the top the stream field of the request. On the left the four steps of a reply in one piece, on the right the four steps of a streamed reply.">
          <Box x={200} y={10} w={240} h={40} lit name="stream" sub="a field of the request" />
          <Wire d="M200 30H147V82" />
          <Words x={174} y={22} anchor="middle">false</Words>
          <Wire d="M440 30H493V82" />
          <Words x={448} y={22}>true, the default</Words>
          <Words x={12} y={72} strong>In one piece</Words>
          <Words x={628} y={72} anchor="end" strong>As a stream</Words>
          {lane(one, 12)}
          {lane(stream, 358)}
        </Diagram>
        <Key items={[{ name: 'the generation loop of lesson 6', tone: RELEASED }, { name: 'what the client receives', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

/** When text reaches the client: the first and the last event of the stream, and the reply in one piece. */
export function ReplyArrival({ first, last, whole }: { first: number; last: number; whole: number }) {
  return (
    <Figure
      title="When the reply reaches the client"
      label="A bar chart of three times after the request was sent: the first event of the stream, the last event of the stream, and the whole reply in one piece."
      note="The stream and the reply in one piece are two requests with the same question. The one in one piece was the first call to the model after it was loaded."
    >
      <Panel title="Seconds after the request was sent">
        <Bars
          names="17rem"
          format={v => `${v.toFixed(2)} s`}
          rows={[
            { name: 'As a stream: the first event', value: first, tone: RELEASED },
            { name: 'As a stream: the last event', value: last, tone: RELEASED },
            { name: 'In one piece: the whole reply', value: whole, tone: QUOTED },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- Sorting a stream into fields -------------------------------------------------------

/** The streaming loop of `generate_stream_response` as its three states, the tag that ends each, and the field each sends its text in. */
export function SortingAStream() {
  return (
    <Figure
      title="Sorting a stream: one tag watched at a time"
      label="A diagram of how the server sorts streamed text into fields. The sorter is in one of three states. In a thought, text is sent as reasoning_content until the closing think tag. In the answer, text is sent as content until the opening tag of a tool call. In a tool call, text is kept until the closing tag, and the whole call is sent as one event in tool_calls, after which the sorter is back in the answer. A second drawing shows text that ends with the first characters of the watched tag: those characters are held back until the next piece arrives."
      note="A call whose text is not valid JSON, and a call that is still open when the reply ends, are sent as content."
    >
      <Panel>
        <Diagram width={640} height={248} label="Three states in a row: a thought, the answer, a tool call. The closing think tag leads from the first to the second, the opening tool call tag from the second to the third, and the closing tool call tag back to the second. Under each state is the field of a streamed event its text is sent in: reasoning_content, content, tool_calls.">
          <Words x={102} y={20} anchor="middle">thinking on: starts here</Words>
          <Wire d="M102 28V62" />
          <Words x={320} y={20} anchor="middle">thinking off: starts here</Words>
          <Wire d="M320 28V62" />
          <Box x={12} y={66} w={180} h={50} tone={THOUGHT} name="A thought" sub="until its closing tag" />
          <Box x={230} y={66} w={180} h={50} tone={ANSWER} name="The answer" sub="until a call’s opening tag" />
          <Box x={448} y={66} w={180} h={50} tone={TOOL_CALL} name="A tool call" sub="kept until its closing tag" />
          <Wire d="M192 91H226" />
          <Words x={211} y={56} anchor="middle">{'</think>'}</Words>
          <Wire d="M410 91H444" />
          <Words x={429} y={56} anchor="middle">{'<tool_call>'}</Words>
          <Wire d="M500 116V140H340V120" />
          <Words x={420} y={156} anchor="middle">{'</tool_call>'}</Words>
          <Wire d="M102 116V186" />
          <Wire d="M280 116V186" />
          <Wire d="M580 116V186" />
          <Box x={12} y={190} w={180} h={46} look="outline" tone={THOUGHT} name="reasoning_content" sub="sent piece by piece" />
          <Box x={230} y={190} w={180} h={46} look="outline" tone={ANSWER} name="content" sub="sent piece by piece" />
          <Box x={448} y={190} w={180} h={46} look="outline" tone={TOOL_CALL} name="tool_calls" sub="one event for the whole call" />
        </Diagram>
        <Key items={[{ name: 'a thought', tone: THOUGHT }, { name: 'the answer', tone: ANSWER }, { name: 'a tool call', tone: TOOL_CALL }, { name: 'the field of the event the text is sent in', mark: 'outline' }]} />
      </Panel>
      <Panel title="A tag that arrives split across two pieces of text">
        <Diagram width={640} height={84} label="The text received so far ends with the first five characters of the closing think tag. Everything before those characters is sent now. The five characters are held back, and the next piece of text completes the tag.">
          <Box x={12} y={8} w={300} h={40} r={6} tone={THOUGHT} name="… the text of the thought so far" />
          <Words x={162} y={66} anchor="middle">sent now, as reasoning_content</Words>
          <Box x={318} y={8} w={64} h={40} r={6} look="dashed" name="</thi" />
          <Words x={350} y={66} anchor="middle">held back</Words>
          <Words x={410} y={33} anchor="middle" strong>+</Words>
          <Box x={438} y={8} w={84} h={40} r={6} look="outline" name="nk> …" />
          <Words x={480} y={66} anchor="middle">the next piece</Words>
          <Words x={534} y={26}>completes</Words>
          <Words x={534} y={41}>{'</think>'}</Words>
        </Diagram>
      </Panel>
    </Figure>
  );
}

export interface ReplyAtACap { cap: number; written: number; stream: { reasoning: number; content: number }; whole: { reasoning: number; content: number } }

/** How many characters of one reply each path labels as reasoning and as content, at each cap on new tokens. */
export function CharactersByField({ replies }: { replies: ReplyAtACap[] }) {
  const most = Math.max(...replies.flatMap(r => [r.stream.reasoning, r.stream.content, r.whole.reasoning, r.whole.content]));
  return (
    <Figure
      title="One reply with thinking on: characters labelled reasoning and content"
      label={`Bar charts, one for each cap on new tokens (${replies.map(r => n(r.cap)).join(' and ')}), of the number of characters of the reply that the stream and the reply in one piece each label as reasoning and as content.`}
    >
      {replies.map((r, i) => (
        <Panel key={r.cap} title={`Cap of ${n(r.cap)} new tokens: characters in each field`} total={`${n(r.written)} tokens written`}>
          <Bars
            names="15rem"
            domain={[0, most]}
            format={n}
            rows={[
              { name: 'As a stream: reasoning', value: r.stream.reasoning, tone: THOUGHT },
              { name: 'As a stream: content', value: r.stream.content, tone: ANSWER },
              { name: 'In one piece: reasoning', value: r.whole.reasoning, tone: THOUGHT },
              { name: 'In one piece: content', value: r.whole.content, tone: ANSWER },
            ]}
          />
          {i === replies.length - 1 && <Key items={[{ name: 'labelled reasoning', tone: THOUGHT }, { name: 'labelled content', tone: ANSWER }]} />}
        </Panel>
      ))}
    </Figure>
  );
}

// ---- What the server leaves out ---------------------------------------------------------

/** What happened after a client read one event and closed the connection. */
export function AfterTheClientLeft({ listened, ranOn, tokens, cap }: { listened: number; ranOn: number; tokens: number; cap: number }) {
  return (
    <Figure
      title="A client that leaves after the first event"
      label="A bar chart of two times: how long the client listened before it closed the connection, and how long the model kept generating after that."
    >
      <Panel title="Seconds" total={`${n(tokens)} tokens generated, at a cap of ${n(cap)}`}>
        <Bars
          names="17rem"
          format={v => `${v.toFixed(2)} s`}
          rows={[
            { name: 'The client listened', value: listened, tone: QUOTED },
            { name: 'The model kept running after', value: ranOn, tone: RELEASED },
          ]}
        />
      </Panel>
    </Figure>
  );
}

interface ClientsTogether { clients: number; seconds: number; new_tokens: number; tokens_a_second_each: number; tokens_a_second_in_total: number }

/** The speed each client gets, and all of them together, as more clients ask at the same moment. */
export function ClientsAtOnce({ runs }: { runs: ClientsTogether[] }) {
  const fastest = Math.max(...runs.flatMap(r => [r.tokens_a_second_each, r.tokens_a_second_in_total]));
  return (
    <Figure
      title="Several clients asking at the same moment"
      label={`A line chart of tokens a second against the number of clients asking at once (${runs.map(r => r.clients).join(', ')}): the speed each client gets and the speed of all clients together. A bar chart of the seconds until all of them are answered.`}
      note="A client’s own speed is timed over its generation alone. The speed of all together is timed over the requests from start to finish, so with one client it is a little lower."
    >
      <Panel>
        <Lines
          height={200}
          x={{ title: 'Clients at once', ticks: runs.map(r => r.clients) }}
          y={{ title: 'Tokens a second', domain: [0, fastest * 1.1], format: v => v.toFixed(v % 1 === 0 ? 0 : 1) }}
          series={[
            { name: 'Each client', tone: RELEASED, points: runs.map(r => ({ x: r.clients, y: r.tokens_a_second_each })) },
            { name: 'All clients together', tone: QUOTED, points: runs.map(r => ({ x: r.clients, y: r.tokens_a_second_in_total })) },
          ]}
        />
      </Panel>
      <Panel title="Seconds until all are answered">
        <Bars names="12rem" format={v => `${v.toFixed(2)} s`} rows={runs.map(r => ({ name: `${r.clients} ${r.clients === 1 ? 'client' : 'clients'}`, detail: `${n(r.new_tokens)} tokens in all`, value: r.seconds, tone: QUOTED }))} />
      </Panel>
    </Figure>
  );
}

/** The speed of generating and of scoring on the processor, with the weights held as 16-bit and as 32-bit values. */
export function SpeedByNumberType({ generating, scoring }: { generating: { '16_bit': number; '32_bit': number }; scoring?: { questions: number; '16_bit': number; '32_bit': number } }) {
  const rows = (v: { '16_bit': number; '32_bit': number }, scale: number) => [
    { name: '16-bit values', value: v['16_bit'] * scale, tone: 'ramp2' as Tone },
    { name: '32-bit values', value: v['32_bit'] * scale, tone: 'ramp4' as Tone },
  ];
  return (
    <Figure
      title="16-bit and 32-bit values on the processor"
      label={`Bar charts of the speed with the weights held as 16-bit and as 32-bit values: tokens a second when generating one reply${scoring ? ', and milliseconds to score one ARC-Easy question with all its candidates in a batch' : ''}.`}
    >
      <Panel title="Generating one reply: tokens a second">
        <Bars names="9rem" format={v => v.toFixed(1)} rows={rows(generating, 1)} />
      </Panel>
      {scoring && (
        <Panel title="Scoring one ARC-Easy question, all candidates in a batch: milliseconds" total={`mean of ${n(scoring.questions)} questions`}>
          <Bars names="9rem" format={v => `${v.toFixed(0)} ms`} rows={rows(scoring, 1000)} />
        </Panel>
      )}
    </Figure>
  );
}
