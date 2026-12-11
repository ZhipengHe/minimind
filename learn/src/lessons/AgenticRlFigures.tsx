import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Key, Panel, Shares, Tap, Wire, Words, type Mark, type Tone } from '../figures';
import { Choice } from '../stage';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const signed = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

/** The colour of a set of weights: the starting model is the quiet one, the released weights orange, a run made on this machine the blue of its training log. */
export const toneOfWeights = (key: string): Tone => (key === 'start' ? 'soft' : key.startsWith('local_') ? 'ramp3' : 'orange');

// ---- One rollout, turn by turn ----------------------------------------------------------

/** The loop of `rollout_single`: the prompt, then a turn by the model and an answer from a tool, as often as the limit of turns allows, and one reward at the end. */
export function RolloutDrawing({ turns, tokensPerTurn, temperature, rollouts }: { turns: number; tokensPerTurn: number; temperature: number; rollouts: number }) {
  const first = 84, pitch = 106, h = 46;
  const reward = first + (turns - 1) * pitch + h + 42;
  return (
    <Figure
      title="One rollout, turn by turn"
      status={`${rollouts} rollouts for each prompt`}
      label={`A diagram of one rollout. The prompt is followed by up to ${turns} turns written by the model. When a call is parsed from a turn, the trainer's mock tool answers, the result is appended, and the model writes the next turn. A turn with no call is the answer and ends the rollout. One reward is computed for the whole exchange.`}
    >
      <Panel>
        <Diagram width={660} height={reward + 54} label={`The prompt, then ${turns} rows. In each row the model writes a turn of up to ${n(tokensPerTurn)} tokens. If a call is parsed, the mock tool answers and its result is appended before the next turn. If none is parsed, the turn is the answer. After turn ${turns} the rollout stops in any case. All paths end in one reward.`}>
          <Box x={100} y={10} w={540} h={44} look="outline" name="The prompt" sub="the declared tools, if the row has any, earlier turns, and the question" />
          <Wire d="M210 54V80" />
          {Array.from({ length: turns }, (_, t) => {
            const y = first + t * pitch, mid = y + h / 2, last = t === turns - 1;
            return (
              <g key={t}>
                <Box x={100} y={y} w={220} h={h} tone="blue" name={`Turn ${t + 1}: the model writes`} sub={`up to ${n(tokensPerTurn)} tokens, temperature ${temperature}`} />
                <Wire d={t === 0 ? `M100 ${mid}H24V${reward + 23}H96` : `M100 ${mid}H24`} arrow={t === 0} />
                {t > 0 && <Tap x={24} y={mid} />}
                <Words x={62} y={mid - 21} anchor="middle">no call:</Words>
                <Words x={62} y={mid - 7} anchor="middle">the answer</Words>
                <Wire d={`M320 ${mid}H416`} />
                <Words x={368} y={mid - 8} anchor="middle">call parsed</Words>
                <Box x={420} y={y} w={220} h={h} tone="aqua" name="The mock tool answers" sub="a program in the trainer’s file" />
                {last ? (
                  <>
                    <Wire d={`M530 ${y + h}V${reward - 4}`} />
                    <Words x={522} y={y + h + 24} anchor="end">turn {turns} was the last: marked unfinished</Words>
                  </>
                ) : (
                  <>
                    <Wire d={`M530 ${y + h}V${y + h + 30}H210V${y + pitch - 4}`} />
                    <Words x={370} y={y + h + 23} anchor="middle">the result, appended in a user turn</Words>
                  </>
                )}
              </g>
            );
          })}
          <Box x={100} y={reward} w={540} h={46} lit name="One reward for the whole exchange" sub="computed from the text of every turn" />
        </Diagram>
        <Key items={[{ name: 'given by the data', mark: 'outline' }, { name: 'written by the model', tone: 'blue' }, { name: 'written by the trainer’s tools', tone: 'aqua' }]} />
      </Panel>
    </Figure>
  );
}

// ---- The rows of the training file ------------------------------------------------------

export interface RowKind {
  /** The kind as a row's name, and as the end of the heading "Length of a prompt ...". */
  name: string;
  inHeading: string;
  rows: number;
  afterEarlierTurns: number;
  median: number;
  mostAreShorterThan: number;
  longest: number;
  shareOverTheWindow: number;
}

/** How many rows of each kind the file has, how many values a row with tools asks for, and how long the prompts are. */
export function RowsOfTheFile({ kinds, window, sampled, valuesPerRow }: { kinds: RowKind[]; window: number; sampled: number; valuesPerRow: { values: number; rows: number }[] }) {
  const longest = Math.max(...kinds.map(k => k.longest), window);
  return (
    <Figure
      title="The training file: its rows and the length of their prompts"
      label={`Bar charts of the training file: the number of rows with tools and without, the rows with tools by their number of values to find, and for each kind of row the median prompt length, the length that nineteen prompts in twenty stay under, and the longest prompt, each beside ${n(window)} tokens.`}
      note={`Lengths are those of ${n(sampled)} sampled rows of each kind, as the trainer renders the prompt, tool list included.`}
    >
      <Panel title="Rows of the file">
        <Bars names="17rem" format={n} rows={kinds.map(k => ({ name: k.name, detail: `${n(k.afterEarlierTurns)} after earlier turns on other subjects`, value: k.rows }))} />
      </Panel>
      <Panel title="Rows with tools, by the number of values to find">
        <Bars names="17rem" format={n} rows={valuesPerRow.map(v => ({ name: `${v.values} ${v.values === 1 ? 'value' : 'values'}`, value: v.rows }))} />
      </Panel>
      {kinds.map((k, i) => (
        <Panel key={k.name} title={`Length of a prompt ${k.inHeading}, in tokens`} total={`${pct(k.shareOverTheWindow, 1)} are longer than ${n(window)}`}>
          <Bars
            names="17rem"
            format={n}
            domain={[0, longest]}
            rows={[
              { name: 'Median', value: k.median, against: window },
              { name: 'Nineteen in twenty are shorter than', value: k.mostAreShorterThan, against: window },
              { name: 'Longest', value: k.longest, against: window },
            ]}
          />
          {i === kinds.length - 1 && <Key items={[{ name: `${n(window)} tokens, the trainer’s --max_seq_len, which the loader does not apply`, mark: 'tick' }]} />}
        </Panel>
      ))}
    </Figure>
  );
}

/** The two kinds of expected value that the right tool does not return: a clock time of another zone than the tool's default, and a converted temperature. */
export function ValuesAgainstTheTools({ zones, defaultZone, conversions }: { zones: { zone: string; rows: number }[]; defaultZone: string; conversions: { name: string; conversions: number; returned: number }[] }) {
  return (
    <Figure
      title="Clock times and conversions: what the data expects and what the tools return"
      label="Two bar charts. The first counts the rows that expect a clock time by the time zone whose time they expect, with the zone the clock tool uses by default marked. The second gives, for temperatures and for other units, the share of conversions for which the converter returns the expected value."
    >
      <Panel title="Rows that expect a clock time, by the zone whose time they expect" total={n(zones.reduce((a, z) => a + z.rows, 0))}>
        <Bars names="12rem" format={n} rows={zones.map(z => ({ name: <code>{z.zone}</code>, value: z.rows, tone: z.zone === defaultZone ? 'aqua' : 'soft' }))} />
        <Key items={[{ name: 'the zone the clock answers for when a call names none', tone: 'aqua' }, { name: 'another zone', tone: 'soft' }]} />
      </Panel>
      <Panel title="Conversions for which the converter returns the expected value">
        <Bars names="17rem" domain={[0, 1]} format={v => pct(v)} rows={conversions.map(c => ({ name: c.name, detail: `${n(c.returned)} of ${n(c.conversions)}`, value: c.returned / c.conversions, tone: 'aqua' }))} />
      </Panel>
    </Figure>
  );
}

// ---- How the reward is put together -----------------------------------------------------

/** One term of the reward as a box: its name, and under it what it adds or takes away. */
function Term({ x, y, w, name, lines, absent = false }: { x: number; y: number; w: number; name: string; lines: string[]; absent?: boolean }) {
  return (
    <g>
      <Box x={x} y={y} w={w} h={32 + 15 * lines.length} look={absent ? 'dashed' : 'solid'} />
      <Words x={x + 12} y={y + 20} strong>{name}</Words>
      {lines.map((line, i) => <Words key={i} x={x + 12} y={y + 35 + 15 * i}>{line}</Words>)}
    </g>
  );
}

/** The two branches of `calculate_rewards`, with the terms each adds up. The numbers are the constants of the function. */
export function RewardDrawing() {
  return (
    <Figure
      title="How the reward of one rollout is put together"
      label="A diagram of the reward function. A term for unbalanced call tags applies to every rollout. Then the function asks whether a call was parsed in any turn. If not, the rollout is scored by its length, its thinking, the reward model's score and a repetition penalty, and the values to find are not looked for. If so, it is scored by the number of counted calls against the number of values to find, the share of the values found in the final text, a penalty for an unfinished rollout and a repetition penalty. The sum is held between minus 3 and plus 3."
      note="The dashed box is something its branch does not look at."
    >
      <Panel>
        <Diagram width={660} height={566} label="From the text of every turn: the term for call tags, then the question whether a call was parsed, then one of two lists of terms, then the sum held between minus 3 and plus 3.">
          <Box x={180} y={8} w={300} h={34} look="outline" name="The text of every turn of the rollout" />
          <Wire d="M330 42V54" />
          <Term x={110} y={58} w={440} name="Opening call tags against closing ones, turn by turn" lines={['−0.5 for each one apart, whichever branch follows']} />
          <Wire d="M330 105V117" />
          <Box x={190} y={121} w={280} h={34} lit name="Was a call parsed in any turn?" />
          <Wire d="M190 138H165V168" />
          <Words x={175} y={131} anchor="middle">no</Words>
          <Wire d="M470 138H495V168" />
          <Words x={486} y={131} anchor="middle">yes</Words>

          <Words x={12} y={187} strong>No call: scored like a reply of lesson 12</Words>
          <Term x={12} y={196} w={306} name="A reply of 5 to 800 characters" lines={['+0.5, otherwise −0.5']} />
          <Term x={12} y={251} w={306} name="Thinking, when its tag is closed" lines={['20 to 300 characters: +1, otherwise −0.5', 'one closing tag: +0.25, otherwise −0.25']} />
          <Term x={12} y={321} w={306} name="The reward model’s score" lines={['between −3 and +3, for the answer']} />
          <Term x={12} y={376} w={306} name="Repeated runs of three words" lines={['0 down to −0.5, in the answer']} />
          <Term x={12} y={431} w={306} absent name="The values to find" lines={['not looked for in this branch']} />
          <Wire d="M165 478V534H196" />

          <Words x={342} y={187} strong>A call: scored by rule alone</Words>
          <Term
            x={342} y={196} w={306}
            name="Counted calls against values to find"
            lines={['a call is counted when its tool was offered', 'and its required arguments are present', '+0.5 when equal, with every call counted', 'otherwise −0.5 for each one apart', 'and −0.5 for each call not counted']}
          />
          <Term x={342} y={311} w={306} name="Values found in the final text" lines={['2.5 × the share of the values found', 'in the last turn, after its last call tag']} />
          <Term x={342} y={381} w={306} name="Still calling in the last turn allowed" lines={['−0.5, and no value is looked for']} />
          <Term x={342} y={436} w={306} name="Repeated runs of three words" lines={['0 down to −0.5, in the final text,', 'or in the whole last turn when that is empty']} />
          <Wire d="M495 498V534H464" />

          <Box x={200} y={512} w={260} h={44} lit name="The reward" sub="the sum, held between −3 and +3" />
        </Diagram>
      </Panel>
    </Figure>
  );
}

/** The reward of every reply written by hand, in the groups of the ledger. */
export function RepliesByReward({ groups }: { groups: { name: string; replies: { name: string; reward: number; callParsed: boolean }[] }[] }) {
  return (
    <Figure
      title="The reward of each reply written by hand"
      label="Bar charts of the reward of every reply written by hand, one chart for each kind of question. Each bar runs from zero to the reply's reward, between minus 3 and plus 3, and is coloured by whether a call was parsed from the reply."
    >
      {groups.map((g, i) => (
        <Panel key={g.name} title={g.name}>
          <Bars names="17rem" domain={[-3, 3]} format={v => signed(v)} rows={g.replies.map(r => ({ name: r.name, value: r.reward, tone: r.callParsed ? 'blue' : 'soft' }))} />
          {i === groups.length - 1 && <Key items={[{ name: 'a call was parsed: scored by rule alone', tone: 'blue' }, { name: 'no call parsed: scored like a reply of lesson 12', tone: 'soft' }]} />}
        </Panel>
      ))}
    </Figure>
  );
}

// ---- Sets of weights on the scoring prompts ---------------------------------------------

export interface ScoredWeights {
  name: string;
  tone: Tone;
  withTools: { prompts: number; reward: number; error: number; shares: number[] } | null;
  withoutTools: { prompts: number; reward: number; error: number; shareWithACall: number; tokensWritten: number } | null;
}

/**
 * The scores of each set of weights on the scoring prompts. The shares on prompts with tools are
 * drawn for the last set, with the first set's value as a tick on the same row.
 */
export function WeightsOnTheScoringPrompts({ weights, shares }: { weights: ScoredWeights[]; shares: string[] }) {
  const tooled = weights.filter(w => w.withTools), plain = weights.filter(w => w.withoutTools);
  const shown = tooled[tooled.length - 1], beside = tooled.length > 1 ? tooled[0] : null;
  const rewards = (rows: Mark[]) => (
    <Dots names="15rem" domain={[-3, 3]} axis="reward, averaged within a prompt and then over prompts" format={v => signed(v)} formatError={e => e.toFixed(2)} rows={rows} />
  );
  return (
    <Figure
      title="Each set of weights on the scoring prompts"
      label="Dot charts of the mean reward of each set of weights, on prompts with tools and on prompts without, with standard errors. Bar charts of what the rollouts on prompts with tools contain, and of calls and tokens written on prompts without tools."
      note="A reward lies between −3 and +3. The line through a dot is one standard error either side, over prompts."
    >
      {shown && (
        <Panel title="Reward on prompts with tools and values" total={`${n(shown.withTools!.prompts)} prompts`}>
          {rewards(tooled.map(w => ({ name: w.name, value: w.withTools!.reward, error: w.withTools!.error, tone: w.tone })))}
        </Panel>
      )}
      {shown && (
        <Panel title="What the rollouts on those prompts contain">
          <Bars
            names="17rem"
            domain={[0, 1]}
            format={v => pct(v)}
            rows={shares.map((name, i) => ({
              name,
              value: shown.withTools!.shares[i],
              tone: shown.tone,
              ...(beside ? { against: beside.withTools!.shares[i], detail: `${beside.name.toLowerCase()} ${pct(beside.withTools!.shares[i])}` } : {}),
            }))}
          />
          <Key items={[{ name: shown.name, tone: shown.tone }, ...(beside ? [{ name: beside.name, mark: 'tick' as const }] : [])]} />
        </Panel>
      )}
      {plain.length > 0 && (
        <>
          <Panel title="Reward on prompts without tools" total={`${n(plain[0].withoutTools!.prompts)} prompts`}>
            {rewards(plain.map(w => ({ name: w.name, value: w.withoutTools!.reward, error: w.withoutTools!.error, tone: w.tone })))}
          </Panel>
          <Panel title="Rollouts with a parsed call, on prompts without tools">
            <Bars names="15rem" domain={[0, 1]} format={v => pct(v, 1)} rows={plain.map(w => ({ name: w.name, value: w.withoutTools!.shareWithACall, tone: w.tone }))} />
          </Panel>
          <Panel title="Tokens written per rollout, on prompts without tools">
            <Bars names="15rem" format={v => v.toFixed(1)} rows={plain.map(w => ({ name: w.name, value: w.withoutTools!.tokensWritten, tone: w.tone }))} />
          </Panel>
        </>
      )}
    </Figure>
  );
}

// ---- The sequence of the training pass --------------------------------------------------

/** One rollout as the single sequence the training pass reads: which stretches get mask 1, and which end is cut. */
export function SequenceDrawing({ cap, turns }: { cap: number; turns: number }) {
  const graded = [268, 520];
  return (
    <Figure
      title="One rollout as the training pass reads it"
      label={`A diagram of the token sequence of one rollout: the prompt, the model's first turn and its end token, the tool result with the template around it, the model's second turn and its end token. Only the tokens of the model's turns have mask 1 and enter the loss. The end tokens, the tool result and the prompt have mask 0. A sequence longer than ${n(cap)} tokens is cut from its start.`}
      note={`Not drawn to scale. Two turns are drawn, and a rollout holds from 1 to ${turns}.`}
    >
      <Panel>
        <Diagram width={620} height={206} label="The sequence from left to right, with the mask of each stretch under it and the two stretches of mask 1 leading into the loss.">
          <Words x={8} y={14}>cut first if over {n(cap)} tokens</Words>
          <Box x={12} y={36} w={196} h={44} look="outline" name="The prompt" />
          <Box x={8} y={30} w={52} h={56} look="dashed" />
          <Box x={216} y={36} w={104} h={44} tone="blue" name="Turn 1" />
          <Box x={324} y={36} w={16} h={44} tone="orange" r={4} />
          <Box x={348} y={36} w={112} h={44} tone="aqua" name="Tool result" sub="and template" />
          <Box x={468} y={36} w={104} h={44} tone="blue" name="Turn 2" />
          <Box x={576} y={36} w={16} h={44} tone="orange" r={4} />
          <Words x={332} y={28} anchor="middle">end token</Words>
          <Words x={584} y={28} anchor="middle">end token</Words>
          <Words x={110} y={97} anchor="middle">mask 0</Words>
          <Words x={268} y={97} anchor="middle" strong>mask 1</Words>
          <Words x={332} y={97} anchor="middle">0</Words>
          <Words x={404} y={97} anchor="middle">mask 0</Words>
          <Words x={520} y={97} anchor="middle" strong>mask 1</Words>
          <Words x={584} y={97} anchor="middle">0</Words>
          <Words x={12} y={124}>mask 0: read as context, not graded</Words>
          {graded.map(x => (
            <g key={x}>
              <Wire d={`M${x} 104V146`} />
              <Words x={x + 8} y={128}>graded</Words>
            </g>
          ))}
          <Box x={40} y={150} w={570} h={48} lit name="The loss of this sequence" sub="each graded token: −advantage × ratio × log-probability + penalty; then the mean" />
        </Diagram>
        <Key
          items={[
            { name: 'the prompt, not graded', mark: 'outline' },
            { name: 'written by the model, graded', tone: 'blue' },
            { name: 'end token written by the model, not graded', tone: 'orange' },
            { name: 'tool results and the template around them, not graded', tone: 'aqua' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

export interface TokensOfARollout { prompt: number; written_and_in_the_loss: number; end_tokens_written: number; tool_results_and_template: number }

/** The mean number of tokens of each kind in one rollout, for each set of weights. */
export function TokensByKind({ weights }: { weights: { name: string; tokens: TokensOfARollout }[] }) {
  return (
    <Figure
      title="The tokens of one rollout on a prompt with tools, by kind"
      label="One bar for each set of weights, cut into the mean number of tokens of each kind in a rollout: the prompt, the tokens written by the model that are in the loss, the end tokens it wrote, and the tool results with the template around them."
      note="Each bar is the mean rollout of one set of weights, and the two bars are not on one scale."
    >
      {weights.map(w => {
        const t = w.tokens;
        return (
          <Panel key={w.name} title={w.name} total={`${n(Math.round(t.prompt + t.written_and_in_the_loss + t.end_tokens_written + t.tool_results_and_template))} tokens`}>
            <Shares
              format={v => `${v.toLocaleString('en', { maximumFractionDigits: 1 })} tokens`}
              parts={[
                { name: 'The prompt, mask 0', value: t.prompt, tone: 'soft' },
                { name: 'Written by the model, mask 1', value: t.written_and_in_the_loss, tone: 'blue' },
                { name: 'End tokens written by the model, mask 0', value: t.end_tokens_written, tone: 'orange' },
                { name: 'Tool results and the template around them, mask 0', value: t.tool_results_and_template, tone: 'aqua' },
              ]}
            />
          </Panel>
        );
      })}
    </Figure>
  );
}

// ---- Steps of the trainer ---------------------------------------------------------------

export interface TrainerStep {
  prompts_with_tools: number; tokens_in_the_pass: number; tokens_in_the_loss: number; rewards: number[]; advantages: number[];
  mean_reward_the_trainer_logged: number; loss_the_trainer_logged: number; loss_recomputed: number; gradient_size_before_the_clip: number;
}

/** The rewards of one prompt's rollouts at one step, and the advantages the trainer made of them. */
export function RewardsToAdvantages({ steps, group }: { steps: TrainerStep[]; group: number }) {
  const [step, setStep] = useState(0);
  const [prompt, setPrompt] = useState(0);
  const prompts = Math.floor(steps[step].rewards.length / group);
  const at = Math.min(prompt, prompts - 1);
  const rewards = steps[step].rewards.slice(at * group, (at + 1) * group), advantages = steps[step].advantages.slice(at * group, (at + 1) * group);
  const centre = mean(rewards), spread = Math.sqrt(mean(rewards.map(r => (r - centre) ** 2)));
  const rollout = (i: number) => `rollout ${i + 1}`;
  // No advantage of a group can lie further from zero than the square root of its size less one.
  const furthest = Math.ceil(Math.sqrt(group - 1));
  return (
    <Figure
      title={`The ${group} rewards of one prompt, and the advantages made of them`}
      label={`Two bar charts for the ${group} rollouts of one prompt at one step of the trainer: the reward of each rollout beside the mean of the ${group}, and the advantage of each rollout. The step and the prompt can be changed.`}
    >
      <Controls>
        <Choice legend="Step" options={steps.map((_, i) => ({ value: i, label: String(i + 1) }))} value={step} onChange={setStep} />
        <Choice legend="Prompt of the step" options={Array.from({ length: prompts }, (_, i) => ({ value: i, label: String(i + 1) }))} value={at} onChange={setPrompt} />
      </Controls>
      <Panel title="Reward of each rollout" total={`mean ${signed(centre)}, standard deviation ${spread.toFixed(2)}`}>
        <Bars names="6rem" domain={[-3, 3]} format={v => signed(v)} rows={rewards.map((r, i) => ({ name: rollout(i), value: r, against: centre, tone: 'soft' }))} />
        <Key items={[{ name: `the mean of the ${group} rewards`, mark: 'tick' }]} />
      </Panel>
      <Panel title="Advantage of each rollout: its reward minus the mean, divided by the standard deviation">
        <Bars names="6rem" domain={[-furthest, furthest]} format={v => signed(v)} rows={advantages.map((a, i) => ({ name: rollout(i), value: a, tone: 'blue' }))} />
      </Panel>
    </Figure>
  );
}

/** The numbers of each step of the trainer, one row per step. */
export function StepsInNumbers({ steps, batch, clip }: { steps: TrainerStep[]; batch: number; clip: number }) {
  const step = (i: number) => `step ${i + 1}`;
  const most = Math.max(...steps.map(s => s.tokens_in_the_pass));
  const loss = (v: number) => v.toFixed(4).replace('-', '−');
  return (
    <Figure
      title="The steps in numbers"
      label="Charts with one row for each step of the trainer: the tokens in the step's sequences, the tokens of them in the loss, the mean reward, the loss the trainer logged beside the loss recomputed, and the size of the gradient beside the clip."
    >
      <Panel title="Tokens in the sequences of the step">
        <Bars names="12rem" domain={[0, most]} format={n} rows={steps.map((s, i) => ({ name: step(i), detail: `${s.prompts_with_tools} of ${batch} prompts with tools`, value: s.tokens_in_the_pass, tone: 'soft' }))} />
      </Panel>
      <Panel title="Of them, tokens in the loss">
        <Bars names="12rem" domain={[0, most]} format={n} rows={steps.map((s, i) => ({ name: step(i), value: s.tokens_in_the_loss, tone: 'blue' }))} />
      </Panel>
      <Panel title="Mean reward of the step’s rollouts">
        <Bars names="12rem" domain={[-3, 3]} format={v => signed(v)} rows={steps.map((s, i) => ({ name: step(i), value: s.mean_reward_the_trainer_logged, tone: 'soft' }))} />
      </Panel>
      <Panel title="Loss in the trainer’s log">
        <Dots names="12rem" axis="loss of the step" format={loss} rows={steps.map((s, i) => ({ name: step(i), detail: `recomputed ${loss(s.loss_recomputed)}`, value: s.loss_the_trainer_logged, against: s.loss_recomputed, tone: 'soft' }))} />
        <Key items={[{ name: 'the loss recomputed beside the trainer', mark: 'tick' }]} />
      </Panel>
      <Panel title="Size of the gradient before the clip">
        <Bars names="12rem" format={v => v.toFixed(2)} rows={steps.map((s, i) => ({ name: step(i), value: s.gradient_size_before_the_clip, against: clip, tone: 'soft' }))} />
        <Key items={[{ name: `the clip, at ${clip}`, mark: 'tick' }]} />
      </Panel>
    </Figure>
  );
}

// ---- After the run on this machine ------------------------------------------------------

export interface ChangeByPrompt {
  name: string;
  tone: Tone;
  /** Each change with its standard error, or null where it was not measured. */
  rewardWithTools: { value: number; error: number } | null;
  rewardWithoutTools: { value: number; error: number } | null;
  valuesFound: { value: number; error: number } | null;
}

/** What changed on the held-out prompts from one set of weights to another, prompt by prompt. */
export function ChangesByPrompt({ changes }: { changes: ChangeByPrompt[] }) {
  const rows = (pick: (c: ChangeByPrompt) => { value: number; error: number } | null, scale = 1): Mark[] =>
    changes.flatMap(c => { const d = pick(c); return d ? [{ name: c.name, value: d.value * scale, error: d.error * scale, tone: c.tone }] : []; });
  const panels = [
    { title: 'Reward on prompts with tools', axis: 'change in reward', rows: rows(c => c.rewardWithTools), digits: 2, unit: undefined as string | undefined },
    { title: 'Share of a prompt’s values found', axis: 'change in percentage points', rows: rows(c => c.valuesFound, 100), digits: 0, unit: ' points' },
    { title: 'Reward on prompts without tools', axis: 'change in reward', rows: rows(c => c.rewardWithoutTools), digits: 2 },
  ].filter(p => p.rows.length > 0);
  return (
    <Figure
      title="Change by prompt on the held-out prompts"
      label="Dot charts of the change, prompt by prompt, in the reward on prompts with tools, in the share of a prompt's values found, and in the reward on prompts without tools, each with its standard error and a line at no change."
      note="The dashed line is no change. The line through a dot is one standard error either side, over prompts."
    >
      {panels.map(p => (
        <Panel key={p.title} title={p.title}>
          <Dots names="15rem" axis={p.axis} format={v => signed(v, p.digits)} formatError={e => `${e.toFixed(p.digits)}${p.unit ?? ''}`} reference={{ value: 0 }} rows={p.rows} />
        </Panel>
      ))}
    </Figure>
  );
}
