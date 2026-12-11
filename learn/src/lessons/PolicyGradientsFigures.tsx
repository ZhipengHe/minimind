import { useState } from 'react';
import { Bars, Box, Controls, Diagram, Dots, Figure, Frame, Heat, Join, Key, Lines, Panel, Shares, Tap, Wire, Words, type Tone } from '../figures';
import { Choice } from '../stage';
import type { Parts } from './PolicyGradientsDemos';

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const raised = (k: number) => `${k < 0 ? '⁻' : ''}${[...String(Math.abs(k))].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('')}`;
const lowered = (k: number) => [...String(k)].map(c => '₀₁₂₃₄₅₆₇₈₉'[Number(c)]).join('');
/** A small number with one digit and its power of ten, a larger one to three decimals. */
const sci = (v: number) => {
  if (v === 0) return '0';
  if (Math.abs(v) >= 0.01) return v.toFixed(3);
  const [digits, power] = v.toExponential(1).split('e');
  return `${digits} × 10${raised(Number(power))}`;
};
const powerOfTen = (v: number) => (v >= 0.01 ? String(+v.toPrecision(1)) : `10${raised(Math.round(Math.log10(v)))}`);

const TRAINED = { name: 'trained', tone: 'blue' as Tone };
const FIXED = { name: 'kept fixed', mark: 'outline' as const };

// ---- One step of training on a reward ---------------------------------------------------

/** The estimator of the first section as a loop: sample, score, compare with a baseline, update. */
export function TrainingStep() {
  return (
    <Figure
      title="One step of training on a reward"
      label="A diagram of one training step. The policy reads a prompt and samples a completion. Fixed rules and a reward model give the completion a reward. A baseline is subtracted from the reward to give the advantage. The update multiplies the advantage with the gradient of the log-probability of the sampled tokens and changes the policy."
    >
      <Panel>
        <Diagram width={640} height={286} label="Prompt x goes into the policy, which samples a completion y. The reward R of the completion, minus a baseline b, is the advantage A. The update is A times the gradient of log π of y given x, and it changes the policy.">
          <Words x={8} y={52} strong>prompt x</Words>
          <Words x={8} y={74}>from rlaif.jsonl</Words>
          <Wire d="M74 56H146" />
          <Box x={150} y={31} w={140} h={50} tone="blue" name="Policy π" sub="the model itself" />
          <Wire d="M290 56H440" />
          <Tap x={330} y={56} />
          <Words x={365} y={48} anchor="middle">samples a completion y</Words>
          <Box x={444} y={31} w={188} h={50} look="outline" name="Reward R" sub="fixed rules + a reward model" />
          <Wire d="M538 81V135" />
          <Words x={546} y={113}>one number R</Words>
          <Box x={444} y={139} w={188} h={50} name="Advantage A = R − b" sub="better or worse than expected" />
          <Box x={444} y={232} w={188} h={44} name="Baseline b" sub="expected for this prompt" />
          <Wire d="M538 232V193" />
          <Words x={434} y={250} anchor="end">GRPO: the group’s mean reward</Words>
          <Words x={434} y={266} anchor="end">PPO: a critic’s prediction</Words>
          <Wire d="M444 164H294" />
          <Words x={369} y={156} anchor="middle" strong>A</Words>
          <Box x={150} y={139} w={140} h={50} name="Update" sub="A × ∇ log π(y | x)" />
          <Wire d="M330 56V110H262V135" />
          <Words x={338} y={100}>sampled tokens y</Words>
          <Wire d="M190 139V85" />
          <Words x={182} y={116} anchor="end">changes π</Words>
        </Diagram>
        <Key items={[TRAINED, FIXED]} />
      </Panel>
    </Figure>
  );
}

// ---- The reward of one completion -------------------------------------------------------

/** The five terms of `calculate_rewards`, each wired to the part of the completion it reads. The terms come in the code's order, the reward model last. */
export function RewardRules({ terms }: { terms: { name: string; rule: string }[] }) {
  const [tag, setTag] = useState<'present' | 'absent'>('present');
  const split = tag === 'present';
  const top = [28, 75, 122, 172, 222];
  const readsTheThinking = [false, true, true, false, false];
  return (
    <Figure
      title="How one completion gets its reward"
      label="A diagram of the reward function. The length rule reads the whole completion. If the completion holds a closing thinking tag, two rules read the thinking and the tag, and the answer is the text after the tag. Otherwise those two rules add nothing and the whole completion is the answer. The repetition rule and the reward model read the answer, and the reward model also reads the prompt. The five terms are added."
    >
      <Controls>
        <Choice legend="Closing tag </think> in the completion" options={[{ value: 'present', label: 'present' }, { value: 'absent', label: 'absent' }]} value={tag} onChange={setTag} />
      </Controls>
      <Panel>
        <Diagram width={640} height={286} label={`The whole completion goes to the length rule. ${split ? 'The thinking before the tag goes to the rule on its length, the tag to the rule that counts closing tags, and the answer after the tag to the repetition rule and the reward model.' : 'There is no closing tag, so the two rules on the thinking are not applied, and the whole completion goes to the repetition rule and the reward model as the answer.'} The reward model also reads the prompt. The terms are added to give the reward.`}>
          <Frame x={4} y={30} w={134} h={222} name="the whole completion" />
          {split ? (
            <>
              <Box x={12} y={66} w={118} h={56} name="thinking" sub="before the tag" />
              <Box x={12} y={128} w={118} h={26} name="</think>" />
              <Box x={12} y={160} w={118} h={62} name="answer" sub="after the tag" />
              <Wire d="M130 94H236" />
              <Wire d="M130 141H236" />
            </>
          ) : (
            <Box x={12} y={66} w={118} h={156} name="answer" sub="all of it" />
          )}
          <Wire d="M138 47H236" />
          <Wire d="M130 191H236" />
          <Tap x={188} y={191} />
          <Wire d="M188 191V234H236" />
          <Words x={8} y={274} strong>prompt x</Words>
          <Wire d="M74 270H212V250H236" />
          {terms.map((t, i) => {
            const off = readsTheThinking[i] && !split;
            return (
              <g key={t.name}>
                <Box x={240} y={top[i]} w={262} h={38} name={t.name} sub={off ? 'not applied: adds 0' : t.rule} look={off ? 'dashed' : i === terms.length - 1 ? 'outline' : 'solid'} dim={off} />
                <Wire d={`M502 ${top[i] + 19}H524`} arrow={false} dim={off} />
              </g>
            );
          })}
          <Wire d="M524 47V241" arrow={false} />
          <Tap x={524} y={141} />
          <Wire d="M524 141H534" />
          <Join x={548} y={141} />
          <Words x={566} y={145} strong>reward R</Words>
        </Diagram>
        <Key items={[{ name: 'a second model, kept fixed', mark: 'outline' }]} />
      </Panel>
    </Figure>
  );
}

interface ScoredSet {
  completions: number; reward: number; reward_standard_error: number; parts: Parts; standard_deviation_of_each_part: Parts;
  variance_within_a_group: number; variance_between_prompts: number;
}

/** The starting model's reward, term by term, and how its variance splits between prompts and within a prompt. */
export function RewardAtTheStart({ terms, start }: { terms: { key: keyof Parts; name: string }[]; start: ScoredSet }) {
  return (
    <Figure
      title="The reward of the starting model, term by term"
      label="Two bar charts over the five terms of the reward, the mean of each term and its standard deviation over the completions, and one bar that splits the variance of the reward into the part between prompts and the part within a prompt."
    >
      <Panel title={`Mean of each term over the ${n(start.completions)} completions`} total={`their sum, the reward: ${signed(start.reward)} ± ${start.reward_standard_error.toFixed(3)}`}>
        <Bars names="15rem" format={v => signed(v)} rows={terms.map(t => ({ name: t.name, value: start.parts[t.key], tone: 'aqua' }))} />
      </Panel>
      <Panel title="Standard deviation of each term, from one completion to the next">
        <Bars names="15rem" format={v => v.toFixed(3)} rows={terms.map(t => ({ name: t.name, value: start.standard_deviation_of_each_part[t.key], tone: 'aqua' }))} />
      </Panel>
      <Panel title="Variance of the reward">
        <Shares
          format={v => v.toFixed(2)}
          parts={[
            { name: 'between prompts, of a prompt’s mean reward', value: start.variance_between_prompts, tone: 'soft' },
            { name: 'within a prompt, around that mean', value: start.variance_within_a_group, tone: 'aqua' },
          ]}
        />
      </Panel>
    </Figure>
  );
}

// ---- A rollout --------------------------------------------------------------------------

/** The two passes of `TorchRolloutEngine.rollout`: tokens sampled from a sharpened distribution, log-probabilities stored from the plain one. */
export function RolloutDrawing({ temperature, topK, topP }: { temperature: number; topK: number; topP: number }) {
  return (
    <Figure
      title="One rollout: what is sampled and what is stored"
      label="A diagram of a rollout in two passes through the same policy. In the first, the logits go through the sampler's temperature and filters and a completion is sampled. In the second, the finished sequences are read once more and a plain softmax gives the old log-probabilities that are stored."
    >
      <Panel>
        <Diagram width={650} height={200} label={`First pass: prompt x into the policy, its logits through a temperature of ${temperature} and two filters (the ${topK} most probable tokens, then a cumulative probability of ${topP}), giving the completion y. Second pass: the finished sequences into the same policy, its logits through a plain softmax, giving the old log-probabilities.`}>
          <Words x={8} y={59} strong>prompt x</Words>
          <Wire d="M72 55H96" />
          <Box x={100} y={30} w={116} h={50} tone="blue" name="Policy π" sub="current weights" />
          <Wire d="M216 55H268" />
          <Words x={242} y={47} anchor="middle">logits</Words>
          <Box x={272} y={30} w={196} h={50} name={`Temperature ${temperature}, filters`} sub={`top ${topK}, then cumulative ${topP}`} />
          <Wire d="M468 55H490" />
          <Words x={496} y={59} strong>completion y</Words>
          <Wire d="M538 70V108H158V136" />
          <Words x={348} y={100} anchor="middle">the finished sequences, one more forward pass</Words>
          <Box x={100} y={140} w={116} h={50} tone="blue" name="Policy π" sub="the same weights" />
          <Wire d="M216 165H268" />
          <Words x={242} y={157} anchor="middle">logits</Words>
          <Box x={272} y={140} w={196} h={50} name="Plain softmax" sub="no temperature, no filter" />
          <Wire d="M468 165H490" />
          <Words x={496} y={161} strong>old log-probabilities</Words>
          <Words x={496} y={177}>stored for the ratio</Words>
        </Diagram>
        <Key items={[{ name: 'one model object, the one being trained', tone: 'blue' }]} />
      </Panel>
    </Figure>
  );
}

// ---- The baseline: a group, or a critic -------------------------------------------------

/** The two trainers in two lanes with the same columns: who writes, how many completions, where the baseline comes from, what gets an advantage. */
export function GroupAndCritic({ group }: { group: number }) {
  const gap = 3, cell = (81 - gap * (group - 1)) / group;
  return (
    <Figure
      title="Where the baseline comes from: GRPO’s group and PPO’s critic"
      label={`A diagram in two lanes. In GRPO the policy writes ${group} completions for a prompt, their rewards give a mean and a standard deviation, and each completion gets one advantage. In PPO the actor writes one completion, a critic gives a value at every token, the reward sits on the last token, and a backward loop gives every token its own advantage.`}
    >
      <Panel>
        <Diagram width={660} height={308} label={`GRPO: prompt x, the policy, ${group} completions, their rewards, the mean and standard deviation of the group, one advantage per completion. PPO: prompt x, the actor, one completion, the reward on its last token and a critic's value at every token, generalized advantage estimation, one advantage per token.`}>
          <Words x={8} y={16} strong>GRPO</Words>
          <Words x={52} y={16}>{group} completions for a prompt, compared with each other</Words>
          <Frame x={2} y={24} w={656} h={124} />
          <Words x={10} y={100} strong>prompt x</Words>
          <Wire d="M74 96H90" />
          <Box x={94} y={71} w={90} h={50} tone="blue" name="Policy π" sub="trained" />
          <Wire d="M184 96H206" />
          <Words x={245} y={46} anchor="middle">{group} completions</Words>
          {Array.from({ length: group }, (_, i) => <Box key={i} x={210} y={55.5 + i * (cell + gap)} w={70} h={cell} r={3} />)}
          <Wire d="M280 96H520" />
          <Words x={336} y={88} anchor="middle">rewards R{lowered(1)} … R{lowered(group)}</Words>
          <Tap x={392} y={96} />
          <Wire d="M392 96V48H408" />
          <Box x={412} y={30} w={150} h={36} name="mean, std" sub="of the group’s rewards" />
          <Wire d="M562 48H588V70" />
          <Box x={524} y={74} w={128} h={44} name="Advantage" sub="one per completion" />
          <Words x={588} y={134} anchor="middle">(reward − mean) / std</Words>

          <Words x={8} y={172} strong>PPO</Words>
          <Words x={42} y={172}>one completion for a prompt, compared with a critic’s prediction</Words>
          <Frame x={2} y={180} w={656} h={120} />
          <Words x={10} y={230} strong>prompt x</Words>
          <Wire d="M74 226H90" />
          <Box x={94} y={201} w={90} h={50} tone="blue" name="Actor π" sub="trained" />
          <Wire d="M184 226H206" />
          <Words x={258} y={206} anchor="middle">1 completion</Words>
          {Array.from({ length: 7 }, (_, i) => <Box key={i} x={210 + i * 14} y={220} w={12} h={12} r={3} lit={i === 6} />)}
          <Wire d="M306 226H448" />
          <Words x={377} y={218} anchor="middle">R, last token only</Words>
          <Wire d="M258 234V274H336" />
          <Box x={340} y={254} w={90} h={40} tone="blue" name="Critic V" sub="trained" />
          <Wire d="M430 274H492V252" />
          <Words x={500} y={280}>a value for every token</Words>
          <Box x={452} y={204} w={80} h={44} name="GAE" sub="backwards" />
          <Wire d="M532 226H548" />
          <Box x={552} y={204} w={100} h={44} name="Advantage" sub="one per token" />
        </Diagram>
        <Key items={[TRAINED]} />
      </Panel>
    </Figure>
  );
}

// ---- The two losses against the ratio ---------------------------------------------------

/** The per-token formulas of `train_grpo.py`, as curves over the probability ratio: the clipped objective, and the weight each loss puts on the gradient of the token's log-probability. */
export function RatioCurves({ epsilon, cap }: { epsilon: number; cap: number }) {
  const [advantage, setAdvantage] = useState(1);
  const low = +(1 - epsilon).toFixed(6), high = +(1 + epsilon).toFixed(6), ends: [number, number] = [0.5, 8];
  // A fine grid on the logarithmic axis, the places where a formula turns, and a point just past each place where a weight jumps to zero.
  const ratios = [...new Set([...Array.from({ length: 49 }, (_, i) => ends[0] * (ends[1] / ends[0]) ** (i / 48)), low / 1.0005, low, 1, high, high * 1.0005, cap].map(r => +r.toFixed(6)))].sort((a, b) => a - b);
  const clipped = (r: number) => Math.min(Math.max(r, low), high);
  const objective = (r: number) => Math.min(r * advantage, clipped(r) * advantage);
  const clippedWeight = (r: number) => ((advantage > 0 && r > high) || (advantage < 0 && r < low) ? 0 : r * advantage);
  const cispoWeight = (r: number) => Math.min(r, cap) * advantage;
  const curve = (f: (r: number) => number) => ratios.map(r => ({ x: r, y: f(r) }));
  const x = { title: 'Probability ratio r (logarithmic axis)', log: true, domain: ends, ticks: [ends[0], low, 1, high, 2, cap, ends[1]], format: (v: number) => String(+v.toFixed(2)) };
  const y = { format: (v: number) => v.toFixed(2).replace('-', '−'), domain: (advantage > 0 ? [0, ends[1]] : [-ends[1], 0]) as [number, number] };
  return (
    <Figure
      title="One token under the two losses, against its probability ratio"
      label={`Two line charts over the probability ratio of a token, for an advantage of plus or minus one. The first shows the clipped objective beside the ratio times the advantage. The second shows the weight on the gradient of the token's log-probability under the clipped loss, which is zero beyond the clip range on one side, and under CISPO, which is capped at a ratio of ${cap}.`}
      note={`The clip range is ${low} to ${high} and CISPO’s cap is a ratio of ${cap}. The penalty towards the reference model is left out of both charts.`}
    >
      <Controls>
        <Choice legend="Advantage of the token" options={[{ value: 1, label: '+1' }, { value: -1, label: '−1' }]} value={advantage} onChange={setAdvantage} />
      </Controls>
      <Panel title="The clipped objective: the smaller of r × A and clip(r) × A">
        <Lines
          height={170}
          x={x}
          y={{ ...y, title: 'Objective of the token, which the loss negates' }}
          series={[
            { name: 'r × A, no clip', tone: 'soft', points: curve(r => r * advantage) },
            { name: 'The clipped objective', tone: 'orange', dashed: true, points: curve(objective) },
          ]}
        />
      </Panel>
      <Panel title="What reaches the weights: the factor on the gradient of the token’s log-probability">
        <Lines
          height={170}
          x={x}
          y={{ ...y, title: 'Factor on ∇ log π of the token' }}
          series={[
            { name: 'CISPO, the default loss', tone: 'blue', points: curve(cispoWeight) },
            { name: 'The clipped loss', tone: 'orange', dashed: true, points: curve(clippedWeight) },
          ]}
        />
      </Panel>
    </Figure>
  );
}

interface RatioLook { largest_log_ratio: number; share_outside_the_clip: number }
interface SingleUpdate {
  step: number; ratio_at_the_update: RatioLook; second_look_as_the_trainer_computes_it: RatioLook; second_look_in_32_bit: RatioLook;
  loss: { grpo: number; cispo: number }; cosine_between_the_gradients_of_the_two_losses: number;
  two_losses_at_a_second_pass: { as_the_trainer_computes_it: { cosine_between_the_gradients: number }; in_32_bit: { cosine_between_the_gradients: number } };
}

/** Each single update at three moments: at the update, and on the same rollout after it as the trainer's 16-bit pass and a 32-bit pass compute it. */
export function SingleUpdates({ updates, epsilon }: { updates: SingleUpdate[]; epsilon: number }) {
  const rows = updates.map(u => `update ${u.step}`);
  const moments = ['At the update', 'After it, trainer', 'After it, 32-bit'];
  const looks = (u: SingleUpdate) => [u.ratio_at_the_update, u.second_look_as_the_trainer_computes_it, u.second_look_in_32_bit];
  return (
    <Figure
      title="The ratio at each update, and on the same rollout after it"
      label="Four grids with one row for each update. Three have a column for the update itself and two for the same rollout read again after the update, by the trainer's 16-bit forward pass and in 32 bits: the largest size of the logarithm of a ratio, the share of tokens outside the clip range, and the cosine between the gradients of the two losses. The fourth gives the loss that the log prints for the default loss and for the clipped loss."
      note="“Trainer” is the trainer’s own 16-bit forward pass, “32-bit” the same weights with every number in 32 bits. A bluer cell is a larger value. In the last grid orange is a value below zero."
    >
      <Panel title="Largest size of the logarithm of a ratio, over all tokens of the rollout">
        <Heat names="5.5rem" rows={rows} columns={moments} values={updates.map(u => looks(u).map(l => l.largest_log_ratio))} format={sci} />
      </Panel>
      <Panel title={`Share of tokens outside the clip range of 1 ± ${epsilon}`}>
        <Heat names="5.5rem" rows={rows} columns={moments} values={updates.map(u => looks(u).map(l => l.share_outside_the_clip))} format={v => pct(v, 1)} />
      </Panel>
      <Panel title="Cosine between the gradients of the two losses">
        <Heat
          names="5.5rem"
          domain={[0, 1]}
          rows={rows}
          columns={moments}
          values={updates.map(u => [u.cosine_between_the_gradients_of_the_two_losses, u.two_losses_at_a_second_pass.as_the_trainer_computes_it.cosine_between_the_gradients, u.two_losses_at_a_second_pass.in_32_bit.cosine_between_the_gradients])}
          format={v => v.toFixed(3)}
        />
      </Panel>
      <Panel title="Loss the log prints at the update">
        <Heat signed names="5.5rem" rows={rows} columns={['Default loss', 'Clipped loss']} values={updates.map(u => [u.loss.cispo, u.loss.grpo])} format={v => signed(v, 4)} />
      </Panel>
    </Figure>
  );
}

// ---- PPO --------------------------------------------------------------------------------

/** The four models of `train_ppo.py` and the two losses, with what each loss trains. */
export function PpoModels({ gamma, lam, klCoef }: { gamma: number; lam: number; klCoef: number }) {
  return (
    <Figure
      title="The four models of a PPO step, and what trains which"
      label="A diagram of the PPO trainer. The prompt and the completion go to four models. The critic gives a value at every token and the reward function one reward, and generalized advantage estimation turns the two into returns and advantages. The value loss compares the critic's values with the returns and trains the critic. The policy loss takes the advantages, the actor's ratio and a penalty for the actor's distance from the fixed reference model, and trains the actor."
    >
      <Panel>
        <Diagram width={660} height={282} label={`The critic's values and the reward R go into generalized advantage estimation with γ = ${gamma} and λ = ${lam}. Its returns and the critic's values make the value loss, which trains the critic. Its advantages, the actor's ratio of new to old probability, and ${klCoef} times the distance of the actor from the reference model make the policy loss, which trains the actor. The reward function and the reference model are kept fixed.`}>
          <Words x={8} y={150} strong>prompt x,</Words>
          <Words x={8} y={166} strong>completion y</Words>
          <Wire d="M102 154H118" arrow={false} />
          <Wire d="M118 58V250" arrow={false} />
          <Tap x={118} y={122} />
          <Tap x={118} y={154} />
          <Tap x={118} y={186} />
          <Wire d="M118 58H146" />
          <Wire d="M118 122H146" />
          <Wire d="M118 186H146" />
          <Wire d="M118 250H146" />
          <Box x={150} y={36} w={150} h={44} tone="blue" name="Critic V" sub="a second copy, trained" />
          <Box x={150} y={100} w={150} h={44} look="outline" name="Reward" sub="rules + reward model" />
          <Box x={150} y={164} w={150} h={44} tone="blue" name="Actor π" sub="the policy, trained" />
          <Box x={150} y={228} w={150} h={44} look="outline" name="Reference model" sub="starting weights, fixed" />
          <Wire d="M300 58H516" />
          <Tap x={380} y={58} />
          <Wire d="M380 58V96" />
          <Words x={408} y={50} anchor="middle">a value at every token</Words>
          <Wire d="M300 122H316" />
          <Words x={308} y={114} anchor="middle" strong>R</Words>
          <Box x={320} y={100} w={120} h={44} name="GAE" sub={`γ = ${gamma}, λ = ${lam}`} />
          <Wire d="M440 112H586V84" />
          <Words x={448} y={104}>returns</Words>
          <Wire d="M440 132H586V160" />
          <Words x={448} y={148}>advantages A</Words>
          <Box x={520} y={36} w={132} h={44} name="Value loss" sub="trains the critic" />
          <Box x={520} y={164} w={132} h={44} name="Policy loss" sub="trains the actor" />
          <Wire d="M300 186H516" />
          <Words x={408} y={178} anchor="middle">ratio of new to old probability</Words>
          <Wire d="M300 250H586V212" />
          <Words x={308} y={242}>distance of π from it, × {klCoef}</Words>
        </Diagram>
        <Key items={[TRAINED, FIXED]} />
      </Panel>
    </Figure>
  );
}

/** The factor (γλ) to the power of the distance, which the backward loop puts on the reward of the last token. */
export function RewardReach({ gamma, lam }: { gamma: number; lam: number }) {
  const far = 150;
  return (
    <Figure
      title="How much of the reward reaches a token"
      label={`A line chart of the factor on the reward in a token's advantage against the number of tokens between it and the last token: γλ to the power of that number, which falls from 1 at the last token towards 0.`}
    >
      <Panel>
        <Lines
          height={170}
          x={{ title: 'Tokens before the last token', ticks: [0, 25, 50, 75, 100, 125, far] }}
          y={{ title: `Factor on the reward in the token’s advantage: γλ = ${+(gamma * lam).toFixed(4)} to the power of that number`, domain: [0, 1], format: v => pct(v, v > 0 && v < 0.1 ? 2 : 0) }}
          series={[{ name: 'Share of the reward that reaches the token', tone: 'aqua', points: Array.from({ length: far + 1 }, (_, k) => ({ x: k, y: (gamma * lam) ** k })) }]}
        />
      </Panel>
    </Figure>
  );
}

interface AdvantageAtAPlace { tokens_from_the_end: string; tokens: number; mean_size_of_the_reward_s_part: number; mean_size_of_the_critic_s_part: number }

/** The two parts of a token's advantage by its distance from the last token, averaged over the tokens of every step. */
export function AdvantageParts({ steps }: { steps: { advantage_before_it_is_normalised: AdvantageAtAPlace[] }[] }) {
  const all = steps.flatMap(s => s.advantage_before_it_is_normalised);
  const places = [...new Set(all.map(a => a.tokens_from_the_end))].map(name => {
    const here = all.filter(a => a.tokens_from_the_end === name);
    const tokens = here.reduce((a, b) => a + b.tokens, 0);
    const weighted = (key: 'mean_size_of_the_reward_s_part' | 'mean_size_of_the_critic_s_part') => here.reduce((a, b) => a + b[key] * b.tokens, 0) / tokens;
    return { name: name === 'the last token' ? 'The last token' : name.includes('before') ? name : `${name} tokens before it`, tokens, reward: weighted('mean_size_of_the_reward_s_part'), critic: weighted('mean_size_of_the_critic_s_part') };
  });
  const total = places.reduce((a, b) => a + b.tokens, 0);
  const domain: [number, number] = [0, Math.max(...places.flatMap(p => [p.reward, p.critic]))];
  return (
    <Figure
      title="The two parts of a token’s advantage, by its place in the completion"
      label="Two bar charts over five distances from the last token: the mean size of the part of a token's advantage that comes from the reward, and of the part that comes from the critic's predictions alone."
      note="A bar is the mean absolute size over the tokens at that place, before the advantage is normalised. Both charts share one scale."
    >
      <Panel title="The part from the reward">
        <Bars names="18rem" domain={domain} format={v => v.toFixed(3)} rows={places.map(p => ({ name: p.name, detail: `${pct(p.tokens / total, 1)} of tokens`, value: p.reward, tone: 'aqua' }))} />
      </Panel>
      <Panel title="The part from the critic alone">
        <Bars names="18rem" domain={domain} format={v => v.toFixed(3)} rows={places.map(p => ({ name: p.name, value: p.critic, tone: 'blue' }))} />
      </Panel>
    </Figure>
  );
}

interface Pass {
  pass: number; stopped_early: boolean; approximate_kl: number; approximate_kl_in_32_bit: number; share_outside_the_clip: number; share_outside_the_clip_in_32_bit: number;
  mean_move_of_a_weight_in_learning_rates: number;
}

/** Every pass of the PPO steps: the estimate the stop tests and the share outside the clip at the later passes, and how far a weight moved in each pass. */
export function PpoPasses({ steps, limit, clip }: { steps: { step: number; passes: Pass[] }[]; limit: number; clip: number }) {
  const passes = steps.flatMap(s => s.passes.map(p => ({ ...p, step: s.step })));
  const later = passes.filter(p => p.pass > 1), first = passes.filter(p => p.pass === 1);
  const several = steps.some(s => s.passes.length > 2);
  const name = (p: { step: number; pass: number }) => `step ${p.step}${several ? `, pass ${p.pass}` : ''}`;
  const firstAtZero = first.every(p => p.approximate_kl === 0 && p.approximate_kl_in_32_bit === 0 && p.share_outside_the_clip === 0 && p.share_outside_the_clip_in_32_bit === 0);
  const tick = { name: 'the same in 32 bits', mark: 'tick' as const };
  return (
    <Figure
      title="PPO’s passes over one rollout, as the trainer computes them and in 32 bits"
      label="Three charts of the PPO steps. A dot chart on a logarithmic axis of the estimated move from the sampling policy at the second pass of each step, with the limit for a stop. A bar chart of the share of tokens outside the clip at the second pass. A bar chart of the mean move of a weight in every pass. The first two also mark the value computed in 32 bits."
      note={firstAtZero ? 'At the first pass of every step the estimate is 0 and no token is outside the clip, in both computations, so the first two charts show the later passes only.' : undefined}
    >
      <Panel title="Estimated move from the sampling policy at the second pass">
        <Dots
          log
          names="14rem"
          axis="half the mean squared logarithm of the ratio, on a logarithmic axis"
          format={sci}
          formatTick={powerOfTen}
          reference={{ value: limit, name: `the limit for a stop, ${limit}` }}
          rows={later.filter(p => p.approximate_kl > 0).map(p => ({
            name: name(p),
            detail: `${p.stopped_early ? 'stopped, ' : ''}32-bit ${sci(p.approximate_kl_in_32_bit)}`,
            value: p.approximate_kl,
            against: p.approximate_kl_in_32_bit > 0 ? p.approximate_kl_in_32_bit : undefined,
          }))}
        />
        <Key items={[{ name: 'as the trainer computes it', tone: 'blue', mark: 'dot' }, tick]} />
      </Panel>
      <Panel title={`Share of tokens outside the clip range of 1 ± ${clip} at the second pass`}>
        <Bars names="14rem" format={v => pct(v, 1)} rows={later.map(p => ({ name: name(p), detail: `32-bit ${pct(p.share_outside_the_clip_in_32_bit, 1)}`, value: p.share_outside_the_clip, against: p.share_outside_the_clip_in_32_bit }))} />
        <Key items={[{ name: 'as the trainer computes it', tone: 'blue' }, tick]} />
      </Panel>
      <Panel title="Mean move of a weight in each pass, in learning rates">
        <Bars names="14rem" format={v => v.toFixed(2)} rows={passes.map(p => ({ name: `step ${p.step}, pass ${p.pass}`, detail: p.stopped_early ? 'stopped: a gradient of zero' : undefined, value: p.mean_move_of_a_weight_in_learning_rates }))} />
      </Panel>
    </Figure>
  );
}

// ---- Weights scored against the starting model ------------------------------------------

interface Difference { difference: number; standard_error: number }
type Measure = 'reward' | 'reward_model' | 'thinking_length' | 'length' | 'repetition' | 'tokens' | 'ended';
type Changes = Record<Measure, Difference>;
const MEASURES: { value: Measure; label: string; axis: string; times: number; digits: number }[] = [
  { value: 'reward', label: 'reward', axis: 'change of the reward', times: 1, digits: 2 },
  { value: 'reward_model', label: 'reward model’s score', axis: 'change of the reward model’s score', times: 1, digits: 2 },
  { value: 'thinking_length', label: 'thinking length term', axis: 'change of the thinking length term of the reward', times: 1, digits: 2 },
  { value: 'length', label: 'length term', axis: 'change of the length term of the reward', times: 1, digits: 2 },
  { value: 'repetition', label: 'repetition term', axis: 'change of the repetition term of the reward', times: 1, digits: 2 },
  { value: 'tokens', label: 'tokens', axis: 'change of the tokens in a completion', times: 1, digits: 0 },
  { value: 'ended', label: 'ended by itself', axis: 'change of the share of completions that end by themselves, in percentage points', times: 100, digits: 1 },
];
const AGAINST_THE_START = 'The dashed line is the starting model. The line through a dot is one standard error either side, over the prompts.';

/** One measure at a time for several sets of weights: its change against the starting model with its standard error. */
function ChangeDots({ rows, measure, names }: { rows: { name: string; detail?: string; tone: Tone; against: Changes }[]; measure: Measure; names: string }) {
  const m = MEASURES.find(x => x.value === measure)!;
  return (
    <Dots
      names={names}
      axis={m.axis}
      format={v => signed(v, m.digits)}
      formatError={e => e.toFixed(m.digits)}
      reference={{ value: 0 }}
      rows={rows.map(r => ({ name: r.name, detail: r.detail, tone: r.tone, value: r.against[measure].difference * m.times, error: r.against[measure].standard_error * m.times }))}
    />
  );
}
const measureSwitch = (measure: Measure, setMeasure: (m: Measure) => void) => (
  <Controls>
    <Choice legend="Change of" options={MEASURES.map(m => ({ value: m.value, label: m.label }))} value={measure} onChange={setMeasure} />
  </Controls>
);

export interface ScoredRun { name: string; tone: Tone; against: Changes; move?: number; summedRates?: number; seconds?: number }

/** This lesson's runs on the held-back prompts, one measure at a time, with how far each run moved its weights and how long it took. */
export function RunsAgainstTheStart({ runs }: { runs: ScoredRun[] }) {
  const [measure, setMeasure] = useState<Measure>('reward');
  const moved = runs.filter(r => r.move !== undefined && r.move > 0), timed = runs.filter(r => r.seconds !== undefined);
  return (
    <Figure
      title="Each run’s saved weights against the starting model"
      label="A dot chart of the change of one measure against the starting model for each run, with its standard error, and a switch between seven measures: the reward, four of its terms, the tokens in a completion and the share of completions that end by themselves. Below it, the mean move of a weight in each run on a logarithmic axis, and the minutes each run took."
      note={AGAINST_THE_START}
    >
      {measureSwitch(measure, setMeasure)}
      <Panel>
        <ChangeDots rows={runs} measure={measure} names="13rem" />
        <Key items={[{ name: 'default rates', tone: 'ramp1', mark: 'dot' }, { name: '50 times the default rates', tone: 'ramp3', mark: 'dot' }]} />
      </Panel>
      {moved.length > 0 && (
        <Panel title="Mean move of a weight over the run">
          <Dots
            log
            names="13rem"
            axis="mean absolute change of a weight, on a logarithmic axis"
            format={sci}
            formatTick={powerOfTen}
            rows={moved.map(r => ({ name: r.name, detail: r.summedRates ? `${pct(r.move! / r.summedRates)} of summed rates` : undefined, tone: r.tone, value: r.move! }))}
          />
        </Panel>
      )}
      {timed.length > 0 && (
        <Panel title="Time the run took">
          <Bars names="13rem" format={v => `${Math.round(v)} minutes`} rows={timed.map(r => ({ name: r.name, tone: r.tone, value: r.seconds! / 60 }))} />
        </Panel>
      )}
    </Figure>
  );
}

/** The released weights on the same prompts, one measure at a time. */
export function ReleasedAgainstTheStart({ weights, startingReward }: { weights: { name: string; reward: number; against: Changes }[]; startingReward: number }) {
  const [measure, setMeasure] = useState<Measure>('reward');
  return (
    <Figure
      title="The released weights against this lesson’s starting model"
      label="A dot chart of the change of one measure against this lesson's starting model for the released GRPO weights and the released PPO weights, with its standard error, and a switch between seven measures: the reward, four of its terms, the tokens in a completion and the share of completions that end by themselves."
      note={AGAINST_THE_START}
    >
      {measureSwitch(measure, setMeasure)}
      <Panel title={measure === 'reward' ? 'Change of the reward' : undefined} total={measure === 'reward' ? `starting model ${signed(startingReward, 2)}` : undefined}>
        <ChangeDots rows={weights.map(w => ({ name: w.name, detail: measure === 'reward' ? `reward ${signed(w.reward, 2)}` : undefined, tone: 'blue', against: w.against }))} measure={measure} names="15rem" />
      </Panel>
    </Figure>
  );
}

// ---- The critic -------------------------------------------------------------------------

export interface CriticTest {
  completions: number; mean_reward: number; variance_of_the_reward: number;
  at: { where: string; mean_value: number; standard_deviation_of_the_value: number; mean_squared_error: number; share_of_the_reward_s_variance_explained: number; correlation_with_the_reward: number | null }[];
}
/** A critic's score with the gap between its mean value and the test's mean reward taken out: a wrong level costs the squared gap and says nothing about what the critic can tell apart. */
export const levelled = (t: CriticTest, a: CriticTest['at'][number]) => 1 - (a.mean_squared_error - (a.mean_value - t.mean_reward) ** 2) / t.variance_of_the_reward;

/** Each critic at five places of a completion: its score, the score with its level corrected, and the score of an untrained value layer. */
export function CriticScores({ critics }: { critics: { name: string; trained: CriticTest; before: CriticTest }[] }) {
  return (
    <Figure
      title="Share of the reward’s variance each critic explains"
      label="One grid for each critic, with five columns for five places in a completion and three rows: the critic as tested, the same critic with its values shifted to the mean reward of the test, and a critic with an untrained value layer on the same completions."
      note="Blue is above zero, where a critic does better than a constant equal to the mean reward, and orange is below zero. A cell has its full colour from 1 on, either side of zero."
    >
      {critics.map(c => (
        <Panel key={c.name} title={capital(c.name)}>
          <Heat
            signed
            domain={[-1, 1]}
            names="13rem"
            corner="At"
            rows={['The critic as tested', 'Its values shifted to the test’s mean reward', 'An untrained value layer']}
            columns={c.trained.at.map(a => a.where)}
            values={[
              c.trained.at.map(a => a.share_of_the_reward_s_variance_explained),
              c.trained.at.map(a => levelled(c.trained, a)),
              c.before.at.map(a => a.share_of_the_reward_s_variance_explained),
            ]}
            format={v => signed(v, 2)}
          />
        </Panel>
      ))}
    </Figure>
  );
}

// ---- The released files, value by value -------------------------------------------------

const FILE_IN_SHORT: Record<string, string> = {
  'the released GRPO weights': 'released GRPO weights',
  'the released PPO weights': 'released PPO weights',
  'the chat model the trainers start from': 'the starting model',
  'this lesson\'s GRPO run at 50 times the rates': 'this lesson’s GRPO run',
  'this lesson\'s PPO run at 50 times the rates': 'this lesson’s PPO run',
};

/** For each pair of weight files, the share of stored values that are equal, in three groups of weights. */
export function StoredValuesEqual<G extends string>({ groups, counts, pairs }: { groups: readonly G[]; counts: Record<G, number>; pairs: ({ first: string; second: string } & Record<G, number>)[] }) {
  const short = (name: string) => FILE_IN_SHORT[name] ?? name;
  return (
    <Figure
      title="Share of stored values that two files have in common"
      label="A grid with one row for each pair of weight files and one column for each group of weights: the token embeddings, the normalisation gains and all other weights. Each cell is the share of the stored 16-bit values that are equal in the two files."
      note="A bluer cell is a larger share. This lesson’s runs are the two at 50 times the default rates."
    >
      <Panel>
        <Heat
          names="15rem"
          domain={[0, 1]}
          corner="Files"
          rows={pairs.map(p => `${capital(short(p.first))} and ${short(p.second)}`)}
          columns={groups.map(g => `${capital(g)}, ${n(counts[g])} values`)}
          values={pairs.map(p => groups.map(g => p[g]))}
          format={v => (v === 1 ? 'all' : pct(v, 1))}
        />
      </Panel>
    </Figure>
  );
}
