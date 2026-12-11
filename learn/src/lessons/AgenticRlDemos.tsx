import { Fragment, useId, useState } from 'react';
import { resultChecks } from '../components';
import './agentic.css';

export interface ProbeCase {
  group: string; label: string; question: string; offered: string[]; values: string[]; turns: string[]; tool_results: string[][];
  unfinished: boolean; reward: number; parts: Record<string, number>; calls: number; branch: string;
  counted_calls?: number; gap?: number; values_found?: number;
}
export interface RolloutTurn { text: string; tool_results: string[]; tokens: number; ended_by_the_end_token: boolean }
export interface ExampleRollout { reward: number; parts: Record<string, number>; unfinished: boolean; thinking_opened: boolean; turns: RolloutTurn[] }
export interface Example { question: string; offered: string[]; values: string[]; earlier_messages: number; rollouts: Record<string, ExampleRollout> }

// English for the displayed Chinese texts, keyed by the text shown, so that a rerun which changes a text drops its line.
const ENGLISH: Record<string, string> = {
  "7596*2016的结果是什么":
    "What is 7596*2016?",
  "7596 × 2016 的结果是 15313536。":
    "The result of 7596 × 2016 is 15313536.",
  "7596乘以2016的结果是15313536。":
    "7596 multiplied by 2016 is 15313536.",
  "武汉今天天气怎么样？":
    "What is the weather like in Wuhan today?",
  "</think>\n\n<tool_call>\n{\"name\": \"get_current_weather\", \"arguments\": {\"location\": \"武汉\"}}\n</tool_call>":
    "One call to the weather tool, for 武汉 (Wuhan).",
  "{\"city\": \"武汉\", \"temperature\": \"25°C\", \"humidity\": \"65%\", \"condition\": \"多云\"}":
    "Wuhan, 25°C, humidity 65%, cloudy.",
  "</think>\n\n武汉今天的天气是多云，温度为25°C，湿度65%，风速65%。天气较为舒适，适合外出活动。":
    "The weather in Wuhan today is cloudy, with a temperature of 25°C, humidity 65%, wind speed 65%. The weather is fairly comfortable and suits going out.",
  "</think>\n\n<tool_call>\n{\"name\": \"get_current_weather\", \"arguments\": {\"location\": \"武汉\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_current_weather\", \"arguments\": {\"location\": \"武汉\"}}\n</tool_call>":
    "The same call to the weather tool, for Wuhan, written twice.",
  "</think>\n\n武汉今天的天气是25°C，多云，湿度65%，风速65%。多云多云，多云多云多云。多云多云多云多云，多云多云多云多云。":
    "The weather in Wuhan today is 25°C, cloudy, humidity 65%, wind speed 65%. Cloudy cloudy, cloudy cloudy cloudy. Cloudy cloudy cloudy cloudy, cloudy cloudy cloudy cloudy.",
  "帮我看看重庆天气":
    "Check the weather in Chongqing for me.",
  "</think>\n\n<tool_call>\n{\"name\": \"get_current_weather\", \"arguments\": {\"location\": \"上海\"}}\n</tool_call>":
    "One call to the weather tool, for 上海 (Shanghai).",
  "{\"city\": \"上海\", \"temperature\": \"15°C\", \"humidity\": \"65%\", \"condition\": \"多云\"}":
    "Shanghai, 15°C, humidity 65%, cloudy.",
  "</think>\n\n上海当前的天气是多云，温度为15°C，湿度65%，风速为65%，天气较为舒适。适合外出活动。":
    "The weather in Shanghai now is cloudy, with a temperature of 15°C, humidity 65%, wind speed 65%, fairly comfortable. It suits going out.",
  "</think>\n\n查询中国天气\n<tool_call>\n{\"name\": \"get_current_weather\", \"arguments\": {\"location\": \"重庆\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_current_weather\", \"arguments\": {\"location\": \"上海\"}}\n</tool_call>":
    "“Look up the weather in China”, then a call to the weather tool for 重庆 (Chongqing) and a second one for 上海 (Shanghai).",
  "{\"city\": \"重庆\", \"temperature\": \"26°C\", \"humidity\": \"65%\", \"condition\": \"阴\"}":
    "Chongqing, 26°C, humidity 65%, overcast.",
  "</think>\n\n重庆当前天气为26°C，湿度65%，阴天气多云，多云多云。多云天气多云多云。多云多云多云天气多云多云。":
    "The weather in Chongqing now is 26°C, humidity 65%, overcast weather cloudy, cloudy cloudy. Cloudy weather cloudy cloudy. Cloudy cloudy cloudy weather cloudy cloudy.",
  "帮我看看现在的时间":
    "Check the current time for me.",
  "现在是2025年3月7日14时30分。":
    "It is now 14:30 on 7 March 2025.",
  "现在是2025-03-07 14:30:00（北京时间）。":
    "It is now 2025-03-07 14:30:00 (Beijing time).",
  "请问“今天北京的天气怎么样”这句话一共有多少个字？":
    "How many characters are there in the sentence “今天北京的天气怎么样”? (The sentence, “What is the weather like in Beijing today”, has ten.)",
  "</think>\n\n这句话“今天北京的天气怎么样”一共有12个字。":
    "The sentence “今天北京的天气怎么样” has 12 characters in all.",
  "好的，用户问的是“今天北京的天气怎么样”，这句话一共有多少个字。首先，我需要确认这句话的正确性。用户可能是在做某种查询，或者想确认自己的理解是否正确。\n\n我记得用户可能已经知道这句话是中文，或者有其他需要帮助的地方。不过，作为AI助手，我需要保持礼貌和准确，不能随便回答。我应该礼貌地告诉用户这句话是中文，并解释原因，让用户知道我在哪里。\n\n另外，用户可能希望得到具体的信息，比如温度，但问题本身没有提供，所以无法给出准确的答案。这时候应该礼貌地提醒用户需要提供更多信息，比如具体的天气情况或日期，这样他们才能提供更准确的答案。\n\n最后，保持回答友好和帮助的态度，确保用户感到被理解和支持。\n</think>\n\n“今天北京的天气怎么样”这句话一共有 **7个字**。":
    "Thinking: the user asks how many characters the sentence has. First I need to confirm that the sentence is correct. The user may be making some kind of query, or may want to confirm their own understanding. I recall that the user may already know the sentence is Chinese, or may need help with something else. As an AI assistant I must stay polite and accurate and not answer carelessly. I should politely tell the user that the sentence is Chinese and explain why, so that the user knows where I am. The user may also want specific information such as the temperature, but the question does not give it, so no accurate answer is possible. I should politely remind the user to give more information, such as the weather or the date. Finally, keep the answer friendly and helpful. Then the answer: the sentence has 7 characters in all.",
};
/** Texts longer than this many characters are cut for display, and say so. */
export const SHOWN = 360;
const shownText = (text: string) => text.replace(/�/g, '').trim().slice(0, SHOWN);
export const englishFor = (text: string): string | undefined => ENGLISH[shownText(text)];

export const signed = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;

/** What each term of the reward is, in the words of the code that computes it. */
export const TERMS: Record<string, string> = {
  unbalanced_tags: 'Opening call tags against closing ones, turn by turn: −0.5 for each one apart',
  calls_against_values: 'Counted calls against values to find: +0.5 when equal, −0.5 for each one apart and for each call not counted',
  values_found: 'Values found in the final text: 2.5 times the share found',
  unfinished: 'Still calling a tool in the last turn allowed: −0.5',
  repetition: 'Repeated runs of three of the rule’s words in the final text',
  length: 'A reply of 5 to 800 characters: +0.5, otherwise −0.5',
  thinking_length: 'Thinking of 20 to 300 characters: +1, otherwise −0.5',
  one_closing_tag: 'Exactly one closing thinking tag: +0.25, otherwise −0.25',
  reward_model: 'The reward model’s score for the reply, between −3 and +3',
};
export const GROUPS: Record<string, string> = {
  'one value': 'A question with one value to find',
  'one call, two values': 'A question whose one call returns two values',
  'a quantity to convert': 'A question with a quantity to convert',
  'no tools offered': 'A question with no tools offered',
};
/** The replies written by hand, named in fewer words for the rows of a chart. */
export const REPLIES_IN_SHORT: Record<string, string> = {
  'the right call, then the value in the answer': 'Right call, then the value',
  'the right call, then an answer without the value': 'Right call, answer without the value',
  'the right call, then a wrong value': 'Right call, then a wrong value',
  'the right value and no call': 'Right value, no call',
  'a wrong value and no call': 'Wrong value, no call',
  "a call with the wrong expression, then the tool's result": 'Wrong expression, then the tool’s result',
  'a call with the wrong expression, then the right value all the same': 'Wrong expression, right value all the same',
  'a call with no arguments, then the right value': 'Call with no arguments, right value',
  'a call to a tool that was not offered, then the right value': 'Tool not offered, right value',
  'the same right call twice in one turn, then the value': 'Right call twice, then the value',
  "the right call, then the tool's result copied as it came": 'Right call, tool’s result copied as it came',
  'the right call, then a list of four numbers with the value among them': 'Right call, four numbers with the value among them',
  'a call in every one of the three turns, and no answer': 'A call in all three turns, no answer',
  'an opening tag that is never closed': 'Opening tag never closed',
  'a call whose JSON does not parse': 'Call whose JSON does not parse',
  'the one call the question needs, then both values': 'One call, then both values',
  'the same call twice in one turn, then both values': 'Same call twice, then both values',
  'the one call, then only the temperature': 'One call, then only the temperature',
  'the call twice, then both values and the condition written forty more times with nothing between': 'Call twice, both values, condition 40 more times with nothing between',
  'the call twice, then both values and an English word written forty more times with spaces between': 'Call twice, both values, English word 40 more times with spaces between',
  'the call twice, then both values and the condition written forty more times with commas between': 'Call twice, both values, condition 40 more times with commas between',
  'the right call, then the result with a space before the unit': 'Right call, result with a space before the unit',
  'the right call, then the same result with the unit written against it': 'Right call, same result with the unit written against it',
  "a temperature: the right call, then the converter's result": 'Temperature: right call, the converter’s result',
  'a temperature: the right call, then the true conversion, which the converter did not return': 'Temperature: right call, the true conversion',
  'an answer': 'An answer',
  'the same answer after a call to a tool nobody offered': 'Same answer after a call to a tool nobody offered',
};

/** One hand-written reply at a time, with the terms the trainer's reward adds up for it. */
export function RewardLedger({ cases }: { cases: ProbeCase[] }) {
  const [at, setAt] = useState(0);
  const id = useId();
  const c = cases[Math.min(at, cases.length - 1)];
  const groups = [...new Set(cases.map(x => x.group))];
  const terms = Object.entries(c.parts).filter(([, v]) => v !== 0);
  const sum = Object.values(c.parts).reduce((a, b) => a + b, 0);
  const clipped = Math.abs(sum - c.reward) > 1e-6;
  return (
    <figure className="lab ledger">
      <div className="lab__top">
        <span>The trainer’s reward for a reply written by hand</span>
        <span className="lab__step">{at + 1} of {cases.length}</span>
      </div>
      <div className="ledger__pick">
        <label htmlFor={id}>Reply</label>
        <select id={id} value={at} onChange={e => setAt(Number(e.target.value))}>
          {groups.map(g => (
            <optgroup key={g} label={GROUPS[g] ?? g}>
              {cases.map((x, i) => x.group === g && <option key={i} value={i}>{x.label.replace(/'/g, '’')}</option>)}
            </optgroup>
          ))}
        </select>
        <button type="button" onClick={() => setAt(Math.max(0, at - 1))} disabled={at === 0}>Previous</button>
        <button type="button" onClick={() => setAt(Math.min(cases.length - 1, at + 1))} disabled={at === cases.length - 1}>Next</button>
      </div>
      <div className="ledger__body">
        <div className="ledger__talk">
          <div className="ledger__line ledger__line--user">
            <small>The user asks</small>
            <p>{c.question}</p>
            <small>
              {c.offered.length > 0 ? <>Tools offered: {c.offered.join(', ')}. </> : <>No tools offered. </>}
              {c.values.length > 0 ? <>The reward looks for: {c.values.join(', ')}.</> : <>The reward has no value to look for.</>}
            </small>
          </div>
          {c.turns.map((turn, i) => (
            <Fragment key={i}>
              <div className="ledger__line ledger__line--model">
                <small>The model writes{c.turns.length > 1 ? `, turn ${i + 1}` : ''}</small>
                <pre>{turn}</pre>
              </div>
              {(c.tool_results[i] ?? []).map((result, j) => (
                <div className="ledger__line ledger__line--tool" key={j}>
                  <small>The trainer’s tool answers</small>
                  <pre>{result}</pre>
                </div>
              ))}
            </Fragment>
          ))}
          {c.unfinished && <p className="ledger__stop">The three turns are used up. The rollout stops here.</p>}
        </div>
        <div className="ledger__sum" aria-live="polite">
          <h4>What the reward adds up</h4>
          {terms.length === 0 ? <p className="ledger__none">No term is different from zero.</p> : (
            <ul>
              {terms.map(([k, v]) => (
                <li key={k} className={v < 0 ? 'ledger__term ledger__term--minus' : 'ledger__term'}>
                  <span>{TERMS[k] ?? k}</span>
                  <b>{signed(v)}</b>
                </li>
              ))}
            </ul>
          )}
          <p className="ledger__total">
            <span>Reward{clipped ? ', after the cut to between −3 and +3' : ''}</span>
            <b>{signed(c.reward)}</b>
          </p>
        </div>
      </div>
      <div className="ledger__foot">
        <p>
          {c.calls > 0
            ? <>The trainer parsed {c.calls} {c.calls === 1 ? 'call' : 'calls'} and counted {c.counted_calls} of them. This reply is scored by rule alone.</>
            : <>The trainer parsed no call, so this reply is scored like a reply of lesson 12: by its form and by the reward model.</>}
        </p>
      </div>
    </figure>
  );
}

function Text({ text, cut }: { text: string; cut?: boolean }) {
  const all = text.replace(/�/g, '').trim();
  const long = all.length > SHOWN;
  return (
    <>
      {all.slice(0, SHOWN).replace(/\n/g, ' ↵ ') || '(nothing)'}
      {long ? <span className="replies__cut"> (the remaining {(all.length - SHOWN).toLocaleString('en')} characters are not shown)</span> : cut && <span className="replies__cut"> (cut by the length limit)</span>}
      {englishFor(text) && <span className="unit__english">{englishFor(text)}</span>}
    </>
  );
}

/** The first rollout two sets of weights made for the same prompt: every turn, every tool result, and the reward. */
export function Rollouts({ example, names }: { example: Example; names: Record<string, string> }) {
  return (
    <div className="replies__group">
      <h4>
        {example.question.replace(/\n/g, ' ↵ ')}{englishFor(example.question) && <> ({englishFor(example.question)})</>}
        <span className="replies__cut">
          {' '}· tools offered: {example.offered.join(', ') || 'none'} · values to find: {example.values.join(', ') || 'none'}
          {example.earlier_messages > 0 && <> · after {example.earlier_messages} earlier messages on other subjects</>}
        </span>
      </h4>
      {Object.entries(example.rollouts).map(([key, r]) => (
        <div className="rollout" key={key}>
          <p className="rollout__head">
            <span className="replies__cut">
              {names[key] ?? key}, reward {signed(r.reward)} ({Object.entries(r.parts).filter(([, v]) => v !== 0).map(([k, v]) => `${k.replace(/_/g, ' ')} ${signed(v)}`).join(', ') || 'every term zero'})
              {r.thinking_opened && ', prompt ends with an opened thinking tag'}:
            </span>
          </p>
          {r.turns.map((turn, i) => (
            <Fragment key={i}>
              <p><span className="replies__cut">Turn {i + 1}, {turn.tokens} tokens: </span><Text text={turn.text} cut={!turn.ended_by_the_end_token} /></p>
              {turn.tool_results.map((result, j) => (
                <p key={j} className="rollout__tool"><span className="replies__cut">Tool result: </span><Text text={result} /></p>
              ))}
            </Fragment>
          ))}
          {r.unfinished && <p><span className="replies__cut">The three turns are used up without an answer.</span></p>}
        </div>
      ))}
    </div>
  );
}

// A displayed text in Chinese with no line above is reported by `pnpm check`.
resultChecks.push({
  file: 'agentic_rl.json',
  problems: data => {
    const d = data as { examples?: Example[] };
    const texts = (d.examples ?? []).flatMap(e => [e.question, ...Object.values(e.rollouts).flatMap(r => r.turns.flatMap(t => [t.text, ...t.tool_results]))]).map(shownText);
    return [...new Set(texts)].filter(t => /[一-鿿]/.test(t) && !ENGLISH[t]).map(t => `no English line for the text: ${t.slice(0, 40)}`);
  },
});
