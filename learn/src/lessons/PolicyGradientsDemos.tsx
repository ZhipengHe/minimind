import { resultChecks } from '../components';

export interface Parts { length: number; thinking_length: number; one_closing_tag: number; repetition: number; reward_model: number }
export interface ScoredCompletion extends Parts { text: string; total: number; closed_its_thinking: boolean; characters: number; tokens: number; ended: boolean }
export interface Example { question: string; thinking_opened: boolean; completions: ScoredCompletion[] }
export interface Sample { question: string; thinking_opened: boolean; text: string; reward: number; tokens: number; ended: boolean }

// English for the displayed Chinese texts, keyed by the text shown, so that a rerun which changes a text drops its line.
const ENGLISH: Record<string, string> = {
  // the examples of the first measurement
  "总结他们的对话内容。":
    "Summarize their conversation.",
  "</think>\n\n在这次对话中，Tom和他的初创企业开始合作，共同探索机器学习在数据分析和预测领域的应用。他们讨论了数据挖掘和神经网络的结合，以及如何利用机器学习来处理气候变化数据。Tom的专业知识和经验表明，机器学习技术可以帮助我们更好地理解环境变化趋势，并为未来的发展提供有力的支持。":
    "</think> In this conversation, Tom and his startup begin to work together, exploring the use of machine learning in data analysis and prediction. They discussed combining data mining with neural networks, and how to use machine learning to process climate change data. Tom’s expertise and experience show that machine learning can help us better understand trends in environmental change and give strong support to future development.",
  "</think>\n\n通过Tom和Lucy的交流，他们讨论了深度学习和神经网络在数据挖掘和分析中的应用，并最终制定了一项新的商业策略。他们讨论了机器学习算法和数据挖掘的算法和工具，并与他们合作，让他们能够更好地理解市场和用户的需求。":
    "</think> Through the exchange between Tom and Lucy, they discussed the use of deep learning and neural networks in data mining and analysis, and in the end drew up a new business strategy. They discussed machine learning algorithms and the algorithms and tools of data mining, and worked with them so that they could better understand the needs of the market and of users.",
  "明天的天气会下雨吗？":
    "Will it rain tomorrow?",
  "</think>\n\n我无法提供关于明天天气的具体信息，因为我没有实时的天气数据。建议您查看天气预报应用或网站以获取最新的天气情况。":
    "</think> I cannot give specific information about tomorrow’s weather, because I have no real-time weather data. I suggest you check a weather forecast app or website for the latest conditions.",
  "</think>\n\n我无法提供明天的天气预报。建议您查看当地的天气预报或使用天气应用获取最新信息。":
    "</think> I cannot provide tomorrow’s weather forecast. I suggest you check the local forecast or use a weather app for the latest information.",
  "请回答这个问题。":
    "Please answer this question.",
  "</think>\n\n鼓励员工间的贡献和合作可以建立一个积极的工作氛围，通过定期的绩效评估和团队建设活动，让员工感受到彼此的关心和支持，从而提高员工的工作效率和工作满意度。":
    "</think> Encouraging contribution and cooperation among employees can build a positive working atmosphere. Regular performance reviews and team-building activities let employees feel each other’s care and support, which raises their efficiency and their satisfaction at work.",
  "</think>\n\n激励员工间的贡献和合作是非常重要的，可以通过提供培训、奖励和成长机会，让员工有更强的职业发展动力，同时也可以让员工感受到自己的价值和成就感。此外，建立一个开放和包容的工作环境，让员工感到他们的工作是被尊重和认可，同时也可以提高员工的自信心和满意度。":
    "</think> Motivating contribution and cooperation among employees is very important. It can be done by offering training, rewards and chances to grow, which gives employees a stronger drive to develop their careers and also lets them feel their own worth and sense of achievement. Besides, building an open and inclusive working environment lets employees feel that their work is respected and recognised, and can also raise their confidence and satisfaction.",
};
/** Texts longer than this many characters are cut for display, and say so. */
export const SHOWN = 420;
const shownText = (text: string) => text.replace(/�/g, '').trim().slice(0, SHOWN);
export const englishFor = (text: string): string | undefined => ENGLISH[shownText(text)];

const signed = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;

function Text({ text, ended }: { text: string; ended: boolean }) {
  const all = text.replace(/�/g, '').trim();
  const cut = all.length > SHOWN;
  return (
    <>
      {all.slice(0, SHOWN).replace(/\n/g, ' ↵ ') || '(nothing)'}
      {cut ? <span className="replies__cut"> (the remaining {(all.length - SHOWN).toLocaleString('en')} characters are not shown)</span> : !ended && <span className="replies__cut"> (cut by the length limit)</span>}
      {englishFor(text) && <span className="unit__english">{englishFor(text)}</span>}
    </>
  );
}

const Question = ({ text, thinking }: { text: string; thinking: boolean }) => (
  <h4>
    {text.replace(/\n/g, ' ↵ ')}{englishFor(text) && <> ({englishFor(text)})</>}
    <span className="replies__cut">{thinking ? ' · prompt ends with an opened thinking tag' : ' · no thinking tag in the prompt'}</span>
  </h4>
);

/** The best and the worst of one group of completions, with the terms of each one's reward. */
export function ScoredGroup({ example }: { example: Example }) {
  return (
    <div className="replies__group">
      <Question text={example.question} thinking={example.thinking_opened} />
      {example.completions.map((c, i) => (
        <p key={i}>
          <span className="replies__cut">
            {i === 0 ? 'Highest reward of its group' : 'Lowest reward of its group'}, {signed(c.total)}: length {signed(c.length)}
            {c.closed_its_thinking ? <>, thinking length {signed(c.thinking_length)}, closing tag {signed(c.one_closing_tag)}</> : ', no closing thinking tag'}
            , repetition {signed(c.repetition)}, reward model {signed(c.reward_model)}. {c.characters.toLocaleString('en')} characters, {c.tokens} tokens:{' '}
          </span>
          <Text text={c.text} ended={c.ended} />
        </p>
      ))}
    </div>
  );
}

/** What several sets of weights wrote for the same prompts: the first completion each one sampled. */
export function Writers({ writers }: { writers: { label: string; samples: Sample[] }[] }) {
  const questions = writers[0]?.samples ?? [];
  return (
    <div className="replies">
      {questions.slice(0, 2).map((q, i) => (
        <div className="replies__group" key={q.question}>
          <Question text={q.question} thinking={q.thinking_opened} />
          {writers.filter(w => w.samples[i]).map(w => (
            <p key={w.label}>
              <span className="replies__cut">{w.label}, reward {signed(w.samples[i].reward)}, {w.samples[i].tokens} tokens: </span>
              <Text text={w.samples[i].text} ended={w.samples[i].ended} />
            </p>
          ))}
        </div>
      ))}
    </div>
  );
}

/** The sets of weights whose samples the lesson prints, by their name in the result. */
export const PRINTED = ['the released GRPO weights', 'the released PPO weights', 'local_grpo_rate_x50', 'local_ppo_rate_x50'];

// A displayed text in Chinese with no line above is reported by `pnpm check`.
resultChecks.push({
  file: 'policy_gradients.json',
  problems: data => {
    const d = data as { examples: Example[]; start_scored_again: { samples: Sample[] } | null; models: { name: string; samples?: Sample[] }[] };
    const printed = [...(d.start_scored_again?.samples ?? []).slice(0, 2), ...d.models.filter(m => PRINTED.includes(m.name)).flatMap(m => (m.samples ?? []).slice(0, 2))];
    const texts = [...d.examples.flatMap(e => [e.question, ...e.completions.map(c => c.text)]), ...printed.flatMap(s => [s.question, s.text])].map(shownText);
    return [...new Set(texts)].filter(t => /[一-鿿]/.test(t) && !ENGLISH[t]).map(t => `no English line for the text: ${t.slice(0, 40)}`);
  },
});
