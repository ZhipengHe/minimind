import { useState } from 'react';
import { resultChecks } from '../components';
import './serving.css';

export interface ScoredExample {
  id: string; question: string; choices: string[]; labels: string[]; answer: number; log_likelihoods: number[]; tokens: number[];
}

// English for the displayed Chinese texts, keyed by the text shown, so that a rerun which changes a text drops its line.
const ENGLISH: Record<string, string> = {
  '你有什么特长？': 'What are you especially good at?',
  '为什么天空是蓝色的': 'Why is the sky blue',
  '请用Python写一个计算斐波那契数列的函数': 'Please write a Python function that computes the Fibonacci sequence',
  '解释一下"光合作用"的基本过程': 'Explain the basic process of “photosynthesis”',
  '如果明天下雨，我应该如何出门': 'If it rains tomorrow, how should I go out',
  '比较一下猫和狗作为宠物的优缺点': 'Compare the pros and cons of cats and dogs as pets',
  '解释什么是机器学习': 'Explain what machine learning is',
  '推荐一些中国的美食': 'Recommend some Chinese food',
  '北京今天天气怎么样？': 'What is the weather like in Beijing today?',
  '{"location": "北京"}': '{"location": "Beijing"}',
  '作为一个AI，我没有个人特长或特长。我的存在是为了提供帮助、解答问题和提供信息。如果你需要了解某个特定领域的知识，比如编程、科学、技术、文化、艺术等，我都可以在这里找到相关的信息。如果你需要帮助规划路线、解决问题或提供相关':
    'As an AI, I have no personal strengths or strengths. I exist to provide help, answer questions and provide information. If you need to learn about a particular field, such as programming, science, technology, culture or art, I can find the relevant information here. If you need help planning a route, solving a problem or providing related',
  '作为一个AI模型，我具备许多特长，包括但不限于：\n\n1. **语言理解与生成**：能够理解并生成人类语言，包括但不限于英语、西班牙语、法语、德语等。\n2. **逻辑推理**：能够分析和推理逻辑关系，包括因果':
    'As an AI model, I have many strengths, including but not limited to: ↵ 1. **Language understanding and generation**: able to understand and generate human language, including but not limited to English, Spanish, French and German. ↵ 2. **Logical reasoning**: able to analyse and reason about logical relations, including cause and',
  '作为AI助手，我专注于提供准确、快速的信息和帮助。以下是一些我的特长：\n\n1. **信息查询**：我可以快速获取和整理各种信息，包括新闻、天气、股票、健康、历史、科技、文化等。\n\n2. **日程管理**：我可以帮助用户管理':
    'As an AI assistant, I focus on providing accurate, fast information and help. Here are some of my strengths: ↵ 1. **Looking up information**: I can quickly fetch and organise all kinds of information, including news, weather, stocks, health, history, technology and culture. ↵ 2. **Managing schedules**: I can help users manage',
  '作为AI助手，我具备多种特长，但我更可能发挥出各自的特长。以下是一些可能具有优势的特长：\n\n1. **自然语言处理（NLP）**：我可以理解、生成和翻译人类语言，包括但不限于问答、文本摘要、翻译、对话系统等。':
    'As an AI assistant, I have several strengths, but I am more likely to bring out each of their strengths. Here are some strengths that may be an advantage: ↵ 1. **Natural language processing (NLP)**: I can understand, generate and translate human language, including but not limited to question answering, text summarisation, translation and dialogue systems.',
  '作为AI助手，我具备多种特长，包括但不限于：\n\n1. **语言理解与生成**：能够理解并生成人类语言，包括中文、英文、日文、韩文等，以及各种主题的文本。\n\n2. **信息检索与知识检索**：能够从大量':
    'As an AI assistant, I have several strengths, including but not limited to: ↵ 1. **Language understanding and generation**: able to understand and generate human language, including Chinese, English, Japanese and Korean, and texts on all kinds of topics. ↵ 2. **Information retrieval and knowledge retrieval**: able to, from a large amount of',
  '天空之所以呈现蓝色，主要是因为大气中的气体和微粒散射了太阳光中的蓝色光。以下是几个关键原因：\n\n1. **散射效应**：大气中的气体和微粒会散射太阳光中的蓝色光。当太阳光照射到大气层时，蓝色光被散射到各个方向，而红色光则被散射':
    'The sky appears blue mainly because the gases and particles in the atmosphere scatter the blue light in sunlight. Here are a few key reasons: ↵ 1. **The scattering effect**: the gases and particles in the atmosphere scatter the blue light in sunlight. When sunlight reaches the atmosphere, blue light is scattered in all directions, while red light is scattered',
  '嗯，用户问为什么天空是蓝色的，这个问题看起来有点奇怪。首先，我得回忆一下天空的颜色。蓝色通常是因为阳光照射到蓝色的表面，所以看起来是蓝色的。但为什么会有人会这样呢？可能用户有误解，或者是想测试我的理解能力。\n\n我应该先解释蓝色的颜色，然后解释为什么天空是蓝色的。可能用户是想测试我的语言能力，或者是想了解天空的颜色背后的原因。我需要确保回答既准确又易懂，避免使用过于专业的术语，但又要保持准确性。\n\n另外，用户可能对天空的颜色有误解，或者想了解为什么天空是蓝色的。这时候，我应该用简单明了的语言，解释蓝色的颜色背后的':
    'Hmm, the user asks why the sky is blue. The question looks a little odd. First I have to recall the colour of the sky. Blue is usually because sunlight falls on a blue surface, so it looks blue. But why would anyone be like this? Perhaps the user has a misunderstanding, or wants to test my understanding. ↵ I should first explain the colour blue, then explain why the sky is blue. Perhaps the user wants to test my language ability, or wants to know the reason behind the sky’s colour. I need to make sure the answer is both accurate and easy to follow, avoiding overly technical terms while staying accurate. ↵ Also, the user may have a misunderstanding about the colour of the sky, or want to know why the sky is blue. In that case I should use simple, clear language to explain what is behind the colour blue',
  '<|im_start|>system\n以下是中国关于注册会计师的单项选择题，请选出其中的正确答案。\n\n<|im_end|>\n<|im_start|>user\n下列关于税法基本原则的表述中，不正确的是____。\nA. 税收法定原则包括税收要件法定原则和税务合法性原则\nB. 税收公平原则源于法律上的平等性原则\nC. 税收效率原则包含经济效率和行政效率两个方面\nD. 税务机关按法定程序依法征税，可以自由做出减征、停征或免征税款的决定\n答案：<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>':
    'System turn: The following are single-choice questions from China’s exam for certified public accountants. Choose the correct answer. User turn: Which of the following statements about the basic principles of tax law is incorrect? A. The principle of statutory taxation includes the principle that the elements of a tax are set by law and the principle of lawful tax administration. B. The principle of tax fairness derives from the legal principle of equality. C. The principle of tax efficiency covers both economic and administrative efficiency. D. Tax authorities levy taxes by law under statutory procedures and may freely decide to reduce, suspend or waive taxes. Answer:',
};
const shownText = (text: string) => text.replace(/�/g, '').trim();
export const englishFor = (text: string): string | undefined => ENGLISH[shownText(text)];

/** A text in Chinese with its English line under it. */
export function Shown({ text }: { text: string }) {
  return (
    <>
      {text.replace(/\n+/g, ' ↵ ')}
      {englishFor(text) && <span className="unit__english">{englishFor(text)}</span>}
    </>
  );
}

/**
 * One question of the test with the score of each choice. The reader switches between the two
 * rules the harness reports, the plain sum and the sum per character, and sees the pick move.
 */
export function ScoredQuestion({ examples }: { examples: ScoredExample[] }) {
  const [at, setAt] = useState(0);
  const [perCharacter, setPerCharacter] = useState(false);
  const e = examples[Math.min(at, examples.length - 1)];
  const values = e.log_likelihoods.map((v, i) => (perCharacter ? v / e.choices[i].length : v));
  const pick = values.indexOf(Math.max(...values));
  const low = Math.min(...values), high = Math.max(...values);
  const right = pick === e.answer;
  return (
    <figure className="lab mcq">
      <div className="lab__top">
        <span>ARC-Easy, test split</span>
        <div className="mcq__pick" role="group" aria-label="Question">
          {examples.map((x, i) => (
            <button key={x.id} type="button" aria-pressed={i === at} onClick={() => setAt(i)}>{i + 1}</button>
          ))}
        </div>
      </div>
      <div className="mcq__body">
        <p className="mcq__q">{e.question}</p>
        <ol className="mcq__rows">
          {e.choices.map((choice, i) => (
            <li key={choice + i} className={`mcq__row${i === pick ? ' mcq__row--picked' : ''}`}>
              <span className="mcq__text">
                {choice}
                <small>
                  {e.tokens[i]} tokens, {choice.length} characters
                  {i === e.answer && <> · <b>the answer key</b></>}
                  {i === pick && <> · <b>picked</b></>}
                </small>
              </span>
              <span className="mcq__value">{values[i].toFixed(perCharacter ? 3 : 1)}</span>
              <span className="mcq__track" aria-hidden="true">
                <i style={{ inlineSize: `${high > low ? 8 + (92 * (values[i] - low)) / (high - low) : 100}%` }} />
              </span>
            </li>
          ))}
        </ol>
      </div>
      <div className="mcq__foot">
        <p className="mcq__verdict" aria-live="polite">
          {right ? 'The highest score is the answer key’s choice.' : 'The highest score is not the answer key’s choice.'}
        </p>
        <fieldset className="lab__choice">
          <legend>Score</legend>
          <label><input type="radio" name="mcq-rule" checked={!perCharacter} onChange={() => setPerCharacter(false)} /><span>Sum</span></label>
          <label><input type="radio" name="mcq-rule" checked={perCharacter} onChange={() => setPerCharacter(true)} /><span>Sum per character</span></label>
        </fieldset>
      </div>
    </figure>
  );
}

/** The raw lines of a streamed reply. The prefix every line carries is drawn lighter than its payload. */
export function Wire({ lines }: { lines: string[] }) {
  return (
    <pre className="wire" tabIndex={0} aria-label="Lines of the streamed reply">
      {lines.map((line, i) => (
        <span key={i}>
          {line.startsWith('data: ') ? <><i>data: </i>{line.slice(6)}</> : line}
          {'\n'}
        </span>
      ))}
    </pre>
  );
}

// A displayed text in Chinese with no line above is reported by `pnpm check`.
resultChecks.push({
  file: 'serving.json',
  problems: data => {
    const d = data as {
      sample?: { prompts: { prompt: string; sampled: string[]; without_sampling: string }[] };
      serve?: {
        in_one_piece: { content: string; question: string }; thinking: { as_a_stream: { reasoning: string } }[];
        tool: { question: string; in_one_piece: { message: { content: string; tool_calls?: { function: { arguments: string } }[] } } };
      };
      ceval?: { released?: { example: { text_read: string } } };
    };
    const first = d.sample?.prompts[0], call = d.serve?.tool.in_one_piece.message.tool_calls?.[0];
    const texts = [
      ...(d.sample ? d.sample.prompts.map(p => p.prompt) : []),
      ...(first ? [...first.sampled, first.without_sampling] : []),
      ...(d.serve ? [d.serve.in_one_piece.question, d.serve.in_one_piece.content, d.serve.tool.question, d.serve.thinking[0].as_a_stream.reasoning, call ? call.function.arguments : d.serve.tool.in_one_piece.message.content] : []),
      ...(d.ceval?.released ? [d.ceval.released.example.text_read] : []),
    ].map(shownText);
    return [...new Set(texts)].filter(t => /[一-鿿]/.test(t) && !ENGLISH[t]).map(t => `no English line for the text: ${t.slice(0, 40)}`);
  },
});
