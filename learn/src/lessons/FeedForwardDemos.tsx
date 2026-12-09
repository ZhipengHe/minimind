import { useId, useState, type CSSProperties } from 'react';
import { Choice, Stage } from '../stage';

const SPECIAL: Record<string, string> = { '<|im_start|>': 'start', '<|im_end|>': 'end', '<think>': 'think', '</think>': '/think' };
/** A printable form of a token. One holding only part of a multi-byte character has none. */
export const visible = (piece: string) =>
  SPECIAL[piece] ?? (piece.includes('�') ? '(bytes)' : piece.replace(/\n/g, '↵').replace(/ /g, '␣') || '·');
const pct = (v: number) => `${Math.round(v * 100)}%`;

// Rough English for the Chinese pieces the figures show, for readers without Chinese. A single
// character is often part of a longer word; those carry the word in brackets.
const GLOSS: Record<string, string> = {
  多: 'many', 少: 'few', 高的: 'high', 高: 'high', 慢: 'slow', 低: 'low', 大: 'big', 长时间: 'a long time', 短: 'short',
  人: 'person', 太: 'too', 转: 'turning', 好: 'good', 没: 'not', 当前: 'current', 好的: 'OK', 非常: 'very', 当: 'when',
  当然可以: 'of course', 确认: 'confirm', '。': 'full stop', 以下是一个: 'below is a', 紧急: 'urgent', 继续: 'continue',
  允许: 'allow', '：': 'colon', 等: 'etc.', 等领域: 'and other fields', 等方面: 'and other aspects', 道: 'said',
  回答: 'answer', 问: 'ask', 他: 'he', 名称: 'name', 预算: 'budget', 地点: 'place', 内容: 'content', 包括: 'include',
  '，': 'comma', 最: 'most', 午: 'noon', 秋: 'autumn', 相对: 'relatively', 三个: 'three', 电脑: 'computer', 收入: 'income',
  投资: 'investment', '、': 'list comma', 该: 'this', 剧: 'drama', 对于: 'for', 作为: 'as', 的: 'of', 建筑: 'architecture',
  诊: 'in 确诊, diagnosed', 确: 'in 确诊, diagnosed', 治: 'in 三明治, sandwich', 明: 'in 三明治, sandwich',
  计: 'in 累计, in total', 累: 'in 累计, in total', '：“': 'colon, opening quote', 证明: 'prove', 价值: 'value',
  超过: 'exceed', 角度: 'angle', 句话: 'sentence', 是: 'is', 和: 'and', 我: 'I', 中: 'in', 在: 'at', 对: 'towards',
  有: 'have', 不: 'not', 用户: 'user', 首先: 'first', 任务: 'task', 可能: 'maybe', 需要: 'need', 要: 'want', 年: 'year',
  或者: 'or', 与: 'with', 书: 'book', 语: 'language', 结构: 'structure', 角色: 'role', 细胞: 'cell', 复杂度: 'complexity',
  '？': 'question mark', '（': 'opening bracket', '《': 'title mark', '“': 'opening quote',
  上下: 'up and down', 亚: 'Asia, or sub-', 任: 'any, or duty', 匀: 'even', 壤: 'soil', 奥: 'in 奥运, Olympic', 察: 'observe',
  差: 'difference', 庭: 'court, household', 扫: 'sweep', 方: 'side, square', 机: 'machine', 架: 'frame', 梯: 'ladder',
  消: 'vanish, consume', 系: 'system, tie', 网: 'net', 营: 'camp, operate', 证: 'proof', 费: 'fee', 起: 'rise',
  载: 'carry, load', 量的: 'amount of', '）：': 'closing bracket, colon', '：**': 'colon, bold mark', 回: 'return',
  男: 'male', 第: 'ordinal marker, as in 第一, first', 行为: 'behaviour', 发现: 'discovery', 问题: 'question',
};
export const gloss = (piece: string): string | undefined => (piece === '\n' ? 'line break' : GLOSS[piece.trim()]);

// ------------------------------------------------------------------ one gated unit

const relu = (x: number) => Math.max(0, x);
const silu = (x: number) => x / (1 + Math.exp(-x));
// The Gaussian error function, by the Abramowitz and Stegun polynomial (error below 2e-7).
function erf(x: number) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}
const gelu = (x: number) => 0.5 * x * (1 + erf(x / Math.SQRT2));
const signed = (v: number) => (Math.abs(v) < 0.005 ? '0.00' : v.toFixed(2).replace('-', '−'));

/** Three activation curves, and a gated unit as the product of an activated reading and a plain one. */
export function GatedUnit() {
  const [g, setG] = useState(1.5);
  const [u, setU] = useState(-1);
  const a = useId(), b = useId();
  const W = 640, H = 200, LO = -6, HI = 6, BOTTOM = -1, TOP = 6;
  const x = (v: number) => ((v - LO) / (HI - LO)) * W;
  const y = (v: number) => H - ((Math.min(TOP, v) - BOTTOM) / (TOP - BOTTOM)) * H;
  const path = (f: (v: number) => number) =>
    Array.from({ length: 241 }, (_, i) => LO + (i / 240) * (HI - LO)).map((v, i) => `${i ? 'L' : 'M'}${x(v).toFixed(1)} ${y(f(v)).toFixed(1)}`).join(' ');
  const opened = silu(g);
  const out = opened * u;
  const verdict =
    g < -4
      ? 'The first reading is far below zero and SiLU returns almost nothing. Whatever the second reading says, the unit writes next to nothing.'
      : g < 0
        ? 'Below zero SiLU is small but not zero, and negative: it reaches its lowest value, about −0.28, near −1.28. The unit writes a little, with the sign flipped.'
        : g < 0.05
          ? 'SiLU of zero is zero, so the unit writes nothing, whatever the second reading says.'
          : `SiLU turns the first reading of ${signed(g)} into ${signed(opened)}${g >= 3 ? ', almost unchanged' : ', somewhat less'}. ${
              Math.abs(u) < 0.05
                ? 'The second reading is zero, so the unit writes nothing.'
                : u < 0
                  ? 'The second reading is negative, so the unit writes its output direction with a minus sign, lowering what it would otherwise raise.'
                  : 'The second reading is positive, so the unit writes its output direction as it is.'}`;
  return (
    <Stage title="One gated unit" status={`SiLU(${signed(g)}) × ${signed(u)} = ${signed(out)}`} label="Three activation functions, and a gated unit as a product of two readings">
      <div className="lab__text">
        <div className="norm__controls">
          <label htmlFor={a}>First reading, through <code>gate_proj</code>: <b>{signed(g)}</b></label>
          <input id={a} type="range" min={LO} max={HI} step={0.1} value={g} onChange={e => setG(Number(e.target.value))} />
          <label htmlFor={b}>Second reading, through <code>up_proj</code>: <b>{signed(u)}</b></label>
          <input id={b} type="range" min={-3} max={3} step={0.1} value={u} onChange={e => setU(Number(e.target.value))} />
        </div>
        <svg className="actv" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="ReLU, GELU and SiLU plotted for inputs from minus six to six">
          <line className="actv__axis" x1="0" x2={W} y1={y(0)} y2={y(0)} />
          <line className="actv__axis" x1={x(0)} x2={x(0)} y1="0" y2={H} />
          <path className="actv__line actv__line--relu" d={path(relu)} />
          <path className="actv__line actv__line--gelu" d={path(gelu)} />
          <path className="actv__line actv__line--silu" d={path(silu)} />
          <line className="actv__at" x1={x(g)} x2={x(g)} y1="0" y2={H} />
        </svg>
        <div className="axis-ends"><span>first reading −{-LO}</span><span>0</span><span>{HI}</span></div>
        <p className="lab__hint actv__key">
          <span><i className="actv__swatch actv__swatch--relu" />ReLU {signed(relu(g))}</span>
          <span><i className="actv__swatch actv__swatch--gelu" />GELU {signed(gelu(g))}</span>
          <span><i className="actv__swatch actv__swatch--silu" />SiLU {signed(opened)}</span>
        </p>
        <div className="unit__sum" role="status">
          <span>SiLU(first)<b>{signed(opened)}</b></span><i>×</i>
          <span>second<b>{signed(u)}</b></span><i>=</i>
          <span>the unit’s activation<b>{signed(out)}</b></span>
        </div>
        <p className="lab__caption norm__verdict">{verdict}</p>
      </div>
    </Stage>
  );
}

// ------------------------------------------------------------------ units of the last block

export interface Unit {
  unit: number; chosen: string; hits: number;
  promotes: { piece: string; score: number }[];
  strongest: { activation: number; before: string[]; at: string; next: string }[];
}

// A reading of what the displayed examples have in common, keyed by the unit's first raised token
// and the token it fires on hardest, so that a rerun which changes a unit drops the note.
// English for the displayed examples, keyed by the text shown (without the unprintable bytes), so that
// a rerun which changes an example drops its line. The token the unit fires on is in square brackets.
// An ellipsis stands for a character that the excerpt shows only as bytes.
const CONTEXT: Record<string, string> = {
  "，2代表每个人的年龄比前一个|人": "2 means that each person’s age, compared with the previous [person], is",
  "存在可能的因果关系，即雨下|太": "there may be a causal link, namely that it rained [too]",
  "因此，答话者可能因为雨下|太": "so the one answering may, because it rained [too]",
  "岁，每个人的年龄都比前一个|人": "years old; each person’s age, compared with the previous [person], is",
  "，明天本市天气以|转": "tomorrow the city’s weather will be … [turning]",
  " 东汉时期 || 火药| |": "a table row: Eastern Han period || gunpowder [|]",
  " || 活字印术| |": "a table row: || movable-type printing [|]",
  "与蓝色搭配\n3|.": "matched with … blue; next line: 3[.]",
  "35士拼盘| -": "a menu line ending in “platter” [-]",
  "、）7|.": "the end of a bracket, then 7[.]",
  ". F: 48岁\n4.| B": "F: aged 48; next line: 4. [B]",
  "8岁，G: 31岁，|H": "aged 8, G: aged 31, [H]",
  "7岁，D: 58岁，|E": "aged 7, D: aged 58, [E]",
  ". D: 58岁\n3.| F": "D: aged 58; next line: 3. [F]",
  " 25岁，I: 39岁，|J": "aged 25, I: aged 39, [J]",
  "生成一个关于旅游的文章|。": "Generate an article about travel[.]",
  "生成五个关于旅行的感主题|。": "Generate five … themes about travel[.]",
  "生成一篇科技类文章|。": "Generate an article on technology[.]",
  "输入一个字符串并将其反转后输出|。": "Take a string as input, reverse it and print it[.]",
  "肉炒的食谱|。": "a recipe for a stir-fry with meat[.]",
  "21年12月10日，全国|累": "10 December 2021, nationwide, the first half of “cumulative” [累]",
  "提供一个可以做成三|明": "give one that can be made into a san[d]",
  "月10日，全国累计报告|确": "the 10th, cumulative reports nationwide of con[firmed]",
  "餐选项：\n- 鸡肉三|明": "meal options: chicken san[d]",
  "，我吃了一个很好吃的三|明": "I ate a very tasty san[d]",
  " 人用手语|回答": "someone, in sign language, [answers]",
  "吗？”于是这个程序员开始|回答": "…?” So the programmer began to [answer]",
  " 那我就举个例子|": "Then let me give an example [part of a character]",
  "么一个程序员去面试，面试官|问": "a programmer goes to an interview, and the interviewer [asks]",
  "我的听说障碍狗。\" HR|问": "…my assistance dog.” HR [asks]",
  "平行状态。在计算机科学中，|par": "a parallel state. In computer science, [par]",
  " == string[::-1]:\n   | print": "Python: == string[::-1]: [print]",
  "是回文\")\nelse:\n   | print": "Python: …is a palindrome\") else: [print]",
  "请求的Python程序：```pythonstr =| input": "the requested Python program: str = [input]",
  " = input(\"请输入一个字符串：\")|print": "Python: = input(\"Please enter a string:\") [print]",
  "人姓名：张三\\n活动|名称": "person’s name: Zhang San; event [name]",
  ". 面包：1（|预算": "bread: 1 … ([budget]",
  "15日 下午2点\\n|地点": "the 15th, 2 pm; [place]",
  "写一封邀请信，|内容": "write a letter of invitation, its [content]",
  "鸡肉：500克（|预算": "chicken …: 500 g ([budget]",
  "气温最高可达28°C|，": "the temperature may reach a high of 28°C[,]",
  "左右。夜间，天气多云|，": "or so. At night the weather is cloudy[,]",
  "晨气温在18°C左右|，": "the morning temperature is around 18°C[,]",
  "阳光和清的雨水中|。": "in the sunshine and the … rain[.]",
  "最低气温约为21°C|，": "the lowest temperature is about 21°C[,]",
  "翻译成中文。\nShe always arr|ives": "Translate into Chinese. She always arr[ives]",
  "答案: \nQ: What happen|ed": "Answer: Q: What happen[ed]",
  "ives on time.She never arr|ives": "…ives on time. She never arr[ives]",
  "参考答案: \nQ: What happ|en": "Reference answer: Q: What happ[en]",
  " are you doing today Is everything go|ing": "are you doing today Is everything go[ing]",
  "受誉，同时也广泛应用于个人|电脑": "praised, and also widely used in personal [computers]",
  "list = [1, 2, 3,| 4": "Python: list = [1, 2, 3, [4]",
  "折旧、专利费用、股息|收入": "depreciation, patent fees, dividend [income]",
  "如下：\n1. iPhone| 11": "as follows: 1. iPhone [11]",
  ". 租金收入3. 股票|投资": "rental income 3. stock [investment]",
  "在阳光下》。剧情介绍：|该": "…in the Sunshine”. Plot summary: [this]",
  "爱在阳光下》。剧情介绍|：": "…Love in the Sunshine”. Plot summary[:]",
  "个单词的首字母进行大写。|对于": "capitalise the first letter of each word. [For]",
  "频率分布。“Taylor”|作为": "frequency distribution. “Taylor” [as]",
  "·普是一位国际知名|的": "is an internationally known [的, the particle that links a description to its noun]",
};
const contextGloss = (before: string[], at: string): string | undefined => CONTEXT[`${before.join('')}|${at}`.replace(/\ufffd/g, '')];

const READING: Record<string, string> = {
  '多|人': 'Fires on 太 (“too”) and on the last word of a comparison with the one before, places where a word of degree follows. The fifth example, from a weather report, fits neither. Raises words of degree: many, few, high, low, big, slow, short.',
  ' l| |': 'Fires on a delimiter in a table or a list (“|”, “3.”, “-”). Raises a space and the beginnings of English words, which is what follows a delimiter.',
  ':| B': 'Fires on a capital letter used as a label, in lists such as “D: 58岁” (D: aged 58). Raises the colon.',
  '好|。': 'Fires on the full stop that ends a request, such as “write an article about travel.” Raises the ways a reply opens: 好的 (OK), 当然可以 (of course), Sure.',
  '诊|累': 'Fires in the middle of a word and raises an ending: 三明 → 治 (sandwich), 确 → 诊 (diagnosed).',
  '：|回答': 'Fires on a verb of speech, 回答 (answer) or 问 (ask). Raises what introduces the speech: a colon, an opening quotation mark, 道 (said).',
  '("|par': 'Four of the five are a function name in Python code (print, input), and what follows is the opening bracket and quotation mark the unit raises. The strongest of the five is not code: it is the start of an English word inside Chinese prose.',
  '):|名称': 'Fires on a field label: 名称 (name), 预算 (budget), 地点 (place). Raises the colon that follows a label.',
  '33|，': 'Fires on punctuation inside weather reports. What it raises, numbers, is not what came next.',
  '扫|ives': 'Fires inside English verbs (arr-ives, happen-ed). What it raises has nothing to do with what came next.',
};

/** A few units of the last block: what each writes, and the five places it fires hardest. */
export function UnitExplorer({ units, layer }: { units: Unit[]; layer: number }) {
  const [picked, setPicked] = useState(units[0]?.unit ?? 0);
  const unit = units.find(u => u.unit === picked) ?? units[0];
  if (!unit) return null;
  const groups = [...new Set(units.map(u => u.chosen))];
  const raised = new Set(unit.promotes.map(p => p.piece));
  const top = Math.max(...unit.promotes.map(p => p.score));
  const reading = READING[`${unit.promotes[0].piece}|${unit.strongest[0].at}`];
  return (
    <Stage title={`Units of block ${layer}`} status={`Unit ${unit.unit}, ${unit.chosen}`} label="What single units of the last feed-forward layer respond to and what they write">
      <div className="lab__text unit__picks">
        {groups.map(group => (
          <span className="amap__pick" key={group}>
            <span>{group === 'fits best' ? 'Fit best' : 'Drawn at random'}</span>
            <Choice legend={`Units that ${group === 'fits best' ? 'fit best' : 'were drawn at random'}`} value={picked} onChange={setPicked} options={units.filter(u => u.chosen === group).map(u => ({ value: u.unit, label: String(u.unit) }))} />
          </span>
        ))}
      </div>
      <div className="lab__text unit__body">
        <div>
          <h4>The {unit.promotes.length} tokens its output raises most</h4>
          <ol className="unit__raised">
            {unit.promotes.map((p, i) => (
              <li key={i}>
                <span className="unit__piece">{visible(p.piece)}</span>
                <span className="unit__gloss">{gloss(p.piece) ?? ''}</span>
                <span className="unit__bar"><i style={{ inlineSize: `${(p.score / top) * 100}%` }} /></span>
              </li>
            ))}
          </ol>
        </div>
        <div>
          <h4>The {unit.strongest.length} positions where it fires hardest, and what came next</h4>
          <ol className="unit__fires">
            {unit.strongest.map((s, i) => {
              const hit = raised.has(s.next);
              return (
                <li key={i}>
                  <span className="unit__context">
                    <span className="unit__before">{s.before.map(visible).join('')}</span><mark>{visible(s.at)}</mark>
                    {contextGloss(s.before, s.at) && <span className="unit__english">{contextGloss(s.before, s.at)}</span>}
                  </span>
                  <span className={`unit__next${hit ? ' unit__next--hit' : ''}`}>
                    → {visible(s.next)}{gloss(s.next) ? ` (${gloss(s.next)})` : ''}
                    <span className="visually-hidden">{hit ? ', among the raised tokens' : ', not among the raised tokens'}</span>
                  </span>
                </li>
              );
            })}
          </ol>
          <p className="lab__hint unit__legend"><span><i className="unit__swatch" />the next token is one of the {unit.promotes.length} raised tokens</span></p>
        </div>
      </div>
      <div className="lab__text">
        <p className="lab__caption norm__verdict" role="status">
          At {unit.hits} of these {unit.strongest.length} positions the token that came next is among the {unit.promotes.length} this unit raises most.
          {reading ? ` ${reading}` : ' No pattern is evident in these examples.'}
        </p>
      </div>
    </Stage>
  );
}

// ------------------------------------------------------------------ routing

export interface RouteExample { gloss: string; tokens: string[]; blocks: { expert: number[]; probability: number[] }[] }

/** One conversation, each token coloured by the expert its block's router picked. */
export function RoutingStrip({ example, experts }: { example: RouteExample; experts: number }) {
  const [block, setBlock] = useState(0);
  const route = example.blocks[block];
  const counts = Array.from({ length: experts }, (_, e) => route.expert.filter(v => v === e).length);
  const certain = route.probability.reduce((s, v) => s + v, 0) / route.probability.length;
  const W = example.tokens.length, R = example.blocks.length;
  return (
    <Stage title="Which expert takes each token" status={`Block ${block + 1}`} label="A short conversation with each token marked by the expert that processes it">
      <div className="lab__text amap__picks">
        <span className="amap__pick"><span>Block</span><Choice legend="Block" value={block} onChange={setBlock} options={example.blocks.map((_, i) => ({ value: i, label: String(i + 1) }))} /></span>
        <span className="route__key">
          {counts.map((_, e) => <span key={e}><i className={`route__swatch route--e${e + 1}`} />expert {e + 1}</span>)}
        </span>
      </div>
      <div className="lab__spot amap__spot">
        <ol className="route__strip">
          {example.tokens.map((t, j) => (
            <li key={j} className="route__tok">
              <span className={`route__piece route--e${route.expert[j] + 1}`} title={`${pct(route.probability[j])} router probability`}>{visible(t)}</span>
              <span className="route__n">{route.expert[j] + 1}</span>
            </li>
          ))}
        </ol>
        <p className="lens__gloss">In English: “{example.gloss}” The tokens before the first Chinese character and around the reply are the chat template of lesson 2.</p>
        <p className="lab__caption" role="status">
          In block {block + 1} the {W} tokens are shared out as {counts.join(', ')}. The router gives its chosen expert a
          probability of {pct(certain)} on average.
        </p>
      </div>
      <div className="lab__text">
        <h4>All {R} blocks at once: one row per block, one column per token</h4>
        <svg className="route__grid" viewBox={`0 0 ${W} ${R}`} preserveAspectRatio="none" role="img" aria-label="The chosen expert for every token in every block">
          {example.blocks.map((b, i) => b.expert.map((e, j) => (
            <rect key={`${i}-${j}`} className={`route--e${e + 1}`} x={j} y={i} width={1.02} height={1.02} onClick={() => setBlock(i)} />
          )))}
          <rect className="route__row" x="0" y={block} width={W} height="1" />
        </svg>
        <p className="lab__hint">Read a column from top to bottom: the expert numbers a token gets are unrelated from one block to the next. The numbers are separate in every block, so expert 3 of one block has nothing to do with expert 3 of the next.</p>
      </div>
    </Stage>
  );
}

/** How the tokens of the sample were shared among the experts of one block. */
export function LoadBar({ load }: { load: number[] }) {
  return (
    <span className="loadbar" role="img" aria-label={`Shares ${load.map(pct).join(', ')}`}>
      {load.map((v, e) => <i key={e} className={`route--e${e + 1}`} style={{ '--share': v } as CSSProperties}>{v >= 0.14 ? pct(v) : ''}</i>)}
    </span>
  );
}
