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
};
export const gloss = (piece: string): string | undefined => GLOSS[piece.trim()];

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
        : `Above zero SiLU passes the first reading almost unchanged, so the unit writes roughly the product of its two readings. With a ${u < 0 ? 'negative' : 'positive'} second reading the unit writes its output direction ${u < 0 ? 'with a minus sign, lowering what it would otherwise raise' : 'as it is'}.`;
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
const READING: Record<string, string> = {
  '多|人': 'Fires after 太 (“too”) and after a comparison with the one before. Raises words of degree: many, few, high, low, big, slow, short.',
  ' l| |': 'Fires on a delimiter in a table or a list (“|”, “3.”, “-”). Raises a space and the beginnings of English words, which is what follows a delimiter.',
  ':| B': 'Fires on a capital letter used as a label, in lists such as “D: 58岁” (D: aged 58). Raises the colon.',
  '好|。': 'Fires on the full stop that ends a request, such as “write an article about travel.” Raises the ways a reply opens: 好的 (OK), 当然可以 (of course), Sure.',
  '诊|累': 'Fires in the middle of a word and raises an ending: 三明 → 治 (sandwich), 确 → 诊 (diagnosed).',
  '：|回答': 'Fires on a verb of speech, 回答 (answer) or 问 (ask). Raises what introduces the speech: a colon, an opening quotation mark, 道 (said).',
  '("| par': 'Fires on a function name in Python code (print, input). Raises the opening bracket and quotation mark.',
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
          <h4>The ten tokens its output raises most</h4>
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
          <h4>The five positions where it fires hardest, and what came next</h4>
          <ol className="unit__fires">
            {unit.strongest.map((s, i) => {
              const hit = raised.has(s.next);
              return (
                <li key={i}>
                  <span className="unit__context"><span className="unit__before">{s.before.map(visible).join('')}</span><mark>{visible(s.at)}</mark></span>
                  <span className={`unit__next${hit ? ' unit__next--hit' : ''}`}>
                    → {visible(s.next)}{gloss(s.next) ? ` (${gloss(s.next)})` : ''}
                    <span className="visually-hidden">{hit ? ', among the raised tokens' : ', not among the raised tokens'}</span>
                  </span>
                </li>
              );
            })}
          </ol>
          <p className="lab__hint unit__legend"><span><i className="unit__swatch" />the next token is one of the ten raised tokens</span></p>
        </div>
      </div>
      <div className="lab__text">
        <p className="lab__caption norm__verdict" role="status">
          At {unit.hits} of these 5 positions the token that came next is among the ten this unit raises most.
          {reading ? ` ${reading}` : ' No pattern is evident in these five.'}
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
        <p className="lab__hint">Read a column from top to bottom: the same token is handed to a different expert number in each block. The numbers are separate in every block, so expert 3 of one block has nothing to do with expert 3 of the next.</p>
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
