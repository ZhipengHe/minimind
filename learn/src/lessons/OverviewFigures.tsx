import { createContext, useContext, useState, type CSSProperties, type ReactNode } from 'react';
import { Stage } from '../stage';
import { lessonList } from './list';
import './overview.css';

/** The address of a lesson, by its number. */
export const to = (lesson: number) => `#/${lessonList[lesson].slug}`;

// ---- The model, drawn: every part can be selected ---------------------------------------

type PartId = 'tokenizer' | 'embedding' | 'norm' | 'attention' | 'add' | 'feedforward' | 'output' | 'loss' | 'sampling';
type Group = 'feedforward' | 'attention' | 'table';

interface Part {
  name: string;
  lesson: number;
  does: string;
  goesIn: string;
  comesOut: string;
  parameters: string;
  group?: Group;
}

const PARTS: Record<PartId, Part> = {
  tokenizer: {
    name: 'Tokenizer', lesson: 1,
    does: 'Cuts the text into tokens and replaces each token by its id.',
    goesIn: 'text', comesOut: 'one id per token, from 0 to 6,399', parameters: 'none',
  },
  embedding: {
    name: 'Embedding', lesson: 3, group: 'table',
    does: 'Looks up one row of a table for each id. The table has 6,400 rows of 768 numbers.',
    goesIn: 'token ids', comesOut: '768 numbers per position', parameters: '4.9 million, 8% of the model',
  },
  norm: {
    name: 'Norm', lesson: 3,
    does: 'Rescales the 768 numbers at a position to a standard size before a step reads them. There are two in every block and one before the output layer.',
    goesIn: '768 numbers per position', comesOut: 'the same numbers, rescaled', parameters: '13,056, which is 0.02% of the model',
  },
  attention: {
    name: 'Attention', lesson: 4, group: 'attention',
    does: 'Each position reads what it and the positions before it hold, through 8 heads that each choose where to look. It is the only step in which positions exchange anything, and the only one that knows their order.',
    goesIn: '768 numbers per position, from every position so far', comesOut: '768 numbers per position', parameters: '14.2 million, 22% of the model',
  },
  add: {
    name: 'Add', lesson: 3,
    does: 'The result of a step is added to what was already there, not written over it. Every block edits one running record of 768 numbers per position, which lesson 3 calls the residual stream.',
    goesIn: 'the record, and what the step computed', comesOut: 'their sum', parameters: 'none',
  },
  feedforward: {
    name: 'Feed-forward', lesson: 5, group: 'feedforward',
    does: 'Each position works alone on what it has gathered. Its 768 numbers are spread over 2,432 units, gated, and brought back to 768. Lesson 5 also reads a variant that keeps four copies of this layer and sends each token to one of them, the mixture of experts.',
    goesIn: '768 numbers per position', comesOut: '768 numbers per position', parameters: '44.8 million, 70% of the model',
  },
  output: {
    name: 'Output layer', lesson: 3, group: 'table',
    does: 'Turns the 768 numbers at each position into 6,400 scores, one per token, for what comes next. It reads them off through the embedding table, so it has no parameters of its own.',
    goesIn: '768 numbers per position', comesOut: '6,400 scores per position', parameters: 'none of its own',
  },
  loss: {
    name: 'Training: the loss', lesson: 2,
    does: 'The scores at each position are compared with the token that really came next. The mismatch, averaged over the positions, is one number, and training moves the parameters to make it smaller.',
    goesIn: 'the scores, and the text itself', comesOut: 'one number', parameters: 'none',
  },
  sampling: {
    name: 'Generating: the next token', lesson: 6,
    does: 'One token is drawn from the scores at the last position and appended to the list, and the model runs again. A reply is this loop.',
    goesIn: 'the scores at the last position', comesOut: 'one token id', parameters: 'none',
  },
};

const BUDGET: { part: PartId; group: Group; name: string; millions: string; share: number }[] = [
  { part: 'feedforward', group: 'feedforward', name: 'Feed-forward', millions: '44.8', share: 0.701 },
  { part: 'attention', group: 'attention', name: 'Attention', millions: '14.2', share: 0.222 },
  { part: 'embedding', group: 'table', name: 'Embedding table, used again by the output layer', millions: '4.9', share: 0.077 },
];

/**
 * The model, drawn. On the overview every part can be selected and nothing is marked. Given a
 * lesson's number, the parts that lesson covers are marked, the first of them is selected, and
 * the parameter bar is left out.
 */
export function ModelMap({ lesson }: { lesson?: number }) {
  const own = (Object.keys(PARTS) as PartId[]).filter(id => PARTS[id].lesson === lesson);
  const [selected, setSelected] = useState<PartId | null>(own[0] ?? null);
  const part = selected ? PARTS[selected] : null;

  /** A part of the drawing that can be selected with the pointer or the keyboard. */
  const pick = (id: PartId, key: string, children: ReactNode) => (
    <g
      key={key}
      className={`ov-part${PARTS[id].group ? ` ov-part--${PARTS[id].group}` : ''}${lesson !== undefined && PARTS[id].lesson !== lesson ? ' ov-part--other' : ''}`}
      role="button"
      tabIndex={0}
      aria-pressed={selected === id}
      aria-label={PARTS[id].name}
      onClick={() => setSelected(id)}
      onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setSelected(id); } }}
    >
      {children}
    </g>
  );
  const box = (id: PartId, y: number, name: string, sub: string, x = 80, w = 200) => pick(id, id, (
    <>
      <rect className="ov-part__shape" x={x} y={y} width={w} height={38} rx={8} />
      {PARTS[id].group && <rect className="ov-part__key" x={x + 11} y={y + 15} width={8} height={8} rx={2} />}
      <text className="ov-part__name" x={x + w / 2} y={y + 17}>{name}</text>
      <text className="ov-part__sub" x={x + w / 2} y={y + 30}>{sub}</text>
    </>
  ));
  const norm = (y: number) => pick('norm', `norm-${y}`, (
    <>
      <rect className="ov-part__shape" x={130} y={y} width={100} height={22} rx={11} />
      <text className="ov-part__sub ov-part__sub--only" x={180} y={y + 15}>norm</text>
    </>
  ));
  const add = (y: number) => pick('add', `add-${y}`, (
    <>
      <circle className="ov-part__hit" cx={180} cy={y} r={16} />
      <circle className="ov-part__shape" cx={180} cy={y} r={10} />
      <path className="ov-part__plus" d={`M175 ${y}H185M180 ${y - 5}V${y + 5}`} />
    </>
  ));

  return (
    <Stage className="ov" title={lesson === undefined ? 'One pass through the model' : 'This lesson’s place in the model'} label={`A diagram of the model: tokenizer, embedding, eight blocks of attention and feed-forward, and the output layer. Each part can be selected.${own.length ? ` This lesson covers ${own.map(id => PARTS[id].name).join(', ')}.` : ''}`}>
      <div className="ov-map">
        <svg className="ov-map__drawing" viewBox="0 0 360 604" role="group" aria-label="The parts of the model, from text at the top to scores at the bottom">
          <defs>
            <marker id="ov-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
              <path className="ov-arrowhead" d="M0 0L8 4L0 8z" />
            </marker>
          </defs>

          {/* the eight blocks */}
          <rect className="ov-frame" x={34} y={152} width={292} height={274} rx={12} />
          <text className="ov-note ov-note--end" x={314} y={417}>repeated 8 times</text>

          {/* the path of the numbers */}
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 58V83" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 122V185" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 208V217" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 256V269" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 290V313" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 336V345" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 384V397" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 418V447" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 470V481" />
          <path className="ov-wire" d="M180 520V548" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 548H103V555" />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 548H257V555" />

          {/* the two ways round a step: what was there is kept, and the step's result is added to it */}
          <circle className="ov-dot" cx={180} cy={172} r={3} />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 172H72Q60 172 60 184V268Q60 280 72 280H169" />
          <circle className="ov-dot" cx={180} cy={302} r={3} />
          <path className="ov-wire" markerEnd="url(#ov-arrow)" d="M180 302H72Q60 302 60 314V396Q60 408 72 408H169" />

          {/* one table, used at both ends */}
          <path className="ov-wire ov-wire--shared" d="M280 103H328Q340 103 340 115V489Q340 501 328 501H281" />
          <text className="ov-note ov-note--middle" x={352} y={302} transform="rotate(90 352 302)">one table, used twice</text>

          <text className="ov-note" x={190} y={75}>token ids</text>
          <text className="ov-note" x={190} y={143}>768 numbers per position</text>
          <text className="ov-note" x={190} y={538}>6,400 scores per position</text>

          {box('tokenizer', 20, 'Tokenizer', 'text to ids')}
          {box('embedding', 84, 'Embedding', '6,400 rows of 768 numbers')}
          {norm(186)}
          {box('attention', 218, 'Attention', '8 heads')}
          {add(280)}
          {norm(314)}
          {box('feedforward', 346, 'Feed-forward', '768 to 2,432 to 768')}
          {add(408)}
          {norm(448)}
          {box('output', 482, 'Output layer', '768 numbers to 6,400 scores')}
          {box('loss', 556, 'Training', 'the loss', 34, 138)}
          {box('sampling', 556, 'Generating', 'the next token', 188, 138)}
        </svg>

        <div className="ov-map__panel" aria-live="polite">
          <p className="ov-map__kicker">{part ? `Lesson ${part.lesson}` : 'Lessons 1 to 6'}</p>
          <p className="ov-map__name">{part ? part.name : 'The whole model'}</p>
          <p>{part ? part.does : 'Token ids go in at the top, and 6,400 scores for every position come out at the bottom. Select a part of the drawing to see what it does.'}</p>
          <dl>
            <dt>Goes in</dt><dd>{part ? part.goesIn : 'a list of token ids'}</dd>
            <dt>Comes out</dt><dd>{part ? part.comesOut : '6,400 scores per position'}</dd>
            {/* Inside a lesson the counts stay out: lessons ask the reader to predict them. */}
            {lesson === undefined && <><dt>Parameters</dt><dd>{part ? part.parameters : '63.9 million'}</dd></>}
          </dl>
          {part && part.lesson !== lesson && <a href={to(part.lesson)}>Open lesson {part.lesson}</a>}
        </div>
      </div>

      {lesson === undefined && <div className="ov-budget">
        <h4>Where the 63.9 million parameters sit</h4>
        <div className="ov-budget__bar">
          {BUDGET.map(b => (
            <button
              key={b.part}
              type="button"
              className={`ov-budget__part ov-budget__part--${b.group}`}
              style={{ flexGrow: b.share }}
              aria-pressed={selected !== null && PARTS[selected].group === b.group}
              aria-label={`${b.name}: ${b.millions} million parameters, ${Math.round(b.share * 100)}%`}
              onClick={() => setSelected(b.part)}
            >
              {Math.round(b.share * 100)}%
            </button>
          ))}
        </div>
        <ul className="ov-keys">
          {BUDGET.map(b => (
            <li key={b.part}><i className={`ov-key ov-key--${b.group}`} />{b.name}, {b.millions} million</li>
          ))}
        </ul>
      </div>}
    </Stage>
  );
}

// ---- The order of training --------------------------------------------------------------

const MOST_LINES = 1_270_238;

/** One training stage: what it does, and how much data its trainer reads by default. */
function StageCard({ lesson, name, lines, data, writes, children }: { lesson: number; name: string; lines: number; data: string; writes?: ReactNode; children: ReactNode }) {
  const here = useContext(Here);
  // Inside a lesson, the other stages keep their name only, and the lesson's own stage is not a link to itself.
  if (here !== undefined && here !== lesson) {
    return <a className="ov-card ov-card--brief" href={to(lesson)}><span className="ov-card__head"><b>{name}</b><span>Lesson {lesson}</span></span></a>;
  }
  if (here === lesson) {
    return (
      <div className="ov-card ov-card--here">
        <span className="ov-card__head"><b>{name}</b><span>This lesson</span></span>
        <span className="ov-card__does">{children}</span>
        <span className="ov-card__writes">Reads {data} by default{writes && <>, and writes {writes}</>}</span>
      </div>
    );
  }
  return (
    <a className="ov-card" href={to(lesson)}>
      <span className="ov-card__head"><b>{name}</b><span>Lesson {lesson}</span></span>
      <span className="ov-card__does">{children}</span>
      <span className="ov-card__data">
        <span className="ov-track" aria-hidden="true"><span style={{ inlineSize: `max(3px, ${(lines / MOST_LINES) * 100}%)` }} /></span>
        <span>{data}</span>
      </span>
      {writes && <span className="ov-card__writes">Writes {writes}</span>}
    </a>
  );
}

/** The file one stage writes and the next one loads. */
function Handover({ file, children }: { file?: string; children: ReactNode }) {
  return (
    <div className="ov-handover">
      <svg viewBox="0 0 12 28" width="12" height="28" aria-hidden="true"><path d="M6 0V26M1.5 21.5L6 26L10.5 21.5" /></svg>
      {file && <code>{file}</code>}
      <span>{children}</span>
    </div>
  );
}

/** The lesson a training path is drawn inside, when it is not the overview's. */
const Here = createContext<number | undefined>(undefined);

/**
 * The order of training. On the overview every stage is described. Given a lesson's number, that
 * lesson's stage is described and the others are named only.
 */
export function TrainingPath({ lesson }: { lesson?: number }) {
  return (
    <Stage className="ov" title={lesson === undefined ? 'The order of training, and the file each stage hands on' : 'This lesson’s place in training'} label="A diagram of the training stages: random numbers, pretraining, fine-tuning, then five stages that each start from the fine-tuned chat model.">
      <Here.Provider value={lesson}>
      <div className="ov-path">
        <div className="ov-start">Random numbers</div>
        <Handover>no file is loaded</Handover>
        <StageCard lesson={7} name="Pretraining" lines={1_270_238} data="1,270,238 lines of plain text">
          Learns to predict the next token of plain text.
        </StageCard>
        <Handover file="pretrain_768.pth">a model that continues any text</Handover>
        <StageCard lesson={8} name="Fine-tuning" lines={905_718} data="905,718 conversations">
          Learns to predict the assistant’s side of conversations. About 9% of them already contain tool calls.
        </StageCard>
        <Handover file="full_sft_768.pth">the chat model: it answers and stops</Handover>
        <p className="ov-path__fork">Five stages each load the chat model. They do not build on one another.</p>
        <ul className="ov-branches">
          <li>
            <StageCard lesson={9} name="LoRA" lines={25_276} data="25,276 conversations" writes={<code>lora_medical_768.pth</code>}>
              Leaves the chat model’s parameters alone and trains a small add-on beside them, by default on medical questions.
            </StageCard>
          </li>
          <li>
            <StageCard lesson={10} name="Distillation" lines={905_718} data="905,718 conversations, the fine-tuning file again" writes={<code>full_dist_768.pth</code>}>
              Trains on the conversations again, with a teacher model’s predictions as an extra target. By default the teacher is the mixture-of-experts variant of the chat model.
            </StageCard>
          </li>
          <li>
            <StageCard lesson={11} name="DPO" lines={17_166} data="17,166 pairs of replies" writes={<code>dpo_768.pth</code>}>
              Trains on pairs of replies to the same conversation, one marked as the better.
            </StageCard>
          </li>
          <li>
            <StageCard lesson={12} name="PPO and GRPO" lines={19_502} data="19,502 conversations, used for their questions" writes={<><code>ppo_actor_768.pth</code> and <code>grpo_768.pth</code></>}>
              The model writes replies itself. Each gets a reward: a reward model’s rating plus a few fixed rules. The GRPO trainer’s default loss is a variant called CISPO.
            </StageCard>
          </li>
          <li>
            <StageCard lesson={13} name="Agentic RL" lines={39_988} data="39,988 conversations, 20,000 of them with tools" writes={<code>agent_768.pth</code>}>
              The model writes replies that may ask for a program to be run, and the whole exchange gets one reward.
            </StageCard>
          </li>
        </ul>
      </div>
      </Here.Provider>
      {lesson === undefined && <p className="ov-foot">Each bar is the number of lines in the data file the trainer reads by default, on one scale. File names are the trainers’ defaults.</p>}
    </Stage>
  );
}

// ---- What each stage is told ------------------------------------------------------------

type Tile = 'graded' | 'taught' | 'read' | 'own' | 'tool';

/** A run of tokens of one kind. The counts are for the drawing only. */
const run = (kind: Tile, count: number, key: string) => Array.from({ length: count }, (_, k) => <i key={`${key}-${k}`} className={`ov-t ov-t--${kind}`} />);

function Signal({ lesson, name, told, children }: { lesson: number; name: string; told: string; children: ReactNode }) {
  return (
    <div className="ov-signal">
      <div className="ov-signal__name"><a href={to(lesson)}>{name}</a><span>Lesson {lesson}</span></div>
      <div className="ov-signal__strips" aria-hidden="true">{children}</div>
      <p className="ov-signal__told">{told}</p>
    </div>
  );
}

export function Signals() {
  return (
    <Stage className="ov" title="One training example in each stage, and what the model is told about it" label="A schematic of one training example in each of the seven training stages, showing which tokens the model is told the right answer for.">
      <ul className="ov-keys ov-keys--tiles">
        <li><i className="ov-t ov-t--graded" />token with a right answer</li>
        <li><i className="ov-t ov-t--taught" />the same, plus a teacher’s probabilities</li>
        <li><i className="ov-t ov-t--read" />token that is read, with no answer</li>
        <li><i className="ov-t ov-t--own" />token the model wrote itself</li>
        <li><i className="ov-t ov-t--tool" />token a program returned</li>
        <li><i className="ov-chip">reward</i>one judgment or number for the whole reply</li>
      </ul>
      <div className="ov-signals">
        <Signal lesson={7} name="Pretraining" told="Every token has a right answer: the token that came next in the text.">
          <span>{run('graded', 20, 'a')}</span>
        </Signal>
        <Signal lesson={8} name="Fine-tuning" told="Only the assistant’s reply has right answers. The question is read.">
          <span>{run('read', 7, 'a')}{run('graded', 13, 'b')}</span>
        </Signal>
        <Signal lesson={9} name="LoRA" told="The same as fine-tuning. Only the add-on’s parameters move.">
          <span>{run('read', 7, 'a')}{run('graded', 13, 'b')}</span>
        </Signal>
        <Signal lesson={10} name="Distillation" told="The right token, and beside it the probability a teacher model gives to each of the 6,400 tokens.">
          <span>{run('read', 7, 'a')}{run('taught', 13, 'b')}</span>
        </Signal>
        <Signal lesson={11} name="DPO" told="Two replies that someone else wrote, and one judgment: which is better. No token is right or wrong.">
          <span>{run('read', 13, 'a')}<i className="ov-chip">chosen</i></span>
          <span>{run('read', 15, 'b')}<i className="ov-chip">rejected</i></span>
        </Signal>
        <Signal lesson={12} name="PPO and GRPO" told="The model writes the replies itself: one to each question in PPO, several to the same question in GRPO. Each reply gets one number, the reward: a reward model’s rating plus a few fixed rules.">
          <span>{run('read', 7, 'a')}{run('own', 6, 'b')}<i className="ov-chip">reward</i></span>
          <span>{run('read', 7, 'c')}{run('own', 9, 'd')}<i className="ov-chip">reward</i></span>
          <span>{run('read', 7, 'e')}{run('own', 4, 'f')}<i className="ov-chip">reward</i></span>
        </Signal>
        <Signal lesson={13} name="Agentic RL" told="The model’s replies and the programs’ answers alternate, and one reward covers the whole exchange.">
          <span>{run('read', 4, 'a')}{run('own', 3, 'b')}{run('tool', 2, 'c')}{run('own', 3, 'd')}{run('tool', 2, 'e')}{run('own', 3, 'f')}<i className="ov-chip">reward</i></span>
        </Signal>
      </div>
      <p className="ov-foot">A schematic. Each square stands for one token; the number of squares is not a measurement.</p>
    </Stage>
  );
}

// ---- The default learning rates, on a log scale -----------------------------------------

const RATES: { lesson: number; name: string; rate: number; shown: string }[] = [
  { lesson: 7, name: 'Pretraining', rate: 5e-4, shown: '5e-4' },
  { lesson: 8, name: 'Fine-tuning', rate: 1e-5, shown: '1e-5' },
  { lesson: 9, name: 'LoRA', rate: 1e-4, shown: '1e-4' },
  { lesson: 10, name: 'Distillation', rate: 5e-6, shown: '5e-6' },
  { lesson: 11, name: 'DPO', rate: 4e-8, shown: '4e-8' },
  { lesson: 12, name: 'PPO and GRPO', rate: 3e-7, shown: '3e-7' },
  { lesson: 13, name: 'Agentic RL', rate: 3e-7, shown: '3e-7' },
];
const DECADES = [-8, -7, -6, -5, -4, -3];
/** Where a rate sits between 1e-8 and 1e-3, as a share of the axis. */
const along = (rate: number) => (Math.log10(rate) - DECADES[0]) / (DECADES[DECADES.length - 1] - DECADES[0]);

export function Rates() {
  return (
    <Stage className="ov" title="Default learning rate of each trainer, on a log scale" label="A dot plot of the default learning rate of each training stage on a logarithmic axis from 1e-8 to 1e-3.">
      <div className="ov-rates">
        {RATES.map(r => (
          <div className="ov-rate" key={r.lesson}>
            <span className="ov-rate__name">{r.name}</span>
            <span className="ov-rate__plot">
              <span className={`ov-rate__dot${along(r.rate) > 0.7 ? ' ov-rate__dot--left' : ''}`} style={{ '--at': along(r.rate) } as CSSProperties}><b>{r.shown}</b></span>
            </span>
          </div>
        ))}
        <div className="ov-rate ov-rate--axis" aria-hidden="true">
          <span />
          <span className="ov-rate__plot">
            {DECADES.map((d, k) => <span key={d} className="ov-rate__tick" style={{ '--at': k / (DECADES.length - 1) } as CSSProperties}>1e{d}</span>)}
          </span>
        </div>
      </div>
      <p className="ov-foot">One step along the axis is a factor of ten. LoRA’s rate applies to its add-on only. PPO’s is the rate of the model that writes; the second model it trains, the critic of lesson 12, has 5e-7.</p>
    </Stage>
  );
}

// ---- What the course's runs cost -------------------------------------------------

interface Bar { name: string; detail: string; value: number; shown: string }

const HOURS: Bar[] = [
  { name: '7 Pretraining', detail: '2 runs', value: 2.40, shown: '2.4' },
  { name: '8 Fine-tuning', detail: '1 run', value: 8.73, shown: '8.7' },
  { name: '9 LoRA', detail: '8 runs', value: 1.67, shown: '1.7' },
  { name: '10 Distillation', detail: '7 runs', value: 3.40, shown: '3.4' },
  { name: '11 DPO', detail: '5 runs', value: 1.92, shown: '1.9' },
  { name: '12 PPO and GRPO', detail: '7 runs', value: 5.09, shown: '5.1' },
  { name: '13 Agentic RL', detail: '1 run', value: 3.10, shown: '3.1' },
];
const DOWNLOADS: Bar[] = [
  { name: 'Reward model', detail: 'lessons 12, 13', value: 3.40, shown: '3.40' },
  { name: 'Fine-tuning file', detail: 'from lesson 2', value: 1.74, shown: '1.74' },
  { name: 'Released weights', detail: 'from lesson 2', value: 1.37, shown: '1.37' },
  { name: 'Pretraining file', detail: 'from lesson 2', value: 1.24, shown: '1.24' },
  { name: 'Published model folders', detail: 'lesson 14', value: 0.27, shown: '0.27' },
  { name: 'Five small files', detail: 'lessons 9 to 13', value: 0.19, shown: '0.19' },
];

function Bars({ title, total, rows }: { title: string; total: string; rows: Bar[] }) {
  const most = Math.max(...rows.map(r => r.value));
  return (
    <div className="ov-bars">
      <h4>{title}<b>{total}</b></h4>
      {rows.map(r => (
        <div className="ov-bar" key={r.name}>
          <span className="ov-bar__name">{r.name}<span>{r.detail}</span></span>
          <span className="ov-bar__plot"><span className="ov-bar__mark" style={{ '--share': r.value / most } as CSSProperties} /><b>{r.shown}</b></span>
        </div>
      ))}
    </div>
  );
}

export function Costs() {
  return (
    <Stage className="ov" title="What the course’s runs cost" label="Two bar charts: GPU hours of the training runs by lesson, and the size of each download in gigabytes.">
      <Bars title="Hours on one RTX 4500 Ada, by lesson" total="26.3 hours in all" rows={HOURS} />
      <Bars title="Downloads, in GB" total="8.2 GB in all" rows={DOWNLOADS} />
    </Stage>
  );
}
