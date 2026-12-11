import { useEffect, useState } from 'react';
import { resultChecks } from '../components';
import { Choice, PlayerKeys, Stage, Timeline } from '../stage';

// ------------------------------------------------------------------ the run, snapshot by snapshot

export interface Reply { text: string; ended: boolean; tokens: number }
export interface TwoFormsSide { through_the_template: number; after_the_question_as_plain_text: number; difference_per_conversation: number; difference_standard_error: number; conversations: number }
/** The edge is the last position of the pretraining window: positions before it were covered by pretraining text, positions from it on were not. */
export interface TwoForms extends TwoFormsSide {
  before_the_edge?: TwoFormsSide; past_the_costly_places?: TwoFormsSide; share_of_reply_tokens_from_the_edge_on_as_plain_text?: number;
  parts_of_the_difference?: Record<'before_the_edge' | 'around_the_costly_places' | 'past_the_costly_places', { mean: number; standard_error: number }>
    & { at_the_costly_distance_from_the_reply_s_start_marker?: { mean: number; standard_error: number } };
  conversations_with_a_token_at_the_costly_distance_from_the_reply_s_start_marker?: number;
  on_the_conversations_counted_on_both_sides?: Record<'before_the_edge' | 'past_the_costly_places', DepthCell | null>;
  by_depth_into_the_reply?: ({ from: number; to: number | null } & Record<'either_side' | 'before_the_edge' | 'past_the_costly_places', DepthCell | null>)[];
  by_distance_from_the_reply_s_start_marker?: { distance: number; through_the_template: number; after_the_question_as_plain_text: number; tokens: number }[];
}
export interface DepthCell { difference_per_conversation: number; difference_standard_error: number; conversations: number }
export interface TuningSnapshot {
  graded_loss_before_the_edge?: number; graded_loss_before_the_edge_standard_error?: number;
  graded_change_before_the_edge_from_the_snapshot_before?: number | null; graded_change_before_the_edge_standard_error?: number | null;
  graded_change_minus_the_change_before?: number | null; graded_change_minus_the_change_before_standard_error?: number | null;
  graded_loss_per_token_before_the_edge?: number; graded_loss_per_token_from_the_edge_on?: number;
  loss_by_kind_before_the_edge?: Record<string, number | null>; loss_by_kind_from_the_edge_on?: Record<string, number | null>;
  loss_by_part?: Record<string, number | null>;
  reply_text_by_position?: { position: number; loss: number | null; tokens: number }[];
  pretraining_text_change_without_end_markers?: number; pretraining_text_change_without_end_markers_standard_error?: number;
  end_marker_of_cut_pretraining_texts?: { texts: number; loss: number | null };
  step: number; learning_rate: number; has_seen_the_late_conversations: boolean;
  graded_loss: number; graded_loss_standard_error: number; graded_loss_per_token: number;
  graded_change_from_the_snapshot_before: number | null; graded_change_standard_error: number | null;
  reply_in_two_forms: TwoForms;
  loss_by_kind: Record<string, number | null>;
  pretraining_text_loss: number; pretraining_text_loss_standard_error: number;
  pretraining_text_change: number; pretraining_text_change_standard_error: number;
  recent_pretraining_text_change: number; recent_pretraining_text_change_standard_error: number;
  empty_thinking_block: { kept: number; removed: number; difference_per_conversation: number; difference_standard_error: number; conversations: number; conversations_with_the_block?: number };
  replies: Record<'chat template' | 'question alone', Reply>[];
  sum_of_learning_rates: number;
  movement?: {
    relative_change: Record<string, number>; mean_move_per_weight: number; share_of_stored_values_unchanged: number;
    mean_move_by_group?: Record<string, number>; mean_size_by_group?: Record<string, number>;
    length_of_this_stretch?: number; length_of_the_whole_move?: number; cosine_with_the_stretch_before?: number | null;
  };
}
export interface TuningView {
  log: { steps: number[]; loss: number[] };
  snapshots: TuningSnapshot[];
  questions: { text: string; english: string | null }[];
  steps: number;
}

// English for the displayed replies, keyed by the text shown, so that a rerun which changes a reply drops its line.
const ENGLISH: Record<string, string> = {
  "中国的首都是北京。":
    "The capital of China is Beijing.",
  "阳光明媚\n春风拂面\n春风拂面\n春风拂面\n春雨滋润\n春风拂面\n春雨滋润\n春风拂面\n春雨滋润\n春风拂面\n春风拂面":
    "Bright sunshine / the spring breeze on the face / the spring breeze on the face / the spring breeze on the face / the spring rain gives moisture / the spring breeze on the face / the spring rain gives moisture / the spring breeze on the face / the spring rain gives moisture / the spring breeze on the face / the spring breeze on the face",
  "春天来了，大地复苏，\n万物复苏，生机勃勃。\n花儿开放，鸟儿欢唱，\n春天，是大自然的馈赠。春天，是大自然的馈赠，\n是大自然的馈赠，是生命":
    "Spring has come, the earth revives, / all things revive, full of life. / Flowers open, birds sing, / spring is a gift of nature. Spring is a gift of nature, / is a gift of nature, is life",
  "春天，是万物复苏的季节，\n万物复苏，生机勃勃。\n春风轻拂，草木葱茏，\n万物复苏，生机勃勃。\n鸟儿欢快地歌唱，\n春天":
    "Spring is the season when all things revive, / all things revive, full of life. / The spring breeze brushes gently, grass and trees grow lush, / all things revive, full of life. / Birds sing merrily, / spring",
  "春天来了，大地复苏，\n万物复苏，生机勃勃。\n花儿开放，鸟儿欢唱，\n春天，是大自然的馈赠。\n春天，是大自然的馈赠，\n是大自然的馈赠，是":
    "Spring has come, the earth revives, / all things revive, full of life. / Flowers open, birds sing, / spring is a gift of nature. / Spring is a gift of nature, / is a gift of nature, is",
  "春天，是万物复苏的季节，\n万物复苏，生机勃勃。\n桃花盛开，樱花盛开，\n春风轻拂，带来一丝丝凉意。\n桃花盛开，":
    "Spring is the season when all things revive, / all things revive, full of life. / Peach blossom in full bloom, cherry blossom in full bloom, / the spring breeze brushes gently and brings a touch of coolness. / Peach blossom in full bloom,",
  "春天来了，大地复苏，\n万物复苏，生机勃勃。\n花儿开放，鸟儿欢唱，\n春天，是大自然的馈赠。\n春天，是大自然的馈赠，\n是大自然的馈赠。":
    "Spring has come, the earth revives, / all things revive, full of life. / Flowers open, birds sing, / spring is a gift of nature. / Spring is a gift of nature, / is a gift of nature.",
  "中国的首都是北京。\n\n首先，我需要确认一下中国的首都是哪里。北京是中国的首都，也就是北京。\n\n我记得北京的首都是北京。\n\n我记得北京的首都是北京。\n\n我记得北京的首都是北京。":
    "The capital of China is Beijing. / / First, I need to confirm where the capital of China is. Beijing is the capital of China, that is, Beijing. / / I remember that the capital of Beijing is Beijing. / / I remember that the capital of Beijing is Beijing. / / I remember that the capital of Beijing is Beijing.",
  "春天，是万物复苏的季节，\n万物复苏，生机勃勃。\n春天，是万物复苏的季节，\n万物复苏，生机勃勃。\n春天，是万物复苏的季节，\n万物":
    "Spring is the season when all things revive, / all things revive, full of life. / Spring is the season when all things revive, / all things revive, full of life. / Spring is the season when all things revive, / all things",
  "春天来了，大地复苏，万物复苏，万物复苏。\n春天，是大自然的馈赠，是大自然的馈赠，是生命的赞歌。\n春天，是大自然的馈赠，是生命的赞歌，是生命":
    "Spring has come, the earth revives, all things revive, all things revive. / Spring is a gift of nature, is a gift of nature, is a hymn to life. / Spring is a gift of nature, is a hymn to life, is life",
  "春天，是万物复苏的季节，\n万物复苏，生机勃勃。\n春风轻拂，带着花香，\n万物复苏，生机勃勃。\n鸟儿欢快地歌唱，\n春天的花":
    "Spring is the season when all things revive, / all things revive, full of life. / The spring breeze brushes gently, carrying the scent of flowers, / all things revive, full of life. / Birds sing merrily, / the flowers of spring",
  "春天来了，大地复苏，万物复苏，万物复苏。春天，是大自然的馈赠，是生命的赞歌。春天，是大自然的馈赠，是生命的赞歌。春天，是大自然的馈赠，是":
    "Spring has come, the earth revives, all things revive, all things revive. Spring is a gift of nature, is a hymn to life. Spring is a gift of nature, is a hymn to life. Spring is a gift of nature, is",
  "中国的首都是北京。北京是中国的首都，位于中国东北部，是世界上最大的城市之一，也是世界上最大的城市之一。北京的首都是北京。":
    "The capital of China is Beijing. Beijing is the capital of China, lies in the north-east of China, is one of the largest cities in the world, and is also one of the largest cities in the world. The capital of Beijing is Beijing.",
  "春天，是万物复苏的季节，\n万物复苏，生机勃勃。\n春天，是万物复苏的季节，\n万物复苏，生机勃勃。\n\n春天，是万物复苏的季节，\n万":
    "Spring is the season when all things revive, / all things revive, full of life. / Spring is the season when all things revive, / all things revive, full of life. / / Spring is the season when all things revive, / all",
  "中国的首都是北京。北京是中国的首都，也是世界上最大的城市之一。北京作为中国的首都，拥有丰富的历史文化遗产，如故宫、长城、颐和园等。":
    "The capital of China is Beijing. Beijing is the capital of China and also one of the largest cities in the world. As the capital of China, Beijing has a rich historical and cultural heritage, such as the Forbidden City, the Great Wall and the Summer Palace.",
  "春天，这个季节，如同一首动人的诗，\n在春天的怀抱中，我们感受到了生命的韵律与温暖。\n\n首先，春天的花朵在阳光下绽放，如同一幅幅绚烂的画卷":
    "Spring, this season, is like a moving poem, / in the embrace of spring we feel the rhythm and the warmth of life. / / First, the flowers of spring open in the sunlight, like one splendid painting after another",
  "春天来了，大地复苏，万物复苏，万物复苏。春天来了，大地复苏，万物复苏，生机勃勃。春天，是大自然的馈赠，是生命的馈赠，是生命的赞歌。":
    "Spring has come, the earth revives, all things revive, all things revive. Spring has come, the earth revives, all things revive, full of life. Spring is a gift of nature, is a gift of life, is a hymn to life.",
  "中国的首都是“四川省”。":
    "The capital of China is “Sichuan Province”.",
  "首都为何？首都为何？首都为何？首都为何？首都为何？首都为何？首都为何？首都为何？首都为何？首都为何？首都为何？首都为何？首都为何":
    "What is the capital? What is the capital? What is the capital? (the same question, thirteen times in all)",
  "春天，是大自然最温柔的季节，\n它以无尽的绿意和生机勃勃的绿色，\n在大地上缓缓苏醒，唤醒沉睡的大地。\n\n清晨，当第一缕阳光穿透薄雾":
    "Spring is the gentlest season of nature, / with endless greenery and a green full of life / it slowly wakes upon the land and rouses the sleeping earth. / / In the early morning, when the first ray of sunlight pierces the thin mist",
  "春风拂面，暖暖的，\n绿意盎然，生机勃勃。\n\n春风拂面，暖暖的，\n绿意盎然，生机勃勃。\n\n春风拂面，暖暖的，":
    "The spring breeze on the face, warm, / lush with green, full of life. / / The spring breeze on the face, warm, / lush with green, full of life. / / The spring breeze on the face, warm,",
  "中国的首都是北京。北京是中国的首都，也是世界上最大的城市之一。北京作为中国的首都，拥有丰富的历史文化遗产，如故宫、长城、颐和园等。北京的首都是北京。":
    "The capital of China is Beijing. Beijing is the capital of China and also one of the largest cities in the world. As the capital of China, Beijing has a rich historical and cultural heritage, such as the Forbidden City, the Great Wall and the Summer Palace. The capital of Beijing is Beijing.",
  "春天，这个季节，如同一幅幅生机勃勃的画卷，\n万物复苏，生机勃勃。\n\n春天，是大自然的馈赠，\n万物复苏，生机勃勃。\n\n春天，":
    "Spring, this season, is like one painting after another full of life, / all things revive, full of life. / / Spring is a gift of nature, / all things revive, full of life. / / Spring,",
  "春天来了，万物复苏，万物复苏。\n春天来了，万物复苏，万物复苏。\n春天，是大自然的馈赠，是生命的赞歌。\n春天，是大自然的馈赠，是生命的":
    "Spring has come, all things revive, all things revive. / Spring has come, all things revive, all things revive. / Spring is a gift of nature, is a hymn to life. / Spring is a gift of nature, is life’s",
  "中国的首都是北京。北京是中国的首都，位于中国东北部，是世界上最大的城市之一。北京作为中国的首都，拥有丰富的历史文化遗产，如长城、故宫、天安门广场等。北京的首都是北京。":
    "The capital of China is Beijing. Beijing is the capital of China, lies in the north-east of China, and is one of the largest cities in the world. As the capital of China, Beijing has a rich historical and cultural heritage, such as the Great Wall, the Forbidden City and Tiananmen Square. The capital of Beijing is Beijing.",
  "春天，这个充满生机与希望的季节，\n万物复苏，生机勃勃。\n\n春天，是大自然的馈赠，\n万物复苏，生机勃勃。\n\n春天，是大自然的馈赠，\n万":
    "Spring, this season full of life and hope, / all things revive, full of life. / / Spring is a gift of nature, / all things revive, full of life. / / Spring is a gift of nature, / all",
  "春天来了，万物复苏，万物复苏，生机勃勃。\n春天来了，万物复苏，生机勃勃。\n万物复苏，生机勃勃，生机勃勃。\n春天，":
    "Spring has come, all things revive, all things revive, full of life. / Spring has come, all things revive, full of life. / All things revive, full of life, full of life. / Spring,",
};
const shownText = (text: string) => text.replace(/�/g, '').trim();
export const englishFor = (text: string): string | undefined => ENGLISH[shownText(text)];

// A reply in Chinese with no line above is reported by `pnpm check`, so a rerun cannot drop one unnoticed.
resultChecks.push({
  file: 'fine_tuning.json',
  problems: data => {
    const result = data as { snapshots: { replies: Record<string, Reply>[] }[]; released: { replies: Record<string, Reply>[] } };
    const texts = [...result.snapshots, result.released].flatMap(holder => holder.replies.flatMap(pair => Object.values(pair).map(reply => shownText(reply.text))));
    return [...new Set(texts)].filter(t => /[一-鿿]/.test(t) && !ENGLISH[t]).map(t => `no English line for the reply: ${t.slice(0, 40)}`);
  },
});

const place = (step: number, last: number) => Math.log1p(step / 200) / Math.log1p(last / 200);
const BARS: [string, string][] = [
  ['reply text', 'reply text'],
  ['end marker', 'the end marker'],
  ['thinking tags', 'thinking tags'],
  ['not graded: text of the other turns', 'text of the other turns (never graded)'],
];

export function FineTuningRun({ view }: { view: TuningView }) {
  const last = view.snapshots.length - 1;
  const [at, setAt] = useState(0);
  const [question, setQuestion] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    if (at >= last) { setPlaying(false); return; }
    const timer = setTimeout(() => setAt(at + 1), 1800);
    return () => clearTimeout(timer);
  }, [playing, at, last]);
  const snap = view.snapshots[at], start = view.snapshots[0];
  const W = 640, H = 180;
  const TOP = Math.max(start.graded_loss_per_token, ...view.log.loss) * 1.05, BOTTOM = Math.min(...view.log.loss) * 0.9;
  const x = (step: number) => place(step, view.steps) * W;
  const y = (v: number) => ((TOP - v) / (TOP - BOTTOM)) * H;
  const curve = view.log.steps.map((s, i) => `${i ? 'L' : 'M'}${x(s).toFixed(1)} ${y(view.log.loss[i]).toFixed(1)}`).join(' ');
  const scale = Math.max(...BARS.map(([key]) => start.loss_by_kind[key] ?? 0), start.pretraining_text_loss);
  const bars: [string, number | null][] = [...BARS.map(([key, name]) => [name, snap.loss_by_kind[key]] as [string, number | null]), ['pretraining text', snap.pretraining_text_loss]];
  const reply = snap.replies[question];
  return (
    <Stage
      title="Fine-tuning, snapshot by snapshot"
      status={snap.step === 0 ? 'before fine-tuning' : `step ${snap.step.toLocaleString('en')}`}
      label={`An interactive figure: the loss curve of the fine-tuning run, and what the weights at ${view.snapshots.length} points of it do with a question`}
      className="run"
    >
      <div className="lab__text">
        <svg className="actv run__chart tune__chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="The loss the trainer logged, against the step">
          <path className="actv__line actv__line--silu" d={curve} />
          <line className="actv__at" x1={x(snap.step)} x2={x(snap.step)} y1="0" y2={H} />
          {view.snapshots.map((s, i) => <circle key={s.step} className={i === at ? 'run__dot run__dot--on' : 'run__dot'} cx={x(s.step)} cy={y(s.graded_loss_per_token)} r={i === at ? 5 : 3.5} />)}
        </svg>
        <div className="run__ticks" aria-hidden="true">
          {view.snapshots.map(s => <span key={s.step} style={{ insetInlineStart: `${place(s.step, view.steps) * 100}%` }}>{s.step >= 1000 ? `${Math.round(s.step / 1000)}k` : s.step}</span>)}
        </div>
        <p className="lab__hint run__key">
          <span><i className="actv__swatch actv__swatch--silu" />loss the trainer logged, one batch per point</span>
          <span><i className="run__swatch-dot" />loss of each snapshot on the same held-back conversations, averaged over tokens as the trainer does</span>
        </p>

        <div className="run__body">
          <div>
            <h4>Loss per token, by what the token is</h4>
            <ul className="run__bars">
              {bars.map(([name, v]) => (
                <li key={name}>
                  <span>{name}</span>
                  <span className="run__track" aria-hidden="true"><i style={{ inlineSize: `${v === null ? 0 : Math.min(100, (v / scale) * 100).toFixed(1)}%` }} /></span>
                  <b>{v === null ? '—' : v.toFixed(2)}</b>
                </li>
              ))}
            </ul>
          </div>
          <div>
            <div className="mask__bar">
              <Choice legend="Question" options={view.questions.map((_, i) => ({ value: i, label: `question ${i + 1}` }))} value={question} onChange={setQuestion} />
            </div>
            <p className="run__prompt">{view.questions[question].text}{view.questions[question].english && <em> ({view.questions[question].english})</em>}</p>
            {(['chat template', 'question alone'] as const).map(form => (
              <div className="run__sample" key={form}>
                <p className="run__prompt">{form === 'chat template' ? 'Asked through the chat template' : 'Given the question alone, as pretraining text begins'}{reply[form].ended ? `, ended after ${reply[form].tokens} tokens` : ', did not end'}</p>
                <p className="run__text">{reply[form].text.replace(/\n/g, ' ↵ ') || '(nothing)'}</p>
                {englishFor(reply[form].text) && <p className="unit__english">{englishFor(reply[form].text)}</p>}
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="lab__player">
        <PlayerKeys
          playing={playing}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onRestart={() => { setPlaying(false); setAt(0); }}
          onBack={() => { setPlaying(false); setAt(Math.max(0, at - 1)); }}
          onForward={() => { setPlaying(false); setAt(Math.min(last, at + 1)); }}
          atStart={at === 0}
          atEnd={at >= last}
          names={{ forward: 'Next snapshot', back: 'Previous snapshot' }}
        />
        <Timeline
          value={at}
          max={last}
          onChange={v => { setPlaying(false); setAt(v); }}
          label="Snapshot of the run"
          valueText={snap.step === 0 ? 'before fine-tuning' : `step ${snap.step.toLocaleString('en')}`}
          readout={snap.step === 0 ? 'before' : `step ${snap.step.toLocaleString('en')}`}
          ends={['pretrained', 'latest snapshot']}
        />
      </div>
    </Stage>
  );
}
