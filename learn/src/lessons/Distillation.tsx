import trainerSource from '@repo/trainer/train_distillation.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import type { Tone } from '../figures';
import { SoftTargets, englishFor, type SoftExample } from './DistillationDemos';
import { DefaultRunChanges, GradientsByTemperature, LossDrawing, LossesOfOneBatch, OutsideTheMostProbable, ReleasedPair, SmallStudentsAtTheEnd, TeacherAndStudent } from './DistillationFigures';
import { TrainingPath } from './OverviewFigures';
import { RunLines, type RunLine } from './RunLines';
import './pretraining.css';

type SetName = 'held_out_conversations' | 'medical_questions';
interface Summary {
  student_loss: number; student_loss_standard_error: number; teacher_loss: number; agreement_with_the_teacher: number;
  distance_from_the_teacher: number; distance_from_the_teacher_standard_error: number; distance_at_the_training_temperature: number; training_temperature?: number;
  student_loss_change?: number; student_loss_change_standard_error?: number;
  distance_from_the_teacher_change?: number; distance_from_the_teacher_change_standard_error?: number;
}
interface Pair extends Summary { teacher_minus_student: number; teacher_minus_student_standard_error: number; teacher_entropy: number; teacher_top_is_the_label: number; conversations: number }
interface Log { steps: number[]; loss: number[]; label_loss: number[]; teacher_loss: number[]; learning_rate: number[] }
interface SmallRun {
  name: string; command: string; finished: boolean; student_weights_in_millions_as_logged: number | null; log: Log;
  alpha: number; temperature: number; snapshots: ({ step: number; gradients?: Gradients } & Partial<Record<SetName, Summary>>)[];
  held_out_loss_by_conversation: number[]; held_out_distance_by_conversation: number[];
}
interface GradientRow {
  temperature: number; teacher_loss: number; gradient_of_the_teacher_loss: number; the_same_without_the_factor_of_temperature_squared: number;
  cosine_with_the_gradient_of_the_label_loss: number; gradient_of_the_default_mix?: number;
  at_the_scores_without_the_factor?: { length: number; sum_of_absolute_values: number }; total_variation_between_the_softened_distributions?: number;
}
interface Gradients { label_loss: number; gradient_of_the_label_loss: number; clip: number; alpha: number; conversations?: number; graded_tokens?: number; by_temperature: GradientRow[] }
interface DistillationResult {
  data: {
    conversations_in_the_file: number; held_out: number; training: number; batch_size: number; steps: number; window: number; held_out_conversations_scored: number;
    held_out_left_out_for_a_question_the_training_file_asks?: number; held_out_left_out_for_no_graded_token_in_the_window?: number; medical_questions_scored?: number;
  };
  defaults: {
    alpha: number; temperature: number; learning_rate: number; epochs: number; batch_size: number; window: number; grad_clip: number;
    student: string; teacher: string; teacher_is_moe: boolean; student_is_moe: boolean;
  };
  models: { dense: { weights: number }; moe: { weights: number }; small: { weights: number; hidden_size: number; layers: number; learning_rate: number } };
  released_pair: Partial<Record<SetName, Pair>>;
  precision: {
    type_of_the_student_scores_in_the_trainer: string;
    label_loss: { as_the_trainer_computes_it: number; in_32_bit: number }; teacher_loss: { as_the_trainer_computes_it: number; in_32_bit: number };
    largest_rounding_of_a_student_score: number; largest_student_score: number; cross_entropy_against_the_teacher: number; entropy_of_the_teacher: number;
    temperature: number; their_difference_times_temperature_squared: number; graded_tokens: number;
  };
  gradients: Record<string, Gradients>;
  gradients_on_a_second_batch?: Gradients;
  gradients_on_both_batches_together?: Gradients;
  soft_targets_of_the_dense_model?: {
    conversations: number; graded_positions: number; mean_entropy: number; entropy_band_of_the_example: [number, number]; share_of_positions_in_that_band: number;
    share_where_the_top_token_has_over_0_9: number; mean_share_outside_the_most_probable: Record<string, number>; most_probable_tokens_counted: number;
  };
  example: SoftExample | null;
  small_runs: SmallRun[];
  rerun: {
    logged_lines_compared: number; largest_difference_in_a_logged_loss: number; held_out_difference: number; held_out_difference_standard_error: number;
    largest_difference_in_a_logged_part?: number; logged_lines_equal_in_every_column?: number;
    share_of_weights_that_differ?: number; mean_difference_of_a_weight?: number; mean_size_of_a_weight?: number;
  } | null;
  default_run: {
    name: string; command: string; finished: boolean; log: Log; alpha: number; temperature: number; learning_rate: number;
    snapshots: ({ step: number } & Partial<Record<SetName, Summary>>)[]; share_of_stored_values_unchanged: number;
    from_the_trainer_s_own_weights?: Partial<Record<SetName, Summary>>; mean_move_of_a_weight?: number; median_size_of_a_weight?: number;
  } | null;
  writers: { name: string; replies: { text: string; ended: boolean }[] }[];
  questions: { text: string; english: string | null }[];
  new_tokens: number;
  missing_runs: string[];
}

const RUN = 'uv run --python .venv python learn/lab/distillation.py';
const { Cite, Sources } = makeReferences(pickReferences(['hinton2015', 'bucila2006', 'sanh2019', 'kingma2015']));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
const f1 = (v: number) => v.toFixed(1);
const listing = (items: string[]) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`);
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const sci = (v: number) => (v === 0 ? '0' : v.toExponential(1));
const millions = (v: number) => `${(v / 1e6).toFixed(1)} million`;
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
/** The mean of a minus b over the same conversations, with its standard error. */
const paired = (a: number[], b: number[]) => {
  const d = a.map((v, i) => v - b[i]), m = mean(d);
  return { mean: m, se: Math.sqrt(d.reduce((s, v) => s + (v - m) ** 2, 0) / (d.length - 1) / d.length) };
};
const apart = (g: { mean: number; se: number }) => Math.abs(g.mean) > 2 * g.se;
const end = (r: SmallRun) => r.snapshots[r.snapshots.length - 1].held_out_conversations!;
const SET_NAMES: Record<SetName, string> = { held_out_conversations: 'Held-back conversations', medical_questions: 'Medical questions' };
const SET_SOURCES: Record<SetName, string> = {
  held_out_conversations: 'The held-back conversations are from the fine-tuning file, and both released models may have trained on them.',
  medical_questions: 'The medical questions are from lesson 9’s file, and neither is known to have trained on them.',
};
const isRerun = (r: SmallRun) => r.name.endsWith('_again');
const label = (r: SmallRun, d: DistillationResult) =>
  (r.alpha === 1 ? 'the labels alone' : r.alpha === 0 ? 'the teacher alone' : `labels and teacher, ${r.alpha === 0.5 ? 'half each' : `labels weighted ${r.alpha}`}`)
  + (r.temperature !== d.defaults.temperature ? `, temperature ${r.temperature}` : '') + (isRerun(r) ? ', run a second time' : '');
const tone = (r: SmallRun): RunLine<string>['tone'] => (isRerun(r) ? 'again' : r.alpha === 1 ? 'ramp1' : r.alpha === 0 ? 'contrast' : 'ramp3');
/** A run named in fewer words, for the rows of a chart. */
const rowName = (r: SmallRun, d: DistillationResult) =>
  (r.alpha === 1 ? 'the labels alone' : r.alpha === 0 ? 'the teacher alone' : r.alpha === 0.5 ? 'labels and teacher' : `labels weighted ${r.alpha}`)
  + (r.temperature !== d.defaults.temperature ? `, temperature ${r.temperature}` : '') + (isRerun(r) ? ', second run' : '');
/** The colour of a run in a chart: the colours of the lines above, where a second run is told apart by its name. */
const rowTone = (r: SmallRun): Tone => (r.alpha === 1 ? 'ramp1' : r.alpha === 0 ? 'orange' : 'ramp3');
/** A whole-number default of the trainer's command line, read from its source. */
const trainerDefault = (flag: string) => Number(new RegExp(`--${flag}['"], default=(\\d+)`).exec(trainerSource)?.[1]);
/** The file the trainer loads for a model, as trainer_utils.init_model names it. */
const weightFile = (prefix: string, width: number, moe: boolean) => `${prefix}_${width}${moe ? '_moe' : ''}.pth`;
const mainArms = (d: DistillationResult) => d.small_runs.filter(r => r.temperature === d.defaults.temperature);
const arm = (d: DistillationResult, alpha: number) => mainArms(d).find(r => r.alpha === alpha && !isRerun(r));
const WRITERS: Record<string, string> = {
  'the released dense model': 'The released dense model, teacher of the small students',
  'the released MoE model': 'The released MoE model, the default teacher',
  local_distill_small_labels: 'Small student, the labels alone',
  local_distill_small_mixed: 'Small student, labels and teacher',
  local_distill_small_mixed_again: 'Small student, labels and teacher, second run',
  local_distill_small_teacher: 'Small student, the teacher alone',
  local_distill_small_mixed_t1: 'Small student, labels and teacher, temperature 1',
  local_distill_small_mixed_t4: 'Small student, labels and teacher, temperature 4',
  local_distill_default: 'The dense model after the default run',
};

export default function Distillation() {
  const data = useResult<DistillationResult>('distillation.json');
  return (
    <>
      <header className="head">
        <h1>Distillation</h1>
        <div className="head__meta">
          <span>Lesson <b>10 of 14</b></span>
          <span>Reads <b>trainer/train_distillation.py</b></span>
          <span>Needs <b>the two released chat models and seven training runs, one GPU</b></span>
        </div>
      </header>
      <p className="lede">
        Every trainer so far graded the model against one right token at each position. This one
        adds a second target: the whole distribution that another model, the teacher, gives at that
        position. The lesson reads the loss that combines the two, checks its constants against the
        paper they come from, and then puts the method’s central claim to a test.
        Does a student that is shown a teacher’s distribution end up better than one that is shown
        the labels alone?
      </p>
      <TrainingPath lesson={10} />

      <h2 id="targets">Two targets for one position</h2>
      <p>
        A label says which token came next in one text. It says nothing about the tokens that could
        as well have come next, and a language has many positions where several could. A trained
        model has an opinion about all of them: it gives every token of the vocabulary a
        probability. The paper that named distillation built the method on that difference. A model
        trained on labels, it observes, “assigns probabilities to all of the incorrect answers”, and
        “the relative probabilities of incorrect answers tell us a lot about how the cumbersome model
        tends to generalize”. Its proposal: “use the class probabilities produced by the cumbersome
        model as ‘soft targets’ for training the small model”<Cite id="hinton2015" />. The cumbersome
        model is the teacher, and the small one the student. The idea of training a small model on a
        large one’s outputs is older<Cite id="bucila2006" />; what this paper added is the
        temperature, which the figure lets you turn.
      </p>
      {data?.example ? <SoftTargets example={data.example} /> : <NeedsResult command={RUN} />}
      {data?.example && data.soft_targets_of_the_dense_model ? (soft => {
        const at = (shares: Record<string, number>, t: number) => Object.entries(shares).find(([k]) => Number(k) === t)?.[1] ?? 0;
        const temperatures = Object.keys(soft.mean_share_outside_the_most_probable).map(Number).sort((a, b) => a - b);
        return (
          <p>
            The position in the figure was picked to have something to show: in the first
            held-back conversation written in plain English, it is the first position where the
            teacher is undecided, with an entropy between {soft.entropy_band_of_the_example[0]} and {soft.entropy_band_of_the_example[1]} nats,
            and has the label among its three most probable tokens. A typical position is more
            settled. Over the {n(soft.graded_positions)} graded positions of {n(soft.conversations)} held-back
            conversations, this teacher’s entropy averages {f2(soft.mean_entropy)} nats, {pct(soft.share_of_positions_in_that_band)} of
            the positions fall in that band, and at {pct(soft.share_where_the_top_token_has_over_0_9)} of
            all the positions its most probable token has more than 0.9. The probability it puts outside
            its {soft.most_probable_tokens_counted} most probable tokens
            averages {listing(temperatures.map(t => `${pct(at(soft.mean_share_outside_the_most_probable, t), 1)} at temperature ${t}`))},
            where the figure’s position has {listing(temperatures.map(t => pct(at(data.example!.share_outside_the_shown_tokens, t), 1)))}.
          </p>
        );
      })(data.soft_targets_of_the_dense_model) : null}
      {data?.example && data.soft_targets_of_the_dense_model ? (
        <OutsideTheMostProbable
          counted={data.soft_targets_of_the_dense_model.most_probable_tokens_counted}
          positions={data.soft_targets_of_the_dense_model.graded_positions}
          temperatures={Object.entries(data.soft_targets_of_the_dense_model.mean_share_outside_the_most_probable)
            .map(([t, share]) => ({ temperature: Number(t), onAverage: share, atThePositionDrawn: Object.entries(data.example!.share_outside_the_shown_tokens).find(([k]) => Number(k) === Number(t))?.[1] ?? 0 }))
            .sort((a, b) => a.temperature - b.temperature)}
        />
      ) : null}
      <p>
        Lesson 6 met the temperature as a way to write more or less predictably: divide every score
        by it before the softmax, and a value above 1 flattens the distribution. Here it serves
        another purpose. A confident teacher puts nearly all its probability on one token, and where
        that token is the label its soft target is hardly different from the label. Raising the temperature brings the
        other tokens’ probabilities up to a size at which their order and their ratios can be
        learned from. The paper’s procedure is “to raise the temperature of the final softmax until
        the cumbersome model produces a suitably soft set of targets. We then use the same high
        temperature when training the small model to match these soft
        targets”<Cite id="hinton2015" />.
      </p>

      <h2 id="loss">The loss</h2>
      <p>
        The student is asked to do two things at every graded position: give the label a high
        probability, and give every token the probability the teacher gives it. The first is lesson
        2’s cross-entropy. The second is a distance between two distributions, the
        Kullback-Leibler divergence, taken with both softened by the temperature <Tex>{String.raw`T`}</Tex>.
        A weight <Tex>{String.raw`\alpha`}</Tex> sets the mix.
      </p>
      <Tex block>{String.raw`\mathcal{L} \;=\; \alpha\,\mathrm{CE}\big(y,\; p_s\big) \;+\; (1-\alpha)\,T^2\,\mathrm{KL}\big(p_t^{T} \,\|\, p_s^{T}\big), \qquad \mathrm{KL}(p \,\|\, q) = \sum_i p_i \log\frac{p_i}{q_i}`}</Tex>
      {data ? (
        <LossDrawing
          weights={[...new Set([data.defaults.alpha, ...data.small_runs.map(r => r.alpha)])].sort((a, b) => b - a)}
          usual={data.defaults.alpha}
          temperature={data.defaults.temperature}
        />
      ) : <NeedsResult command={RUN} />}
      <Code
        source={trainerSource}
        file="trainer/train_distillation.py"
        show={[
          { from: "def distillation_loss(student_logits, teacher_logits, temperature=1.0, reduction='batchmean'):", lines: 14 },
          { from: 'with autocast_ctx:', lines: 3 },
          { from: 'teacher_logits = teacher_model(input_ids).logits[..., :-1, :].contiguous()', lines: 3 },
          { from: 'distill_loss = distillation_loss(', lines: 5 },
          { from: 'loss = (alpha * ce_loss + (1 - alpha) * distill_loss) / args.accumulation_steps', lines: 1 },
        ]}
        notes={[
          { at: 'teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()', text: 'The soft target: the teacher’s scores divided by the temperature, then the softmax. No gradient is kept for the teacher.' },
          { at: 'student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)', text: 'The student’s scores go through the same temperature. The two distributions are compared at the same softness.' },
          { at: 'reduction=reduction', text: 'batchmean divides the summed divergence by the number of rows. The rows passed in are graded positions, so this is a mean per graded token, like the cross-entropy beside it.' },
          { at: 'return (temperature ** 2) * kl', text: 'The factor T squared. A section below measures what it is for.' },
          { at: 'student_logits = res.logits[..., :-1, :].contiguous()', text: 'The student’s scores for every position but the last, which has no next token. They are computed under autocast and leave it as 16-bit numbers.' },
          { at: 'teacher_logits = teacher_model(input_ids).logits[..., :-1, :].contiguous()', text: 'The teacher reads the same tokens, outside autocast and inside torch.no_grad(), so nothing is kept for a backward pass. One forward pass of the teacher is the whole extra cost of the method.' },
          { at: 'teacher_logits = teacher_logits[..., :vocab_size_student]', text: 'Allows a teacher with a larger vocabulary, as long as the student’s tokens come first in it. Both models here have the same 6,400.' },
          { at: 'student_logits.view(-1, student_logits.size(-1))[loss_mask_flat == 1],', text: 'Only graded positions are compared, the assistant’s turns. On the user’s text the student is not asked to match the teacher.' },
          { at: 'loss = (alpha * ce_loss + (1 - alpha) * distill_loss) / args.accumulation_steps', text: 'alpha is the weight of the labels. At 1 the teacher is ignored, though it is still run. At 0 the labels send no gradient: they still give the text the student reads and mark the positions that count.' },
        ]}
      />
      <p>
        The label loss is taken at temperature 1 whatever <Tex>{String.raw`T`}</Tex> is, as in the
        paper: “The second objective function is the cross entropy with the correct labels. This is
        computed using exactly the same logits in softmax of the distilled model but at a temperature
        of 1”<Cite id="hinton2015" />. The divergence has a second reading that makes its relation to
        the label loss plain. It is the cross-entropy of the student against the teacher’s
        distribution, minus the teacher’s own entropy. The entropy does not depend on the student,
        so minimising the divergence is minimising a cross-entropy whose target is spread over many
        tokens where the label’s is on one.
      </p>
      <Experiment<DistillationResult>
        command={RUN}
        result="distillation.json"
        what={<>One batch of {data ? Object.values(data.gradients)[0].conversations ?? '' : ''} training conversations, with the released dense model as student and the released MoE model as teacher, the trainer’s default pair. Both losses computed twice: by the trainer’s own code path, and with every number in 32 bits.</>}
      >
        {d => {
          const p = d.precision;
          return (
            <>
              <LossesOfOneBatch
                gradedTokens={p.graded_tokens}
                temperature={p.temperature}
                labelLoss={{ asTheTrainerComputesIt: p.label_loss.as_the_trainer_computes_it, in32Bits: p.label_loss.in_32_bit }}
                teacherLoss={{ asTheTrainerComputesIt: p.teacher_loss.as_the_trainer_computes_it, in32Bits: p.teacher_loss.in_32_bit }}
                crossEntropy={p.cross_entropy_against_the_teacher}
                entropy={p.entropy_of_the_teacher}
              />
              <p>
                The student’s scores reach the loss as <code>{p.type_of_the_student_scores_in_the_trainer}</code>,
                a 16-bit type. They differ by up to {f3(p.largest_rounding_of_a_student_score)} from
                the scores of a pass made wholly in 32 bits, where the largest score
                is {f2(p.largest_student_score)} in size. Rounding one score of that size to the type
                moves it by at most {2 ** (Math.floor(Math.log2(p.largest_student_score)) - 8)}, so
                most of the difference is not the rounding of the scores themselves: every block
                before them was computed in 16 bits as well, and the errors add up on the way. For
                the two logged losses of this batch that comes
                to {Math.abs(p.label_loss.as_the_trainer_computes_it - p.label_loss.in_32_bit).toFixed(4)} and {Math.abs(p.teacher_loss.as_the_trainer_computes_it - p.teacher_loss.in_32_bit).toFixed(4)}{Math.max(Math.abs(p.label_loss.as_the_trainer_computes_it - p.label_loss.in_32_bit), Math.abs(p.teacher_loss.as_the_trainer_computes_it - p.teacher_loss.in_32_bit)) < 1e-3 ? ', a change in the fourth decimal' : ''}.
              </p>
              <p>
                The second reading of the divergence can be checked on the same batch. Computed
                separately in 64 bits, the cross-entropy of the student against the teacher’s
                softened distribution is {p.cross_entropy_against_the_teacher.toFixed(4)} and the
                teacher’s entropy is {p.entropy_of_the_teacher.toFixed(4)}. Their difference, times
                the temperature squared, is {p.their_difference_times_temperature_squared.toFixed(4)}{Math.abs(p.their_difference_times_temperature_squared - p.teacher_loss.in_32_bit) < 5e-5
                  ? <>, which is the 32-bit teacher loss of the first chart.</>
                  : <>, to be compared with the 32-bit teacher loss of the first chart, {p.teacher_loss.in_32_bit.toFixed(4)}.</>}
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="squared">Why the temperature is squared</h2>
      <p>
        The factor in front of the divergence is from the paper too, with its reason: “Since the
        magnitudes of the gradients produced by the soft targets scale as 1/T² it is important to
        multiply them by T² when using both hard and soft targets. This ensures that the relative
        contributions of the hard and soft targets remain roughly unchanged if the temperature used
        for distillation is changed”<Cite id="hinton2015" />. The claim can be checked directly, by
        computing the gradient of each part of the loss at several temperatures.
      </p>
      {data ? (
        <Predict
          id="distill-squared-size"
          question="Leave the factor out. Compared with temperature 1, how much shorter is the gradient of the teacher loss over the student’s weights at temperature 4?"
          answer={{
            kind: 'choice',
            options: ['About 16 times shorter, as 1/T² says', 'About 4 times shorter, as 1/T alone would give', 'Less than 3 times shorter'],
            correct: (rows => {
              const at = (t: number) => rows.find(r => r.temperature === t)!.the_same_without_the_factor_of_temperature_squared;
              const shorter = at(1) / at(4);
              return shorter > 8 ? 0 : shorter >= 3 ? 1 : 2;
            })(Object.values(data.gradients)[0].by_temperature),
          }}
        >
          <p>
            {(rows => {
              const at = (t: number) => rows.find(r => r.temperature === t)!;
              return <>Without the factor the gradient at temperature 4 is {f2(at(1).the_same_without_the_factor_of_temperature_squared / at(4).the_same_without_the_factor_of_temperature_squared)} times shorter than at temperature 1. With it, the two lengths are {f3(at(1).gradient_of_the_teacher_loss)} and {f3(at(4).gradient_of_the_teacher_loss)}.</>;
            })(Object.values(data.gradients)[0].by_temperature)} A rule of 1/T² would have made it 16 times shorter. The experiment below
            measures more temperatures, and then asks the paper where its rule holds.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<DistillationResult>
        command={RUN}
        result="distillation.json"
        what={<>The length of the gradient of each part of the loss over all the student’s weights, on one batch of {data ? Object.values(data.gradients)[0].conversations ?? '' : ''} training conversations, in 32 bits. The cosine says whether the two parts pull the weights the same way: 1 is the same direction, 0 is unrelated.</>}
        hold
      >
        {d => (
          <>
            <GradientsByTemperature
              pairs={Object.entries(d.gradients).map(([name, g]) => {
                const [student, teacher] = name.split(' under ');
                return {
                  student: student[0].toUpperCase() + student.slice(1),
                  teacher,
                  labelLoss: g.label_loss,
                  labelGradient: g.gradient_of_the_label_loss,
                  temperatures: g.by_temperature.map(r => ({
                    temperature: r.temperature, teacherLoss: r.teacher_loss, withTheFactor: r.gradient_of_the_teacher_loss,
                    withoutTheFactor: r.the_same_without_the_factor_of_temperature_squared, cosine: r.cosine_with_the_gradient_of_the_label_loss,
                  })),
                };
              })}
            />
            {Object.entries(d.gradients).map(([name, g]) => {
              const mix = g.by_temperature.find(r => r.gradient_of_the_default_mix !== undefined);
              return mix && (
                <p key={name}>
                  For {name}, with the default weight of {g.alpha} on the labels and temperature {mix.temperature}, the
                  gradient of the whole loss is {f3(mix.gradient_of_the_default_mix!)} long, and the
                  trainer clips at {g.clip}{mix.gradient_of_the_default_mix! > g.clip ? ', so this batch’s gradient is scaled down before the update' : ', so this batch’s gradient is not clipped'}.
                </p>
              );
            })}
            {(() => {
              const [trained, fresh] = Object.values(d.gradients);
              const bare = (g: Gradients, t: number) => g.by_temperature.find(r => r.temperature === t)?.the_same_without_the_factor_of_temperature_squared;
              const shorter = (g: Gradients, t: number) => bare(g, 1)! / bare(g, t)!;
              const others = trained.by_temperature.filter(r => r.temperature !== 1 && bare(trained, 1));
              if (!others.length) return null;
              const follows = others.every(r => Math.abs(shorter(trained, r.temperature) / r.temperature ** 2 - 1) < 0.25);
              const last = trained.by_temperature.find(r => r.temperature === 4) ?? others[others.length - 1];
              const divergence = trained.by_temperature.map(r => ({ t: r.temperature, v: r.teacher_loss / r.temperature ** 2 }));
              const peak = divergence.reduce((a, b) => (b.v > a.v ? b : a));
              if (follows) {
                return <p>For the released pair the gradient without the factor is {listing(others.map(r => f2(shorter(trained, r.temperature))))} times shorter at temperatures {listing(others.map(r => String(r.temperature)))} than at 1, close to the {listing(others.map(r => String(r.temperature ** 2)))} that 1/T² gives. With the factor the teacher’s part of the gradient stays near one length, as the paper says.</p>;
              }
              const row = (g: Gradients, t: number) => g.by_temperature.find(r => r.temperature === t);
              const highest = trained.by_temperature[trained.by_temperature.length - 1];
              // from the last temperature but one to the last, where the paper's condition is closest to holding
              const below = trained.by_temperature[trained.by_temperature.length - 2];
              const topStep = highest.temperature > last.temperature && below ? { from: below.temperature, to: highest.temperature, shorter: bare(trained, below.temperature)! / bare(trained, highest.temperature)!, rule: (highest.temperature / below.temperature) ** 2 } : null;
              const share = (g: Gradients, t: number) => row(g, t)!.gradient_of_the_teacher_loss / g.gradient_of_the_label_loss;
              const scores = (t: number) => row(trained, t)?.at_the_scores_without_the_factor;
              const variation = (t: number) => row(trained, t)?.total_variation_between_the_softened_distributions;
              const batches = [trained, d.gradients_on_a_second_batch, d.gradients_on_both_batches_together].filter((g): g is Gradients => !!g);
              const cosines = (t: number) => batches.map(g => row(g, t)?.cosine_with_the_gradient_of_the_label_loss).filter((v): v is number => v !== undefined);
              const oneSign = (v: number[]) => v.every(c => c > 0) || v.every(c => c < 0);
              const compared = [1, d.defaults.temperature, last.temperature].filter((t, i, all) => all.indexOf(t) === i && cosines(t).length === batches.length);
              return (
                <>
                  <p>
                    Between temperatures 1 and {last.temperature} the rule does not describe these
                    gradients. For the released pair, the gradient without the factor
                    is {listing(others.map(r => f2(shorter(trained, r.temperature))))} times
                    shorter at temperatures {listing(others.map(r => String(r.temperature)))} than at 1,
                    where 1/T² gives {listing(others.map(r => String(r.temperature ** 2)))}.
                    {topStep
                      ? Math.abs(topStep.shorter / topStep.rule - 1) < 0.25
                        ? <> Higher up it does: from temperature {topStep.from} to {topStep.to} the gradient shortens {f2(topStep.shorter)} times, where the rule gives {topStep.rule}.</>
                        : <> From temperature {topStep.from} to {topStep.to} it shortens {f2(topStep.shorter)} times, where the rule gives {topStep.rule}.</>
                      : null}
                    {' '}So with the factor in place the teacher’s part does not stay level. It
                    is {listing(trained.by_temperature.map(r => f2(share(trained, r.temperature))))} times as long as the
                    label loss’s gradient at temperatures {listing(trained.by_temperature.map(r => String(r.temperature)))}.
                    {fresh && bare(fresh, 1) && bare(fresh, last.temperature)
                      ? <> The small student at its random start departs from the rule the other way: without the factor its gradient is {f1(shorter(fresh, last.temperature))} times shorter at temperature {last.temperature} than at 1, so with the factor its teacher’s part {share(fresh, last.temperature) < share(fresh, 1) ? 'shrinks' : 'grows'}, from {f2(share(fresh, 1))} times the label loss’s gradient to {f2(share(fresh, last.temperature))}.</>
                      : null}
                  </p>
                  {scores(1) && scores(last.temperature) && (
                    <p>
                      A length over all the weights is one way to size a gradient, and the paper’s
                      sentence is about the soft targets, which act at the student’s scores. There the
                      gradient has a closed form. On one score it is
                      exactly <Tex>{String.raw`(q_i - p_i)/T`}</Tex>, the difference between the two
                      softened probabilities of that token divided by the temperature, and by the number
                      of graded positions. Sized on this batch without the factor, it
                      is {f1(scores(1)!.length / scores(last.temperature)!.length)} times shorter at
                      temperature {last.temperature} than at 1 by its Euclidean length
                      and {f1(scores(1)!.sum_of_absolute_values / scores(last.temperature)!.sum_of_absolute_values)} times
                      by the sum of its absolute values, against {f2(shorter(trained, last.temperature))} over
                      the weights and {last.temperature ** 2} by the rule. The three sizes disagree
                      with one another, and none of them follows 1/T² in this range. How the
                      contributions of {n(trained.graded_tokens ?? d.precision.graded_tokens)} positions
                      add up in the weights is a further question, which this lesson measures and does
                      not derive.
                    </p>
                  )}
                  <p>
                    The closed form shows where a rule of 1/T² can come from. One factor of 1/T is in
                    it at any temperature. A second appears in the paper’s next section, as an
                    approximation that holds “if the temperature is high compared with the magnitude
                    of the logits”<Cite id="hinton2015" />: a softened probability is then a
                    straight-line function of its score, and the difference between the two
                    distributions shrinks as 1/T as well. With each model’s scores also averaging zero,
                    the paper arrives at a gradient of the difference between the two scores divided
                    by NT², for N classes. The student’s
                    scores on this batch reach {f1(d.precision.largest_student_score)} in size, and
                    temperatures of 1 to 4 are not high beside that.
                    {peak.t !== 1
                      ? <> In this range softening does not simply bring the two models together: the divergence before the factor, which is the teacher loss of the last chart divided by T², is {f3(divergence[0].v)} at temperature {divergence[0].t} and {f3(peak.v)} at {peak.t}{variation(1) !== undefined && variation(last.temperature) !== undefined ? <>, and the share of probability the two distributions place differently, averaged over positions, goes from {pct(variation(1)!, 1)} at temperature 1 to {pct(variation(last.temperature)!, 1)} at {last.temperature}</> : null}.</>
                      : null}
                    {' '}For this trainer the consequence is practical. Between temperatures 1 and {last.temperature} the
                    temperature is also a dial on how much of the gradient is the teacher’s, so changing
                    it changes more than one thing at once.
                  </p>
                  {batches.length === 3 && (
                    <p>
                      How much of these charts is this one batch? The same measurement was made on the
                      next {batches[1].conversations ?? ''} conversations of the training file and on
                      all {batches[2].conversations ?? ''} together. Without the factor, the gradient
                      is {listing(batches.map(g => f2(shorter(g, last.temperature))))} times shorter at
                      temperature {last.temperature} than at 1 on the three, so the verdict on the rule
                      does not hang on the batch. The lengths do. The label loss’s gradient
                      is {listing(batches.map(g => f2(g.gradient_of_the_label_loss)))} long
                      {batches[2].gradient_of_the_label_loss < Math.min(batches[0].gradient_of_the_label_loss, batches[1].gradient_of_the_label_loss)
                        ? <>: shorter on both batches together than on either, which is what averaging gradients that mostly do not point the same way does. For this trained pair much of a batch’s gradient is the batch.</>
                        : <>.</>}
                      {' '}The cosine between the two parts of the loss
                      is {listing(compared.map(t => `${cosines(t).map(c => signed(c, 2)).join(', ')} at temperature ${t}`))}.
                      {compared.some(t => !oneSign(cosines(t)))
                        ? <> At temperature{compared.filter(t => !oneSign(cosines(t))).length > 1 ? 's' : ''} {listing(compared.filter(t => !oneSign(cosines(t))).map(String))} its sign changes with the rows measured, so there the chart’s cosine says only that the two parts are close to unrelated.</>
                        : null}
                      {compared.some(t => oneSign(cosines(t)))
                        ? <> At temperature{compared.filter(t => oneSign(cosines(t))).length > 1 ? 's' : ''} {listing(compared.filter(t => oneSign(cosines(t))).map(String))} it keeps its sign on all three.</>
                        : null}
                    </p>
                  )}
                </>
              );
            })()}
            <p>
              One more thing decides what these lengths mean. Lesson 7 found that the size of an
              Adam step does not follow the size of the gradient<Cite id="kingma2015" />. Doubling
              the whole loss changes almost nothing about the update. What the factor and the
              weight <Tex>{String.raw`\alpha`}</Tex> control is the ratio between the two parts,
              that is, which of them decides the direction.
            </p>
          </>
        )}
      </Experiment>

      <h2 id="defaults">Who teaches whom</h2>
      <Code
        source={trainerSource}
        file="trainer/train_distillation.py"
        show={[
          { from: 'parser.add_argument("--epochs"', lines: 3 },
          { from: "parser.add_argument('--student_hidden_size'", lines: 11 },
        ]}
        notes={[
          { at: 'parser.add_argument("--learning_rate"', text: 'A lower rate than lesson 8’s fine-tuning uses. The student is expected to be a finished model already.' },
          { at: "parser.add_argument('--teacher_use_moe'", text: 'The default teacher is the mixture-of-experts model of lesson 5, with the same width and depth as the student.' },
          { at: "parser.add_argument('--from_student_weight'", text: 'The student starts from the fine-tuned chat model, not from random weights and not from the pretrained ones.' },
          { at: "parser.add_argument('--from_teacher_weight'", text: 'The same name as the student’s. With the MoE switch on, it resolves to the MoE file: full_sft_768_moe.pth.' },
          { at: "parser.add_argument('--alpha'", text: 'Half the loss from the labels, half from the teacher.' },
          { at: "parser.add_argument('--temperature'", text: 'A mild softening. The paper reports runs at temperatures from 1 to 20, on digit images and on speech.' },
        ]}
      />
      {data ? (
        <p>
          As it ships, then, the trainer teaches the dense chat model
          of {millions(data.models.dense.weights)} weights from the MoE chat model
          of {millions(data.models.moe.weights)}. The MoE model routes each token through one of four
          feed-forward experts, so it uses about as many weights per token as the dense one. Both
          were fine-tuned on the same kind of conversations. A teacher can only pass on what it has
          and the student lacks, so the first thing to measure is whether this teacher is ahead of
          this student at all.
        </p>
      ) : <NeedsResult command={RUN} />}
      {data ? (
        <TeacherAndStudent
          title="Teacher and student, as the trainer ships them"
          teacher={{
            name: 'The MoE chat model', blocks: trainerDefault('teacher_num_layers'), width: trainerDefault('teacher_hidden_size'), weights: data.models.moe.weights,
            file: `loaded from ${weightFile(data.defaults.teacher, trainerDefault('teacher_hidden_size'), data.defaults.teacher_is_moe)}`,
          }}
          student={{
            name: 'The dense chat model', blocks: trainerDefault('student_num_layers'), width: trainerDefault('student_hidden_size'), weights: data.models.dense.weights,
            file: `starts from ${weightFile(data.defaults.student, trainerDefault('student_hidden_size'), data.defaults.student_is_moe)}`,
          }}
        />
      ) : null}
      <Experiment<DistillationResult>
        command={RUN}
        result="distillation.json"
        what={<>The two released models on the same conversations, rendered identically and cut at {data ? data.data.window : ''} tokens. Losses are per conversation, and the difference is taken conversation by conversation, with its standard error. The distance is the divergence of the student’s distribution from the teacher’s at temperature 1, in nats per graded token.</>}
      >
        {d => {
          const sets = (Object.keys(d.released_pair) as SetName[]);
          return (
            <>
              <ReleasedPair
                sets={sets.map(s => {
                  const r = d.released_pair[s]!;
                  return {
                    name: SET_NAMES[s], studentLoss: r.student_loss, teacherLoss: r.teacher_loss, teacherMinusStudent: r.teacher_minus_student,
                    error: r.teacher_minus_student_standard_error, sameTopToken: r.agreement_with_the_teacher, distance: r.distance_from_the_teacher,
                  };
                })}
              />
              <p>{sets.map(s => SET_SOURCES[s]).join(' ')}</p>
              <p>
                {sets.map(s => {
                  const r = d.released_pair[s]!, gap = { mean: r.teacher_minus_student, se: r.teacher_minus_student_standard_error };
                  return <span key={s}>On the {s === 'medical_questions' ? 'medical questions' : 'held-back conversations'} the teacher’s loss is {!apart(gap) ? 'not distinguishable from the student’s' : gap.mean < 0 ? `lower than the student’s by ${f3(-gap.mean)}, ${pct(-gap.mean / r.student_loss, 1)} of the student’s loss` : `higher than the student’s by ${f3(gap.mean)}`}. </span>;
                })}
                {sets.every(s => d.released_pair[s]!.teacher_minus_student < 0 && apart({ mean: d.released_pair[s]!.teacher_minus_student, se: d.released_pair[s]!.teacher_minus_student_standard_error }))
                  ? <>So this teacher is ahead of this student, and by little. As far as the labels go, that lead is what the default run has to pass on. The second and third charts say how differently the two models spread their probability, which is what the teacher loss works on.</>
                  : null}
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="small">A small student, taught three ways</h2>
      {data ? (
        <p>
          The method was made for a different situation: a student much smaller than its teacher.
          The trainer can build one. With two options it makes a student
          of {data.models.small.layers} blocks and width {data.models.small.hidden_size}, {millions(data.models.small.weights)} weights
          against the dense model’s {millions(data.models.dense.weights)}, and with a third it starts
          that student from random weights. The teacher for these runs is the released dense model.
          Each run reads the same {n(data.data.training)} conversations once, in the same order,
          from the same starting weights. Only the loss differs: the labels alone, labels and
          teacher in equal parts, or the teacher alone. A student that starts from nothing cannot
          use the trainer’s default rate, so these runs use {data.models.small.learning_rate}, which
          is not a default of this trainer. {n(data.data.held_out)} conversations were held back
          from all of them, though the teacher may have trained on those.
          {data.data.held_out_left_out_for_a_question_the_training_file_asks ? <> The file repeats questions: {n(data.data.held_out_left_out_for_a_question_the_training_file_asks)} of
            the held-back conversations ask at one of their turns, word for word and with the same turns before it, what a training conversation asks, and are left out of the scoring.</> : null}
          {data.data.held_out_left_out_for_no_graded_token_in_the_window ? <> Another {n(data.data.held_out_left_out_for_no_graded_token_in_the_window)} are
            left out because their first reply starts beyond the window of {data.data.window} tokens, which leaves nothing to grade. That leaves {n(data.data.held_out_conversations_scored)}.</> : null}
        </p>
      ) : <NeedsResult command={RUN} />}
      {data ? (
        <TeacherAndStudent
          title="Teacher and student in the small runs"
          teacher={{
            name: 'The dense chat model', blocks: trainerDefault('teacher_num_layers'), width: trainerDefault('teacher_hidden_size'), weights: data.models.dense.weights,
            file: `loaded from ${weightFile(data.defaults.teacher, trainerDefault('teacher_hidden_size'), false)}`,
          }}
          student={{ name: 'The small student', blocks: data.models.small.layers, width: data.models.small.hidden_size, weights: data.models.small.weights, file: 'starts from random weights' }}
        />
      ) : null}
      {data && arm(data, 1) && arm(data, 0.5) && arm(data, 0) ? (
        <Predict
          id="distill-arms"
          question="After one epoch, which small student has the lowest loss on the labels of the held-back conversations?"
          answer={{
            kind: 'choice',
            options: ['The one trained on the labels alone', 'The one trained on labels and teacher, half each', 'The one trained on the teacher alone, with no loss on the labels'],
            correct: (losses => losses.indexOf(Math.min(...losses)))([1, 0.5, 0].map(a => end(arm(data, a)!).student_loss)),
          }}
        >
          <p>
            The three losses are {[1, 0.5, 0].map(a => f3(end(arm(data, a)!).student_loss)).join(', ')}, in
            the order of the options. The chart below follows them over the run, and the one after it compares them conversation by conversation.
          </p>
        </Predict>
      ) : null}
      {data && data.small_runs.length ? (
        <RunLines
          title="A small student, three losses"
          measures={[
            { value: 'loss', label: 'loss on the labels' },
            { value: 'distance', label: 'distance from the teacher' },
            { value: 'agreement', label: 'agreement with the teacher' },
          ]}
          note="on held-back conversations"
          format={v => v.toFixed(3)}
          axis={name => `${name}, on held-back conversations`}
          runs={mainArms(data).map(r => ({
            label: label(r, data),
            tone: tone(r),
            points: r.snapshots.map(s => ({
              step: s.step,
              values: {
                loss: { value: s.held_out_conversations!.student_loss, error: s.held_out_conversations!.student_loss_standard_error },
                distance: { value: s.held_out_conversations!.distance_from_the_teacher, error: s.held_out_conversations!.distance_from_the_teacher_standard_error },
                agreement: { value: s.held_out_conversations!.agreement_with_the_teacher },
              },
            })),
          }))}
        />
      ) : <NeedsResult command={RUN} />}
      <Experiment<DistillationResult>
        command={RUN}
        result="distillation.json"
        what={<>Each small student’s last saved weights on the {data ? n(data.data.held_out_conversations_scored) : ''} held-back conversations. The loss on the labels is per conversation with its standard error. The teacher is the released dense model, whose own loss on these conversations is printed beside the first heading.</>}
        hold
      >
        {d => {
          const labels = arm(d, 1), mixed = arm(d, 0.5), teacher = arm(d, 0), second = d.small_runs.find(isRerun);
          const rows = [...mainArms(d), ...d.small_runs.filter(r => r.temperature !== d.defaults.temperature)];
          const against = (r: SmallRun | undefined) => (r && labels ? paired(r.held_out_loss_by_conversation, labels.held_out_loss_by_conversation) : null);
          const gapMixed = against(mixed), gapTeacher = against(teacher);
          const temperatures = d.small_runs.filter(r => r.alpha === 0.5 && !isRerun(r)).sort((a, b) => a.temperature - b.temperature);
          return (
            <>
              {labels ? (
                <SmallStudentsAtTheEnd
                  teacherLoss={end(labels).teacher_loss}
                  students={rows.map(r => ({
                    name: rowName(r, d),
                    tone: rowTone(r),
                    loss: end(r).student_loss,
                    lossError: end(r).student_loss_standard_error,
                    againstTheLabelsAlone: r === labels ? null : paired(r.held_out_loss_by_conversation, labels.held_out_loss_by_conversation),
                    distance: end(r).distance_from_the_teacher,
                    sameTopToken: end(r).agreement_with_the_teacher,
                  }))}
                />
              ) : <NeedsResult command={RUN} />}
              {gapMixed && gapTeacher && (
                <p>
                  Conversation by conversation, against the student trained on the labels alone: the
                  student with labels and teacher differs by {signed(gapMixed.mean)} ± {f3(gapMixed.se)} in
                  its loss on the labels, and the student with the teacher alone
                  by {signed(gapTeacher.mean)} ± {f3(gapTeacher.se)}. A negative number is a lower loss.
                </p>
              )}
              {gapMixed && gapTeacher && labels && mixed && teacher && apart(gapMixed) && gapMixed.mean < 0 && (
                <p>
                  So the answer to the question this lesson opened with is yes, in these runs,
                  after {n(labels.snapshots[labels.snapshots.length - 1].step)} steps, and by a small
                  margin. Shown the teacher’s distribution beside the labels, the small
                  student ends {f3(-gapMixed.mean)} lower on the labels. That
                  is {Math.round(-gapMixed.mean / gapMixed.se)} standard errors{d.rerun ? <>, against a difference of {Math.abs(d.rerun.held_out_difference).toFixed(4)} ± {d.rerun.held_out_difference_standard_error.toFixed(4)} between the two runs of one command described below</> : null}.
                  It is also {pct(-gapMixed.mean / (end(labels).student_loss - end(labels).teacher_loss))} of
                  the distance from the labels-alone student to the teacher, whose loss is {f3(end(labels).teacher_loss)}.
                  {apart(gapTeacher) && gapTeacher.mean < 0
                    ? <> The student with no loss on the labels also ends lower on the labels than the one trained on nothing else, by {(-gapTeacher.mean / gapTeacher.se).toFixed(1)} standard errors on one seed, which is a sign more than a measurement.</>
                    : !apart(gapTeacher)
                      ? <> The student with no loss on the labels ends where the one trained on nothing else does, within the errors.</>
                      : <> The student with no loss on the labels ends higher on the labels than the one trained on them.</>}
                  {end(teacher).distance_from_the_teacher > end(mixed).distance_from_the_teacher
                    ? <> By the second chart’s distance it ends farther from the teacher than the mixed student does ({f3(end(teacher).distance_from_the_teacher)} against {f3(end(mixed).distance_from_the_teacher)}). That distance is taken at temperature 1, and both runs trained at {d.defaults.temperature}.{end(teacher).training_temperature === d.defaults.temperature && end(mixed).training_temperature === d.defaults.temperature
                      ? end(teacher).distance_at_the_training_temperature < end(mixed).distance_at_the_training_temperature
                        ? <> At {d.defaults.temperature}, where the teacher loss was computed, the order is the other way: {f3(end(teacher).distance_at_the_training_temperature)} for the student trained on the teacher alone and {f3(end(mixed).distance_at_the_training_temperature)} for the mixed one. The student trained on nothing but the teacher loss is the closer one where that loss was taken. The mixed student’s labels act at temperature 1, and it is the closer one there.</>
                        : <> At {d.defaults.temperature}, where the teacher loss was computed, the two distances are {f3(end(teacher).distance_at_the_training_temperature)} and {f3(end(mixed).distance_at_the_training_temperature)}.</>
                      : null} The paper’s remark on why labels help a small student is under Going deeper.</>
                    : null}
                </p>
              )}
              {labels && mixed && (() => {
                // None of these runs is near its end, so every difference is a difference at this step count.
                const path = (r: SmallRun) => r.snapshots.map(s => ({ step: s.step, loss: s.held_out_conversations!.student_loss }));
                const alone = path(labels), both = path(mixed);
                if (alone.length < 2) return null;
                const stillFalling = alone[alone.length - 2].loss - alone[alone.length - 1].loss;
                const ahead = both.find(p => p.loss < alone[alone.length - 1].loss);
                return (
                  <p>
                    These are differences at a step count, not at the end of training. No student is
                    near the teacher’s loss of {f3(end(labels).teacher_loss)}, and over its
                    last {n(alone[alone.length - 1].step - alone[alone.length - 2].step)} steps, at the
                    low end of the learning-rate schedule, the labels-alone student still fell
                    by {f3(stillFalling)}.
                    {ahead && ahead.step < alone[alone.length - 1].step
                      ? <> The mixed student was already below the labels-alone student’s final loss at step {n(ahead.step)} ({f3(ahead.loss)} against {f3(alone[alone.length - 1].loss)}), which puts the teacher’s worth at something over {n(alone[alone.length - 1].step - ahead.step)} steps of this run.</>
                      : null}
                  </p>
                );
              })()}
              {d.rerun && second && (
                <p>
                  The trainer fixes its random seed, so the second run of the mixed loss was the same
                  command from the same starting weights. It is not a copy of the first. Its logged
                  losses follow the first run’s line by line and differ from them by up
                  to {f3(d.rerun.largest_difference_in_a_logged_loss)} in the total{d.rerun.largest_difference_in_a_logged_part !== undefined ? <> and {f3(d.rerun.largest_difference_in_a_logged_part)} in one of its two parts</> : null} over {n(d.rerun.logged_lines_compared)} lines
                  {d.rerun.logged_lines_equal_in_every_column === 0 ? ', none of which is the same in every column' : ''}
                  {(w => (w.length === 2 && w[0].replies.some((r, i) => r.text !== w[1].replies[i].text) ? ', and the two students write different completions in the last section' : ''))(d.writers.filter(w => w.name === mixed?.name || w.name === second.name))}.
                  {d.rerun.share_of_weights_that_differ !== undefined && d.rerun.mean_difference_of_a_weight !== undefined && d.rerun.mean_size_of_a_weight !== undefined
                    ? <> The two runs end on different weights: {pct(d.rerun.share_of_weights_that_differ, 1)} of them differ in 32 bits, by {f3(d.rerun.mean_difference_of_a_weight / d.rerun.mean_size_of_a_weight)} of the mean size of a weight on average.</>
                    : null}
                  {' '}Lesson 12 meets trainers whose second run repeats the first to the last bit. This
                  one does not. The data are not the reason: the trainer’s loader, built twice with
                  its seed, yields the same batches, token for token (the first 120 were compared). So the difference arises in the
                  computation. Where in it was not traced for this trainer. Lesson 11 finds a likely place
                  for its own: on this card gradients through PyTorch’s fused attention function
                  do not repeat in 16 bits, and this trainer calls the model the same way, with no
                  padding mask. On the
                  held-back conversations the two runs differ
                  by {signed(d.rerun.held_out_difference, 4)} ± {d.rerun.held_out_difference_standard_error.toFixed(4)},
                  an error over the conversations and not over runs. That is what one repeat of a command
                  changed. How widely repeats vary, and what another random start would change, was not
                  measured.
                </p>
              )}
              {temperatures.length > 1 && labels && (
                <p>
                  The temperature, with the mix held at half each: {temperatures.map(r => {
                    const gap = paired(r.held_out_loss_by_conversation, labels.held_out_loss_by_conversation);
                    return `at ${r.temperature}, ${signed(gap.mean)} ± ${f3(gap.se)} against the labels alone`;
                  }).join('; ')}.
                </p>
              )}
              {temperatures.length > 2 && labels && (() => {
                const gaps = temperatures.map(r => paired(r.held_out_loss_by_conversation, labels.held_out_loss_by_conversation));
                const rising = gaps.every((g, i) => i === 0 || g.mean > gaps[i - 1].mean + 2 * Math.hypot(g.se, gaps[i - 1].se));
                const top = gaps[gaps.length - 1], hot = temperatures[temperatures.length - 1], cool = temperatures[0];
                if (!rising) return null;
                // each student's own last weights at its own temperature: how long the teacher's part of the gradient is beside the labels', and where it points
                const pull = temperatures.map(r => {
                  const g = r.snapshots[r.snapshots.length - 1].gradients, at = g?.by_temperature.find(x => x.temperature === r.temperature);
                  return g && at ? { length: at.gradient_of_the_teacher_loss / g.gradient_of_the_label_loss, cosine: at.cosine_with_the_gradient_of_the_label_loss } : null;
                });
                const pulls = pull.filter((p): p is { length: number; cosine: number } => !!p);
                const soft = d.soft_targets_of_the_dense_model;
                const outside = (t: number) => soft && Object.entries(soft.mean_share_outside_the_most_probable).find(([k]) => Number(k) === t)?.[1];
                // the hottest arm against the labels alone, save by save
                const behind = hot.snapshots.map((s, i) => s.held_out_conversations!.student_loss - (labels.snapshots[i]?.held_out_conversations?.student_loss ?? NaN)).filter(v => !Number.isNaN(v));
                const worse = apart(top) && top.mean > 0;
                return (
                  <p>
                    Of the {temperatures.length === 3 ? 'three' : temperatures.length} temperatures the lowest did best{worse ? <>, and at {hot.temperature} the student ended worse than with no teacher at all</> : null}.
                    {worse && behind.length > 2 && behind[behind.length - 1] < behind[0] / 2
                      ? <> That last gap was {signed(behind[0])} at step {n(hot.snapshots[0].step)} and is {signed(behind[behind.length - 1])} at the end, so “worse than no teacher” describes where this run stopped, on one seed.</>
                      : null}
                    {' '}The order runs against the case for raising the temperature made at the top of
                    this lesson, and four things bear on it.
                    {pulls.length === temperatures.length
                      ? <> First, the mix was held at half each, and the temperature still changes what the teacher’s half does. On each student’s own last weights, at its own temperature, the teacher’s part of the gradient is {listing(pulls.map(p => f2(p.length)))} times as long as the labels’ part at temperatures {listing(temperatures.map(r => String(r.temperature)))}, and its cosine with the labels’ part is {listing(pulls.map(p => f2(p.cosine)))}.{pulls.every((p, i) => i === 0 || p.cosine < pulls[i - 1].cosine) ? ' The higher the temperature, the less the teacher’s pull points where the labels’ does.' : ''}</>
                      : <> First, the mix was held at half each in name only: by the gradients measured above, the temperature also changes how much of the gradient is the teacher’s and where it points.</>}
                    {' '}Second, the paper expects a small student to be the hard case: “when the distilled model is
                    much too small to capture all of the knowledege in the cumbersome model, intermediate
                    temperatures work best which strongly suggests that ignoring the large negative
                    logits can be helpful” (the spelling is the paper’s)<Cite id="hinton2015" />. Its
                    intermediate range lay higher than anything that did well here, though: for a
                    very small student on digit images, “temperatures in the range 2.5 to 4 worked
                    significantly better than higher or lower temperatures”.
                    {cool.temperature < 2.5 && hot.temperature >= 2.5 && hot.temperature <= 4 ? <> Here {hot.temperature} was the worst of the temperatures tried and {cool.temperature} the best, so this result does not match the paper’s, and the remark on large negative logits explains at most why a high temperature can hurt.</> : null}
                    {outside(cool.temperature) !== undefined && outside(hot.temperature) !== undefined && soft
                      ? <> Third, over the positions measured in the first section, the teacher at temperature {hot.temperature} puts {pct(outside(hot.temperature)!)} of its probability outside its {soft.most_probable_tokens_counted} most probable tokens on average, against {pct(outside(cool.temperature)!)} at temperature {cool.temperature}. Most of such a target is the teacher’s ranking of thousands of unlikely tokens.</>
                      : null}
                    {' '}And the distance of the second chart is measured at temperature 1, so it favours the student
                    trained at 1 by construction. The loss on the labels does not.
                  </p>
                );
              })()}
            </>
          );
        }}
      </Experiment>

      <h2 id="default-run">The run the trainer makes by default</h2>
      <p>
        Back to the pair the trainer ships with: the dense chat model as student, the MoE chat model
        as teacher, at the default rate, mix and temperature. The run here is one epoch over the
        same training conversations
        {data ? <>, {n(data.data.steps)} steps. Left to its defaults the trainer makes {data.defaults.epochs} epochs over the whole file of {n(data.data.conversations_in_the_file)} conversations, {n(data.defaults.epochs * Math.ceil(data.data.conversations_in_the_file / data.defaults.batch_size))} steps, so this run is {pct(data.data.steps / (data.defaults.epochs * Math.ceil(data.data.conversations_in_the_file / data.defaults.batch_size)), 1)} of that in length, with the learning rate decaying over the short run</> : null}.
        The measurement is made on the 32-bit weights the trainer keeps for resuming, and the
        16-bit file it saves is scored beside them.
      </p>
      <Experiment<DistillationResult>
        command={RUN}
        result="distillation.json"
        what={<>The dense model before and after the default run, scored against the MoE teacher on the same conversations. Changes are per conversation, with standard errors.</>}
      >
        {d => {
          const run = d.default_run, exact = run?.from_the_trainer_s_own_weights;
          if (!run || !exact) return <NeedsResult command={RUN} />;
          const sets = Object.keys(exact) as SetName[];
          return (
            <>
              <DefaultRunChanges
                sets={sets.map(s => {
                  const after = exact[s]!, before = d.released_pair[s]!;
                  return {
                    name: SET_NAMES[s], lossBefore: before.student_loss, lossChange: after.student_loss_change ?? 0, lossChangeError: after.student_loss_change_standard_error ?? 0,
                    teacherMinusStudentBefore: before.teacher_minus_student, distanceBefore: before.distance_from_the_teacher,
                    distanceChange: after.distance_from_the_teacher_change ?? 0, distanceChangeError: after.distance_from_the_teacher_change_standard_error ?? 0,
                    sameTopTokenBefore: before.agreement_with_the_teacher, sameTopTokenAfter: after.agreement_with_the_teacher,
                  };
                })}
              />
              {(kept => (kept.length > 1 ? (
                <RunLines
                  title="The default run, at each step where its weights were saved"
                  measures={sets.map(s => ({ value: s, label: s === 'medical_questions' ? 'the medical questions' : 'the held-back conversations' }))}
                  plotted="Change in loss on the labels of"
                  note="against the dense model before the run, scored on the 16-bit file saved at that step"
                  start={Object.fromEntries(sets.map(s => [s, 0]))}
                  format={v => signed(v, 4)}
                  formatError={e => e.toFixed(4)}
                  axis={name => `change in loss on the labels of ${name}, against the dense model before the run`}
                  runs={[{
                    label: 'the dense model in the default run',
                    tone: 'ramp4',
                    points: kept.map(p => ({
                      step: p.step,
                      values: Object.fromEntries(sets.map(s => [s, { value: p[s]!.student_loss_change!, error: p[s]!.student_loss_change_standard_error }])) as Record<SetName, { value: number; error?: number }>,
                    })),
                  }]}
                />
              ) : null))(run.snapshots.filter(p => sets.every(s => p[s]?.student_loss_change !== undefined)))}
              {run.mean_move_of_a_weight !== undefined && run.median_size_of_a_weight !== undefined && (
                <p>
                  Over the run the mean move of a weight is {sci(run.mean_move_of_a_weight)}, against a
                  median weight of {f3(run.median_size_of_a_weight)} in size.
                  In the 16-bit file the trainer saves, {pct(run.share_of_stored_values_unchanged, 1)} of
                  the stored values are exactly what they were before the run.
                  {(saved => (saved?.student_loss_change !== undefined && exact.held_out_conversations?.student_loss_change !== undefined
                    ? <> Scored the same way, that file’s loss on the held-back conversations changed by {signed(saved.student_loss_change, 4)}, and the 32-bit weights’ by {signed(exact.held_out_conversations.student_loss_change, 4)}{Math.abs(saved.student_loss_change - exact.held_out_conversations.student_loss_change) < 0.001 ? ': at this rate the rounding of the saved file does not change the result, unlike in lesson 11' : ''}.</>
                    : null))(run.snapshots[run.snapshots.length - 1]?.held_out_conversations)}
                </p>
              )}
              {(() => {
                const rows = sets.map(s => ({ s, after: exact[s]!, before: d.released_pair[s]! })).filter(r => r.after.student_loss_change !== undefined && r.after.distance_from_the_teacher_change !== undefined);
                if (rows.length !== sets.length) return null;
                const name = (s: SetName) => (s === 'medical_questions' ? 'the medical questions' : 'the held-back conversations');
                const loss = (r: typeof rows[number]) => ({ mean: r.after.student_loss_change!, se: r.after.student_loss_change_standard_error ?? 0 });
                const closer = rows.every(r => r.after.distance_from_the_teacher_change! < 0 && apart({ mean: r.after.distance_from_the_teacher_change!, se: r.after.distance_from_the_teacher_change_standard_error ?? 0 }));
                const gained = rows.filter(r => apart(loss(r)) && loss(r).mean < 0);
                const path = rows.map(r => ({ r, losses: run.snapshots.map(p => p[r.s]?.student_loss).filter((v): v is number => v !== undefined) }));
                const dipped = run.snapshots.length > 2 && path.every(p => p.losses.length === run.snapshots.length && p.losses[0] > p.r.before.student_loss && p.losses[p.losses.length - 1] < p.losses[0]);
                return (
                  <p>
                    {closer
                      ? <>The student moved towards its teacher: the distance between them fell by {listing(rows.map(r => `${pct(-r.after.distance_from_the_teacher_change! / r.before.distance_from_the_teacher)} on ${name(r.s)}`))}.</>
                      : <>The distance between student and teacher did not fall on every text.</>}
                    {gained.length === 0
                      ? <> Its loss on the labels did not fall.{rows.map(r => (
                        <span key={r.s}> On {name(r.s)} the change is {signed(loss(r).mean)} ± {f3(loss(r).se)}, where the teacher’s lead was {f3(-r.before.teacher_minus_student)}.</span>
                      ))}</>
                      : <> Its loss on the labels fell on {listing(gained.map(r => `${name(r.s)} (${signed(loss(r).mean)} ± ${f3(loss(r).se)})`))}.</>}
                    {dipped
                      ? <> The saved snapshots show the path. At step {n(run.snapshots[0].step)} the loss on the labels stood {listing(path.map(p => `${f3(p.losses[0] - p.r.before.student_loss)} above its start on ${name(p.r.s)}`))}, and it came down from there over the rest of the run.{path.length > 1 && path.every(p => p.losses[0] - p.r.before.student_loss > 0.5 * Math.max(...path.map(q => q.losses[0] - q.r.before.student_loss)))
                        ? <> The early rise is about as large on text the student is not known to have trained on as on text it probably has, so a fading memory of its training text does not explain it. Two things could: the teacher’s pull, or the restart of training with an empty optimizer at the full rate. This run cannot tell them apart. The same run with the weight of the labels at 1 would.</>
                        : null}</>
                      : null}
                    {closer && gained.length === 0
                      ? <> So these {n(d.data.steps)} steps brought the student’s distribution closer to the teacher’s and handed over none of the teacher’s lead on the labels. What the whole default run would do was not measured.</>
                      : null}
                  </p>
                );
              })()}
            </>
          );
        }}
      </Experiment>

      <h2 id="writes">What each one writes</h2>
      <Experiment<DistillationResult>
        command={RUN}
        result="distillation.json"
        what={<>Each set of weights completes the same questions through the chat template, taking the most probable token at every step, for at most {data ? data.new_tokens : ''} tokens. One completion shows what a model can write and says nothing about how often it is right.</>}
      >
        {d => (
          <div className="replies">
            {d.questions.map((question, i) => (
              <div className="replies__group" key={question.text}>
                <h4>{question.text}{question.english && <> ({question.english})</>}</h4>
                {d.writers.map(w => (
                  <p key={w.name}>
                    <span className="replies__cut">{WRITERS[w.name] ?? w.name}: </span>{w.replies[i].text.replace(/\n/g, ' ↵ ') || '(nothing)'}{!w.replies[i].ended && <span className="replies__cut"> (cut here)</span>}
                    {englishFor(w.replies[i].text) && <span className="unit__english">{englishFor(w.replies[i].text)}</span>}
                  </p>
                ))}
              </div>
            ))}
          </div>
        )}
      </Experiment>

      <Deeper title="Two meanings of distillation, and what the paper weighted differently">
        <p>
          The repository’s README separates two things that go by this name. What this trainer does
          it calls white-box distillation: the student sees the teacher’s whole distribution, which
          needs the teacher’s weights. The other it calls black-box: a stronger model writes answers,
          and the student is fine-tuned on that text with the ordinary label loss. By that
          description lesson 8 was already distillation in part: the README says the fine-tuning
          data has “a considerable portion of this approach mixed in”, answers written by much
          larger models. Only the white-box kind needs a loss of its own.
        </p>
        <p>
          On the mix, the paper says two things. As a general finding, “the best results were
          generally obtained by using a condiderably lower weight on the second objective
          function”, the one with the labels (the spelling is the paper’s)<Cite id="hinton2015" />.
          In its speech recognition experiment it “used a relative weight of 0.5 on the
          cross-entropy for the hard targets”. The paper does not say what that weight is relative
          to. If the two weights are 0.5 each it is this trainer’s default, and if it is 0.5 beside
          a soft term weighted 1 it is a third of the loss. It also gives the
          reason to keep the labels at all: “the small model cannot exactly match the soft targets
          and erring in the direction of the correct answer turns out to be helpful”.
        </p>
        <p>
          The best-known distilled language model added a third term. DistilBERT was trained with “a
          triple loss combining language modeling, distillation and cosine-distance losses”. The
          last of the three, in the paper’s words, “will tend to align the directions of the student
          and teacher hidden states vectors”. The result is a model 40% smaller “while retaining 97%
          of its language understanding capabilities”<Cite id="sanh2019" />. This trainer compares
          outputs only. Nothing inside
          the two models is matched, which is what lets a dense student learn from an MoE teacher
          whose layers are built differently.
        </p>
      </Deeper>

      <h2 id="check">Check yourself</h2>
      <Check question="The teacher loss is a divergence, the label loss a cross-entropy. In what sense are they the same kind of loss?">
        <p>
          The divergence from the teacher is the cross-entropy of the student against the teacher’s
          distribution, minus the teacher’s entropy, and that entropy does not depend on the student.
          So both parts push the student’s log-probabilities up, weighted by a target. For the label
          loss the target puts all its weight on one token. For the teacher loss it spreads the
          weight as the teacher does.
        </p>
      </Check>
      <Check question="Why is the teacher loss multiplied by the temperature squared?">
        <p>
          Because, by the paper’s argument, its gradient shrinks by that factor as the temperature
          rises: once because the scores are divided by the temperature before the softmax, which
          holds exactly, and once because softened distributions differ by less, which holds when
          the temperature is high compared with the scores. The factor is meant to let the
          temperature and the mix be chosen separately. On the batches measured in this lesson the
          second part does not hold between temperatures 1 and 4. What the factor then does to the
          teacher’s share depends on the student: for the released pair the teacher’s part of the
          gradient grows as the temperature rises from 1 to 4, and for a small student at its
          random start it is smaller at 4 than at 1.
        </p>
      </Check>
      <Check question="With alpha set to 1 the teacher is ignored. Is that run then the same as lesson 8’s fine-tuning?">
        <p>
          In its loss, yes: the cross-entropy on the labels over the assistant’s turns. The trainer
          still loads the teacher and runs it on every batch, so the run costs a teacher’s forward
          pass for nothing. It also differs from lesson 8’s defaults in its window, batch size and
          learning rate.
        </p>
      </Check>
      <Check question="The student’s scores are compared with the teacher’s only at graded positions. What does that leave out?">
        <p>
          Everything the teacher thinks about the user’s text, the system prompt and the markers
          that open a turn. The mask that keeps the label loss to the assistant’s turns is applied
          to the teacher loss as well, so the student is taught the teacher’s distribution only
          where a reply is being written, the marker that ends the reply included.
        </p>
      </Check>
      <Check question="Before spending a run on distillation, what is the one measurement worth making first?">
        <p>
          Whether the teacher is better than the student on text that matters, scored the same way
          on the same tokens. A teacher that is not ahead has nothing to add but its disagreements.
          The comparison is a forward pass of each model over a held-back set.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <Sources
        groups={[
          {
            title: 'The method',
            items: [
              { id: 'hinton2015', why: 'The paper this trainer follows: soft targets, the temperature, the factor of T squared and the mix with the label loss are all in its sections 1 and 2.' },
              { id: 'bucila2006', why: 'The earlier work the method builds on: a small model trained to reproduce the outputs of a large ensemble, on data the ensemble labelled.' },
              { id: 'sanh2019', why: 'Distillation applied to a pretrained language model, with a third loss that matches hidden states. A short paper, and the usual reference for what the method buys in size and speed.' },
            ],
          },
          {
            title: 'Reading the size of a gradient',
            items: [
              { id: 'kingma2015', why: 'Section 2 again: the size of an Adam step is roughly bounded by the learning rate and does not change when every gradient is rescaled, which is why the scale of a loss matters less than the ratio between its parts.' },
            ],
          },
        ]}
      />
    </>
  );
}
