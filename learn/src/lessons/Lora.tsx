import loraSource from '@repo/model/model_lora.py?raw';
import trainerSource from '@repo/trainer/train_lora.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { englishFor, type Scores, type SetName } from './LoraDemos';
import { RunLines, type RunLine } from './RunLines';
import './pretraining.css';

interface Run {
  name: string; kind: 'adapter' | 'every weight'; command: string; finished: boolean; seconds: number | null;
  adapter_weights_in_millions_as_logged: number | null;
  log: { steps: number[]; loss: number[]; learning_rate: number[] };
  snapshots: ({ step: number } & Scores)[];
  held_out_loss_by_conversation: number[];
  rank?: number; scaling?: number; trained_weights: number; adapter_file_bytes?: number | null; learning_rate: number;
}
interface Written { question: string; text: string; ended: boolean }
interface Writer extends Partial<Scores> {
  name: string; replies: Written[]; identity_file_loss: number; identity_file_change?: number;
  epochs?: number; rank?: number; keys_in_the_file?: number; file_bytes?: number;
}
interface Kept { directions_kept: number | null; loss: number; loss_per_token: number; change: number; change_standard_error: number }
interface LoraResult {
  data: {
    conversations_in_the_file: number; dropped_as_repeated_questions: number; training: number; held_out: number; window: number;
    held_out_scored: number; general_conversations: number; pretraining_texts: number; identity_conversations: number; questions_in_the_identity_file: string[];
  };
  defaults: { rank: number; epochs: number; batch_size: number; learning_rate: number; window: number; base: string; full_fine_tuning_learning_rate: number; full_fine_tuning_epochs: number; full_fine_tuning_window: number; full_fine_tuning_batch_size: number };
  adapted: {
    layers: string[]; kinds_of_linear_layer: { layer: string; shape: number[]; count: number; gets_an_adapter: boolean }[];
    model_weights: number; adapter_weights_at_the_default_rank: number;
    start: { largest_change_to_any_score: number; gradient: { A: number; B: number }; size_of_A: number; size_of_B: number; weight_decay_of_the_optimizer: number };
  };
  base: Record<keyof Scores, { loss: number; loss_standard_error: number; loss_per_token: number }>;
  base_held_out_loss_by_conversation: number[];
  runs: Run[];
  checks: {
    run: string; adapter_file_keys: number; adapter_file_bytes: number; whole_model_file_bytes: number; merged_file_bytes: number;
    loaded_adapter_against_the_kept_snapshot: number; loaded_adapter_against_the_trainer_s_own_weights: number | null; largest_score: number;
    loaded_adapter_against_the_base: number; load_without_apply_against_the_base: number; merged_against_the_loaded_adapter: number;
    held_out_loss: { base: number; base_with_adapter: number; merged: number };
    gradient_after_training: { A: number; B: number };
  };
  rerun_of_the_default_rank: {
    logged_lines_compared: number; largest_difference_in_a_logged_loss: number; held_out_difference: number;
    held_out_difference_standard_error: number; largest_held_out_difference_for_one_conversation: number;
  } | null;
  spectrum: {
    directions: number[];
    layers: { layer: string; shape: number[]; matrices: number; gets_an_adapter: boolean; relative_change: number; share_of_all_change: number; energy_in_top_directions: number[]; random_matrix_of_the_same_shape: number[] }[];
    adapters: { name: string; rank: number; energy_in_the_top_direction: number; relative_change: number; size_against_the_full_run: number; overlap_with_the_full_run: number; overlap_by_chance: number }[];
    share_of_all_change_in_adapted_layers: number;
    full_update_cut_to_its_top_directions: Kept[];
    full_update_in_the_adapted_layers_only: Omit<Kept, 'directions_kept'>;
  } | null;
  writers: Writer[];
  missing_runs: string[];
}

const RUN = 'uv run --python .venv python learn/lab/lora.py';
const { Cite, Sources } = makeReferences(pickReferences(['hu2022', 'li2018', 'aghajanyan2021', 'houlsby2019', 'kingma2015']));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const sci = (v: number) => (v === 0 ? '0' : v.toExponential(1));
const megabytes = (bytes: number) => `${(bytes / 1e6).toFixed(bytes < 1e7 ? 2 : 0)} MB`;
const listing = (items: string[]) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`);
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
/** The mean of a minus b over the same conversations, with its standard error. */
const paired = (a: number[], b: number[]) => {
  const d = a.map((v, i) => v - b[i]), m = mean(d);
  return { mean: m, se: Math.sqrt(d.reduce((s, v) => s + (v - m) ** 2, 0) / (d.length - 1) / d.length) };
};
const apart = (g: { mean: number; se: number }) => Math.abs(g.mean) > 2 * g.se;
const end = (r: Run) => r.snapshots[r.snapshots.length - 1];
const isRerun = (r: Run) => r.name.endsWith('_again');
const ranked = (d: LoraResult) => d.runs.filter(r => r.kind === 'adapter' && !isRerun(r)).sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0));
const fullRun = (d: LoraResult) => d.runs.find(r => r.kind === 'every weight');
const label = (r: Run) => (r.kind === 'every weight' ? 'every weight, as in lesson 8' : `rank ${r.rank}${isRerun(r) ? ', run a second time' : ''}`);
const tone = (r: Run, ranks: Run[]): RunLine<SetName>['tone'] => (r.kind === 'every weight' ? 'contrast' : isRerun(r) ? 'again' : (`ramp${Math.min(4, ranks.findIndex(x => x.rank === r.rank) + 1)}` as RunLine<SetName>['tone']));
const SETS: { value: SetName; label: string }[] = [
  { value: 'held_out_medical', label: 'held-back medical questions' },
  { value: 'general_conversations', label: 'general conversations' },
  { value: 'pretraining_texts', label: 'pretraining text' },
];
const WRITERS: Record<string, string> = {
  'the weights every run starts from': 'The released chat model, with no adapter',
  local_lora_identity_10_epochs: 'Adapter trained here on the identity file, 10 epochs',
  local_lora_identity_50_epochs: 'Adapter trained here on the identity file, 50 epochs',
  'released identity adapter': 'Released identity adapter, lora_identity_768.pth',
  'released medical adapter': 'Released medical adapter, lora_medical_768.pth',
  local_lora_medical_rank16: 'Adapter trained here on the medical file, rank 16',
  local_full_medical: 'Every weight trained here on the medical file',
};
const writerName = (w: Writer) => WRITERS[w.name] ?? w.name;

export default function Lora() {
  const data = useResult<LoraResult>('lora.json');
  const adapted = data?.adapted;
  const square = adapted?.kinds_of_linear_layer.find(k => k.gets_an_adapter);
  return (
    <>
      <header className="head">
        <h1>LoRA</h1>
        <div className="head__meta">
          <span>Lesson <b>9 of 14</b></span>
          <span>Reads <b>model/model_lora.py</b></span>
          <span>Needs <b>the released chat model and eight short training runs on this machine, one GPU</b></span>
        </div>
      </header>
      <p className="lede">
        Lesson 8 changed every weight of the model to teach it one thing. This lesson leaves every one
        of them alone. It puts a pair of small matrices beside some of the model’s layers, trains only
        those, and saves them in a file of their own. The method is called LoRA, for low-rank
        adaptation, and its code here is seventy lines. The lesson reads them, then tests on this model
        the two claims the method rests on: that so few weights are enough, and that they are enough
        because what fine-tuning changes is low in rank.
      </p>

      <h2 id="idea">A second matrix beside the first</h2>
      <p>
        A linear layer multiplies its input by a matrix. Fine-tuning, as lesson 8 ran it, ends with a
        different matrix in the same place, and the difference between the two has as many numbers as
        the matrix itself. LoRA keeps the pretrained matrix as it is and learns the difference
        separately, in a form that cannot hold so many numbers: the product of two thin matrices. In
        the words of the paper, it “freezes the pre-trained model weights and injects trainable rank
        decomposition matrices into each layer of the Transformer architecture”<Cite id="hu2022" />.
      </p>
      <Tex block>{String.raw`h \;=\; W_0\,x \;+\; \frac{\alpha}{r}\,B\,A\,x, \qquad A \in \mathbb{R}^{r \times d},\quad B \in \mathbb{R}^{d \times r}`}</Tex>
      <p>
        <Tex>{String.raw`A`}</Tex> takes the layer’s input down to <Tex>{String.raw`r`}</Tex> numbers,
        and <Tex>{String.raw`B`}</Tex> takes those back up to the layer’s output. Whatever the two
        learn, their product <Tex>{String.raw`BA`}</Tex> is a matrix of rank at
        most <Tex>{String.raw`r`}</Tex>: it can change the layer’s output along at
        most <Tex>{String.raw`r`}</Tex> directions. The number <Tex>{String.raw`r`}</Tex> is the rank
        that gives the method its name, and <Tex>{String.raw`\alpha / r`}</Tex> is a fixed scale.
      </p>
      {square ? (
        <div className="table-wrap">
          <table className="data">
            <thead><tr><th>Rank</th><th>Numbers in A and B together</th><th>Against the {n(square.shape[0] * square.shape[1])} of the matrix beside them</th></tr></thead>
            <tbody>
              {[1, 4, 16, 64, square.shape[0] / 2, square.shape[0]].map(r => (
                <tr key={r}><td>{n(r)}</td><td>{n(2 * r * square.shape[0])}</td><td>{pct((2 * r * square.shape[0]) / (square.shape[0] * square.shape[1]), r < 16 ? 2 : 1)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : <NeedsResult command={RUN} />}
      <p>
        Why should a difference of so low a rank be enough? The paper does not prove that it is. It
        states a hypothesis, and names where the hypothesis came from: “We take inspiration from Li et
        al. (2018a); Aghajanyan et al. (2020) which show that the learned over-parametrized models in
        fact reside on a low intrinsic dimension. We hypothesize that the change in weights during
        model adaptation also has a low ‘intrinsic rank’”<Cite id="hu2022" />. The first of those two
        papers trained networks “not in their native parameter space, but instead in a smaller,
        randomly oriented subspace”, and found small subspaces in which solutions
        exist<Cite id="li2018" />. The second did the same to the fine-tuning of language models and
        concluded that “there exists a low dimension reparameterization that is as effective for
        fine-tuning as the full parameter space”<Cite id="aghajanyan2021" />. LoRA is one such
        reparameterization, chosen so that it is cheap to compute. Whether its hypothesis holds for
        this model and this data is a thing to measure, and the second half of the lesson measures it.
      </p>
      <Code
        source={loraSource}
        file="model/model_lora.py"
        show={[{ from: 'class LoRA(nn.Module):', lines: 15 }]}
        notes={[
          { at: 'scaling = (rank if lora_alpha is None else lora_alpha) / rank', text: 'The scale α / r. With no α given, α is set to the rank, so the scale is 1 at every rank. The paper fixes α and lets the scale shrink as the rank grows. Here a higher rank is not scaled down.' },
          { at: 'self.register_buffer("scaling"', text: 'A buffer is saved with the module and moves with it to the GPU, and is not a parameter: the optimizer never sees it.' },
          { at: 'self.A = nn.Linear(in_features, rank, bias=False)', text: 'A, from the layer’s input down to rank numbers. Its weight is a rank × in_features matrix.' },
          { at: 'self.B = nn.Linear(rank, out_features, bias=False)', text: 'B, from those numbers up to the layer’s output: an out_features × rank matrix.' },
          { at: 'self.A.weight.data.normal_(mean=0.0, std=0.02)', text: 'A starts as small random numbers, with a standard deviation of 0.02.' },
          { at: 'self.B.weight.data.zero_()', text: 'B starts at zero, so BA is zero and a model with fresh adapters computes exactly what it computed without them.' },
          { at: 'return self.B(self.A(x)) * self.scaling', text: 'The adapter’s whole computation. It never forms the matrix BA: it applies A, then B, to the input.' },
        ]}
      />
      <p>
        The two starting values are the paper’s: “We use a random Gaussian initialization for A and
        zero for B, so ΔW = BA is zero at the beginning of training”<Cite id="hu2022" />. Starting
        from the pretrained model’s exact behaviour is the point of the zero. The choice of which of
        the two is zero has a consequence for the first step.
      </p>
      {adapted ? (
        <Predict
          id="lora-first-gradient"
          question="B starts at zero and A starts random. On the first batch, which of the two receives a gradient that is not zero?"
          answer={{
            kind: 'choice',
            options: ['Both', 'Only A', 'Only B', 'Neither: the adapter adds nothing to the output, so nothing flows back to it'],
            correct: (g => (g.A > 0 && g.B > 0 ? 0 : g.A > 0 ? 1 : g.B > 0 ? 2 : 3))(adapted.start.gradient),
          }}
        >
          <p>
            Measured on one batch, the gradient on all the A matrices has
            length {sci(adapted.start.gradient.A)} and the gradient on all the B matrices {f3(adapted.start.gradient.B)}.
            The adapter’s output is B applied to Ax. The gradient on B is built from Ax, which is not
            zero, so B moves at once. The gradient on A has to pass back through B, and B is zero, so
            nothing arrives. After the first update B is no longer zero and A begins to move too. Had
            both started at zero, neither would ever have moved. Had both started random, the model
            would not have begun as the pretrained model.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<LoraResult>
        command={RUN}
        result="lora.json"
        what={<>The released chat model with fresh adapters of rank {data ? data.defaults.rank : ''} on it, before any training, compared with the same model without them on one batch of training conversations.</>}
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data data--text">
                <thead><tr><th>Before the first step</th><th>Value</th></tr></thead>
                <tbody>
                  <tr><td>Largest change the adapters make to any score the model outputs</td><td>{sci(d.adapted.start.largest_change_to_any_score)}</td></tr>
                  <tr><td>Length of all the A matrices together</td><td>{f2(d.adapted.start.size_of_A)}</td></tr>
                  <tr><td>Length of all the B matrices together</td><td>{sci(d.adapted.start.size_of_B)}</td></tr>
                  <tr><td>Length of the gradient on the A matrices</td><td>{sci(d.adapted.start.gradient.A)}</td></tr>
                  <tr><td>Length of the gradient on the B matrices</td><td>{f3(d.adapted.start.gradient.B)}</td></tr>
                </tbody>
              </table>
            </div>
            {d.checks.gradient_after_training && (
              <p>
                After one epoch of training at rank {d.defaults.rank}, the same batch gives a gradient of
                length {f3(d.checks.gradient_after_training.A)} on the A matrices
                and {f3(d.checks.gradient_after_training.B)} on the B matrices: both are being trained.
              </p>
            )}
          </>
        )}
      </Experiment>

      <h2 id="where">Which layers get one</h2>
      <p>
        The class above is one adapter. A second function decides where adapters go, and it is the
        part of the file with the most consequences for so few lines.
      </p>
      <Code
        source={loraSource}
        file="model/model_lora.py"
        show={[{ from: 'def apply_lora(model, rank=16, lora_alpha=None):', lines: 12 }]}
        notes={[
          { at: 'if isinstance(module, nn.Linear) and module.in_features == module.out_features:', text: 'The whole rule of selection: a linear layer whose matrix is square. No layer is named. Which layers that means depends on the shapes of this model.' },
          { at: 'setattr(module, "lora", lora)', text: 'Hanging the adapter on the layer makes it a submodule. Its weights now appear among the model’s parameters, under names that contain “lora”, which is how the trainer finds them.' },
          { at: 'def forward_with_lora(x, layer1=original_forward, layer2=lora):', text: 'The default arguments fix this layer’s own function and this layer’s own adapter at the moment the function is made. Without them, every patched layer would use the last adapter the loop created.' },
          { at: 'module.forward = forward_with_lora', text: 'The layer’s forward is replaced on this one object: the old output plus the adapter’s. The trainer switches torch.compile off for this reason.' },
        ]}
      />
      <Experiment<LoraResult>
        command={RUN}
        result="lora.json"
        what={<>Every linear layer of the model, grouped by its name inside a block, with the shape of its matrix and whether <code>apply_lora</code> gave it an adapter.</>}
      >
        {d => {
          const kinds = d.adapted.kinds_of_linear_layer, chosen = kinds.filter(k => k.gets_an_adapter);
          const every = d.adapted.model_weights + d.adapted.adapter_weights_at_the_default_rank;
          const logged = d.runs.find(r => r.rank === d.defaults.rank)?.adapter_weights_in_millions_as_logged;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--text">
                  <thead><tr><th>Layer</th><th>Matrix, output × input</th><th>How many</th><th>Adapter</th></tr></thead>
                  <tbody>
                    {kinds.map(k => <tr key={k.layer}><td><code>{k.layer}</code></td><td>{k.shape[0]} × {k.shape[1]}</td><td>{k.count}</td><td>{k.gets_an_adapter ? 'yes' : 'no'}</td></tr>)}
                  </tbody>
                </table>
              </div>
              <p>
                {n(d.adapted.layers.length)} layers get an adapter: {listing(chosen.map(k => `the ${k.count} called ${k.layer}`))}.
                At rank {d.defaults.rank} that is {n(d.adapted.adapter_weights_at_the_default_rank)} trainable
                numbers beside a model of {n(d.adapted.model_weights)}, which
                is {pct(d.adapted.adapter_weights_at_the_default_rank / every, 2)} of the two
                together.{logged ? <> The trainer’s own log says {logged} M.</> : null}
              </p>
            </>
          );
        }}
      </Experiment>
      <p>
        The paper chose its layers by name. It studied attention only, “both for simplicity and
        parameter-efficiency”, and in most experiments adapted two of the four attention
        matrices: “we only apply LoRA to Wq and Wv”. Its own comparison found that “adapting both Wq
        and Wv gives the best performance overall”<Cite id="hu2022" />. This repository arrives
        somewhere else by its rule of shape. The query projection is square and gets an adapter.
        The value projection is not square in this model, because lesson 4’s attention shares each
        key and value head between two query heads, so it gets none. The output projection of
        attention is square and takes its place. The feed-forward layers are left alone here as in
        the paper, though by the accident of their shape and not by decision. Nothing in this lesson
        compares the two choices of layer. What the experiments below say about rank is about
        adapters on the query and output projections.
      </p>

      <h2 id="trainer">What the trainer changes</h2>
      <p>
        <code>train_lora.py</code> is lesson 8’s loop again. The lines that differ are the ones that
        decide which weights exist, which of them learn, and what is saved.
      </p>
      <Code
        source={trainerSource}
        file="trainer/train_lora.py"
        show={[
          { from: 'torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)', lines: 1 },
          { from: 'save_lora(model, lora_save_path)', lines: 1 },
          { from: 'parser.add_argument("--lora_rank"', lines: 2 },
          { from: 'parser.add_argument("--epochs"', lines: 3 },
          { from: "parser.add_argument('--from_weight'", lines: 1 },
          { from: 'apply_lora(model, rank=args.lora_rank, lora_alpha=args.lora_alpha)', lines: 1 },
          { from: 'lora_params = []', lines: 7 },
          { from: 'optimizer = optim.AdamW(lora_params, lr=args.learning_rate)', lines: 1 },
        ]}
        notes={[
          { at: 'torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)', text: 'Lesson 7’s clipping, over the adapters’ gradients only. No other gradient exists.' },
          { at: 'save_lora(model, lora_save_path)', text: 'Only the adapters are written to out/. The base model is not saved again: it has not changed.' },
          { at: 'parser.add_argument("--lora_alpha"', text: 'Left at None, which the adapter class turns into a scale of 1.' },
          { at: 'parser.add_argument("--epochs"', text: 'Ten passes over the data by default, where the full fine-tuning of lesson 8 makes two.' },
          { at: 'parser.add_argument("--learning_rate"', text: 'Ten times the rate of full fine-tuning. The adapters start from nothing and are few, and the pretrained weights that a high rate could damage are not being moved.' },
          { at: "parser.add_argument('--from_weight'", text: 'The adapter is trained on top of the fine-tuned chat model, not the pretrained one. An adapter belongs to the base it was trained beside.' },
          { at: 'apply_lora(model, rank=args.lora_rank, lora_alpha=args.lora_alpha)', text: 'After the base weights are loaded, so the adapters wrap the finished model.' },
          { at: 'param.requires_grad = False', text: 'Every weight without “lora” in its name is frozen. PyTorch then keeps no gradient for it.' },
          { at: 'optimizer = optim.AdamW(lora_params, lr=args.learning_rate)', text: 'The optimizer is given the adapters alone, so Adam keeps its two running averages for them alone. AdamW’s default weight decay applies to A and B: it pulls the adapter towards zero, which is towards the base model.' },
        ]}
      />
      <p>
        The paper says the same in one sentence: “During training, W0 is frozen and does not receive
        gradient updates, while A and B contain trainable parameters”<Cite id="hu2022" />. Freezing
        saves the gradient and the optimizer’s state for the frozen weights. It does not shorten the
        computation: the input still passes through every layer, and the error still travels back
        through every layer to reach the adapters near the bottom.
      </p>
      {data ? (
        <div className="table-wrap">
          <table className="data">
            <thead><tr><th>Default</th><th>Full fine-tuning, lesson 8</th><th>LoRA</th></tr></thead>
            <tbody>
              <tr><td>Weights that learn</td><td>{n(data.adapted.model_weights)}</td><td>{n(data.adapted.adapter_weights_at_the_default_rank)}</td></tr>
              <tr><td>Starting learning rate</td><td>{data.defaults.full_fine_tuning_learning_rate}</td><td>{data.defaults.learning_rate}</td></tr>
              <tr><td>Epochs</td><td>{data.defaults.full_fine_tuning_epochs}</td><td>{data.defaults.epochs}</td></tr>
              <tr><td>Conversations per batch</td><td>{data.defaults.full_fine_tuning_batch_size}</td><td>{data.defaults.batch_size}</td></tr>
              <tr><td>Window, in tokens</td><td>{data.defaults.full_fine_tuning_window}</td><td>{data.defaults.window}</td></tr>
              <tr><td>Weight decay of the optimizer</td><td>{data.adapted.start.weight_decay_of_the_optimizer}, on every weight</td><td>{data.adapted.start.weight_decay_of_the_optimizer}, on the adapters</td></tr>
            </tbody>
          </table>
        </div>
      ) : <NeedsResult command={RUN} />}

      <h2 id="runs">Four ranks, and every weight</h2>
      {data ? (
        <p>
          The repository’s example task is a file of medical questions and answers in
          Chinese, <code>lora_medical.jsonl</code>, with {n(data.data.conversations_in_the_file)} conversations
          of one question and one answer. {n(data.data.dropped_as_repeated_questions)} of them repeat a
          question that is already there and were dropped, so that no question is both trained on and
          tested. Of the rest, {n(data.data.held_out)} chosen at random were held back, and every run
          below trained on the other {n(data.data.training)}. The answers in that file, and everything
          a model writes about medicine on this page, are material for studying a training method.
          They are not medical information to act on.
        </p>
      ) : <NeedsResult command={RUN} />}
      <p>
        Each run starts from the released chat model and makes one pass over the training
        conversations. Four of them train adapters, at ranks 1, 4, 16 and 64. A fifth repeats rank 16.
        The sixth trains every weight on the same conversations with lesson 8’s trainer, at that
        trainer’s own learning rate, with the batch size and window of the adapter runs. All six are
        scored at every hundredth step on three sets of text none of them trained on: the held-back
        medical questions, general conversations from lesson 8’s data, and pretraining text. The last
        two show what the new skill costs elsewhere. The commands are printed
        by <code>{RUN} prepare</code>.
      </p>
      {data && data.runs.length ? (
        <RunLines
          title="Every run, on text it did not train on"
          measures={SETS}
          start={{ held_out_medical: 0, general_conversations: 0, pretraining_texts: 0 }}
          format={v => signed(v)}
          axis={name => `change in loss on ${name}, against the released chat model`}
          runs={[...ranked(data), ...data.runs.filter(isRerun), ...data.runs.filter(r => r.kind === 'every weight')].map(r => ({
            label: label(r),
            tone: tone(r, ranked(data)),
            points: r.snapshots.map(s => ({
              step: s.step,
              values: {
                held_out_medical: { value: s.held_out_medical.change, error: s.held_out_medical.change_standard_error },
                general_conversations: { value: s.general_conversations.change, error: s.general_conversations.change_standard_error },
                pretraining_texts: { value: s.pretraining_texts.change, error: s.pretraining_texts.change_standard_error },
              },
            })),
          }))}
        />
      ) : <NeedsResult command={RUN} />}
      {data && ranked(data).length > 1 ? (
        <Predict
          id="lora-rank"
          question={<>Rank {ranked(data)[ranked(data).length - 1].rank} trains {Math.round(ranked(data)[ranked(data).length - 1].trained_weights / ranked(data)[0].trained_weights)} times as many numbers as rank {ranked(data)[0].rank}. Rank {ranked(data)[0].rank} lowered the loss on the held-back questions by some amount. How much more did rank {ranked(data)[ranked(data).length - 1].rank} lower it?</>}
          answer={{
            kind: 'choice',
            options: ['No more: the two cannot be told apart', 'Less than half as much again', 'Between half as much again and twice as much', 'More than twice as much'],
            correct: ((low, high) => {
              const more = paired(high.held_out_loss_by_conversation, low.held_out_loss_by_conversation);
              const ratio = end(high).held_out_medical.change / end(low).held_out_medical.change;
              return !apart(more) ? 0 : ratio < 1.5 ? 1 : ratio <= 2 ? 2 : 3;
            })(ranked(data)[0], ranked(data)[ranked(data).length - 1]),
          }}
        >
          <p>
            Rank {ranked(data)[0].rank} changed the loss by {signed(end(ranked(data)[0]).held_out_medical.change)} and
            rank {ranked(data)[ranked(data).length - 1].rank} by {signed(end(ranked(data)[ranked(data).length - 1]).held_out_medical.change)},
            which is {f2(end(ranked(data)[ranked(data).length - 1]).held_out_medical.change / end(ranked(data)[0]).held_out_medical.change)} times
            as much. The table below has every rank, with the differences measured conversation by
            conversation.
          </p>
        </Predict>
      ) : null}
      <Experiment<LoraResult>
        command={RUN}
        result="lora.json"
        what={<>Each run’s last saved weights, scored on the {data ? n(data.data.held_out_scored) : ''} held-back medical questions, {data ? n(data.data.general_conversations) : ''} general conversations and {data ? n(data.data.pretraining_texts) : ''} pretraining texts. Every change is against the released chat model on the same texts, averaged per text, with its standard error.</>}
      >
        {d => {
          const ranks = ranked(d), full = fullRun(d), second = d.runs.find(isRerun), noise = d.rerun_of_the_default_rank;
          const rows = [...ranks, ...(second ? [second] : []), ...(full ? [full] : [])];
          const steps = ranks.slice(1).map((r, i) => ({ from: ranks[i], to: r, gap: paired(r.held_out_loss_by_conversation, ranks[i].held_out_loss_by_conversation) }));
          const top = ranks[ranks.length - 1];
          const againstFull = full ? paired(top.held_out_loss_by_conversation, full.held_out_loss_by_conversation) : null;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Run</th><th>Numbers trained</th><th>Learning rate</th><th>Held-back medical questions</th><th>General conversations</th><th>Pretraining text</th></tr></thead>
                  <tbody>
                    <tr><td>The released chat model, loss</td><td>—</td><td>—</td><td>{f3(d.base.held_out_medical.loss)}</td><td>{f3(d.base.general_conversations.loss)}</td><td>{f3(d.base.pretraining_texts.loss)}</td></tr>
                    {rows.map(r => (
                      <tr key={r.name}>
                        <td>{label(r)}, step {end(r).step}</td><td>{n(r.trained_weights)}</td><td>{r.learning_rate}</td>
                        {(['held_out_medical', 'general_conversations', 'pretraining_texts'] as const).map(set => <td key={set}>{signed(end(r)[set].change)} ± {f3(end(r)[set].change_standard_error)}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Each ± above is the spread over texts, which is wide because texts differ. Two runs
                scored on the same {n(d.data.held_out_scored)} questions can be compared question by
                question, and that difference is known far more
                closely. {listing(steps.map(s => `Rank ${s.to.rank} against rank ${s.from.rank}: ${signed(s.gap.mean)} ± ${f3(s.gap.se)}`))}.
                {againstFull && full ? <> Rank {top.rank} against every weight: {signed(againstFull.mean)} ± {f3(againstFull.se)}, where a positive number means the adapter is worse.</> : null}
              </p>
              {noise && second && (
                <p>
                  How large must a difference be to mean anything? The second run of
                  rank {second.rank} is the yardstick for one kind of noise. The trainer fixes its
                  random seed, so that run began from the same random A matrices and read the
                  conversations in the same order. What differs is only what a GPU does not repeat
                  exactly. The two runs’ logged losses differ by at
                  most {sci(noise.largest_difference_in_a_logged_loss)} over {n(noise.logged_lines_compared)} log
                  lines, and their loss on the held-back questions
                  by {signed(noise.held_out_difference, 4)} ± {noise.held_out_difference_standard_error.toFixed(4)}.
                  This is not what a different random start would give. That was not measured, so a
                  difference between ranks that is small against the differences above should not be
                  leaned on.
                </p>
              )}
            </>
          );
        }}
      </Experiment>

      <h2 id="rank">Is the change low in rank?</h2>
      <p>
        The paper’s own evidence for its hypothesis is of the kind just shown: small ranks do nearly
        as well as large ones. “To our surprise, a rank as small as one suffices for adapting
        both Wq and Wv on these datasets”, it reports, and concludes: “This suggests the update
        matrix ΔW could have a very small ‘intrinsic rank’.” A footnote adds the caution: “However,
        we do not expect a small r to work for every task or dataset”<Cite id="hu2022" />. That
        evidence is indirect. It shows that a low-rank change can be enough. It does not look at the
        change that fine-tuning makes when nothing limits its rank. The sixth run allows that look:
        subtract the released chat model from the weights it ended with, matrix by matrix, and ask
        how the difference is spread over directions.
      </p>
      <p>
        The tool is the singular value decomposition, which writes any matrix as a sum of rank-one
        pieces ordered from the largest to the smallest. If the first few pieces hold nearly all of
        the matrix, it is low in rank in the sense that matters, whatever its rank on paper. A
        matrix of independent random numbers is the opposite case, and gives the scale: its pieces
        are all of similar size.
      </p>
      <Experiment<LoraResult>
        command={RUN}
        result="lora.json"
        what={<>The change that full fine-tuning on the medical conversations made to each kind of matrix in the model, taken from the trainer’s own 32-bit weights. For each matrix, the share of the squared change that lies in its largest directions, averaged over the eight blocks, beside the same share for a matrix of independent random numbers of that shape.</>}
      >
        {d => {
          const s = d.spectrum;
          if (!s) return <NeedsResult command={RUN} />;
          const at = (k: number) => s.directions.indexOf(k);
          const shown = [16, 64].filter(k => at(k) >= 0);
          const adaptedRows = s.layers.filter(l => l.gets_an_adapter);
          return (
            <>
              <div className="table-wrap">
                <table className="data data--text">
                  <thead>
                    <tr>
                      <th>Matrix</th><th>Shape</th><th>Adapter</th><th>Change, against its own size</th><th>Share of all the change</th>
                      {shown.map(k => <th key={k}>In its top {k} directions</th>)}
                      {shown.map(k => <th key={k}>Random matrix, top {k}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {s.layers.map(l => (
                      <tr key={l.layer}>
                        <td><code>{l.layer}</code></td><td>{l.shape[0]} × {l.shape[1]}</td><td>{l.gets_an_adapter ? 'yes' : 'no'}</td>
                        <td>{pct(l.relative_change, 2)}</td><td>{pct(l.share_of_all_change, 1)}</td>
                        {shown.map(k => <td key={k}>{pct(l.energy_in_top_directions[at(k)], 1)}</td>)}
                        {shown.map(k => <td key={k}>{pct(l.random_matrix_of_the_same_shape[at(k)], 1)}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                The matrices that get an adapter hold {pct(s.share_of_all_change_in_adapted_layers, 1)} of
                everything full fine-tuning changed. In them, the top 16 directions
                hold {listing(adaptedRows.map(l => `${pct(l.energy_in_top_directions[at(16)], 1)} of the change to ${l.layer}`))},
                where a random matrix of that shape would
                have {pct(adaptedRows[0].random_matrix_of_the_same_shape[at(16)], 1)} there.
              </p>
            </>
          );
        }}
      </Experiment>
      <p>
        A spectrum describes the change. It does not say which part of the change the task needed.
        The size of an Adam step does not follow the size of the gradient, as lesson 7 found, so a
        direction that the loss barely depends on can be moved as far as one it depends on
        strongly, and the change is spread over many directions. The direct test is to throw directions away.
        Keep only the largest pieces of every matrix’s change, add them to the released chat model,
        and score the result.
      </p>
      <Experiment<LoraResult>
        command={RUN}
        result="lora.json"
        what={<>The released chat model plus only the top directions of what full fine-tuning changed in each matrix, scored on the held-back medical questions, beside the adapter trained at the same rank. Changes are against the released chat model, per question, with standard errors.</>}
      >
        {d => {
          const s = d.spectrum;
          if (!s) return <NeedsResult command={RUN} />;
          const ranks = ranked(d), whole = s.full_update_cut_to_its_top_directions.find(row => row.directions_kept === null);
          const trained = (k: number | null) => ranks.find(r => r.rank === k);
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Directions kept in every matrix</th><th>Full fine-tuning’s change, cut to that many</th><th>Adapter trained at that rank, on two kinds of matrix</th></tr></thead>
                  <tbody>
                    {s.full_update_cut_to_its_top_directions.map(row => {
                      const adapter = trained(row.directions_kept);
                      return (
                        <tr key={String(row.directions_kept)}>
                          <td>{row.directions_kept === null ? 'all of them' : n(row.directions_kept)}</td>
                          <td>{signed(row.change)} ± {f3(row.change_standard_error)}</td>
                          <td>{adapter ? <>{signed(end(adapter).held_out_medical.change)} ± {f3(end(adapter).held_out_medical.change_standard_error)}</> : '—'}</td>
                        </tr>
                      );
                    })}
                    <tr>
                      <td>all of them, in the adapted matrices only</td>
                      <td>{signed(s.full_update_in_the_adapted_layers_only.change)} ± {f3(s.full_update_in_the_adapted_layers_only.change_standard_error)}</td><td>—</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              {whole && (
                <p>
                  With every direction kept the change is {signed(whole.change)}, the full run’s own
                  result. {listing(s.full_update_cut_to_its_top_directions.filter(row => row.directions_kept !== null).map(row => `With ${row.directions_kept} kept, ${pct(row.change / whole.change)} of that gain remains`))}.
                  Keeping the whole change in the query and output projections alone, and none of it
                  anywhere else, leaves {pct(s.full_update_in_the_adapted_layers_only.change / whole.change)}.
                </p>
              )}
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Adapter</th><th>Share of its change in its single largest direction</th><th>Its change, against the size of the matrix</th><th>Against the size of full fine-tuning’s change there</th><th>Overlap with full fine-tuning’s top directions</th><th>Overlap of random directions</th></tr></thead>
                  <tbody>
                    {s.adapters.filter(a => !a.name.endsWith('_again')).sort((a, b) => a.rank - b.rank).map(a => (
                      <tr key={a.name}>
                        <td>rank {a.rank}</td><td>{pct(a.energy_in_the_top_direction, 1)}</td><td>{pct(a.relative_change, 2)}</td>
                        <td>{f2(a.size_against_the_full_run)} times</td><td>{pct(a.overlap_with_the_full_run, 1)}</td><td>{pct(a.overlap_by_chance, 1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                The last two columns ask whether an adapter found the directions full fine-tuning
                found. For an adapter of rank r, the overlap is the share of its r output directions
                that lies inside the top r output directions of full fine-tuning’s change to the same
                matrix. Directions chosen at random would share r parts in {d.adapted.kinds_of_linear_layer.find(k => k.gets_an_adapter)?.shape[0]}.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="file">The file, and three ways to misuse it</h2>
      <p>
        The practical case for LoRA is the size of what is saved. A task needs its adapters and
        nothing else, and the same base model can serve many tasks. The paper that introduced small
        trainable modules for this purpose put the problem plainly: “fine-tuning is parameter
        inefficient: an entire new model is required for every task”<Cite id="houlsby2019" />. Those
        earlier modules sat inside a model’s blocks, in the path of the data, and so added a
        computation to every forward pass that could not be removed; the LoRA paper’s complaint about them is that “there is no direct
        ways to bypass the extra compute in adapter layers”. A LoRA adapter stands beside a matrix and
        has the matrix’s own form, so it can be added into it: “we can explicitly compute and
        store W = W0 + BA and perform inference as usual”<Cite id="hu2022" />. Three functions of the
        file do the saving, the loading and that addition.
      </p>
      <Code
        source={loraSource}
        file="model/model_lora.py"
        show={[
          { from: 'def load_lora(model, path):', lines: 8 },
          { from: 'def save_lora(model, path):', lines: 10 },
          { from: 'def merge_lora(model, lora_path, save_path):', lines: 12 },
        ]}
        notes={[
          { at: 'def load_lora(model, path):', text: 'load_lora fills adapters that are already on the model. It does not create them. Its loop looks for layers that have a “lora” attribute, and on a model that apply_lora was never called on there are none, so the function returns having done nothing.' },
          { at: 'module.lora.load_state_dict(lora_state, strict=False)', text: 'strict=False again: a file with missing or misnamed keys loads without complaint, and the adapter keeps its starting values, which make it do nothing.' },
          { at: "lora_state = {f'{clean_name}.lora.{k}': v.cpu().half() if k.endswith('.weight') else v.cpu().float()", text: 'A and B are written as 16-bit floats, like every weight file of this repository. The scale is written beside them.' },
          { at: 'load_lora(model, lora_path)', text: 'merge_lora too expects a model that already has adapters on it.' },
          { at: 'delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()', text: 'Here, and only here, the matrix BA is formed. It has the shape of the layer’s own matrix.' },
          { at: "state_dict[f'{name}.weight'] += delta.cpu()", text: 'W0 + BA. The file that is saved has no adapters in it and loads into the plain model.' },
          { at: "state_dict[f'{name}.weight'] = state_dict[f'{name}.weight'].half()", text: 'The sum is rounded to 16 bits. A change smaller than half the spacing of the 16-bit values at that weight is lost, as lesson 8 measured for a whole run.' },
        ]}
      />
      {data && data.checks.run ? (
        <Predict
          id="lora-forgotten-apply"
          question={<>A model is built from the base weights and <code>load_lora</code> is called on it with a trained adapter file. The call to <code>apply_lora</code> was forgotten. What happens?</>}
          answer={{
            kind: 'choice',
            options: ['An error: the names in the file match nothing in the model', 'No error, and the model answers exactly as the base model does', 'No error, and the adapter is in effect'],
            correct: data.checks.load_without_apply_against_the_base === 0 ? 1 : 2,
          }}
        >
          <p>
            No error. The largest difference between that model’s scores and the base model’s
            is {sci(data.checks.load_without_apply_against_the_base)}. With the adapters applied first,
            the same file changes a score by up to {f2(data.checks.loaded_adapter_against_the_base)}.
            Nothing is printed in either case, so the mistake shows only in what the model writes.
          </p>
        </Predict>
      ) : null}
      <Experiment<LoraResult>
        command={RUN}
        result="lora.json"
        what={<>The adapter file the rank {data ? data.defaults.rank : ''} run saved, loaded the repository’s way and compared, on one batch of conversations, with the model the trainer had in memory. Differences are the largest over every score the model outputs for that batch.</>}
      >
        {d => {
          const c = d.checks;
          if (!c.run) return <NeedsResult command={RUN} />;
          const released = d.writers.filter(w => w.keys_in_the_file !== undefined);
          return (
            <>
              <div className="table-wrap">
                <table className="data data--text">
                  <thead><tr><th>Compared</th><th>Largest difference in a score</th></tr></thead>
                  <tbody>
                    <tr><td>Adapter file loaded onto the base model, against the base model</td><td>{f2(c.loaded_adapter_against_the_base)}</td></tr>
                    <tr><td>The same, against the trainer’s own 32-bit weights</td><td>{c.loaded_adapter_against_the_trainer_s_own_weights === null ? '—' : sci(c.loaded_adapter_against_the_trainer_s_own_weights)}</td></tr>
                    <tr><td><code>load_lora</code> without <code>apply_lora</code>, against the base model</td><td>{sci(c.load_without_apply_against_the_base)}</td></tr>
                    <tr><td>Merged model, against the adapter file loaded onto the base model</td><td>{sci(c.merged_against_the_loaded_adapter)}</td></tr>
                  </tbody>
                </table>
              </div>
              <p>
                The largest score in that batch is {f2(c.largest_score)} in size, which is the scale for
                these differences. The adapter file
                is {megabytes(c.adapter_file_bytes)} with {c.adapter_file_keys} entries, against {megabytes(c.whole_model_file_bytes)} for
                the model: {Math.round(c.whole_model_file_bytes / c.adapter_file_bytes)} adapters fit in the
                space of one copy. The merged file is {megabytes(c.merged_file_bytes)}, a whole model
                again. On the held-back questions the loss per token is {c.held_out_loss.base.toFixed(4)} for
                the base model, {c.held_out_loss.base_with_adapter.toFixed(4)} with the adapter loaded
                and {c.held_out_loss.merged.toFixed(4)} after merging.
              </p>
              {released.length > 0 && (
                <p>
                  The adapter files the repository’s author
                  released, {listing(released.map(w => `${w.name.replace(/^released /, 'the ')} of rank ${w.rank} with ${w.keys_in_the_file} entries`))}, have
                  fewer entries than a file this code writes at the same number of
                  layers, {c.adapter_file_keys}: they hold A and B and no scale. They load
                  because <code>load_lora</code> is not strict, and the scale they are given is the one
                  that <code>apply_lora</code> was called with. An adapter trained at another scale
                  would load as silently and be wrong.
                </p>
              )}
            </>
          );
        }}
      </Experiment>

      <h2 id="identity">A small file: who are you?</h2>
      <p>
        The repository’s second example is the smallest
        one: <code>lora_identity.jsonl</code>, {data ? n(data.data.identity_conversations) : 'a few dozen'} conversations
        that all ask the model who it is and who made it. Two adapters were trained on it here at the
        default rank, for the default {data ? data.defaults.epochs : ''} epochs and for five times as
        many. The author’s own identity adapter is beside them. A file this small has no part that
        can be held back, so there is no loss on new text to report for it. What can be looked at is
        what each model writes, and what the adapter did to the model’s loss on everything else.
      </p>
      <Experiment<LoraResult>
        command={RUN}
        result="lora.json"
        what={<>Each set of weights completes the same questions, taking the most probable token at every step. The loss on the identity file is a training loss for every adapter trained on that file, and the released medical adapter was presumably trained on the whole medical file, which includes this lesson’s held-back questions. Those cells are marked.</>}
      >
        {d => {
          const inFile = new Set(d.data.questions_in_the_identity_file);
          const order = ['the weights every run starts from', 'local_lora_identity_10_epochs', 'local_lora_identity_50_epochs', 'released identity adapter', 'released medical adapter', 'local_lora_medical_rank16', 'local_full_medical'];
          const writers = order.map(name => d.writers.find(w => w.name === name)).filter((w): w is Writer => Boolean(w));
          const questions = writers[0].replies.map(r => r.question);
          const seenIdentity = (w: Writer) => w.name.includes('identity');
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Weights</th><th>Loss on the identity file</th><th>Held-back medical questions, change</th><th>General conversations, change</th><th>Pretraining text, change</th></tr></thead>
                  <tbody>
                    {writers.map(w => (
                      <tr key={w.name}>
                        <td>{writerName(w)}</td>
                        <td>{f2(w.identity_file_loss)}{seenIdentity(w) ? ' (trained on it)' : ''}</td>
                        <td>{w.held_out_medical ? <>{signed(w.held_out_medical.change)}{w.name === 'released medical adapter' ? ' (probably trained on them)' : ''}</> : <>a loss of {f3(d.base.held_out_medical.loss)}</>}</td>
                        <td>{w.general_conversations ? signed(w.general_conversations.change) : <>a loss of {f3(d.base.general_conversations.loss)}</>}</td>
                        <td>{w.pretraining_texts ? signed(w.pretraining_texts.change) : <>a loss of {f3(d.base.pretraining_texts.loss)}</>}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="replies">
                {questions.map((question, i) => (
                  <div className="replies__group" key={question}>
                    <h4>
                      {question}{englishFor(question) && <> ({englishFor(question)})</>}
                      {i < questions.length - 1 ? (inFile.has(question) ? ', a question that is in the identity file' : ', a question that is not in the identity file') : ', the first held-back medical question'}
                    </h4>
                    {writers.map(w => (
                      <p key={w.name}>
                        <span className="replies__cut">{writerName(w)}: </span>{w.replies[i].text.replace(/\n/g, ' ↵ ') || '(nothing)'}{!w.replies[i].ended && <span className="replies__cut"> (cut here)</span>}
                        {englishFor(w.replies[i].text) && <span className="unit__english">{englishFor(w.replies[i].text)}</span>}
                      </p>
                    ))}
                  </div>
                ))}
              </div>
            </>
          );
        }}
      </Experiment>

      <Deeper title="What the paper measured that this lesson did not">
        <p>
          The paper’s headline numbers are about cost at a scale this model does not have: “LoRA can
          reduce the number of trainable parameters by 10,000 times and the GPU memory requirement
          by 3 times”<Cite id="hu2022" />. Neither was measured here. The first depends on the size
          of the model, and for this one the tables above give the ratio directly. The second is a
          property of the optimizer’s state and of the gradients that need not be stored, and would
          need a memory measurement this lesson did not make.
        </p>
        <p>
          The paper also asked what an adapter’s change looks like against the matrix it stands
          beside, and found that the adapter strengthens directions that the pretrained matrix
          barely uses: “the amplification factor is rather huge: 21.5 ≈ 6.91/0.32 for
          r = 4”<Cite id="hu2022" />. The overlap table above asks a neighbouring question, how an
          adapter’s directions relate to full fine-tuning’s, and is not a repetition of that
          analysis.
        </p>
        <p>
          On the scale: the paper writes that “tuning α is roughly the same as tuning the learning
          rate if we scale the initialization appropriately”, and so it sets α once and leaves
          it<Cite id="hu2022" />. With Adam, whose step does not grow with the size of the
          gradient<Cite id="kingma2015" />, a larger scale makes every step of A and B count for
          more in the product. This repository removes the question by holding the scale at 1.
        </p>
      </Deeper>

      <h2 id="check">Check yourself</h2>
      <Check question="Why is B started at zero and A at random, and not both at zero or both at random?">
        <p>
          One of them must be zero for BA to be zero, so that training begins from the pretrained
          model’s exact behaviour. Both cannot be zero, because each one’s gradient passes through
          the other: with both at zero, both gradients are zero for ever. With B zero and A random,
          B has a gradient from the first batch, and A has one as soon as B has moved.
        </p>
      </Check>
      <Check question="The paper adapts the query and value projections. Why does this code adapt the query and output projections?">
        <p>
          Because <code>apply_lora</code> chooses layers by shape and names none. It adapts every
          linear layer whose matrix is square. In this model the value projection maps 768 numbers
          to 384, so it is passed over, and the output projection of attention, which is square, is
          taken. On a model with as many key and value heads as query heads, the same code would
          adapt all four attention matrices.
        </p>
      </Check>
      <Check question="The second run of rank 16 gave almost the same result as the first. Does that show the result does not depend on the random start?">
        <p>
          No. The trainer sets the same seed every time, so the second run had the same random A
          matrices and the same order of conversations. It shows how much two identical runs differ
          on this GPU, which is the smallest noise there is. A different seed was not tried.
        </p>
      </Check>
      <Check question="An adapter file loads without an error and the model’s answers do not change. Name two causes the code allows.">
        <p>
          The adapters were never put on the model, so <code>load_lora</code> found no layer to
          fill. Or the names in the file do not match the model’s, and the non-strict load skipped
          every one of them, leaving B at zero. In both cases the model computes exactly what the
          base model computes.
        </p>
      </Check>
      <Check question="A change spread evenly over hundreds of directions sounds like the opposite of low rank. Why does that alone not refute the paper’s hypothesis?">
        <p>
          Because the hypothesis is about what the task needs, and a spectrum shows what the
          optimizer did. The size of an Adam step does not follow the size of the gradient, so the
          optimizer can spread a change over directions the loss hardly depends on. The test is to remove directions and score
          the model, which is the second table of that section.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <Sources
        groups={[
          {
            title: 'The method',
            items: [
              { id: 'hu2022', why: 'The paper this file implements. Section 4.1 is the whole method in a page: the two matrices, their starting values, the scale, and the merge. Section 7.2 is the evidence about rank, with its own caution in footnote 6.' },
              { id: 'houlsby2019', why: 'The earlier answer to the same problem: small trainable modules placed between the layers of a frozen model. Reading its abstract beside LoRA’s shows what LoRA changed, which is where the module sits.' },
            ],
          },
          {
            title: 'Why a small change might be enough',
            items: [
              { id: 'li2018', why: 'Trains networks inside a random subspace of their weights and asks how small the subspace can be. The idea of an intrinsic dimension comes from here.' },
              { id: 'aghajanyan2021', why: 'The same measurement for the fine-tuning of pretrained language models, and the direct source of LoRA’s hypothesis.' },
              { id: 'kingma2015', why: 'Section 2.1, on the size of an Adam step. It is why the spectrum of a change made with Adam says less about the task than it seems to.' },
            ],
          },
        ]}
      />
    </>
  );
}
