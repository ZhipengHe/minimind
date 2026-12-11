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
interface Kept { directions_kept: number | null; loss: number; loss_per_token: number; change: number; change_standard_error: number; held_out_loss_by_conversation?: number[] }
interface LoraResult {
  data: {
    conversations_in_the_file: number; dropped_as_repeated_questions: number; training: number; held_out: number; window: number;
    held_out_scored: number; general_conversations: number; pretraining_texts: number; identity_conversations: number; questions_in_the_identity_file: string[];
    met_in_fine_tuning?: { file: string; held_out_questions: number; asked_there_too: number } | null;
    met_in_pretraining?: { file: string; held_out_questions: number; found_in_a_text_there: number } | null;
    held_out_against_the_window?: { window: number; conversations: number; longer_than_the_window: number; median_tokens: number; share_of_tokens_beyond_the_window: number } | null;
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
  adapters_against_full_fine_tuning?: {
    fixed: number;
    adapters: { rank: number; output_side: number; input_side: number; output_side_inside_the_top_64: number; input_side_inside_the_top_64: number; by_chance: number; by_chance_inside_the_top_64: number }[];
    cosine_of_A_between_the_medical_and_the_identity_adapter_of_rank_16?: number;
  } | null;
  identity_adapters_compared?: Record<string, { size_against_the_released_adapter: number; cosine_of_the_two_changes: number; cosine_of_the_two_A: number }> | null;
}

const RUN = 'uv run --python .venv python learn/lab/lora.py';
const { Cite, Sources } = makeReferences(pickReferences(['hu2022', 'li2018', 'aghajanyan2021', 'houlsby2019', 'kingma2015']));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
const signed = (v: number, digits = 3) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const sci = (v: number) => (v === 0 ? '0' : v.toExponential(1));
const sciSigned = (v: number) => (v === 0 ? '0' : `${v < 0 ? '−' : '+'}${Math.abs(v).toExponential(1)}`);
const f1 = (v: number) => v.toFixed(1);
const climbs = (v: number[]) => v.every((x, i) => i === 0 || x > v[i - 1]);
/** How a price changes from the smallest run to the largest. A step counts when it is more than twice its error, which is taken from the numerator alone. */
const priceTrend = (items: { name: string; value: number; error: number }[]) => {
  const steps = items.slice(1).map((c, i) => ({ pair: `${items[i].name} and ${c.name}`, change: c.value - items[i].value, error: Math.hypot(c.error, items[i].error) }));
  const first = items[0], last = items[items.length - 1];
  const level = steps.filter(s => Math.abs(s.change) <= 2 * s.error).map(s => s.pair);
  if (steps.some(s => s.change < -2 * s.error)) return 'does not rise steadily';
  if (level.length === steps.length) {
    return last.value - first.value > 2 * Math.hypot(first.error, last.error)
      ? `differs too little between neighbouring runs to tell them apart, and is still higher for ${last.name} (${f2(last.value)}) than for ${first.name} (${f2(first.value)})`
      : 'cannot be told apart between the runs';
  }
  return `rises from ${f2(first.value)} to ${f2(last.value)}${level.length ? `, with ${listing(level)} not told apart` : ', at every step'}`;
};
const ranksNamed = (r: (number | undefined)[]) => `${r.length > 1 ? 'ranks' : 'rank'} ${listing(r.map(String))}`;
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
          { at: 'def forward_with_lora(x, layer1=original_forward, layer2=lora):', text: 'The default arguments fix this layer’s own forward function and this layer’s own adapter at the moment the function is made. Without them, every patched layer would call the function and the adapter of the last layer the loop visited.' },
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
          { at: 'save_lora(model, lora_save_path)', text: 'Only the adapters are written to out/. The next line of the trainer still writes the whole model, adapters included, to checkpoints/ in 16 and in 32 bits, so that a run can be resumed.' },
          { at: 'parser.add_argument("--lora_alpha"', text: 'Left at None, which the adapter class turns into a scale of 1.' },
          { at: 'parser.add_argument("--epochs"', text: 'Ten passes over the data by default, where the full fine-tuning of lesson 8 makes two.' },
          { at: 'parser.add_argument("--learning_rate"', text: 'Ten times the rate of full fine-tuning. Neither the repository nor the paper gives a reason. A plausible one is that the adapters start from nothing and are few. It is not a gentle setting: the measurements below find adapters whose change to their matrices is larger than full fine-tuning’s change to the same matrices.' },
          { at: "parser.add_argument('--from_weight'", text: 'The adapter is trained on top of the fine-tuned chat model, not the pretrained one. An adapter belongs to the base it was trained beside.' },
          { at: 'apply_lora(model, rank=args.lora_rank, lora_alpha=args.lora_alpha)', text: 'After the base weights are loaded, so the adapters wrap the finished model.' },
          { at: 'param.requires_grad = False', text: 'Every weight without “lora” in its name is frozen. PyTorch then keeps no gradient for it.' },
          { at: 'optimizer = optim.AdamW(lora_params, lr=args.learning_rate)', text: 'The optimizer is given the adapters alone, so Adam keeps its two running averages for them alone. AdamW’s default weight decay applies to A and B: it pulls the adapter towards zero, which is towards the base model.' },
        ]}
      />
      <p>
        The paper says the same in one sentence: “During training, W0 is frozen and does not receive
        gradient updates, while A and B contain trainable parameters”<Cite id="hu2022" />. Freezing
        saves the gradient and the optimizer’s state for the frozen weights, and their updates. It
        does not remove the forward pass, or the pass back through every layer that carries the
        error to the adapters near the bottom.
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
          below trained on the other {n(data.data.training)}.
          {data.data.met_in_fine_tuning && data.data.met_in_pretraining ? (data.data.met_in_fine_tuning.asked_there_too + data.data.met_in_pretraining.found_in_a_text_there === 0
            ? <> None of the held-back questions is asked in the fine-tuning file of lesson 8, and none appears word for word in the pretraining file of lesson 7.</>
            : <> {n(data.data.met_in_fine_tuning.asked_there_too)} of the held-back questions are also asked in the fine-tuning file of lesson 8 and {n(data.data.met_in_pretraining.found_in_a_text_there)} appear word for word in the pretraining file of lesson 7.</>) : null}
          {data.data.met_in_fine_tuning && data.data.met_in_pretraining ? <> Those are the two small data files of this repository. The README names two larger files as the ones for reproducing the released chat model and does not say whether the small ones are contained in them; the larger files were not searched. So this is a statement about where one could look and not about what the starting model has seen.</> : null}
          {data.data.held_out_against_the_window ? <> {n(data.data.held_out_against_the_window.longer_than_the_window)} of the {n(data.data.held_out_against_the_window.conversations)} held-back conversations are longer than the trainer’s window of {data.data.held_out_against_the_window.window} tokens (their median is {data.data.held_out_against_the_window.median_tokens}). Training and scoring both stop at the window, so {pct(data.data.held_out_against_the_window.share_of_tokens_beyond_the_window)} of the tokens are never read and those answers are graded without their ending.</> : null}
          {' '}The answers in that file, and everything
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
        two show what the new skill costs elsewhere, with one caution. Both are drawn from the two
        small data files of lessons 7 and 8. The README names two larger files as the ones for
        reproducing the released chat model, and does not say whether the small ones are part of
        them. If they are, its loss there is a loss on its own training text, and a rise can be the
        loosening of a fit to those particular texts as much as a loss of general skill. The
        commands are printed
        by <code>{RUN} prepare</code>.
      </p>
      {data && ranked(data).length > 1 ? (
        <Predict
          id="lora-rank"
          question={<>Rank {ranked(data)[ranked(data).length - 1].rank} trains {Math.round(ranked(data)[ranked(data).length - 1].trained_weights / ranked(data)[0].trained_weights)} times as many numbers as rank {ranked(data)[0].rank}. Rank {ranked(data)[0].rank} lowered the loss on the held-back questions by some amount. How many times that amount did rank {ranked(data)[ranked(data).length - 1].rank} lower it by?</>}
          answer={{
            kind: 'choice',
            options: ['The same amount: the two cannot be told apart', 'Less than one and a half times that amount', 'Between one and a half and three times that amount', 'More than three times that amount'],
            correct: ((low, high) => {
              const more = paired(high.held_out_loss_by_conversation, low.held_out_loss_by_conversation);
              const ratio = end(high).held_out_medical.change / end(low).held_out_medical.change;
              return !apart(more) ? 0 : ratio < 1.5 ? 1 : ratio <= 3 ? 2 : 3;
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
      {data && data.runs.length ? (
        <RunLines
          title="Every run, on text it did not train on"
          measures={SETS}
          plotted="Change in loss on"
          note="against the released chat model"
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
          const sized = full ? [...ranks, full] : ranks;
          const costs = sized.every(r => end(r).held_out_medical.change < 0)
            ? sized.map(r => ({
              name: r.kind === 'every weight' ? 'every weight' : `rank ${r.rank}`,
              general: end(r).general_conversations.change / -end(r).held_out_medical.change,
              generalError: end(r).general_conversations.change_standard_error / -end(r).held_out_medical.change,
              pretraining: end(r).pretraining_texts.change / -end(r).held_out_medical.change,
              pretrainingError: end(r).pretraining_texts.change_standard_error / -end(r).held_out_medical.change,
            }))
            : [];
          const untouched = sized.filter(r => Math.abs(end(r).pretraining_texts.change) <= 2 * end(r).pretraining_texts.change_standard_error);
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
                Each ± above is the standard error of a run’s mean change against the released chat
                model, taken text by text. Two runs scored on the same {n(d.data.held_out_scored)} questions
                can be compared with each other in the same way, question by question, and that
                difference is known more closely
                still. {listing(steps.map((s, i) => `${i ? 'rank' : 'Rank'} ${s.to.rank} against rank ${s.from.rank}: ${signed(s.gap.mean, 4)} ± ${s.gap.se.toFixed(4)}`))}.
                {againstFull && full ? <> Rank {top.rank} against every weight: {signed(againstFull.mean, 4)} ± {againstFull.se.toFixed(4)}, where a positive number means the adapter is worse.</> : null}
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
                  by {sciSigned(noise.held_out_difference)} ± {sci(noise.held_out_difference_standard_error)}.
                  This is not what a different random start would give. That was not measured, so a
                  difference between ranks that is small against the differences above should not be
                  leaned on.
                </p>
              )}
              {full && againstFull && (
                <>
                  <p>
                    {steps.every(s => apart(s.gap) && s.gap.mean < 0)
                      ? <>Every step up in rank lowered the loss further, by more than twice the standard error of the difference.</>
                      : <>Not every step up in rank lowered the loss by more than twice the standard error of the difference.</>}
                    {' '}{apart(againstFull) && againstFull.mean > 0 ? <>No rank matched training every weight.</> : null}
                    {' '}Rank {top.rank} trained {Math.round(top.trained_weights / ranks[0].trained_weights)} times
                    as many numbers as rank {ranks[0].rank} for {f2(end(top).held_out_medical.change / end(ranks[0]).held_out_medical.change)} times
                    its gain, and reached {pct(end(top).held_out_medical.change / end(full).held_out_medical.change)} of
                    what the full run gained.
                  </p>
                  <p>
                    That is a result about these runs and not yet about the method. Each run made one
                    pass at its own trainer’s default rate, {d.defaults.learning_rate} for the adapters
                    and {d.defaults.full_fine_tuning_learning_rate} for every weight, and the adapter
                    trainer’s default is {d.defaults.epochs} passes, not one. The ranks are compared at
                    this code’s default scale{ranks.every(r => r.scaling === 1) ? ' of 1' : ''}, where the paper keeps α fixed and lets the scale
                    fall as the rank grows. Both trainers also lower
                    the rate along a cosine to a tenth of where it began, so the last steps of every
                    run are small ones, and a curve that flattens at its end shows the schedule ending
                    as much as a run reaching its limit. More passes, or another rate, could move any
                    row of the table.
                  </p>
                  {costs.length > 0 && (
                    <p>
                      What did the gain cost? Divide each run’s change on the other two sets by its
                      gain on the medical questions. On general conversations the price
                      is {listing(costs.map(c => `${f2(c.general)} for ${c.name}`))}. On pretraining
                      text it is {listing(costs.map(c => f2(c.pretraining)))}, in the same order.
                      {' '}A step between two runs counts here when it is more than twice its error. On
                      general conversations the price {priceTrend(costs.map(c => ({ name: c.name, value: c.general, error: c.generalError })))}.
                      On pretraining text it {priceTrend(costs.map(c => ({ name: c.name, value: c.pretraining, error: c.pretrainingError })))}.
                      {untouched.length > 0 && <> The change that {listing(untouched.map(r => (r.kind === 'every weight' ? 'the full run' : `rank ${r.rank}`)))} made to pretraining text is within twice its standard error of none.</>}
                      {' '}Both prices are for text the starting model may have been trained on, as said above.
                    </p>
                  )}
                </>
              )}
            </>
          );
        }}
      </Experiment>

      <h2 id="rank">Is the change low in rank?</h2>
      <p>
        The paper’s own evidence for its hypothesis is mostly of the kind just shown: small ranks do
        nearly as well as large ones. “To our surprise, a rank as small as one suffices for adapting
        both Wq and Wv on these datasets”, it reports, and concludes: “This suggests the update
        matrix ΔW could have a very small ‘intrinsic rank’.” A footnote adds the caution: “However,
        we do not expect a small r to work for every task or dataset”<Cite id="hu2022" />. The paper
        also compares the directions that adapters of different ranks and seeds find with one
        another, by the measure used at the end of this section. That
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
          const biggest = [...s.layers].sort((a, b) => b.share_of_all_change - a.share_of_all_change)[0];
          const others = s.layers.filter(l => l !== biggest);
          const againstRandom = s.layers.map(l => l.energy_in_top_directions[at(16)] / l.random_matrix_of_the_same_shape[at(16)]);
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
              <p>
                The largest share of the change, {pct(biggest.share_of_all_change, 1)}, is
                in <code>{biggest.layer}</code>{biggest.gets_an_adapter ? '' : ', which gets no adapter'},
                and {pct(biggest.energy_in_top_directions[at(16)], 1)} of the change there lies in 16
                directions{at(1) >= 0 ? <>, {pct(biggest.energy_in_top_directions[at(1)], 1)} in one</> : null}. {biggest.layer === 'embed_tokens' ? <>This is the table of token vectors, and the same matrix is the output layer: the first table of this lesson lists it as <code>lm_head</code>. </> : null}Why
                that matrix moved the most, and along so few directions, was not measured here. In every kind of matrix the top 16 directions hold more of the change
                than they would of random numbers, by a factor
                of {f1(Math.min(...againstRandom))} to {f1(Math.max(...againstRandom))}. {others.every(l => l.energy_in_top_directions[at(16)] < 0.5)
                  ? <>Outside <code>{biggest.layer}</code>, no kind of matrix has half of its change in its top 16 directions.</>
                  : <>Outside <code>{biggest.layer}</code>, some kinds of matrix also have half of their change in their top 16 directions.</>}
              </p>
            </>
          );
        }}
      </Experiment>
      <p>
        A spectrum describes the change. It does not say which part of the change the task needed.
        The size of an Adam step does not follow the size of the gradient, as lesson 7 found, so a
        direction that the loss barely depends on can be moved as far as one it depends on
        strongly, and a change may be spread over many directions for that reason alone. A closer test is to throw directions away.
        Keep only the largest pieces of every matrix’s change, add them to the released chat model,
        and score the result.
      </p>
      <Experiment<LoraResult>
        command={RUN}
        result="lora.json"
        what={<>The released chat model plus only the top directions of what full fine-tuning changed in each matrix, scored on the held-back medical questions, beside the adapter trained at the same rank. The normalisation gains, which are not matrices, keep their whole change. Changes are against the released chat model, per question, with standard errors.</>}
      >
        {d => {
          const s = d.spectrum;
          if (!s) return <NeedsResult command={RUN} />;
          const ranks = ranked(d), whole = s.full_update_cut_to_its_top_directions.find(row => row.directions_kept === null);
          const trained = (k: number | null) => ranks.find(r => r.rank === k);
          const cuts = s.full_update_cut_to_its_top_directions.filter(row => row.directions_kept !== null);
          const firstKeeping = (share: number) => (whole ? cuts.find(row => row.change / whole.change >= share)?.directions_kept : undefined);
          const versus = cuts.flatMap(row => {
            const adapter = trained(row.directions_kept);
            if (!adapter) return [];
            const e = end(adapter).held_out_medical;
            const together = row.held_out_loss_by_conversation ? paired(adapter.held_out_loss_by_conversation, row.held_out_loss_by_conversation) : null;
            const difference = together ? together.mean : e.change - row.change;
            const error = together ? together.se : Math.hypot(e.change_standard_error, row.change_standard_error);
            return [{ rank: adapter.rank, paired: Boolean(together), side: Math.abs(difference) <= 2 * error ? 'level' : difference < 0 ? 'ahead' : 'behind' }];
          });
          const cut16 = whole ? cuts.find(row => row.directions_kept === 16) : undefined;
          const full = fullRun(d);
          const shared = d.adapters_against_full_fine_tuning;
          const adaptedLayers = s.layers.filter(l => l.gets_an_adapter);
          const side = (name: string) => versus.filter(v => v.side === name).map(v => v.rank);
          const inAdapted = s.full_update_in_the_adapted_layers_only;
          const beyond = ranks.filter(r => end(r).held_out_medical.change < inAdapted.change - 2 * Math.hypot(end(r).held_out_medical.change_standard_error, inAdapted.change_standard_error));
          const matrices = s.layers.reduce((sum, l) => sum + l.matrices, 0);
          const adaptedMatrices = s.layers.filter(l => l.gets_an_adapter).reduce((sum, l) => sum + l.matrices, 0);
          const adapters = s.adapters.filter(a => !a.name.endsWith('_again')).sort((a, b) => a.rank - b.rank);
          const overChance = adapters.map(a => a.overlap_with_the_full_run / a.overlap_by_chance);
          const mostOverlap = Math.max(...adapters.map(a => a.overlap_with_the_full_run));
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
                <>
                  <p>
                    With every direction kept the change is {signed(whole.change)}, the full run’s own
                    result. Cut to its top directions, this much of that gain
                    remains: {listing(cuts.map(row => `${pct(row.change / whole.change)} with ${n(row.directions_kept ?? 0)} kept`))}.
                    Keeping the whole change in the query and output projections alone, and none of it
                    anywhere else, leaves {pct(inAdapted.change / whole.change)}.
                  </p>
                  <p>
                    {firstKeeping(0.5) && firstKeeping(0.9) ? <>The solution full fine-tuning arrived at is spread over many directions: the first cut that keeps half of its gain is the one with {n(firstKeeping(0.5) ?? 0)} directions in every matrix, and the first that keeps nine tenths is the one with {n(firstKeeping(0.9) ?? 0)}. </> : null}
                    {cut16 ? <>Its small directions are not idle: those beyond the top 16 of each matrix carry {pct(1 - cut16.change / whole.change)} of the gain. </> : null}
                    That describes one solution. It does not show that the task needs so many
                    directions, because nothing in full fine-tuning asks for a change of low rank.
                    The paper’s claim is about what is enough, and the test of that is the third
                    column. The two columns are not like for like: a cut to r directions keeps r in
                    each of the model’s {matrices} matrices, and an adapter of rank r has r in {adaptedMatrices} of
                    them.
                    {side('ahead').length > 0 && <> At {ranksNamed(side('ahead'))} the trained adapter lowered the loss more than the cut of the same size.</>}
                    {side('behind').length > 0 && <> At {ranksNamed(side('behind'))} it lowered it less.</>}
                    {side('level').length > 0 && <> At {ranksNamed(side('level'))} the two are within twice their standard errors of each other.</>}
                    {versus.some(v => !v.paired) && <> The errors of the two are combined here as if they were independent. Both are changes on the same questions, and if they rise and fall together from question to question the true error is smaller.</>}
                    {beyond.length > 0 && <> {beyond.length === ranks.length ? 'Every adapter' : `The adapters of ${ranksNamed(beyond.map(r => r.rank))}`} also
                      did more than the last row, which is all of full fine-tuning’s change to the same two kinds of
                      matrix. That row is therefore no ceiling for an adapter. Full fine-tuning spread
                      its work over every matrix, and an adapter, trained with the rest frozen, has to
                      do all of its work in those two kinds.</>}
                  </p>
                </>
              )}
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Adapter</th><th>Share of its change in its single largest direction</th><th>Its change, against the size of the matrix</th><th>Against the size of full fine-tuning’s change there</th><th>Overlap with full fine-tuning’s top directions</th><th>Overlap of random directions</th></tr></thead>
                  <tbody>
                    {adapters.map(a => (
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
                {' '}{overChance.every(x => x > 1)
                  ? <>At every rank the overlap is above that.</>
                  : <>The overlap is not above that at every rank.</>}
                {mostOverlap < 0.5 && <> It is also far from complete: at most {pct(mostOverlap, 1)} of an adapter’s r output directions lies inside full fine-tuning’s top r. The measure counts every direction alike, whatever its size.</>}
                {' '}Every run began from the same weights and read the same batches in the same order,
                so some of the overlap may come from the first gradients they shared, and need not mean
                that the task singles those directions out.
              </p>
              {shared && (
                <>
                  <p>
                    How far “inside” an adapter lies depends on where the line is drawn, and on
                    which side of the matrix is looked at. A matrix has output directions and input
                    directions, and for an adapter the input directions are the rows of A. The next
                    table repeats the measure on the input side, and against one fixed line for every
                    rank: the top {shared.fixed} directions of full fine-tuning’s change.
                  </p>
                  <div className="table-wrap">
                    <table className="data">
                      <thead><tr><th>Adapter</th><th>Output directions inside the top r</th><th>Input directions inside the top r</th><th>By chance</th><th>Output directions inside the top {shared.fixed}</th><th>Input directions inside the top {shared.fixed}</th><th>By chance</th></tr></thead>
                      <tbody>
                        {shared.adapters.map(a => (
                          <tr key={a.rank}>
                            <td>rank {a.rank}</td><td>{pct(a.output_side, 1)}</td><td>{pct(a.input_side, 1)}</td><td>{pct(a.by_chance, 1)}</td>
                            <td>{pct(a.output_side_inside_the_top_64, 1)}</td><td>{pct(a.input_side_inside_the_top_64, 1)}</td><td>{pct(a.by_chance_inside_the_top_64, 1)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p>
                    Against the fixed line, the output directions of the adapters
                    are {pct(Math.min(...shared.adapters.map(a => a.output_side_inside_the_top_64)))} to {pct(Math.max(...shared.adapters.map(a => a.output_side_inside_the_top_64)))} inside.
                    {adaptedLayers.length > 0 && s.directions.includes(d.defaults.rank) ? <> Full fine-tuning’s own change is not confined to its top directions either: its top {d.defaults.rank} hold {listing(adaptedLayers.map(l => `${pct(l.energy_in_top_directions[s.directions.indexOf(d.defaults.rank)], 1)} of its change to ${l.layer}`))}. So an adapter that lies outside the top r does not lie outside the change.</> : null}
                    {' '}On the input side the adapter of rank {shared.adapters[shared.adapters.length - 1].rank} shares {pct(shared.adapters[shared.adapters.length - 1].input_side, 1)} with the top r, where
                    chance gives {pct(shared.adapters[shared.adapters.length - 1].by_chance, 1)}.
                    {shared.cosine_of_A_between_the_medical_and_the_identity_adapter_of_rank_16 !== undefined ? <> A reason is at hand. A starts as random numbers and B as zero, and A moves little: the A matrices of two rank {d.defaults.rank} adapters that began from the same seed and were trained on different files, the medical conversations and the identity file that the end of this lesson turns to, still have a cosine of {f2(shared.cosine_of_A_between_the_medical_and_the_identity_adapter_of_rank_16)}. So the input directions of an adapter are largely the random ones it began with.</> : null}
                  </p>
                </>
              )}
              <p>
                The first column shows whether an adapter uses the rank it is given. {climbs(adapters.map(a => -a.energy_in_the_top_direction))
                  ? <>The share of its change in one direction falls at every step in rank, to {pct(adapters[adapters.length - 1].energy_in_the_top_direction, 1)} at rank {adapters[adapters.length - 1].rank}. A higher rank is used, though not evenly: an even spread over {adapters[adapters.length - 1].rank} directions would put {pct(1 / adapters[adapters.length - 1].rank, 1)} in each.</>
                  : <>The share of its change in one direction does not fall at every step in rank.</>}
                {' '}The adapters also differ in size as well as in rank. {climbs(adapters.map(a => a.relative_change))
                  ? <>Their change grows at every step, from {pct(adapters[0].relative_change, 2)} of the matrix at rank {adapters[0].rank} to {pct(adapters[adapters.length - 1].relative_change, 2)} at rank {adapters[adapters.length - 1].rank}</>
                  : <>Their change does not grow at every step in rank</>}{adapters.every(a => a.size_against_the_full_run > 1) ? ', and each is larger than full fine-tuning’s change to the same matrices' : ''}.
                Two settings are the likely reasons, and neither was varied here. The scale
                is {ranks.every(r => r.scaling === 1) ? '1 at every rank' : 'this code’s default'}, so nothing shrinks the update of a higher rank, and
                the adapters’ learning rate is {Math.round(d.defaults.learning_rate / d.defaults.full_fine_tuning_learning_rate)} times
                full fine-tuning’s.
                So the runs of this lesson cannot say whether a higher rank gained from having more
                directions or from making a larger change.
              </p>
              {whole && full && cut16 && (
                <p>
                  Is the change low in rank, then? The question has three readings, and the answers
                  differ. The change that full fine-tuning made is not low in rank: it is more
                  concentrated than random numbers, and still {pct(1 - cut16.change / whole.change)} of
                  its gain lies beyond the top 16 directions of each matrix. A change of low rank was
                  enough for part of the gain: rank {ranks[ranks.length - 1].rank} on two kinds of
                  matrix reached {pct(end(ranks[ranks.length - 1]).held_out_medical.change / end(full).held_out_medical.change)} of
                  it in one pass. Whether a low rank would be enough for all of it, these runs cannot
                  say, because the adapters and the full run differ in more than rank: in the size of
                  the change, in the learning rate, and in which matrices may move.
                </p>
              )}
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
          { at: 'module.lora.load_state_dict(lora_state, strict=False)', text: 'strict=False, as in the loaders of lesson 8: a file with missing or misnamed keys loads without complaint, and the adapter keeps its starting values, which make it do nothing.' },
          { at: "lora_state = {f'{clean_name}.lora.{k}': v.cpu().half() if k.endswith('.weight') else v.cpu().float()", text: 'A and B are written as 16-bit floats, like every weight file of this repository. The scale is written beside them.' },
          { at: 'load_lora(model, lora_path)', text: 'merge_lora too expects a model that already has adapters on it.' },
          { at: 'delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()', text: 'Here, and only here, the matrix BA is formed. It has the shape of the layer’s own matrix.' },
          { at: "state_dict[f'{name}.weight'] += delta.cpu()", text: 'W0 + BA. The file that is saved has no adapters in it and loads into the plain model.' },
          { at: "state_dict[f'{name}.weight'] = state_dict[f'{name}.weight'].half()", text: 'The sum is rounded to 16 bits. A change smaller than half the spacing of the 16-bit values at that weight is lost, as lesson 8 measured for a whole run.' },
        ]}
      />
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
                the base model (an average over all tokens, as a trainer averages a batch; the tables
                above average over questions, which gives {f3(d.base.held_out_medical.loss)}), {c.held_out_loss.base_with_adapter.toFixed(4)} with the adapter loaded
                and {c.held_out_loss.merged.toFixed(4)} after merging.
              </p>
              {released.length > 0 && (
                <p>
                  The adapter files the repository’s author
                  released, {listing(released.map(w => `${w.name.replace(/^released /, 'the ')} of rank ${w.rank} with ${w.keys_in_the_file} entries`))}, have
                  fewer entries than a file this code writes at the same number of
                  layers, {c.adapter_file_keys}: they hold A and B and no scale. They load
                  because <code>load_lora</code> is not strict, and the scale they are given is the one
                  that <code>apply_lora</code> was called with. A file like these from an adapter
                  trained at another scale would load as silently and be wrong. A file written by
                  today’s <code>save_lora</code> carries its scale, and <code>load_lora</code> puts
                  it back.
                </p>
              )}
              <p>
                That makes the three ways to misuse an adapter file, and none of them raises an error.
                One: load it onto a model that <code>apply_lora</code> was never called on. Two: load
                a file whose names do not match the model’s. Three: load a file that holds no scale
                onto adapters that were applied with a scale other than the one it was trained at.
              </p>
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
          const named = (w: Writer) => w.replies.filter(r => inFile.has(r.question) && /minimind/i.test(r.text)).length;
          const asked = questions.filter(q => inFile.has(q)).length;
          const writer = (name: string) => writers.find(w => w.name === name);
          const start = writers[0], short = writer('local_lora_identity_10_epochs'), long = writer('local_lora_identity_50_epochs');
          const released = writer('released identity adapter'), medical = writer('released medical adapter'), ranked16 = writer('local_lora_medical_rank16');
          const last = questions.length - 1;
          const alike = long && released ? long.replies.map((r, i) => i).filter(i => long.replies[i].text === released.replies[i].text) : [];
          const alikeAndNew = alike.filter(i => long && long.replies[i].text !== start.replies[i].text);
          const weights = d.identity_adapters_compared;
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
                      {i < questions.length - 1 ? (inFile.has(question) ? ', a question that is in the identity file' : ', a question that is not in the identity file in these words') : ', the first held-back medical question'}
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
              {short && long && released && (
                <>
                  <p>
                    {asked} of the questions above are in the identity file. The starting model
                    answers {named(start)} of them with the name MiniMind, the adapter trained
                    for {short.epochs} epochs {named(short)}, the adapter trained
                    for {long.epochs} epochs {named(long)} and the released adapter {named(released)}.
                    The default {short.epochs} epochs brought the loss on the file
                    from {f2(start.identity_file_loss)} to {f2(short.identity_file_loss)}, and {long.epochs} epochs
                    to {f2(long.identity_file_loss)}. With {n(d.data.identity_conversations)} conversations
                    and {d.defaults.batch_size} to a batch, an epoch is {Math.ceil(d.data.identity_conversations / d.defaults.batch_size)} steps.
                  </p>
                  <p>
                    The adapter trained here for {long.epochs} epochs and the released one behave
                    much alike: a loss on the file of {f3(long.identity_file_loss)} and {f3(released.identity_file_loss)}
                    {long.general_conversations && released.general_conversations && long.pretraining_texts && released.pretraining_texts
                      ? <>, and changes of {signed(long.general_conversations.change)} and {signed(released.general_conversations.change)} on general conversations and {signed(long.pretraining_texts.change)} and {signed(released.pretraining_texts.change)} on pretraining text</> : null}.
                    {' '}{alike.length} of the {questions.length} replies above are the same word for
                    word. That counts for less than it seems: {alike.length - alikeAndNew.length} of
                    them the starting model gives too, and the other {alikeAndNew.length} are {new Set(alikeAndNew.map(i => long.replies[i].text)).size} different
                    texts, one of them a sentence that stands as an answer in the identity file itself.
                    {long.replies[last].text === released.replies[last].text && long.replies[last].text !== start.replies[last].text ? <> The reply that carries weight is the last one, the same new answer to a medical question that the file never asks.</> : null}
                  </p>
                  {weights && weights[`${long.epochs}_epochs`] && weights[`${short.epochs}_epochs`] && (
                    <p>
                      As weights the two are not the same adapter. Their A matrices have a cosine
                      of {signed(weights[`${long.epochs}_epochs`].cosine_of_the_two_A)}, so they did not begin from the same random
                      numbers, and their changes BA have a cosine
                      of {f2(weights[`${long.epochs}_epochs`].cosine_of_the_two_changes)}. What does agree is the size of the
                      change: the one trained here is {f3(weights[`${long.epochs}_epochs`].size_against_the_released_adapter)} times
                      the released one’s, where the adapter trained for {short.epochs} epochs
                      is {f2(weights[`${short.epochs}_epochs`].size_against_the_released_adapter)} times it.
                      The README does not say how many epochs the released file was trained for. The
                      two are alike in what they do and in how far they moved, and that is all this
                      shows.
                    </p>
                  )}
                  <p>
                    {long.general_conversations && released.general_conversations && ranked16?.general_conversations
                      ? <>{[long, released].every(w => w.general_conversations && w.general_conversations.change > 2 * w.general_conversations.change_standard_error) ? 'Learning one name was not free. ' : ''}The two identity adapters that learned the name changed the loss on general conversations by {signed(long.general_conversations.change)} and {signed(released.general_conversations.change)}; the rank {d.defaults.rank} adapter trained on the medical conversations changed it by {signed(ranked16.general_conversations.change)}.</> : null}
                    {long.replies[last].text !== start.replies[last].text && <> The identity adapter also changed the answer to the medical question, which its file never mentions.</>}
                    {medical?.held_out_medical && medical.general_conversations
                      ? <> The released medical adapter is the far end of the same trade: {signed(medical.held_out_medical.change)} on the held-back questions, which it probably trained on, for {signed(medical.general_conversations.change)} on general conversations. Its replies to the questions about identity are printed above.</> : null}
                    {' '}Each reply is one completion of one question, taking the most probable token
                    every time. The replies illustrate the losses in the table and measure nothing by
                    themselves.
                  </p>
                </>
              )}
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
          more in the product. This repository’s default, α equal to the rank, keeps the scale at 1
          at every rank. That is not the paper’s setting: there α stays fixed, so the scale falls
          as the rank grows. Here nothing shrinks the update of a higher rank, and the adapters of
          this lesson grew in size with their rank.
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
      <Check question="A change spread over hundreds of directions sounds like the opposite of low rank. Why does that alone not refute the paper’s hypothesis?">
        <p>
          Because the hypothesis is about what the task needs, and a spectrum shows what the
          optimizer did. The size of an Adam step does not follow the size of the gradient, so the
          optimizer can spread a change over directions the loss hardly depends on. A closer test is
          to remove directions and score the model, which is the second table of that section. Even
          that describes one solution, found by a method that was never asked for a low rank. The
          direct test is to train under the limit, which is what an adapter does.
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
