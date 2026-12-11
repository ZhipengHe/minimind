import modelSource from '@repo/model/model_minimind.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { GatedUnit, LoadBar, RoutingStrip, UnitExplorer, gloss, visible, type RouteExample, type Unit } from './FeedForwardDemos';
import './feedforward.css';

interface GateRow {
  layer: number; gate_below_zero: number; gate_activation_mean: number; negative_share: number;
  top_tenth_share: number; hidden_rms: number; gate_up_correlation: number;
  second_reading_below_zero: number; energy_at_positive_first_reading: number; median_share_on_a_unit_s_weaker_sign: number;
}
interface MemoryRow {
  layer: number; next_is_top_promoted: number; next_in_promoted: number;
  shuffled_next_is_top_promoted: number; shuffled_next_in_promoted: number;
  either_sign_next_is_top_promoted: number; either_sign_next_in_promoted: number;
  either_sign_shuffled_next_is_top_promoted: number; either_sign_shuffled_next_in_promoted: number;
  largest_activations_that_are_negative: number;
  /** The either-sign test again, with the kept activations divided by their sign. */
  either_sign_by_sign: Record<'positive' | 'negative', { kept_activations: number; next_is_top_promoted: number; next_in_promoted: number }>;
}
interface Spread { mean: number; lowest: number; highest: number }
interface Tracked { group: string; piece: string; expert: number; share: number }
interface PaddedRow {
  layer: number; load_real_tokens: number[]; load_padding: number[]; load_all_positions: number[];
  balance_term_real_tokens: number; balance_term_all_positions: number;
}
interface RouteRow {
  layer: number; most_routed_tokens: { piece: string; times: number; share_of_that_token: number }[][]; tracked_tokens: Tracked[];
  load: number[]; mean_probability: number[]; top_probability_mean: number; entropy_bits: number; balance_term: number;
  same_token_same_expert: number; same_token_same_expert_if_shuffled: number; largest_load_among_those_tokens: number;
}
interface FeedForwardResult {
  shape: {
    hidden_size: number; intermediate_size: number; activation: string; width_rule_value: number; has_bias: boolean;
    parameters: number; classic_width: number; classic_parameters: number; matched_width: number; matched_parameters: number;
    model_parameters: number; layers: number;
  };
  dense: {
    texts: number; tokens_each: number; positions: number; recomputation_max_error: number; gate: GateRow[];
    memory: { strongest_positions_per_unit: number; promoted_tokens_per_unit: number; shuffles: number; layers: MemoryRow[] };
    units: { layer: number; best_considered: number; best_promoting_a_partial_character: number; best_promoting_and_firing_on_a_partial_character: number; list: Unit[] };
  };
  moe: {
    conversations: number; tokens_each: number; real_tokens: number; graded_tokens: number;
    sizes: {
      experts: number; experts_per_token: number; expert_width: number; balance_coefficient: number; parameters: number;
      dense_parameters: number; feed_forward_parameters_per_block: number; router_parameters_per_block: number; one_expert_parameters: number;
    };
    dense_loss: number; loss: number; unweighted_output_max_error: number;
    paired: { conversations: number; mean_difference: number; standard_error: number; conversations_where_mixture_is_lower: number };
    routing: RouteRow[];
    same_token_test: { minimum_occurrences: number; tokens: number; distinct_tokens: number; share_of_positions: number; shuffles: number };
    overrides: {
      as_routed: number; second_choice_everywhere: number; third_choice_everywhere: number; last_choice_everywhere: number;
      another_expert_everywhere: number; second_choice_in_one_block: number[]; third_choice_in_one_block: number[];
      last_choice_in_one_block: number[]; another_expert_in_one_block: number[];
      output_removed_everywhere: number; output_averaged_everywhere: number; output_removed_in_one_block: number[]; output_averaged_in_one_block: number[];
      loss_from_token_frequencies_alone: number; loss_of_a_uniform_guess: number;
    };
    padding: { conversations: number; tokens_each: number; padding_share: number; layers: PaddedRow[] };
    training: {
      conversations: number; tokens_each: number; balance_loss: number; task_loss: number; balance_loss_if_even: number; balance_loss_if_one_expert: number;
      router_gradient_from_task_loss: number; router_gradient_from_balance_loss: number;
      /** The same two gradients on several batches of the same size, the first being the batch above. */
      over_batches: {
        batches: number; ratio_lowest: number; ratio_highest: number; ratio_of_the_averaged_gradients: number;
        cosine_between_batches_task: Spread; cosine_between_batches_balance: Spread;
      };
    };
    example: RouteExample;
  };
}

const RUN = 'uv run --python .venv python learn/lab/feedforward.py';
const { Cite, Sources } = makeReferences(pickReferences([
  'vaswani2017', 'dauphin2017', 'shazeer2020', 'hendrycks2016', 'elfwing2018', 'ramachandran2017', 'geva2021',
  'jacobs1991', 'shazeer2017', 'fedus2022', 'bengio2013',
]));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const range = (values: number[], show: (v: number) => string) => `${show(Math.min(...values))} to ${show(Math.max(...values))}`;
const times = (v: number, digits = 2) => `${v.toLocaleString('en', { maximumSignificantDigits: digits })} times`;
/** Which of three options a share falls in: below the first bound, below the second, or above. */
const bucket = (v: number, low: number, high: number) => (v < low ? 0 : v < high ? 1 : 2);

export default function FeedForward() {
  const data = useResult<FeedForwardResult>('feedforward.json');
  const shape = data?.shape;
  const lastMemory = data?.dense.memory.layers[data.dense.memory.layers.length - 1];
  return (
    <>
      <header className="head">
        <h1>Feed-forward and MoE</h1>
        <div className="head__meta">
          <span>Lesson <b>5 of 14</b></span>
          <span>Reads <b>model/model_minimind.py</b></span>
          <span>Needs <b>the released pretrained and fine-tuned weights, dense and MoE</b></span>
        </div>
      </header>
      <p className="lede">
        Attention moves information between positions. The feed-forward layer is where each position works on
        what it has gathered, alone, and it is where {shape ? pct(shape.layers * shape.parameters / shape.model_parameters) : 'most'} of
        this model’s parameters sit. This lesson reads its few lines, tests what its units do in the released
        weights, and then reads the variant that keeps four copies of the layer and sends each token to one of
        them: the mixture of experts.
      </p>

      <h2 id="layer">A small network at every position</h2>
      <p>
        In the original Transformer every block has, after attention, “a fully connected feed-forward network,
        which is applied to each position separately and identically”<Cite id="vaswani2017" />. It is two
        linear maps with a ReLU between them, wider in the middle than at the ends: 512 numbers in, 2,048
        inside, 512 out.
      </p>
      <Tex block>{'\\mathrm{FFN}(x) \\;=\\; W_2\\,\\max(0,\\; W_1 x + b_1) + b_2'}</Tex>
      <p>
        The reason it is needed is visible in lesson 4’s formula. Once the attention weights are fixed, the
        output of attention is a weighted average of linear maps of the inputs. All of its nonlinearity is in
        choosing where to look. Something else has to compute on what was found, and the feed-forward layer
        is that something: the same small network run at every position, with no view of the others.
      </p>
      <p>
        It helps to read the formula one inner unit at a time. Unit <Tex>{'i'}</Tex> owns one row
        of <Tex>{'W_1'}</Tex>, call it <Tex>{'k_i'}</Tex>, and one column of <Tex>{'W_2'}</Tex>, call
        it <Tex>{'v_i'}</Tex>. Leaving the two biases aside,
      </p>
      <Tex block>{'\\mathrm{FFN}(x) \\;=\\; \\sum_i a_i\\, v_i, \\qquad a_i = \\max(0,\\; k_i \\cdot x)'}</Tex>
      <p>
        Each unit reads the stream with one vector and, in proportion to what it read, adds another vector to
        the stream. The layer’s output is the sum of those additions. The whole lesson rests on this
        picture: a unit is a detector joined to something it writes.
      </p>

      <h2 id="gated">The gated form in this repository</h2>
      <p>
        The layer here has three matrices instead of two, and no ReLU. Two of them read the stream, the
        results are multiplied unit by unit, and the third writes back:
      </p>
      <Tex block>{'\\mathrm{FFN}(x) \\;=\\; W_{\\text{down}}\\Big( \\mathrm{SiLU}(W_{\\text{gate}}\\, x) \\odot W_{\\text{up}}\\, x \\Big), \\qquad \\mathrm{SiLU}(z) = z\\,\\sigma(z)'}</Tex>
      <p>
        Multiplying one linear reading by a squashed second reading came from convolutional language models,
        where it was introduced as a simplified gating mechanism<Cite id="dauphin2017" />.
        A short note of 2020 put the same product into the Transformer’s feed-forward layer and tried
        several functions on the gated side<Cite id="shazeer2020" />. With the sigmoid replaced by{' '}
        <Tex>{'z\\,\\sigma(z)'}</Tex> the variant is called SwiGLU, after Swish, the name an automated search
        for activation functions gave that function<Cite id="ramachandran2017" />. The function has two
        earlier sources. The paper that introduced the GELU names it too, as “what we call the Sigmoid
        Linear Unit (SiLU)”<Cite id="hendrycks2016" />, and work on reinforcement learning proposed it as the
        sigmoid-weighted linear unit<Cite id="elfwing2018" />. PyTorch and this code call it SiLU.
      </p>
      <Predict
        id="ffn-width"
        question="A two-matrix layer on a stream of 768 numbers has an inner width of 4 × 768 = 3,072. A gated layer has three matrices. What inner width gives it the same number of parameters?"
        answer={{ kind: 'number', value: 2048, tolerance: 0 }}
        after={shape ? (
          <>
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Feed-forward layer on a stream of {n(shape.hidden_size)}</th><th>Matrices</th><th>Inner width</th><th>Parameters</th></tr></thead>
                <tbody>
                  <tr><td>Classic, two matrices</td><td>2</td><td>{n(shape.classic_width)}</td><td>{n(shape.classic_parameters)}</td></tr>
                  <tr><td>Gated, matched to it</td><td>3</td><td>{n(shape.matched_width)}</td><td>{n(shape.matched_parameters)}</td></tr>
                  <tr><td>Gated, as built here</td><td>3</td><td>{n(shape.intermediate_size)}</td><td>{n(shape.parameters)}</td></tr>
                </tbody>
              </table>
            </div>
            <p>
              The last row is this repository’s layer, read in the code below. It
              is {pct(shape.parameters / shape.classic_parameters - 1)} larger than the classic one it replaces.
              Over {shape.layers} blocks that
              is {n(shape.layers * shape.parameters)} of the model’s {n(shape.model_parameters)} parameters. That
              share says where the numbers are. It does not say where any particular piece of knowledge is.
            </p>
          </>
        ) : <NeedsResult command={RUN} />}
      >
        <p>
          2,048. Two matrices of <Tex>{'d \\times 4d'}</Tex> hold <Tex>{'8d^2'}</Tex> numbers. Three matrices of
          width <Tex>{'w'}</Tex> hold <Tex>{'3dw'}</Tex>, and the two are equal
          at <Tex>{'w = 8d/3'}</Tex>. This is the rule the note itself used: “we reduce the number of hidden
          units … by a factor of 2/3 when comparing these layers to the original two-matrix
          version”<Cite id="shazeer2020" />, from 3,072 to 2,048 in its experiments. On that equal footing the
          gated variants reached slightly better perplexity than ReLU, and the note is frank about why: “We
          offer no explanation as to why these architectures seem to work; we attribute their success, as all
          else, to divine benevolence.”
        </p>
      </Predict>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'self.intermediate_size = kwargs.get(', lines: 1 },
          { from: 'class FeedForward(nn.Module):', to: 'return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))' },
        ]}
        notes={[
          { at: 'self.intermediate_size = kwargs.get(', text: 'The inner width: 768 × π, rounded up to a multiple of 64, which is 2,432. The code gives no reason for π. It is wider than a gated layer matched to the classic one, as the table above shows.' },
          { at: 'self.gate_proj = nn.Linear(', text: 'The first reading. Its result goes through SiLU. No bias, like every linear layer of this model.' },
          { at: 'self.down_proj = nn.Linear(', text: 'The matrix that writes back to the stream. Each of its 2,432 columns is what one unit adds.' },
          { at: 'self.up_proj = nn.Linear(', text: 'The second reading, used as it is. The three names match those of the same layer in the Hugging Face Llama code; “up” and “gate” both go from 768 to 2,432.' },
          { at: 'return self.down_proj(', text: 'The whole layer in one line: activate one reading, multiply by the other, write the product back.' },
        ]}
      />
      <p>
        What changes in a single unit is easiest to see by moving its two readings by hand. The figure draws
        three activation functions: ReLU, SiLU and, for comparison, the
        GELU, <Tex>{'z\\,\\Phi(z)'}</Tex> with <Tex>{'\\Phi'}</Tex> the standard Gaussian cumulative distribution
        function<Cite id="hendrycks2016" />.
      </p>
      <GatedUnit />
      <p>
        A ReLU unit computes one reading and clips it. Its activation is never negative, so it can only add
        its output vector, never subtract it. A gated unit multiplies two readings of the stream, which gives
        it two things the ReLU unit lacks: the product responds to two features being present together, and
        its sign is free.
      </p>
      {data ? (
        <Predict
          id="ffn-negative"
          question="In the trained model, what share of the squared activation inside a feed-forward layer is carried by units whose activation is negative at that moment?"
          answer={{ kind: 'choice', options: ['Almost none: SiLU is close to zero for negative inputs', 'About half', 'Nearly all of it'], correct: bucket(data.dense.gate[data.dense.gate.length - 1].negative_share, 0.2, 0.8) }}
        >
          <p>
            {range(data.dense.gate.map(g => g.negative_share), v => pct(v, 1))} depending on the block. The first
            option describes the gated side only, and the script checks both halves of the explanation.
            From {range(data.dense.gate.map(g => g.energy_at_positive_first_reading), v => pct(v, 1))} of the squared
            activation, depending on the block, sits where the first reading is positive. The second reading,
            which then sets the sign, is below zero
            at {range(data.dense.gate.map(g => g.second_reading_below_zero), v => pct(v, 1))} of all pairs of unit and
            position. That is the layer as a whole. A single unit is less even: for the
            median unit, the sign it uses less
            carries {range(data.dense.gate.map(g => g.median_share_on_a_unit_s_weaker_sign), v => pct(v))} of its squared
            activation, depending on the block. So the typical unit writes in both directions, unequally, and
            an analysis that looks only at where a unit is most positive, like the first one in the next
            section, misses part of what it does.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<FeedForwardResult>
        command={RUN}
        result="feedforward.json"
        what="The script runs the released pretrained model over a sample of pretraining text and records, in every block, the two readings of every unit at every position. It first checks that multiplying them and applying the third matrix reproduces the layer’s own output."
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr><th>Block</th><th>First reading below zero</th><th>Mean of SiLU(first reading)</th><th>Squared activation with a minus sign</th><th>Squared activation in the strongest tenth of units</th><th>RMS of the activations</th></tr>
                </thead>
                <tbody>
                  {d.dense.gate.map(g => (
                    <tr key={g.layer}><td>{g.layer}</td><td>{pct(g.gate_below_zero)}</td><td>{g.gate_activation_mean.toFixed(2)}</td><td>{pct(g.negative_share)}</td><td>{pct(g.top_tenth_share)}</td><td>{g.hidden_rms.toFixed(2)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p>
              Measured on {n(d.dense.positions)} positions
              ({d.dense.texts} texts of {d.dense.tokens_each} tokens, leaving out the first and last position of
              each); {d.dense.recomputation_max_error === 0
                ? 'the recomputed output is identical to the layer’s own'
                : `the recomputed output differs from the layer’s own by at most ${d.dense.recomputation_max_error.toExponential(0)}`}. Three
              things are worth reading off. The layer is not sparse in the way a ReLU layer is, since no
              activation is exactly zero, yet the strongest tenth of the units at a position carry, on
              average, {range(d.dense.gate.map(g => g.top_tenth_share), v => pct(v))} of the squared activation.
              The first reading is below zero for {pct(d.dense.gate[0].gate_below_zero)} of the units in the
              first block and for {pct(d.dense.gate[d.dense.gate.length - 1].gate_below_zero)} in the last. And the
              activations grow with depth, by a factor
              of {(d.dense.gate[d.dense.gate.length - 1].hidden_rms / d.dense.gate[0].hidden_rms).toFixed(0)} from
              the first block to the last. These are measurements of this one model; nothing here says why
              training arrived at them.
            </p>
            <p>
              One more number rules out a simple reading of the product. If the two matrices had learned the
              same thing, a unit would compute roughly a square of one reading. They have not: across units,
              the correlation between the two readings has an average size
              of {range(d.dense.gate.map(g => g.gate_up_correlation), v => v.toFixed(2))}. The two readings of a
              unit are nearly uncorrelated, so the product combines two different features.
            </p>
          </>
        )}
      </Experiment>

      <h2 id="units">Units as detectors that write</h2>
      <p>
        If a unit reads a pattern and writes a vector, the layer can be seen as a memory: the reading vectors
        are keys, the written vectors are values, and the output is a sum of the values whose keys matched.
        A study of a 16-layer ReLU language model argued for exactly this view, that “feed-forward layers in
        transformer-based language models operate as key-value memories”<Cite id="geva2021" />. It found that
        the inputs which activate a unit most tend to share a pattern a person can name, and that in the upper
        layers the value of a unit, read as a preference over the vocabulary, agrees with the token that
        actually followed those inputs far more often than chance. The size of that agreement is worth
        keeping in mind before guessing at this model’s: “the agreement rate is close to zero in the lower
        layers (1-10)”, and from layer 11 it “quickly rises until 3.5%”<Cite id="geva2021" />.
      </p>
      <p>
        The test carries over with two adjustments. A gated unit has two keys, the rows
        of <code>gate_proj</code> and <code>up_proj</code>, so the script does not look at the keys at all:
        it finds, for every unit, the {data?.dense.memory.strongest_positions_per_unit ?? 5} positions in the
        sample where the unit’s activation is largest. And the value is read the way lesson 3 read the
        stream: the unit’s column of <code>down_proj</code> is scaled by the final norm’s gains and scored
        against every token by the output matrix, giving the tokens the unit raises when it fires. The
        question is then whether the token that really came next at those positions is one the unit raises.
        The control shuffles the pairing, comparing the positions of one unit with the raised tokens of
        another.
      </p>
      <Predict
        id="ffn-agreement"
        question="Take the units of the last block. At the positions where a unit fires hardest, how often is the real next token the single token that unit raises most?"
        answer={{ kind: 'choice', options: ['Less than 5% of the time', 'Between 5% and 30% of the time', 'More than 30% of the time'], correct: lastMemory ? bucket(lastMemory.next_is_top_promoted, 0.05, 0.3) : 0 }}
      >
        <p>
          {lastMemory
            ? <>{pct(lastMemory.next_is_top_promoted, 2)} of the time. That is small, and it is still about {times(lastMemory.next_is_top_promoted / lastMemory.shuffled_next_is_top_promoted, 1)} the rate of the shuffled control.</>
            : <>Rarely.</>}{' '}
          No single unit predicts the next token. A position has hundreds of units active at once and eight
          blocks of them, with attention in between, and the prediction is what all of those writes add up to.
          The memory picture is a statement about a tendency across thousands of units, not about what any one
          of them does on its own.
        </p>
      </Predict>
      <Experiment<FeedForwardResult>
        command={RUN}
        result="feedforward.json"
        what={<>For each block, the share of (unit, position) pairs at which the real next token is the unit’s most raised token, and the share at which it is among the unit’s ten most raised. “Shuffled” pairs each unit’s positions with another unit’s raised tokens, averaged over {data?.dense.memory.shuffles ?? 'several'} shuffles.</>}
      >
        {d => {
          const rows = d.dense.memory.layers;
          const last = rows[rows.length - 1];
          // The either-sign test divided by sign: the gap between the two rates and its standard error.
          const sign = last.either_sign_by_sign;
          const signGap = sign.negative.next_is_top_promoted - sign.positive.next_is_top_promoted;
          const signError = Math.sqrt((['positive', 'negative'] as const).reduce(
            (s, k) => s + (sign[k].next_is_top_promoted * (1 - sign[k].next_is_top_promoted)) / sign[k].kept_activations, 0));
          const early = rows.slice(0, Math.floor(rows.length / 2));
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr><th>Block</th><th>Next token is the most raised</th><th>Shuffled</th><th>Next token is among the {d.dense.memory.promoted_tokens_per_unit} most raised</th><th>Shuffled</th></tr>
                  </thead>
                  <tbody>
                    {rows.map(m => (
                      <tr key={m.layer}><td>{m.layer}</td><td>{pct(m.next_is_top_promoted, 2)}</td><td>{pct(m.shuffled_next_is_top_promoted, 2)}</td><td>{pct(m.next_in_promoted, 2)}</td><td>{pct(m.shuffled_next_in_promoted, 2)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                The shape matches the study: almost nothing in the lower blocks, then a rise that is steepest
                at the end. In block {last.layer} the next token is among a unit’s {d.dense.memory.promoted_tokens_per_unit} most raised
                at {pct(last.next_in_promoted, 1)} of its strongest positions,
                against {pct(last.shuffled_next_in_promoted, 2)} for the control. The rates themselves should
                not be compared with the 3.5% above, because that test used one position per unit, a ReLU
                layer and a different vocabulary.
              </p>
              <p>
                In blocks 1 to {early.length} the two top-ten columns differ by a factor of
                about {(early.reduce((s, m) => s + m.next_in_promoted / m.shuffled_next_in_promoted, 0) / early.length).toFixed(0)},
                and the most-raised columns are too close to zero to compare. That does not mean those units do nothing. One
                reading is that what they write is not yet expressed in the coordinates of the output, which is
                the same caveat lesson 3 attached to reading the stream early.
              </p>
              <p>
                Every row so far looks only at where a unit is most positive. The script repeats the test on
                each unit’s largest activations of either sign, of
                which {pct(last.largest_activations_that_are_negative)} are negative in block {last.layer}. A negative
                activation pushes the unit’s output direction backwards, so there the tokens it raises are the
                ones the direction lowers most. Counted this way, the next token is the most raised one
                at {pct(last.either_sign_next_is_top_promoted, 2)} of positions in block {last.layer} (control {pct(last.either_sign_shuffled_next_is_top_promoted, 2)})
                and among the {d.dense.memory.promoted_tokens_per_unit} most raised
                at {pct(last.either_sign_next_in_promoted, 1)} (control {pct(last.either_sign_shuffled_next_in_promoted, 2)}).
                Counting the negative activations as well raises the rate, and the split by sign shows why.
                Of the {n(sign.positive.kept_activations + sign.negative.kept_activations)} activations this test
                keeps in block {last.layer}, {n(sign.positive.kept_activations)} are positive
                and {n(sign.negative.kept_activations)} negative, and the next token is the most raised one
                at {pct(sign.positive.next_is_top_promoted, 2)} of the first and {pct(sign.negative.next_is_top_promoted, 2)} of
                the second. The two signs differ by {(Math.abs(signGap) * 100).toFixed(1)} points with a standard
                error of {(signError * 100).toFixed(1)}, so {Math.abs(signGap) < 2 * signError
                  ? 'neither can be said to agree more often than the other'
                  : `the ${signGap > 0 ? 'negative' : 'positive'} side agrees somewhat more often`}. The rate is
                higher than in the positive-only rows ({pct(last.next_is_top_promoted, 2)}) because the two tests
                keep different positions: here a unit’s weaker positive activations give way to stronger
                negative ones. The agreement sits in a unit’s largest activations of whichever sign.
              </p>
            </>
          );
        }}
      </Experiment>
      {data ? (
        <>
          <p>
            Here are {data.dense.units.list.length} units of block {data.dense.units.layer} to look at. They are an
            excerpt, and a chosen one: {data.dense.units.list.filter(u => u.chosen === 'fits best').length} are the units for
            which the picture fits best among those whose tokens can be printed,
            and {data.dense.units.list.filter(u => u.chosen !== 'fits best').length} were drawn at random from the rest of
            those as a comparison. The restriction to printable tokens matters. Of
            the {data.dense.units.best_considered} best-fitting units of the
            block, {data.dense.units.best_promoting_a_partial_character} raise a fragment of a multi-byte
            character first, and {data.dense.units.best_promoting_and_firing_on_a_partial_character} of those also fire
            on such a fragment at most of their strongest positions. Completing the characters that lesson
            1’s tokenizer split is a visible part of what this layer does at the output.
          </p>
          <UnitExplorer units={data.dense.units.list} layer={data.dense.units.layer} />
          <p>
            The descriptions under each unit are a reading of a handful of examples, not a finding. What the random
            units show is the more instructive part: some of them fire on a pattern that is just as easy to
            name, and still raise tokens unrelated to what follows. A unit that detects something is common. A
            unit whose write lines up with the next token is the exception, even in the last block.
          </p>
        </>
      ) : <NeedsResult command={RUN} />}

      <h2 id="moe">A mixture of experts</h2>
      <p>
        One feed-forward layer handles every token: punctuation, Python, a role name in the chat template.
        The oldest alternative is to keep several networks and let the input decide which one answers. In its
        original form this was “a new supervised learning procedure for systems composed of many separate
        networks, each of which learns to handle a subset of the complete set of training
        cases”<Cite id="jacobs1991" />, with a gating network deciding which one answers. The idea returned at
        scale as a layer inside a language model, “consisting of up to thousands of feed-forward
        sub-networks”, of which a trainable gate picks a few for each input<Cite id="shazeer2017" />. The
        appeal is that parameters and computation come apart: the model holds many experts and pays for the
        few it runs. The Switch Transformer took this to its limit inside the Transformer block with “a
        simplified strategy where we route to only a <em>single</em> expert”<Cite id="fedus2022" />.
      </p>
      <p>
        That last form is the model for what <code>use_moe=True</code> builds here, with one departure
        that a later section takes apart. Each block’s feed-forward layer is
        replaced by four copies of it, the experts, plus a router: one linear map from the stream to four
        scores. Each token goes to the expert with the highest score, and only that expert runs. This lesson
        calls the map the router, although the code names it <code>gate</code>, to keep it apart from
        the <code>gate_proj</code> inside every expert.
      </p>
      {data ? (
        <Predict
          id="ffn-moe-cost"
          question="Every expert is as large as the dense model’s feed-forward layer, there are four per block, and each token uses one. Compared with the dense model, what does the mixture cost?"
          answer={{ kind: 'choice', options: ['About four times the parameters and four times the computation', 'About three times the parameters and nearly the same computation per token', 'The same parameters, a quarter of the computation'], correct: 1 }}
        >
          <p>
            {n(data.moe.sizes.parameters)} parameters against {n(data.moe.sizes.dense_parameters)}, a factor
            of {(data.moe.sizes.parameters / data.moe.sizes.dense_parameters).toFixed(1)}. It is not 4 because
            attention and the embedding are not copied. The computation per token is that of the dense model
            plus the router, which is {n(data.moe.sizes.router_parameters_per_block)} numbers per block. What
            does grow with the parameters is memory, the size of the file, and the amount of training each
            expert needs, since each one now sees only part of the data.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'self.num_experts = kwargs.get(', lines: 5 },
          { from: 'class MOEFeedForward(nn.Module):', to: 'return y.view(batch_size, seq_len, hidden_dim)' },
        ]}
        notes={[
          { at: 'self.num_experts_per_tok = kwargs.get(', text: 'One expert per token by default. The code also supports more, with their outputs mixed.' },
          { at: 'self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)', text: 'The router: four vectors of 768 numbers. A token’s score for an expert is a dot product with that expert’s vector.' },
          { at: 'self.experts = nn.ModuleList(', text: 'Four complete feed-forward layers, each exactly the class read above.' },
          { at: 'scores = F.softmax(self.gate(x_flat), dim=-1)', text: 'Four probabilities per token. They are used twice: to choose, and later in the balance loss.' },
          { at: 'topk_weight, topk_idx = torch.topk(', text: 'With one expert per token this is an argmax: the index of the chosen expert and its probability.' },
          { at: 'topk_weight = top1 - top1.detach() + 1.0', text: 'The weight on the chosen expert’s output. Its value is exactly 1; the subtraction is there for the gradient. A section below takes this line apart.' },
          { at: 'mask = (topk_idx == i)', text: 'The tokens that chose expert i, gathered from every text in the batch.' },
          { at: 'y.index_add_(', text: 'Only those tokens are passed through the expert, and the results are written back to their places.' },
          { at: 'y[0, 0] += 0 * sum(', text: 'An expert that no token chose in this batch is still tied into the result, multiplied by zero. It then receives a zero gradient instead of none, which some training setups require.' },
          { at: 'self.aux_loss = (load', text: 'The balance loss, computed only in training. The next section reads it.' },
        ]}
      />
      {data && <RoutingStrip example={data.moe.example} experts={data.moe.sizes.experts} />}
      <p>
        The figure suggests two things to test: the experts do not get equal shares, and tokens of a kind
        seem to travel together. The script measures both on a sample of fine-tuning conversations.
      </p>
      <Experiment<FeedForwardResult>
        command={RUN}
        result="feedforward.json"
        what={<>The released fine-tuned MoE model reads a sample of fine-tuning conversations. For every block the script records which expert each token went to and how sure the router was. The token test takes every token that occurs at least {data?.moe.same_token_test.minimum_occurrences ?? 'a few'} times and counts how many of its occurrences go to the expert that token most often goes to; “shuffled” repeats the count with the choices dealt out at random among the positions.</>}
      >
        {d => {
          const rows = d.moe.routing;
          const shown = [rows[0], rows[rows.length - 1]];
          const test = d.moe.same_token_test;
          const groups = [...new Set(shown[0].tracked_tokens.map(t => t.group))];
          const experts = (r: RouteRow, group: string) => new Set(r.tracked_tokens.filter(t => t.group === group).map(t => t.expert)).size;
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr><th>Block</th><th>Share of tokens per expert</th><th>Probability of the chosen expert</th><th>Same token, same expert</th><th>Shuffled</th></tr>
                  </thead>
                  <tbody>
                    {rows.map(r => (
                      <tr key={r.layer}><td>{r.layer}</td><td><LoadBar load={r.load} /></td><td>{pct(r.top_probability_mean)}</td><td>{pct(r.same_token_same_expert)}</td><td>{pct(r.same_token_same_expert_if_shuffled)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Measured on the first {d.moe.tokens_each} tokens of each of {d.moe.conversations} conversations,{' '}
                {n(d.moe.real_tokens)} tokens in all. The token test covers the {n(test.tokens)} tokens that occur at
                least {test.minimum_occurrences} times, out of {n(test.distinct_tokens)} different ones, and they
                make up {pct(test.share_of_positions)} of all positions. Among those, in every
                block, {range(rows.map(r => r.same_token_same_expert), v => pct(v))} of the occurrences of a
                token go to that token’s usual expert, where shuffled choices
                give {range(rows.map(r => r.same_token_same_expert_if_shuffled), v => pct(v))}. For frequent
                tokens the router’s choice can to a large extent be predicted from the token alone. In block 1
                that is to be expected, since only one attention layer has written to the stream by then; the
                later blocks are the informative rows. Here is what each expert receives most in the first and
                last block:
              </p>
              {shown.map(r => (
                <div className="table-wrap" key={r.layer}>
                  <table className="data favourites">
                    <thead><tr><th>Block {r.layer}</th><th>Share</th><th>Tokens it receives most, with how many times</th></tr></thead>
                    <tbody>
                      {r.most_routed_tokens.map((list, e) => (
                        <tr key={e}>
                          <td><i className={`expert-dot route--e${e + 1}`} />Expert {e + 1}</td>
                          <td>{pct(r.load[e])}</td>
                          <td>{list.map((t, i) => <span className="tokchip" key={i}>{visible(t.piece)}{gloss(t.piece) && <em>{gloss(t.piece)}</em>}<small>{t.times}</small></span>)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ))}
              <p>
                The lists suggest that tokens of a kind travel together. To check, the script follows three
                small groups of tokens by name through the same two blocks: punctuation, the commonest
                function words, and the pieces into which the tokenizer cuts the role names of the chat
                template. Each cell gives the expert the token usually goes to in that block, and the share
                of its occurrences that go there.
              </p>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Token</th><th>Group</th>{shown.map(r => <th key={r.layer}>Block {r.layer}</th>)}</tr></thead>
                  <tbody>
                    {shown[0].tracked_tokens.map(t => (
                      <tr key={t.piece}>
                        <td><span className="tokchip">{visible(t.piece)}{gloss(t.piece) && <em>{gloss(t.piece)}</em>}</span></td>
                        <td>{t.group}</td>
                        {shown.map(r => {
                          const now = r.tracked_tokens.find(x => x.piece === t.piece);
                          return <td key={r.layer}>{now ? <><i className={`expert-dot route--e${now.expert}`} />expert {now.expert}, {pct(now.share)}</> : 'not seen'}</td>;
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Count the experts each group uses: {groups.map((group, i) => (
                  <span key={group}>{i ? '; ' : ''}{group}, {experts(shown[0], group)} in block {shown[0].layer} and {experts(shown[1], group)} in block {shown[1].layer}</span>
                ))}. A group that shares one expert in one block need not do so in another, and the expert
                numbers of different blocks have nothing to do with each other. The groupings are tendencies
                of single blocks, not a division of labour that runs through the model. What the split is good
                for is a different question, and a later section tests one version of it.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="balance">Keeping every expert in use</h2>
      <p>
        A router trained only on the task has an easy failure. Whichever expert is slightly better early on
        gets more tokens, so it trains more, so it gets better still, and the others are left untrained. The
        usual remedy is an extra loss that prefers an even split. This code uses the Switch Transformer’s
        form<Cite id="fedus2022" />:
      </p>
      <Tex block>{'\\mathcal{L}_{\\text{balance}} \\;=\\; \\alpha \\, N \\sum_{i=1}^{N} f_i \\, P_i'}</Tex>
      <p>
        Here <Tex>{'N'}</Tex> is the number of experts, <Tex>{'f_i'}</Tex> is the share of the batch’s
        positions that were sent to expert <Tex>{'i'}</Tex>, and <Tex>{'P_i'}</Tex> is the average probability
        the router gave that expert over the same positions. The two measure the same thing in a hard and a soft
        way, and the paper says why both are there: “the P-vector is differentiable, but the f-vector is
        not”<Cite id="fedus2022" />. A count of decisions has no gradient. So the loss acts
        through <Tex>{'P'}</Tex> alone, with <Tex>{'f'}</Tex> as fixed weights: each expert’s average
        probability is pushed down in proportion to how many tokens it already receives.
      </p>
      <Predict
        id="ffn-balance"
        question="With 4 experts, a router sends every token to the same expert and is certain about it. What is the value of N · Σ f·P, the balance term before the coefficient α?"
        answer={{ kind: 'number', value: 4, tolerance: 0 }}
      >
        <p>
          4. One expert has <Tex>{'f = 1'}</Tex> and <Tex>{'P = 1'}</Tex>, the others have zero, so the sum
          is 1 and the factor <Tex>{'N'}</Tex> makes it 4. An even
          split, <Tex>{'f_i = P_i = 1/4'}</Tex>, gives <Tex>{'4 \\cdot 4 \\cdot \\tfrac{1}{16} = 1'}</Tex>, and
          the multiplication by <Tex>{'N'}</Tex> is there so that this even value is 1 for any number of
          experts. Note that an even split with a certain router also gives 1: the loss is about balance and
          says nothing against confidence.
        </p>
      </Predict>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[{ from: 'if self.training and self.config.router_aux_loss_coef > 0:', lines: 5 }]}
        notes={[
          { at: 'load = F.one_hot(topk_idx', text: 'f: the share of this batch’s tokens that chose each expert. Built from indices, so no gradient passes through it.' },
          { at: 'self.aux_loss = (load * scores.mean(0)).sum()', text: 'scores.mean(0) is P, the average probability per expert. The product is summed, multiplied by the number of experts and by the coefficient, 0.0005 by default.' },
          { at: 'self.aux_loss = scores.new_zeros(1).squeeze()', text: 'Outside training the loss is zero. The model sums the eight blocks’ values, and the trainer adds that sum to the task loss.' },
        ]}
      />
      <Experiment<FeedForwardResult>
        command={RUN}
        result="feedforward.json"
        what={`The balance term N · Σ f·P of every block, computed from the routing of the same sample, and the balance loss the model itself reports in training mode on ${data?.moe.training.conversations ?? 'a few'} conversations. A second table repeats the count on conversations padded to the fine-tuning window, the way the trainer feeds them.`}
      >
        {d => {
          const t = d.moe.training;
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Block</th><th>Share of tokens per expert</th><th>Smallest share</th><th>Largest share</th><th>Balance term (1 when even)</th></tr></thead>
                  <tbody>
                    {d.moe.routing.map(r => (
                      <tr key={r.layer}><td>{r.layer}</td><td><LoadBar load={r.load} /></td><td>{pct(Math.min(...r.load))}</td><td>{pct(Math.max(...r.load))}</td><td>{r.balance_term.toFixed(2)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                No expert has been abandoned, and the split is not even either: the smallest share in a block
                is {range(d.moe.routing.map(r => Math.min(...r.load)), v => pct(v))} across the blocks, where an
                even split would give every expert {pct(1 / d.moe.sizes.experts)}. In training mode
                the model reports a balance loss of {t.balance_loss.toFixed(4)} summed over the blocks, where a
                perfectly even split would give {t.balance_loss_if_even.toFixed(3)} and a collapse onto one
                expert {t.balance_loss_if_one_expert.toFixed(3)}. Next to a task loss
                of {t.task_loss.toFixed(2)} on the same conversations it
                is {pct(t.balance_loss / t.task_loss, 1)} of that loss. The
                coefficient, {d.moe.sizes.balance_coefficient}, is {Math.round(0.01 / d.moe.sizes.balance_coefficient)} times
                smaller than the one the Switch Transformer reports, “an α = 10⁻² which was sufficiently large to ensure load
                balancing”<Cite id="fedus2022" />.
              </p>
              <p>
                The table above leaves something out. The loss counts every position of a batch, padding
                included: the layer takes no mask, the trainers pass none, and every training conversation
                is padded to the window, which lesson 2 found to be a large part of every batch. The sample
                above holds no padding, because each conversation in it is cut before it ends. So the script
                also pads {d.moe.padding.conversations} conversations to {d.moe.padding.tokens_each} tokens, of
                which {pct(d.moe.padding.padding_share)} are then padding, and counts again.
              </p>
              <div className="table-wrap">
                <table className="data data--heads">
                  <thead><tr><th>Block</th><th>Real tokens</th><th>Padding</th><th>Balance term, real tokens</th><th>Balance term, all positions</th></tr></thead>
                  <tbody>
                    {d.moe.padding.layers.map(r => (
                      <tr key={r.layer}>
                        <td>{r.layer}</td><td><LoadBar load={r.load_real_tokens} /></td><td><LoadBar load={r.load_padding} /></td>
                        <td>{r.balance_term_real_tokens.toFixed(2)}</td><td>{r.balance_term_all_positions.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Padding is routed like any other token, and not to the same experts as the text. In {d.moe.padding.layers.filter(r => r.balance_term_all_positions < r.balance_term_real_tokens).length} of
                the {d.moe.padding.layers.length} blocks the balance term is lower over all positions than over
                the real tokens alone. What the loss kept near even during training was the split of real
                tokens and padding together, and part of that evenness is supplied by padding, whose output
                no graded position reads and no loss grades. This is a small sample, shown to make the point
                and not to size it.
              </p>
            </>
          );
        }}
      </Experiment>
      <Deeper title="The even split is not the lowest value of this loss">
        <p>
          It is tempting to read 1 as a floor. It is not, because <Tex>{'f'}</Tex> and <Tex>{'P'}</Tex> can
          disagree. Take two experts. Let 90% of the tokens have router probabilities (0.51, 0.49), so they all
          go to the first expert, and let the other 10% have (0, 1). Then <Tex>{'f = (0.9,\\, 0.1)'}</Tex> while{' '}
          <Tex>{'P = (0.459,\\, 0.541)'}</Tex>, and the
          term is <Tex>{'2\\,(0.9 \\cdot 0.459 + 0.1 \\cdot 0.541) = 0.93'}</Tex>, below 1 with a split of nine
          to one. A router that is barely decided on most tokens can hide an imbalance from this loss. The paper’s
          own statement, that the loss “encourages uniform routing since it is minimized under a uniform
          distribution”<Cite id="fedus2022" />, holds when <Tex>{'f'}</Tex> and <Tex>{'P'}</Tex> agree. What the
          loss guarantees in general is only the direction of its push: away from the experts that are
          loaded most.
        </p>
      </Deeper>

      <h2 id="router">How the router learns</h2>
      <p>
        Choosing the largest of four scores is a step function of the router’s weights: nudge a weight and,
        almost always, every token still goes where it went, so the loss does not change and the gradient is
        zero. Something has to stand in for it. With several experts per token the stand-in is natural, since
        the outputs are mixed with the router’s probabilities and those are differentiable. With one expert
        per token the code does this instead:
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[{ from: 'if self.config.norm_topk_prob:', lines: 6 }]}
        notes={[
          { at: 'if self.config.norm_topk_prob:', text: 'On by default. With it switched off none of the five lines below run, and the chosen expert’s output is multiplied by its raw probability.' },
          { at: 'topk_weight = topk_weight / (topk_weight.sum(', text: 'More than one expert per token: their probabilities are rescaled to sum to 1 and used as mixing weights.' },
          { at: 'top1 = torch.topk(F.softmax(self.gate(x_flat.detach())', text: 'The chosen expert’s probability, computed a second time from a detached copy of the input. A gradient through it reaches the router’s weights and stops there; it does not travel back into the stream.' },
          { at: 'topk_weight = top1 - top1.detach() + 1.0', text: 'p − p + 1. The value is exactly 1. In the backward pass the detached copy counts as a constant, so the weight has the gradient of p.' },
        ]}
      />
      <p>
        In the forward pass the expert’s output is multiplied by 1 and passes unchanged. In the backward pass
        the weight behaves like the router’s probability <Tex>{'p'}</Tex> for the chosen expert. The gradient
        that reaches the router is therefore
      </p>
      <Tex block>{'\\frac{\\partial \\mathcal{L}}{\\partial \\theta_{\\text{router}}} \\;=\\; \\Big\\langle \\frac{\\partial \\mathcal{L}}{\\partial y},\\; \\mathrm{expert}(x) \\Big\\rangle \\; \\frac{\\partial p}{\\partial \\theta_{\\text{router}}}'}</Tex>
      <p>
        for one token, summed over the batch. The first factor asks one question of each token: would the loss fall if this expert’s output were a
        little larger? If so, the router is moved to make the chosen expert more probable for inputs like this
        one, and otherwise less. Evaluating a hard choice in the forward pass while differentiating a smooth
        stand-in in the backward pass is known as a straight-through estimator, a name from work on training
        through stochastic binary units, where the approach “heuristically copies the gradient with respect to
        the stochastic output directly”<Cite id="bengio2013" />. This is the departure from the Switch
        Transformer mentioned earlier. In that paper’s words, “The switch FFN layer returns the output of the
        selected FFN multiplied by the router gate value”<Cite id="fedus2022" />, so the router gets its gradient through
        an ordinary product, and the size of what the layer writes depends on how sure the router was. This
        code keeps that gradient and drops the scaling. The limits of the trick are plain from
        the formula. The router learns only from the expert it chose. It gets no signal about whether another
        expert would have done better, and the question it answers, larger or smaller, is not the question
        that matters, this expert or that one.
      </p>
      <p>
        One asymmetry is easy to miss. The routing weight is computed from a detached copy of the input, so
        the task loss reaches the router’s own weights through it and goes no further. The probabilities in
        the balance loss come from the first softmax, whose input is not detached. The balance loss
        therefore does send a gradient back into the stream, and through it into every earlier block.
      </p>
      <Experiment<FeedForwardResult>
        command={RUN}
        result="feedforward.json"
        what={`Two checks on the released MoE model. In evaluation mode, the layer’s output is compared with the chosen expert’s output computed separately and not multiplied by anything. In training mode, on ${data?.moe.training.conversations ?? 'a few'} conversations of ${data?.moe.training.tokens_each ?? 'some'} tokens, the gradient that reaches the first block’s router is computed separately for the task loss and for the balance loss, on that batch and on ${data ? data.moe.training.over_batches.batches - 1 : 'several'} more of the same size.`}
      >
        {d => {
          const b = d.moe.training.over_batches;
          const signed = (v: number) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2);
          return (
          <>
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Check</th><th>Value</th></tr></thead>
                <tbody>
                  <tr><td>Largest difference between the layer’s output and the chosen expert’s own</td><td>{d.moe.unweighted_output_max_error}</td></tr>
                  <tr><td>Size of the gradient on the first router from the task loss</td><td>{d.moe.training.router_gradient_from_task_loss.toFixed(3)}</td></tr>
                  <tr><td>Size of the gradient on the first router from the balance loss</td><td>{d.moe.training.router_gradient_from_balance_loss.toFixed(5)}</td></tr>
                </tbody>
              </table>
            </div>
            <p>
              The weight is exactly 1, as the line promises. And in this finished model, on this one small
              batch, the gradient that the task loss sends to the first block’s router is
              about {n(Math.round(d.moe.training.router_gradient_from_task_loss / d.moe.training.router_gradient_from_balance_loss / 100) * 100)} times
              the size of the one the balance loss sends. That is one batch. Over {b.batches} batches of this
              size the ratio runs from about {n(Math.round(b.ratio_lowest / 10) * 10)} to
              about {n(Math.round(b.ratio_highest / 10) * 10)}, and for the two gradients averaged over all of them
              it is about {n(Math.round(b.ratio_of_the_averaged_gradients / 10) * 10)}. Neither gradient keeps its
              direction from one batch to the next. Between two batches the cosine of the task gradient
              averages {signed(b.cosine_between_batches_task.mean)}, and that of the balance gradient
              averages {signed(b.cosine_between_batches_balance.mean)} and runs
              from {signed(b.cosine_between_batches_balance.lowest)} to {signed(b.cosine_between_batches_balance.highest)}.
              So in this finished model the balance loss is not a steady pull that adds up while the task
              gradient cancels: averaging over batches shrinks both. What the ratio would be over many steps
              was not measured. The optimizer does not change it, because the trainer adds the two losses
              before the backward pass, so the optimizer sees one gradient and rescales both parts of it by
              the same numbers. The ratio is also a
              statement about the end of training. It does not say what the balance loss did early on, when an uneven
              start is most dangerous and the measurement cannot be repeated on released weights.
            </p>
          </>
          );
        }}
      </Experiment>

      <h2 id="different">Can one expert stand in for another?</h2>
      <p>
        The routing is far from random. Whether it matters is a separate question, and it can be asked
        directly: keep the model as it is and overrule the router.
      </p>
      {data ? (
        <Predict
          id="ffn-override"
          question={<>As routed, the MoE model’s loss on the sample is {data.moe.overrides.as_routed.toFixed(2)}. Now send every token, in every block, to its router’s second choice. What happens to the loss?</>}
          answer={{ kind: 'choice', options: ['It barely moves: the four experts were trained on the same data and are much alike', 'It rises by a noticeable fraction', 'It rises to several times its value'], correct: bucket(data.moe.overrides.second_choice_everywhere / data.moe.overrides.as_routed, 1.1, 2) }}
        >
          <p>
            It rises to {data.moe.overrides.second_choice_everywhere.toFixed(2)}, {(data.moe.overrides.second_choice_everywhere / data.moe.overrides.as_routed).toFixed(1)} times
            as high. The experts cannot stand in for each other throughout the model. The reason need not be
            a deep division of labour: each expert has only ever been trained on the tokens the router sent
            it. How bad a wrong expert is in a single block, and whether it is worse than having no
            feed-forward layer there at all, is what the experiment below measures.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<FeedForwardResult>
        command={RUN}
        result="feedforward.json"
        what="A hook rewrites the router’s scores before the repository’s own code uses them, so that every token goes to the router’s second choice, to its third, to its last, or to one of the three experts it did not choose, drawn evenly, in all blocks or in one block only. Two controls take the layer away instead: its output is set to zero, or replaced by its average over the sample. The loss is measured on the replies of the same conversations."
      >
        {d => {
          const o = d.moe.overrides;
          const one = o.second_choice_in_one_block;
          const worst = one.indexOf(Math.max(...one)), mildest = one.indexOf(Math.min(...one));
          const p = d.moe.paired;
          // The milder of the two ways of taking the layer away, and in how many blocks a wrong expert is
          // better or worse than it by more than 0.1 in loss.
          const noLayer = one.map((_, i) => Math.min(o.output_removed_in_one_block[i], o.output_averaged_in_one_block[i]));
          const tally = (column: number[]) => {
            const margin = column.map((v, i) => noLayer[i] - v);
            const better = margin.filter(m => m > 0.1).length, worse = margin.filter(m => m < -0.1).length;
            return { better, worse, close: column.length - better - worse };
          };
          const { better, worse, close } = tally(one);
          const drawn = tally(o.another_expert_in_one_block), lowest = tally(o.last_choice_in_one_block);
          // The share of what the layer is worth (the loss it saves over the milder control) that the second choice keeps.
          const kept = one.map((v, i) => (noLayer[i] - v) / (noLayer[i] - o.as_routed));
          const mostKept = kept.indexOf(Math.max(...kept));
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Where</th><th>Second choice</th><th>Third choice</th><th>Last choice</th><th>One of the other three, drawn</th><th>Output set to zero</th><th>Output replaced by its average</th></tr></thead>
                  <tbody>
                    <tr><td>Nowhere: as the router decides</td><td colSpan={6}>{o.as_routed.toFixed(2)}</td></tr>
                    <tr><td>In every block</td><td>{o.second_choice_everywhere.toFixed(2)}</td><td>{o.third_choice_everywhere.toFixed(2)}</td><td>{o.last_choice_everywhere.toFixed(2)}</td><td>{o.another_expert_everywhere.toFixed(2)}</td><td>{o.output_removed_everywhere.toFixed(2)}</td><td>{o.output_averaged_everywhere.toFixed(2)}</td></tr>
                    {one.map((v, i) => (
                      <tr key={i}><td>In block {i + 1} only</td><td>{v.toFixed(2)}</td><td>{o.third_choice_in_one_block[i].toFixed(2)}</td><td>{o.last_choice_in_one_block[i].toFixed(2)}</td><td>{o.another_expert_in_one_block[i].toFixed(2)}</td><td>{o.output_removed_in_one_block[i].toFixed(2)}</td><td>{o.output_averaged_in_one_block[i].toFixed(2)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Overruling a single block is enough to do real damage even with the router’s second choice,
                most in block {worst + 1} ({one[worst].toFixed(2)}) and least in
                block {mildest + 1} ({one[mildest].toFixed(2)}). So the experts cannot replace each other at
                no cost. What a wrong expert is still worth depends on which one it is. The router’s second
                choice is better than taking the layer away by either control, by more than 0.1 in loss,
                in {better} of the {one.length} blocks; in {close} the difference is within
                0.1{worse > 0 ? `, and in ${worse} it is worse by more than that` : ''}. An expert drawn evenly from
                the three the router did not choose is better in {drawn.better || 'none'}, within 0.1 in {drawn.close} and
                worse in {drawn.worse}, and the router’s last choice is better in {lowest.better || 'none'} and worse
                in {lowest.worse}.{drawn.better <= drawn.worse && lowest.worse > lowest.better
                  ? ' So a typical wrong expert is about as bad as no layer, and the one the router rates lowest is worse than none.'
                  : ''} Even
                the second choice keeps at most {pct(kept[mostKept])} of what the layer is worth, counted as the
                loss the layer saves over the milder control (that is block {mostKept + 1}). Each number is one
                pass over one sample and comes without an error bar, and the drawn column is one draw, so only
                the larger gaps should be read. A second-choice expert still does part of the job: part of
                what an expert learned on its own tokens carries over to the tokens of the expert the router
                ranks next to it.
              </p>
              <p>
                The rows for every block at once say less than they seem to. Errors made in one block are
                fed to the next, and the results leave the range of a working model: with every token
                misrouted the loss is above {o.loss_from_token_frequencies_alone.toFixed(2)}, what a guesser would
                score that ignores the context and knows only how often each token occurs in these replies,
                and with every layer taken away it is above {o.loss_of_a_uniform_guess.toFixed(2)}, the loss of a
                uniform guess over the vocabulary.
              </p>
              <p>
                What the experiment shows is that the experts are not copies of one another. It does not
                show that they have learned different skills. Networks trained on sets of tokens that
                differ in kind, as these do, would lose something in this swap whatever they had learned.
                The honest description of the split is the token lists above.
              </p>
              <p>
                Does the mixture pay for its parameters? On the same replies the dense fine-tuned model has a
                loss of {d.moe.dense_loss.toFixed(2)} and the MoE model {d.moe.loss.toFixed(2)}. Conversation by
                conversation the mixture is lower by {Math.abs(p.mean_difference).toFixed(2)} on average, with
                a standard error of {p.standard_error.toFixed(2)}, and lower
                in {p.conversations_where_mixture_is_lower} of {p.conversations}{d.moe.conversations > p.conversations
                  ? ` (${d.moe.conversations - p.conversations} of the ${d.moe.conversations} conversations has no reply token within the cut and is left out)`
                  : ''}. That is a consistent but small
                difference for {(d.moe.sizes.parameters / d.moe.sizes.dense_parameters).toFixed(1)} times the
                parameters, and it comes with two cautions: these conversations are drawn from the
                fine-tuning data, which both models may have seen, and how long each released model was
                trained is not recorded. At this size the mixture is here to be read and understood. The
                case for it is made at scales where a dense model of equal capacity would be too slow to
                run<Cite id="shazeer2017" />.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="check">Check yourself</h2>
      <Check question="Remove the SiLU and the product from the layer, leaving down_proj(up_proj(x)). What has the block lost?">
        <p>
          Everything the layer was for. Two linear maps in a row are one linear map from 768 numbers to 768.
          The block would then compute nothing nonlinear on what attention gathered, apart from the norms
          and the choice of where to look.
        </p>
      </Check>
      <Check question="A gated layer of width 2,048 and a classic layer of width 3,072 have the same parameters. Which has more units, and why might that not matter?">
        <p>
          The classic one, by half again. But a gated unit is not the same kind of thing: it has two reading
          vectors instead of one and responds to their product, so each unit can express a condition on two
          features and write with either sign. Fewer units, each with a richer response. Whether that trade is
          a good one is an empirical matter, and the source that proposed it offers results and no theory.
        </p>
      </Check>
      <Check question="The balance loss could have used the hard counts on both sides, N · Σ f². Why does it not?">
        <p>
          Because nothing could be learned from it. The counts come from an argmax, and an argmax has no
          gradient with respect to the router’s weights. Putting the differentiable average
          probability <Tex>{'P'}</Tex> on one side gives the router something to move, with the counts acting
          as weights that say which experts to move away from.
        </p>
      </Check>
      <Check question="The chosen expert’s output is multiplied by exactly 1, not by the router’s probability as in the Switch Transformer. What would change if it were multiplied by the probability?">
        <p>
          The size of what the layer writes would depend on how sure the router was. The measured probability
          of the chosen expert averages {data ? range(data.moe.routing.map(r => r.top_probability_mean), v => pct(v)) : 'well below 100%'} depending
          on the block, so an unsure router would shrink its expert’s output, and the experts would have to
          learn to compensate. With
          the weight fixed at 1 the router decides only who writes, never how much, while still receiving the
          gradient it would have had. This holds for the default setting. With <code>norm_topk_prob</code> off,
          the code multiplies by the raw probability.
        </p>
      </Check>
      <Check question="Overruling the router raises the loss. Why is that weak evidence that the experts specialise in different kinds of language?">
        <p>
          Because the test cannot tell specialisation from separate training. An expert has only ever been
          trained on the inputs routed to it, and those differ in kind from the inputs of the others, so it
          does worse on theirs whatever it learned on its own. The controls add a second caution: in most
          blocks the router’s second choice still beats no layer at all, so part of what an expert does is
          shared with the one ranked next to it, while an expert drawn from the other three is about as bad
          as no layer. To
          show specialisation one would need to say what each expert does that the others could not have
          learned, and the routing here mostly follows the identity of the token.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <Sources
        groups={[
          {
            title: 'The layer and its gated form',
            items: [
              { id: 'vaswani2017', why: 'Section 3.3 defines the position-wise feed-forward network in a few lines.' },
              { id: 'dauphin2017', why: 'Where the gated linear unit comes from: a linear map multiplied by a sigmoid of another, in a convolutional language model.' },
              { id: 'shazeer2020', why: 'A short note that puts the gated unit into the Transformer and compares the variants at equal parameter count. The source of the 2/3 rule.' },
              { id: 'hendrycks2016', why: 'Introduces the GELU and names the function this code uses, SiLU. Its abstract states the idea the two share: weight an input by its value instead of gating it by its sign.' },
              { id: 'elfwing2018', why: 'Proposes the same function as the sigmoid-weighted linear unit, in work on reinforcement learning.' },
              { id: 'ramachandran2017', why: 'Finds the same function by automated search and names it Swish, which is where the “Swi” in SwiGLU comes from.' },
            ],
          },
          {
            title: 'What the units do',
            items: [
              { id: 'geva2021', why: 'The key-value reading of the feed-forward layer, with the agreement test this lesson repeats. Read section 4 for how modest the numbers are.' },
            ],
          },
          {
            title: 'Mixtures of experts',
            items: [
              { id: 'jacobs1991', why: 'The original: several networks and a gate that learns which one should handle each case. Nine pages, and the idea is all there.' },
              { id: 'shazeer2017', why: 'The mixture as a sparse layer in a large language model, where only a few experts run for each input.' },
              { id: 'fedus2022', why: 'One expert per token inside the Transformer block. Section 2 gives the balance loss used in this repository.' },
              { id: 'bengio2013', why: 'On passing gradients through hard decisions. The source of the term straight-through estimator.' },
            ],
          },
        ]}
      />
    </>
  );
}
