import modelSource from '@repo/model/model_minimind.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { AttentionMap, CacheStepper, Curves, HeadGrid, RotationDials, StretchBars, type HeadRow, type MapPrompt } from './AttentionDemos';
import './attention.css';

interface EdgeModel {
  weights: string; rope_scaling: boolean; peak_input_position: number; peak_probability: number;
  mean_probability_elsewhere: number; curve_from: number; curve: number[];
}
interface AttentionResult {
  window_edge: { texts: number; tokens_each: number; default_window: number; texts_read: number; share_longer_than_default_window: number; models: EdgeModel[] };
  shapes: {
    hidden_size: number; layers: number; heads: number; key_value_heads: number; head_dim: number; queries_per_key_head: number;
    projections: Record<string, [number, number]>; parameters_per_block: number; parameters_per_block_unshared: number;
    cache_numbers_per_token: number; cache_numbers_per_token_unshared: number;
  };
  rope: {
    base: number; pairs: number; table_positions: number; frequency: number[]; wavelength: number[]; formula_max_relative_error: number;
    pretraining_window: number; fine_tuning_window: number; pairs_turning_fully_in_pretraining_window: number;
    pairs_turning_fully_in_fine_tuning_window: number; pairs_turning_fully_in_table: number;
    checks: { trials: number; length_change: number; score_change_shift_up_to_1500: number; score_change_shift_30000: number };
  };
  qk_norm: {
    bound_with_unit_gains: number; untrained: { weight_std: number; score_std_with_norms: number; score_std_without_norms: number };
    layers: { layer: number; query_gain_mean: number; key_gain_mean: number; score_std: number; score_max: number; score_min: number; largest_weight_mean: number }[];
  };
  patterns: {
    texts: number; tokens_each: number; loss: number; recomputation_max_error: number; uniform: Record<string, number>; heads: HeadRow[];
    same_keys: { pairs: number; mean_similarity: number }; different_keys: { pairs: number; mean_similarity: number };
  };
  maps: MapPrompt[];
  cache: {
    prompt: string; prompt_tokens: number; new_tokens: number; same_tokens: boolean; max_logit_difference: number; text: string; pieces: string[];
    cached_key_shape: number[]; cached_tensors: number; cached_numbers: number;
  };
  yarn: {
    settings: { factor: number; original_max_position_embeddings: number; beta_fast: number; beta_slow: number; attention_factor: number };
    frequency_ratio: number[]; pairs_unchanged: number; pairs_fully_stretched: number;
    ordinary_text: { texts: number; tokens_each: number; loss_off: number; loss_on: number };
    repeated_passage: { passages: number; passage_tokens: number; copies: number; loss_off: number[]; loss_on: number[] };
  };
}

const RUN = 'uv run --python .venv python learn/lab/attention.py';
const { Cite, Sources } = makeReferences(pickReferences([
  'bahdanau2014', 'vaswani2017', 'shazeer2019', 'ainslie2023', 'henry2020', 'shaw2018', 'su2021', 'haviv2022',
  'clark2019', 'michel2019', 'jain2019', 'peng2024',
]));

const n = (v: number) => v.toLocaleString('en');
const sig = (v: number, digits = 2) => v.toLocaleString('en', { maximumSignificantDigits: digits });
const sci = (v: number) => v.toExponential(0).replace('e-', ' × 10⁻').replace(/⁻(\d)$/, (_, d: string) => `⁻${'⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]}`);
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const range = (values: number[], show: (v: number) => string) => `${show(Math.min(...values))} to ${show(Math.max(...values))}`;
const mean = (values: number[]) => values.reduce((s, v) => s + v, 0) / values.length;
/** Positions of further clear peaks in the end-marker curve, away from the main one. */
const laterPeaks = (m: EdgeModel) =>
  m.curve
    .map((v, i) => ({ v, position: m.curve_from + i, top: v >= (m.curve[i - 1] ?? 0) && v >= (m.curve[i + 1] ?? 0) }))
    .filter(p => p.top && p.v > 0.2 && Math.abs(p.position - m.peak_input_position) > 3)
    .map(p => p.position);

export default function Attention() {
  const data = useResult<AttentionResult>('attention.json');
  const heads = data?.patterns.heads ?? [];
  const cost = (h: HeadRow) => h.loss_increase_when_removed;
  const first = heads.filter(h => h.layer === 1);
  const later = heads.filter(h => h.layer > 1);
  const sinks = [...heads].sort((p, q) => q.to_start_marker - p.to_start_marker).slice(0, 2);
  const median = heads.length ? [...heads].map(cost).sort((p, q) => p - q)[Math.floor(heads.length / 2)] : 0;
  const blockShare = (from: number, to: number) =>
    Array.from({ length: to - from + 1 }, (_, i) => mean(heads.filter(h => h.layer === from + i).map(h => h.to_start_marker)));
  const depth = data?.shapes.layers ?? 0;
  return (
    <>
      <header className="head">
        <h1>Attention and RoPE</h1>
        <div className="head__meta">
          <span>Lesson <b>4 of 14</b></span>
          <span>Reads <b>model/model_minimind.py</b></span>
          <span>Needs <b>the released pretrained weights and the pretraining file</b></span>
        </div>
      </header>
      <p className="lede">
        Everything in lesson 3 happened to one position at a time. Attention is the only place in the model
        where a position reads what other positions hold, and the only place where the order of the tokens
        enters. This lesson reads that function line by line, then tests each of its parts on the released
        weights: the scores, the shared heads, the norm inside it, the rotation that encodes position, the
        cache that makes generation affordable, and what happens past the length the model was trained on.
      </p>

      <h2 id="scores">One position asks, the others answer</h2>
      <p>
        The idea is older than the Transformer. A translation model of 2014 let its decoder “search” the
        source sentence at every step and take a weighted average of what it found, with the weights
        computed by the network itself<Cite id="bahdanau2014" />. The Transformer made that operation the
        whole architecture and gave it the form used here<Cite id="vaswani2017" />. Each position{' '}
        <Tex>{'i'}</Tex> turns its input <Tex>{'x_i'}</Tex> into three vectors: a query (what it is looking
        for), a key (what it can be found by) and a value (what it hands over when found). Then
      </p>
      <Tex block>{'a_{ij} \\;=\\; \\operatorname{softmax}_j\\!\\Big( \\frac{q_i \\cdot k_j}{\\sqrt{d}} \\Big), \\qquad \\mathrm{out}_i \\;=\\; W_O \\sum_{j \\le i} a_{ij}\\, v_j'}</Tex>
      <p>
        A query is compared with every key by a dot product, the scores become weights that sum to 1, and
        the output is the weighted average of the values. The sum stops at <Tex>{'j = i'}</Tex>: a position
        may read itself and everything before it, never what comes after. That restriction is what lets one
        pass over a text train a prediction at every position at once, as lesson 2 showed.
      </p>
      <Predict
        id="attention-scale"
        question="A query and a key each have 96 entries, drawn independently with mean 0 and variance 1. What is the standard deviation of their dot product, before any division?"
        answer={{ kind: 'number', value: 9.8, tolerance: 0.4 }}
      >
        <p>
          About 9.8, the square root of 96. Each of the 96 products has variance 1 and they add, so the sum
          has variance 96. Scores that typically differ by ten or more would put nearly all of the softmax
          on one key, and a saturated softmax passes almost no gradient. The Transformer paper gives exactly
          this reason: “We suspect that for large values of <Tex>{'d_k'}</Tex>, the dot products grow large in
          magnitude, pushing the softmax function into regions where it has extremely small gradients. To
          counteract this effect, we scale the dot products by <Tex>{'1/\\sqrt{d_k}'}</Tex>”<Cite id="vaswani2017" />.
          Dividing by <Tex>{'\\sqrt{96}'}</Tex> brings the spread back to 1.
        </p>
      </Predict>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'def forward(self, x, position_embeddings', lines: 6 },
          { from: 'xq, xk, xv = (xq.transpose(1, 2)', to: 'return output, past_kv' },
        ]}
        notes={[
          { at: 'xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)', text: 'Three linear maps of the same input: the query, the key and the value of every position.' },
          { at: 'xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)', text: 'The 768 numbers of a query are cut into 8 heads of 96. Each head runs its own attention.' },
          { at: 'output = F.scaled_dot_product_attention(', text: 'The fast path. PyTorch’s fused routine computes the scores, the mask, the softmax and the average in one call. It does not return the weights, which is why this lesson’s script recomputes them.' },
          { at: 'scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)', text: 'The same computation written out: every query against every key, divided by the square root of 96.' },
          { at: 'float("-inf")', text: 'The causal mask. Minus infinity above the diagonal becomes a weight of exactly zero after the softmax, so no position reads a later one.' },
          { at: 'F.softmax(scores, dim=-1)', text: 'Each row of scores becomes weights that sum to 1, and multiplying by the values takes their weighted average.' },
          { at: 'self.o_proj(output)', text: 'The results of the 8 heads are laid side by side and mixed by one more linear map. This is the update that lesson 3 saw added to the stream.' },
        ]}
      />
      <p>
        The lines left out of this excerpt are the subject of the rest of the lesson: a norm on queries and
        keys, the rotation that encodes position, and the cache.
      </p>

      <h2 id="heads">Eight heads, four sets of keys</h2>
      <p>
        One softmax gives one pattern of weights per position, and a position often needs several things at
        once: the word before it, the subject of its sentence, the last occurrence of the same word. So the
        vectors are split into heads that attend separately, “to jointly attend to information from
        different representation subspaces”<Cite id="vaswani2017" />. Here 768 numbers make 8 heads of 96.
      </p>
      <p>
        This model departs from the original in one detail. Queries have 8 heads, keys and values only 4,
        and each set of keys and values is read by two query heads.
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'def repeat_kv(x: torch.Tensor, n_rep: int)', lines: 4 },
          { from: 'self.n_rep = self.n_local_heads // self.n_local_kv_heads' },
          { from: 'self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)', lines: 4 },
        ]}
        notes={[
          { at: 'x[:, :, :, None, :].expand(', text: 'Each of the 4 key heads is repeated in place: query heads 1 and 2 read key head 1, heads 3 and 4 read key head 2, and so on.' },
          { at: 'self.n_rep =', text: '8 query heads over 4 key and value heads: 2 query heads for each.' },
          { at: 'self.k_proj = nn.Linear', text: 'Keys for 4 heads only: 384 outputs, half the width of the query projection. The value projection on the next line is the same size.' },
        ]}
      />
      <p>
        The idea comes from work on decoding speed. When a model writes one token at a time, the stored keys
        and values of all earlier tokens must be loaded at every step, and that memory traffic is what limits
        speed. Sharing one set of keys and values among all heads cuts it sharply<Cite id="shazeer2019" />,
        at some cost in quality, and sharing within groups of heads is the compromise that keeps most of
        both<Cite id="ainslie2023" />.
      </p>
      {data ? (
        <p>
          In this model the saving is modest. Attention has {n(data.shapes.parameters_per_block)} weights per
          block where four full-width projections would have {n(data.shapes.parameters_per_block_unshared)},
          and the cache holds {n(data.shapes.cache_numbers_per_token)} numbers per token
          where it would hold {n(data.shapes.cache_numbers_per_token_unshared)}. Sharing does not reduce the
          number of scores: all {data.shapes.heads} query heads still compare themselves with every earlier
          position. At 64 million parameters nothing here is a bottleneck, and the design is best read as a
          small copy of what large models do.
        </p>
      ) : <NeedsResult command={RUN} />}

      <h2 id="qknorm">A norm inside attention</h2>
      <p>
        Two lines of the function have no counterpart in the original Transformer. Before queries and keys
        are compared, each is passed through an RMSNorm of its own:
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)', lines: 2 },
          { from: 'xq, xk = self.q_norm(xq), self.k_norm(xk)', lines: 3 },
        ]}
        notes={[
          { at: 'self.q_norm = RMSNorm(self.head_dim', text: 'A norm over the 96 numbers of one head, with 96 learned gains that all heads of the block share.' },
          { at: 'xq, xk = self.q_norm(xq), self.k_norm(xk)', text: 'Queries and keys are rescaled to RMS 1, head by head, before anything else happens to them. Values are left as they are.' },
          { at: 'apply_rotary_pos_emb(xq, xk, cos, sin)', text: 'Position is applied after the norm. A rotation does not change a vector’s length, so the two steps do not interfere.' },
        ]}
      />
      <p>
        A vector of 96 numbers with RMS 1 has length <Tex>{'\\sqrt{96}'}</Tex>, so with the gains at their
        starting value of 1 the score becomes
      </p>
      <Tex block>{'\\frac{\\hat q \\cdot \\hat k}{\\sqrt{d}} \\;=\\; \\frac{\\sqrt{d}\\,\\sqrt{d}\\,\\cos(\\hat q, \\hat k)}{\\sqrt{d}} \\;=\\; \\sqrt{d}\\,\\cos(\\hat q, \\hat k)'}</Tex>
      <p>
        The score no longer depends on how long the query and the key are, only on the angle between them,
        and it cannot leave the interval from <Tex>{'-\\sqrt{96}'}</Tex> to <Tex>{'\\sqrt{96}'}</Tex>, about
        ±9.8. The learned gains then stretch that interval: they act as the temperature of the softmax. The
        idea was proposed as query-key normalisation, in a slightly different form: unit-length vectors and
        one learned multiplier in place of the division by <Tex>{'\\sqrt{d}'}</Tex>, so that the softmax is
        less prone to saturate<Cite id="henry2020" />. This repository keeps the division and lets the 96
        gains of each norm do the scaling.
      </p>
      <Experiment<AttentionResult>
        command={RUN}
        result="attention.json"
        what="The script builds a fresh, untrained model and measures the spread of its first block’s attention scores on real text twice: as the code computes them, and with the two norms skipped. It then measures the scores of the released, trained model in every block."
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Untrained model, block 1</th><th>Standard deviation of the scores</th></tr></thead>
                <tbody>
                  <tr><td>With the query and key norms</td><td>{d.qk_norm.untrained.score_std_with_norms.toFixed(2)}</td></tr>
                  <tr><td>With the norms skipped</td><td>{d.qk_norm.untrained.score_std_without_norms.toFixed(2)}</td></tr>
                </tbody>
              </table>
            </div>
            <p>
              Both numbers can be worked out in advance. With the norms, two unrelated directions give a
              cosine with standard deviation <Tex>{'1/\\sqrt{d}'}</Tex>, and multiplying
              by <Tex>{'\\sqrt{d}'}</Tex> gives 1. Without them, the scale is whatever the initial weights
              happen to produce: each entry of a query is a sum of {d.shapes.hidden_size} inputs of RMS 1 times
              weights of standard deviation {d.qk_norm.untrained.weight_std.toFixed(2)}, which has standard
              deviation <Tex>{`${d.qk_norm.untrained.weight_std.toFixed(2)}\\sqrt{${d.shapes.hidden_size}} = ${(d.qk_norm.untrained.weight_std * Math.sqrt(d.shapes.hidden_size)).toFixed(2)}`}</Tex>.
              A key entry has the same, and the score’s spread is the product of the two
              scales, <Tex>{`${(d.qk_norm.untrained.weight_std * Math.sqrt(d.shapes.hidden_size)).toFixed(2)}^2 = ${(d.qk_norm.untrained.weight_std ** 2 * d.shapes.hidden_size).toFixed(2)}`}</Tex>.
              So the norms make the starting sharpness of attention independent of how the weights were
              initialised.
            </p>
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Trained model</th><th>Average gain (queries, keys)</th><th>Spread of the scores</th><th>Largest score</th><th>Average largest weight in a row</th></tr></thead>
                <tbody>
                  {d.qk_norm.layers.map(l => (
                    <tr key={l.layer}>
                      <td>Block {l.layer}</td>
                      <td>{l.query_gain_mean.toFixed(2)}, {l.key_gain_mean.toFixed(2)}</td>
                      <td>{l.score_std.toFixed(2)}</td>
                      <td>{l.score_max.toFixed(1)}</td>
                      <td>{pct(l.largest_weight_mean)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p>
              Training raised the gains a little above 1 in every block, so some scores now exceed the
              unit-gain limit of {d.qk_norm.bound_with_unit_gains.toFixed(1)}, and the spread of the scores
              about doubled. The last column says what that sharpness amounts to: on average the single
              most-read position receives {range(d.qk_norm.layers.map(l => l.largest_weight_mean), v => pct(v))} of
              a query’s attention, depending on the block.
            </p>
          </>
        )}
      </Experiment>

      <h2 id="rope">Position as rotation</h2>
      <p>
        Nothing so far knows the order of the tokens. The score of a query and a key depends on their
        contents alone, so apart from the mask a sentence and a shuffled copy of it would be treated alike.
        (The mask does leak some order: a causal model with no position signal at all can still learn
        roughly where it is<Cite id="haviv2022" />.) The original Transformer solved this at the input, by
        adding a vector for each absolute position to the embeddings<Cite id="vaswani2017" />. Later work
        moved position into attention itself and made it relative, letting the score depend on how far
        apart two tokens are<Cite id="shaw2018" />. Rotary position embedding, RoPE, gets the relative
        behaviour with no learned parameters at all: it rotates queries and keys by an angle proportional
        to their position<Cite id="su2021" />.
      </p>
      <p>
        Group the 96 numbers of a head into 48 pairs and read each pair as a point in the plane. A token at
        position <Tex>{'m'}</Tex> has pair <Tex>{'i'}</Tex> of its query turned by the
        angle <Tex>{'m\\theta_i'}</Tex>, and a key at position <Tex>{'n'}</Tex> has its pair turned
        by <Tex>{'n\\theta_i'}</Tex>. A dot product of two turned vectors depends only on the difference of
        the two angles, which gives the property everything rests on:
      </p>
      <Tex block>{'\\langle R_m q,\\; R_n k \\rangle \\;=\\; \\sum_{i=1}^{48} \\lvert q_i \\rvert\\, \\lvert k_i \\rvert \\cos\\!\\big( (m-n)\\,\\theta_i + \\phi_i \\big), \\qquad \\theta_i = \\mathrm{base}^{-2(i-1)/d}'}</Tex>
      <p>
        Here <Tex>{'\\lvert q_i \\rvert'}</Tex> and <Tex>{'\\lvert k_i \\rvert'}</Tex> are the lengths of the
        two pairs and <Tex>{'\\phi_i'}</Tex> is the angle between them before any rotation, all three set by
        the content. Position enters only as <Tex>{'m - n'}</Tex>. Each pair turns at its own speed, the
        first by one radian per token and each later one more slowly, so that between them the pairs can
        tell apart both neighbouring tokens and tokens thousands of positions apart.
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'def precompute_freqs_cis(', lines: 2 },
          { from: 't = torch.arange(end, device=freqs.device)', lines: 5 },
          { from: 'def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):', lines: 5 },
        ]}
        notes={[
          { at: 'freqs, attn_factor = 1.0 / (rope_base **', text: '48 rotation speeds for a head of 96 numbers, from 1 radian per token down to about a millionth of that. The base is 1e6 here; the RoPE paper used 10,000.' },
          { at: 'freqs = torch.outer(t, freqs).float()', text: 'Angle = position × speed, for every position in the table and every pair.' },
          { at: 'freqs_cos = torch.cat(', text: 'The table is written twice side by side because of how this code pairs the numbers: entry i is paired with entry i + 48, not with its neighbour.' },
          { at: 'def rotate_half(x)', text: 'Swaps the two halves and negates one. For a pair (a, b) this returns (−b, a): the same point turned a quarter circle.' },
          { at: 'q_embed = ', text: 'x·cos + rotate_half(x)·sin turns every pair by its angle. The key gets the same treatment on the next line.' },
        ]}
      />
      {data ? (
        <Predict
          id="attention-shift"
          question="Two tokens sit 3 positions apart near the start of a text. The same two tokens, still 3 apart, appear again 1,000 positions later. How does the second attention score compare with the first?"
          answer={{ kind: 'choice', options: ['It is smaller: far positions are rotated more', 'It is the same', 'It differs unpredictably: every pair has turned by a different amount'], correct: 1 }}
          after={<RotationDials frequency={data.rope.frequency} />}
        >
          <p>
            The same. Every pair of both vectors has turned by a large and different amount, but query and
            key have turned together, and the score only sees the angle between them. The figure that has
            opened below shows it with four of the 48 pairs.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<AttentionResult>
        command={RUN}
        result="attention.json"
        what="The same script checks the two properties numerically with the repository’s own rotation function, on random vectors at random positions, and reads the 48 speeds back out of the model’s table."
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Check, over {d.rope.checks.trials} random trials</th><th>Largest change</th></tr></thead>
                <tbody>
                  <tr><td>Length of a vector, before and after rotation</td><td>{sci(d.rope.checks.length_change)}</td></tr>
                  <tr><td>Score when both tokens move later by up to 1,500 positions</td><td>{sci(d.rope.checks.score_change_shift_up_to_1500)}</td></tr>
                  <tr><td>Score when both tokens move later by 30,000 positions</td><td>{sci(d.rope.checks.score_change_shift_30000)}</td></tr>
                  <tr><td>Speeds in the table against the formula above (relative)</td><td>{sci(d.rope.formula_max_relative_error)}</td></tr>
                </tbody>
              </table>
            </div>
            <p>
              Scores are of order 1, so the first two rows are rounding error: rotation preserves length and
              the score depends on distance alone. The third row is a thousand times larger and still small.
              The table stores angles as 32-bit numbers, and near position 30,000 two neighbouring 32-bit
              values are about 0.002 radians apart, which matches the size of the error.
            </p>
          </>
        )}
      </Experiment>
      {data ? (
        <Predict
          id="attention-turns"
          question={`The pretraining default cuts every text at ${data.rope.pretraining_window} tokens. How many of the 48 rotation pairs complete at least one full turn within that window?`}
          answer={{ kind: 'choice', options: ['All 48', '30', `${data.rope.pairs_turning_fully_in_pretraining_window}`, '3'], correct: 2 }}
        >
          <p>
            {data.rope.pairs_turning_fully_in_pretraining_window}. The fastest pair turns once
            every {sig(data.rope.wavelength[0])} tokens and the slowest once every {sig(data.rope.wavelength[data.rope.pairs - 1])},
            with the periods growing by a constant factor from pair to pair. The fine-tuning window
            of {data.rope.fine_tuning_window} tokens is long enough for {data.rope.pairs_turning_fully_in_fine_tuning_window} pairs,
            and even the whole table of {n(data.rope.table_positions)} positions for
            only {data.rope.pairs_turning_fully_in_table}. The remaining pairs move through a small arc during
            any text the model will ever see. They are what tells far positions apart, and they come back
            in the last section, where the model is pushed past its training length.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Deeper title="Why the score depends only on the distance, in two lines">
        <p>
          Write pair <Tex>{'i'}</Tex> of the query as a complex number <Tex>{'q_i'}</Tex> and of the key
          as <Tex>{'k_i'}</Tex>. Turning by an angle is multiplying by a unit complex number, and the dot
          product of two points in the plane is the real part of one times the conjugate of the other:
        </p>
        <Tex block>{'\\langle R_m q, R_n k \\rangle \\;=\\; \\operatorname{Re} \\sum_i \\big(q_i e^{\\mathrm{i} m \\theta_i}\\big)\\, \\overline{\\big(k_i e^{\\mathrm{i} n \\theta_i}\\big)} \\;=\\; \\operatorname{Re} \\sum_i q_i \\overline{k_i}\\; e^{\\mathrm{i}(m-n)\\theta_i}'}</Tex>
        <p>
          The two exponents combine into one that contains only <Tex>{'m - n'}</Tex>. The RoPE paper
          starts from the other end: it asks for a way of marking positions such that the dot product is
          a function of the two contents and the distance alone, and derives rotation as a
          solution<Cite id="su2021" />.
        </p>
        <p>
          The order of operations in the code matters here. The norm on queries and keys is applied first
          and the rotation second, so the gains of the norm scale the content before the turn, and the
          identity above holds exactly.
        </p>
      </Deeper>
      <Deeper title="The same rotation with the halves stacked">
        <p>
          The paper pairs each number with its neighbour: entries 1 and 2, entries 3 and 4. This code
          pairs entry <Tex>{'i'}</Tex> with entry <Tex>{'i + 48'}</Tex>. Call the two
          numbers <Tex>{'a'}</Tex> and <Tex>{'b'}</Tex>. In <code>rotate_half</code> the first half of the
          output is minus the second half of the input, so the pair <Tex>{'(a, b)'}</Tex> comes back
          as <Tex>{'(-b, a)'}</Tex>, and the line that follows computes
        </p>
        <Tex block>{'(a, b)\\cos\\alpha + (-b, a)\\sin\\alpha \\;=\\; (a\\cos\\alpha - b\\sin\\alpha,\\;\\; b\\cos\\alpha + a\\sin\\alpha)'}</Tex>
        <p>
          which is the point <Tex>{'(a, b)'}</Tex> turned by <Tex>{'\\alpha'}</Tex>. Which entries are
          called a pair makes no difference to the model, since the projections before it can learn any
          arrangement. It does matter when loading weights trained with the other layout.
        </p>
      </Deeper>

      <h2 id="patterns">What the heads look at</h2>
      <p>
        With the mechanism in hand, the trained weights can be inspected directly. The fast path does not
        return attention weights, so the script recomputes them from each attention layer’s input with the
        layer’s own projections and norms, and first confirms that this reproduces the layer’s actual
        output{data ? <> (to within {sci(data.patterns.recomputation_max_error)})</> : null}.
      </p>
      {data ? (
        <Predict
          id="attention-removal"
          question={`The script silences one attention head at a time, 64 in all, and measures how much the loss on real text rises. Where are the heads whose removal hurts most?`}
          answer={{ kind: 'choice', options: ['In block 1', 'In the middle blocks', 'In the last block, next to the output', 'Nowhere in particular: all 64 cost about the same'], correct: 0 }}
          after={<HeadGrid heads={data.patterns.heads} uniform={data.patterns.uniform} perKeyHead={data.shapes.queries_per_key_head} baseLoss={data.patterns.loss} />}
        >
          <p>
            In block 1, by a wide margin. Removing any one of its heads raises the loss
            by {range(first.map(cost), v => v.toFixed(2))}, from a starting loss of {data.patterns.loss.toFixed(2)}.
            The most costly head anywhere else adds {Math.max(...later.map(cost)).toFixed(2)}, and half of
            all {heads.length} heads add less than {median.toFixed(2)}. The table that has opened below has
            every head, and three other measures to switch between.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      {data && (
        <>
          <p>
            Switch the table through its measures and three kinds of head stand out. The heads of block 1
            mostly read the token they are standing on ({range(first.map(h => h.to_itself), v => pct(v))} of
            their attention). In blocks 2 to 4 a good part goes to the token just before,
            up to {pct(Math.max(...heads.filter(h => h.layer >= 2 && h.layer <= 4).map(h => h.to_previous_token)))} for
            one head, where an even spread would give {pct(data.patterns.uniform.to_previous_token)}. And from
            block 5 on, a large share goes to the very first position, the start marker: averaged over a
            block’s heads it is {range(blockShare(1, 4), v => pct(v))} in blocks 1 to 4
            and {range(blockShare(5, depth), v => pct(v))} in blocks 5 to {depth}. These are measurements
            on {data.patterns.texts} texts of {data.patterns.tokens_each} tokens, and they describe where the
            weights fall, not what the heads compute.
          </p>
          <p>
            Attention to the start marker deserves a second look, because it seems wasteful. That
            position always holds the same token and can see nothing but itself, so its stream is the
            same vector in every text, at every depth. Its key and its value in a given head are therefore
            constants. A head that puts 80% of its weight there adds a fixed vector to the stream and
            reads only 20% from the actual text. A study of BERT found the same habit with that model’s
            separator token and suggested it serves as a no-op, a place to look when the head has nothing
            to contribute<Cite id="clark2019" />. The removal test is consistent with that reading here.
            The two heads that look at the start marker most, {sinks.map((h, i) => `${i ? ' and ' : ''}head ${h.head} of block ${h.layer} (${pct(h.to_start_marker)})`).join('')},
            cost {sinks.map(cost).map(v => v.toFixed(2)).join(' and ')} to remove.
          </p>
          <p>
            Two cautions before reading more into the table. A large weight is not evidence that the
            position mattered to the result: attention weights often disagree with other measures of
            importance, and quite different weights can give the same output<Cite id="jain2019" />. And a
            small cost of removal does not mean a head does nothing, only that the rest of the model can
            cover for it, one head at a time. Many heads of trained Transformers can be removed this way
            with little loss<Cite id="michel2019" />.
          </p>
          <p>
            The table also shows what sharing keys does. Heads under one “keys” heading read the same keys
            and values and differ only in their queries, and their rows of weights are more alike than
            those of other heads in the same block: an average cosine similarity
            of {data.patterns.same_keys.mean_similarity.toFixed(2)} over
            the {data.patterns.same_keys.pairs} sharing pairs, against {data.patterns.different_keys.mean_similarity.toFixed(2)} over
            the {data.patterns.different_keys.pairs} pairs that do not share (start-marker column left out).
            The difference is real but not large. Two queries on the same keys are still two different
            questions.
          </p>
          <AttentionMap maps={data.maps} heads={data.patterns.heads} />
          <p>
            The explorer shows single heads on two short sentences. Try block 1 (any head), then block 4,
            heads 5 and 6, then block 5, heads 1 and 2. In the English sentence the model goes on to
            predict “{data.maps[0].next.piece.trim()}” with probability {data.maps[0].next.p.toFixed(2)}, a word
            it can only have taken from earlier in the sentence, and attention is the only route by which
            it could have got there.
          </p>
        </>
      )}

      <h2 id="cache">The cache: write each token once</h2>
      <p>
        A language model writes one token at a time, and each new token needs the whole sequence as
        context. Run naively, that means pushing the entire text through all eight blocks again for every
        token written. The causal mask makes most of that work redundant. Position <Tex>{'j'}</Tex> reads
        only positions up to <Tex>{'j'}</Tex>, so nothing computed at position <Tex>{'j'}</Tex> changes
        when a token is appended after it. Its keys and values in every block can be computed once and
        kept. A new token then needs only its own pass through the blocks, with its query compared against
        the stored keys.
      </p>
      <Predict
        id="attention-cache"
        question="A prompt of 50 tokens, then 200 new tokens written one at a time. Without a cache, how many token positions are pushed through the blocks in total?"
        answer={{ kind: 'choice', options: ['About 250', 'About 3,000', 'About 30,000', 'About 300,000'], correct: 2 }}
        after={data ? <CacheStepper pieces={data.cache.pieces} promptTokens={data.cache.prompt_tokens} /> : undefined}
      >
        <p>
          29,900. Step 1 processes 50 positions, step 2 processes 51, and so on up to 249:
          <Tex>{'\\;200 \\times 50 + \\tfrac{200 \\times 199}{2}'}</Tex>. With the cache it is 249, each
          position exactly once. The total without the cache grows with the square of the length, and the
          stage below lets you try other lengths.
        </p>
      </Predict>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'if past_key_value is not None:', lines: 4 },
          { from: 'if self.flash and (seq_len > 1)' },
          { from: 'start_pos = past_key_values[0][0].shape[1]' },
          { from: 'position_embeddings = (self.freqs_cos[start_pos' },
          { from: 'past_len = past_key_values[0][0].shape[1] if past_key_values else 0', lines: 2 },
          { from: 'past_key_values = outputs.past_key_values if use_cache else None' },
        ]}
        notes={[
          { at: 'xk = torch.cat([past_key_value[0], xk], dim=1)', text: 'The new position’s key is appended to the stored ones. Stored keys were rotated to their positions when they were first computed, so they are ready to use.' },
          { at: 'past_kv = (xk, xv) if use_cache else None', text: 'What is kept for the next step: keys and values for 4 heads, before they are repeated for the 8 query heads. Sharing halves the cache.' },
          { at: 'if self.flash and (seq_len > 1)', text: 'The fused routine is used only when there is no cache. A cached step takes the written-out path, where the mask covers just the new rows.' },
          { at: 'start_pos = past_key_values[0][0].shape[1]', text: 'How many positions are already cached, read off the length of the first stored tensor.' },
          { at: 'position_embeddings = (self.freqs_cos[start_pos', text: 'New tokens get the rotation rows of their true positions, not rows 0, 1, 2.' },
          { at: 'outputs = self.forward(input_ids[:, past_len:]', text: 'Only tokens not yet in the cache are fed in: the whole prompt on the first step, one token on every later step.' },
        ]}
      />
      <Experiment<AttentionResult>
        command={RUN}
        result="attention.json"
        what="The script writes the same continuation twice, greedily: once by running the whole sequence through the model at every step, once with the cache. It compares the scores for the next token at every step."
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data">
                <tbody>
                  <tr><th scope="row">Prompt</th><td>“{d.cache.prompt}” ({d.cache.prompt_tokens} tokens with the start marker)</td></tr>
                  <tr><th scope="row">Tokens written</th><td>{d.cache.new_tokens}, {d.cache.same_tokens ? 'identical in both runs' : 'not identical in the two runs'}</td></tr>
                  <tr><th scope="row">Largest difference in any score</th><td>{sci(d.cache.max_logit_difference)}</td></tr>
                  <tr><th scope="row">One cached tensor</th><td>{d.cache.cached_key_shape.join(' × ')} (batch, positions, key heads, numbers per head)</td></tr>
                  <tr><th scope="row">Whole cache at the end</th><td>{d.cache.cached_tensors} tensors, {n(d.cache.cached_numbers)} numbers</td></tr>
                </tbody>
              </table>
            </div>
            <p>
              The two runs agree to rounding error, although they do not even share code: the uncached run
              uses the fused routine and the cached one the written-out path. The price of the cache is
              memory, {n(d.shapes.cache_numbers_per_token)} numbers for every token of context. At the
              longest position the table allows, {n(d.rope.table_positions)}, that would
              be {(d.shapes.cache_numbers_per_token * d.rope.table_positions * 4 / 1e6).toFixed(0)} MB in 32-bit
              numbers for one conversation. How much time the cache saves on this machine is measured in
              lesson 14.
            </p>
          </>
        )}
      </Experiment>

      <h2 id="yarn">Past the training length</h2>
      <p>
        A score that depends only on distance suggests a model that works at any length. Two things stand
        in the way. The model has only ever seen distances shorter than its training window, so the slow
        pairs have only ever been in the first small part of their turn. And although no token is told its
        absolute position, every token can work it out: the first position is always the start marker, and
        the angle between a token and that marker is the token’s position.
      </p>
      <p>
        The second point has a visible consequence, traceable to lesson 2. A training text longer than the
        window is cut, and the end marker is written into the last place. So during training, the end
        marker follows one particular position far more often than any other.
      </p>
      <Experiment<AttentionResult>
        command={RUN}
        result="attention.json"
        what="The script takes pretraining texts that run well past the window and asks, at every position, how much probability the model gives to the end marker coming next."
      >
        {d => (
          <>
            <Curves
              title="Probability that the end marker comes next, by position"
              label={`Probability of the end marker by position: the released model peaks at position ${d.window_edge.models[0].peak_input_position}`}
              series={d.window_edge.models.map((m, i) => ({
                name: `${m.weights} weights${m.rope_scaling ? ', stretch on' : ''}`,
                values: m.curve,
                tone: (m.rope_scaling ? 'blue' : i === 0 ? 'hot' : 'plain') as 'blue' | 'hot' | 'plain',
              }))}
              xStart={d.window_edge.models[0].curve_from}
              xStep={1}
              xLabel="position"
              hint={`Average over ${d.window_edge.texts} texts of ${d.window_edge.tokens_each} tokens, none of which ends anywhere near these positions.`}
            />
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Model</th><th>Position with the highest end-marker probability</th><th>Probability there</th><th>Average elsewhere</th></tr></thead>
                <tbody>
                  {d.window_edge.models.map((m, i) => (
                    <tr key={i}>
                      <td>{m.weights} weights{m.rope_scaling ? ', stretch on (see below)' : ''}</td>
                      <td>{m.peak_input_position}</td>
                      <td>{m.peak_probability.toFixed(2)}</td>
                      <td>{m.mean_probability_elsewhere.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p>
              In the middle of running text, around position {d.window_edge.models[0].peak_input_position}, the
              released model is certain the text is about to end. Nothing in the text says so. The model has
              learned where its training texts were cut. In a sample of {n(d.window_edge.texts_read)} pretraining
              texts, {pct(d.window_edge.share_longer_than_default_window)} are longer than the default window
              and would be cut by it.{' '}
              {laterPeaks(d.window_edge.models[0]).length > 0 && (
                <>Past that point the model is at positions it never trained on, and weaker peaks follow at
                positions {laterPeaks(d.window_edge.models[0]).join(' and ')}, which this lesson does not explain.</>
              )}
            </p>
            <p>
              The position also says something about the released weights. With a window
              of <Tex>{'N'}</Tex> places the end marker of a cut text sits in place <Tex>{'N - 1'}</Tex>, counting
              from 0, and is predicted from place <Tex>{'N - 2'}</Tex>. The peak is about three positions wide,
              so the reading is not exact, but its top at {d.window_edge.models[0].peak_input_position} points to a
              window of about {d.window_edge.models[0].peak_input_position + 2}, not today’s default
              of {d.window_edge.default_window}.{' '}
              {d.window_edge.models.some(m => m.weights !== 'released')
                ? (() => {
                    const own = d.window_edge.models.find(m => m.weights !== 'released')!;
                    return <>That reading makes a prediction that can be tested. A model trained with the default window should peak at or next to position {d.window_edge.default_window - 2}. The pretraining run made on this machine for lesson 7 used the default, and it peaks at position {own.peak_input_position} with probability {own.peak_probability.toFixed(2)}.</>;
                  })()
                : <>That reading makes a prediction that can be tested: a model trained with the default window should peak at or next to position {d.window_edge.default_window - 2}. The row for such a model appears here once the pretraining run of lesson 7 has finished on this machine and the script is run again.</>}
            </p>
          </>
        )}
      </Experiment>
      <p>
        So what does the model do with a text several times longer than anything it was trained on? Natural
        texts of that length are not in the training file, so the script builds a controlled one: a passage
        of 100 tokens repeated 20 times after a single start marker. Every copy has identical content. Any
        change in the loss from one copy to the next is then an effect of what is in the context and how
        far away it is, not of the text getting harder.
      </p>
      {data ? (
        <Predict
          id="attention-copies"
          question="On copy 1 the model has never seen the passage. On copy 20 it has seen it 19 times, but sits about 1,900 positions into the text. How does its loss on copy 20 compare with copy 1?"
          answer={{ kind: 'choice', options: ['Far lower: it can copy the answer from the context', 'About the same', 'Higher than on copy 1'], correct: 2 }}
          after={
            <Curves
              title="Loss on each copy of a repeated passage"
              label="Loss per copy of a passage repeated twenty times, with and without the stretch"
              series={[
                { name: 'as trained', values: data.yarn.repeated_passage.loss_off, tone: 'hot' },
                { name: 'with the stretch switched on', values: data.yarn.repeated_passage.loss_on, tone: 'blue' },
              ]}
              xStart={1}
              xStep={1}
              xLabel="copy"
              mark={{ x: (data.window_edge.models[0].peak_input_position + 2) / data.yarn.repeated_passage.passage_tokens + 0.5, text: 'training texts ended here' }}
              hint={`Average over ${data.yarn.repeated_passage.passages} passages of ${data.yarn.repeated_passage.passage_tokens} tokens. Each point is the mean loss over one copy.`}
            />
          }
        >
          <p>
            Higher: {data.yarn.repeated_passage.loss_off[data.yarn.repeated_passage.copies - 1].toFixed(2)} against{' '}
            {data.yarn.repeated_passage.loss_off[0].toFixed(2)}. The first copies go as hoped. The loss falls
            to {data.yarn.repeated_passage.loss_off[1].toFixed(2)} on copy 2 and {data.yarn.repeated_passage.loss_off[2].toFixed(2)} on
            copy 3, so the model does read the earlier copies. Copy 4 contains the position where training
            texts ended, and the certainty about an end marker costs it dearly there. After that the loss
            climbs steadily, until the model with the answer in its context nineteen times over does worse
            than it did with no context at all.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <p>
        The second curve in that figure is the same model with one configuration flag set. The flag
        switches on a method called YaRN<Cite id="peng2024" />, which changes nothing but the 48 rotation
        speeds:
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)', lines: 9 },
          { from: 'if rope_scaling is not None:', lines: 10 },
        ]}
        notes={[
          { at: 'self.inference_rope_scaling = kwargs.get', text: 'Off unless asked for. eval_llm.py and the API server expose it as --inference_rope_scaling.' },
          { at: '"factor": 16', text: 'How much the slowest pairs are slowed.' },
          { at: '"original_max_position_embeddings": 2048', text: 'The length the thresholds below are worked out for. It is a fixed setting, not the length this model was trained at.' },
          { at: 'if end / orig_max > 1.0:', text: 'end is the size of the position table, 32,768, so this holds whenever the flag is on. The stretch applies to short inputs too.' },
          { at: 'inv_dim = lambda b:', text: 'The index of the pair that completes exactly b turns in 2,048 tokens.' },
          { at: 'ramp = torch.clamp(', text: '0 for pairs that turn more than 32 times in 2,048 tokens, 1 for pairs that turn less than once, a straight line in between.' },
          { at: 'freqs = freqs * (1 - ramp + ramp / factor)', text: 'Ramp 0 keeps a pair’s speed. Ramp 1 divides it by 16.' },
        ]}
      />
      {data && <StretchBars ratio={data.yarn.frequency_ratio} wavelength={data.rope.wavelength} />}
      <p>
        The reasoning of the method runs as follows. The fast pairs encode the order of nearby tokens.
        They turned many times within the training window, the model has seen every angle they can take,
        and slowing them would blur neighbours together, so they are left alone. The slow pairs never
        completed a turn in training. At 2,000 tokens they reach angles the model has never met, but
        slowed 16 times they show the angle they used to show at 125 tokens, which it has. Distance is
        compressed for exactly the pairs that would otherwise be out of range.
      </p>
      <Experiment<AttentionResult>
        command={RUN}
        result="attention.json"
        what="The script loads the same released weights into a model built with the flag on, and compares the two on the repeated passages and on ordinary short texts."
      >
        {d => {
          const r = d.yarn.repeated_passage;
          const picks = [1, 2, 3, 4, 5, 10, 15, r.copies].filter(c => c <= r.copies);
          return (
            <>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Copy of the passage</th><th>Positions</th><th>Loss as trained</th><th>Loss with the stretch</th></tr></thead>
                  <tbody>
                    {picks.map(c => (
                      <tr key={c}>
                        <td>{c}</td>
                        <td>{n((c - 1) * r.passage_tokens + 1)} to {n(c * r.passage_tokens)}</td>
                        <td>{r.loss_off[c - 1].toFixed(2)}</td>
                        <td>{r.loss_on[c - 1].toFixed(2)}</td>
                      </tr>
                    ))}
                    <tr><td>Ordinary text</td><td>1 to {d.yarn.ordinary_text.tokens_each - 1}</td><td>{d.yarn.ordinary_text.loss_off.toFixed(3)}</td><td>{d.yarn.ordinary_text.loss_on.toFixed(3)}</td></tr>
                  </tbody>
                </table>
              </div>
              <p>
                With the stretch on, the loss keeps falling past the old edge, reaches {Math.min(...r.loss_on).toFixed(2)},
                and is still at {r.loss_on[r.copies - 1].toFixed(2)} on copy {r.copies}, where the unmodified model is
                at {r.loss_off[r.copies - 1].toFixed(2)}. The spike at the window edge is gone as well, as the first
                figure of this section showed: the cue for “the text ends here” was carried by pairs that
                the stretch slows, and they no longer reach the angle that meant it. The cost is the last row. On ordinary short
                text the stretched model is slightly worse, because {d.rope.pairs - d.yarn.pairs_unchanged} of
                its {d.rope.pairs} pairs now turn at speeds it was not trained with.
              </p>
              <p>
                Three details of this implementation are worth knowing before relying on it.
                Of the {d.rope.pairs} pairs, {d.yarn.pairs_unchanged} keep their speed, {d.yarn.pairs_fully_stretched} are
                slowed the full {d.yarn.settings.factor} times and the rest lie on the ramp, with the boundaries
                worked out for a training length of {n(d.yarn.settings.original_max_position_embeddings)} tokens,
                several times this model’s real one. The paper also sharpens the softmax a little at long
                lengths; here that multiplier, <code>attention_factor</code>, is left at {d.yarn.settings.attention_factor.toFixed(1)}.
                And the paper pairs the method with a short fine-tune at the longer length, where this
                repository applies it at inference only. The measurement above is therefore one test on one
                kind of text, not a claim that the flag makes this model good at long documents.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="check">Check yourself</h2>
      <p>Answer each one aloud or on paper before opening it.</p>
      <Check question="Why can keys and values be cached, while nothing needs to be stored for queries?">
        <p>
          Because of the causal mask, what is computed at a position never changes when later tokens are
          appended, so its key and value stay valid for good and every later token will need them. Its
          query was used once, to produce that position’s own output, and no later position ever uses it.
        </p>
      </Check>
      <Check question="The norm on queries and keys comes before the rotation. Would the order matter?">
        <p>
          Not for the length: a rotation preserves it, so a vector normalised before or after the turn has
          the same RMS. It matters for the gains. Applied before the turn, each gain scales one entry of
          the content, and the score still depends only on distance. Applied after, a pair whose two
          entries have different gains would no longer be purely rotated, and the exact relative property
          would be lost.
        </p>
      </Check>
      <Check question="A head puts 80% of its attention on the start marker. What does it add to the stream?">
        <p>
          Mostly a constant. The start marker’s value is the same vector in every text, so 80% of the
          head’s output is that vector times a number, and only the remaining 20% carries anything read
          from the text. Varying the share is a way of turning the head’s real contribution up or down.
        </p>
      </Check>
      <Check question="Sharing keys and values between heads saves two things. What does it not save?">
        <p>
          It shrinks the key and value projections and halves the cache. It does not reduce the number of
          attention scores: every one of the 8 query heads still compares each position with all earlier
          ones, and that comparison is what grows with the square of the length.
        </p>
      </Check>
      <Check question="RoPE scores depend only on distance. Why does the model still fail past its training length?">
        <p>
          Depending only on distance is not the same as working at every distance. The model has only seen
          distances inside its window, so beyond it the slow pairs reach angles that never occurred in
          training. And absolute position is not hidden: the distance to the start marker is the position,
          and the model has learned position-specific habits from it, including where training texts were
          cut.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <Sources
        groups={[
          {
            title: 'Attention',
            items: [
              { id: 'bahdanau2014', why: 'Where attention comes from: a decoder that learns where to look in the source sentence. Worth reading for how natural the idea is in its original setting.' },
              { id: 'vaswani2017', why: 'Section 3.2 defines scaled dot-product attention and multiple heads in two pages, including the reason for the square root.' },
            ],
          },
          {
            title: 'Fewer keys, and a norm on them',
            items: [
              { id: 'shazeer2019', why: 'A short note showing that one shared set of keys and values makes token-by-token decoding much faster, and why memory traffic is the reason.' },
              { id: 'ainslie2023', why: 'The grouped form used here: more than one set of keys and values, fewer than the number of heads.' },
              { id: 'henry2020', why: 'Proposes normalising queries and keys so that the softmax saturates less. This repository uses a variant of the idea.' },
            ],
          },
          {
            title: 'Position',
            items: [
              { id: 'shaw2018', why: 'The first widely used relative scheme: let the score depend on the distance between two tokens.' },
              { id: 'su2021', why: 'RoPE. Section 3.2 derives the rotation from the requirement that the dot product depend on distance alone.' },
              { id: 'haviv2022', why: 'Shows that a causal model with no position signal still learns where it is, which is worth remembering whenever a scheme is called purely relative.' },
              { id: 'peng2024', why: 'YaRN. Explains why slow and fast rotation pairs should be treated differently when the context is extended.' },
            ],
          },
          {
            title: 'Reading attention weights with care',
            items: [
              { id: 'clark2019', why: 'A careful survey of what the heads of one trained model attend to, including heavy attention to a delimiter token and the no-op reading of it.' },
              { id: 'michel2019', why: 'Removes heads one at a time and many at once. The source of the removal test used in this lesson.' },
              { id: 'jain2019', why: 'The standard caution against reading attention weights as explanations.' },
            ],
          },
        ]}
      />
    </>
  );
}
