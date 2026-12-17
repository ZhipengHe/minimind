import modelSource from '@repo/model/model_minimind.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { AttentionMap, CacheStepper, HeadGrid, RotationDials, StretchBars, type HeadRow, type MapPrompt } from './AttentionDemos';
import {
  AS_TRAINED, AttentionPath, BeforeTheScore, CacheOfOneBlock, EndMarkerByPosition, EndOfWindowCue, HeadsOverKeys, LossByCopy, PairTurned, PairsStopped,
  RotationChecks, SOME_PAIRS, STRETCHED, StartMarkerParts, StretchOffAndOn, StretchTakenApart, TrainedScoresByBlock, TurnPeriods, UntrainedSpread,
  type CopyLosses, type PairTestRow,
} from './AttentionFigures';
import { ModelMap } from './OverviewFigures';
import './attention.css';

interface EdgeModel {
  weights: string; rope_scaling: boolean; peak_input_position: number; peak_probability: number;
  mean_probability_elsewhere: number; curve_from: number; curve: number[];
  first_position_above_half: number | null; positions_above_half: number[];
}
interface PairTest {
  key: string; change: string; loss_inside_window: number; ordinary_text_loss: number;
  end_marker_first_position_above_half: number | null; end_marker_highest_probability: number; loss_per_copy: number[] | null;
}
interface AttentionResult {
  window_edge: { texts: number; tokens_each: number; default_window: number; texts_read: number; share_longer_than_default_window: number; share_with_end_marker_in_last_place: number; largest_share_with_end_marker_elsewhere: number; models: EdgeModel[] };
  shapes: {
    hidden_size: number; layers: number; heads: number; key_value_heads: number; head_dim: number; queries_per_key_head: number;
    projections: Record<string, [number, number]>; parameters_per_block: number; parameters_per_block_unshared: number;
    cache_numbers_per_token: number; cache_numbers_per_token_unshared: number;
  };
  rope: {
    base: number; pairs: number; table_positions: number; frequency: number[]; wavelength: number[]; formula_max_relative_error: number;
    pretraining_window: number; fine_tuning_window: number; pairs_turning_fully_in_pretraining_window: number;
    pairs_turning_fully_in_fine_tuning_window: number; pairs_turning_fully_in_table: number;
    checks: {
      trials: number; length_change: number; max_shift_small: number; shift_large: number;
      score_change_shift_up_to_1500: number; score_change_shift_30000: number;
      score_change_shift_up_to_1500_exact_angles: number; score_change_shift_30000_exact_angles: number;
    };
  };
  qk_norm: {
    bound_with_unit_gains: number; untrained: { weight_std: number; score_std_with_norms: number; score_std_without_norms: number };
    layers: { layer: number; query_gain_mean: number; key_gain_mean: number; score_std: number; score_max: number; score_min: number; score_std_with_unit_gains: number; largest_weight_mean: number }[];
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
    pair_tests: PairTest[]; pair_test_settings: { speed_when_slowed: number; table_moved_by: number };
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
const sci = (v: number) => {
  if (v === 0) return '0';
  const [mantissa, exponent] = v.toExponential(0).split('e');
  const raised = [...String(Math.abs(Number(exponent)))].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('');
  return `${mantissa} × 10${Number(exponent) < 0 ? '⁻' : ''}${raised}`;
};
const list = (items: (string | number)[]) =>
  items.length < 3 ? items.join(' and ') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const range = (values: number[], show: (v: number) => string) => `${show(Math.min(...values))} to ${show(Math.max(...values))}`;
const mean = (values: number[]) => values.reduce((s, v) => s + v, 0) / values.length;
/** The copy from which the loss rises with every further copy. */
const risesFrom = (losses: number[]) => losses.reduce((last, loss, k) => (k > 0 && loss < losses[k - 1] ? k + 1 : last), 1);
/** The training window, read off the first position where the end marker becomes more likely than not. */
const windowOf = (m: EdgeModel) => (m.first_position_above_half ?? m.peak_input_position) + 2;
/** The run of positions, starting at the first, where the end marker is more likely than not. */
const plateau = (m: EdgeModel) => m.positions_above_half.filter(p => p - (m.first_position_above_half ?? p) < 5);
/** Positions of further clear peaks in the end-marker curve, away from the main one. */
const laterPeaks = (m: EdgeModel) =>
  m.curve
    .map((v, i) => ({ v, position: m.curve_from + i, top: v >= (m.curve[i - 1] ?? 0) && v >= (m.curve[i + 1] ?? 0) }))
    .filter(p => p.top && p.v > 0.2 && Math.abs(p.position - m.peak_input_position) > 3)
    .map(p => p.position);

/** The repeated passage of the last section, and the copy that holds the place where training texts ended. */
const passageOf = (d: AttentionResult) => ({
  passages: d.yarn.repeated_passage.passages,
  passageTokens: d.yarn.repeated_passage.passage_tokens,
  edgeCopy: Math.ceil(windowOf(d.window_edge.models[0]) / d.yarn.repeated_passage.passage_tokens),
});

export default function Attention() {
  const data = useResult<AttentionResult>('attention.json');
  const heads = data?.patterns.heads ?? [];
  const cost = (h: HeadRow) => h.loss_increase_when_removed;
  const first = heads.filter(h => h.layer === 1);
  const later = heads.filter(h => h.layer > 1);
  const sinks = [...heads].sort((p, q) => q.to_start_marker - p.to_start_marker).slice(0, 2);
  const lowestFirst = first.length ? Math.min(...first.map(cost)) : 0;
  const laterAsCostly = later.filter(h => cost(h) >= lowestFirst).length;
  const early = heads.filter(h => h.layer >= 2 && h.layer <= 4);
  const previous = [...early].sort((p, q) => q.to_previous_token - p.to_previous_token)[0];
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
      <ModelMap lesson={4} />

      <h2 id="scores">One position asks, the others answer</h2>
      <p>
        The idea is older than the Transformer. A translation model of 2014 let its decoder “search” the
        source sentence at every step and take a weighted average of what it found, with the weights
        computed by the network itself<Cite id="bahdanau2014" />. The Transformer made that operation the
        whole architecture and gave it the form used here<Cite id="vaswani2017" />. Each position{' '}
        <Tex>{'i'}</Tex> turns its input <Tex>{'x_i'}</Tex> into three vectors: a query (what it is looking
        for), a key (what it can be found by) and a value (what it hands over when found). Then
      </p>
      <Tex block>{'a_{ij} \\;=\\; \\frac{\\exp\\!\\big( q_i \\cdot k_j / \\sqrt{d} \\big)}{\\sum_{l \\le i} \\exp\\!\\big( q_i \\cdot k_l / \\sqrt{d} \\big)} \\quad (j \\le i), \\qquad \\mathrm{out}_i \\;=\\; \\sum_{j \\le i} a_{ij}\\, v_j'}</Tex>
      <p>
        Here <Tex>{'d'}</Tex> is the number of entries in a query. A query is compared by a dot product with
        the key of every position up to its own, the scores become weights that sum to 1, and the output is
        the weighted average of the values. Both sums stop at <Tex>{'i'}</Tex>: a position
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
          this reason, with the same variance argument in a footnote: “We suspect that for large values of <Tex>{'d_k'}</Tex>, the dot products grow large in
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
          { at: 'if attention_mask is not None: scores', text: 'A second mask, for padding. A position marked 0 gets a large negative number added to its column and so receives no attention. The pretraining and fine-tuning trainers pass no mask: padding sits at the end of a training text, where the causal mask already hides it from every real token, and padded positions are left out of the loss. Passing a mask with any 0 in it also switches the fused path off.' },
          { at: 'F.softmax(scores, dim=-1)', text: 'Each row of scores becomes weights that sum to 1, and multiplying by the values takes their weighted average.' },
          { at: 'self.o_proj(output)', text: 'The results of the 8 heads are laid side by side and mixed by one more linear map. This is the update that lesson 3 saw added to the stream. The two dropouts in this function, one on the weights and one here on the output, have a rate of 0 by default.' },
        ]}
      />
      {data && <AttentionPath hidden={data.shapes.hidden_size} heads={data.shapes.heads} keyHeads={data.shapes.key_value_heads} headDim={data.shapes.head_dim} />}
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
        The 8 outputs are laid side by side again, and one more matrix, <Tex>{'W_O'}</Tex>, mixes them into
        the update that is added to the stream.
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
      {data && (
        <HeadsOverKeys
          hidden={data.shapes.hidden_size}
          layers={data.shapes.layers}
          heads={data.shapes.heads}
          keyHeads={data.shapes.key_value_heads}
          headDim={data.shapes.head_dim}
          weightsAsBuilt={data.shapes.parameters_per_block}
          weightsUnshared={data.shapes.parameters_per_block_unshared}
          cacheAsBuilt={data.shapes.cache_numbers_per_token}
          cacheUnshared={data.shapes.cache_numbers_per_token_unshared}
        />
      )}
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
          block in its four projections (the two norms of the next section add {2 * data.shapes.head_dim} gains)
          where four full-width projections would have {n(data.shapes.parameters_per_block_unshared)},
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
      {data && <BeforeTheScore headDim={data.shapes.head_dim} />}
      <p>
        A vector of 96 numbers with RMS 1 has length <Tex>{'\\sqrt{96}'}</Tex>, so with the gains at their
        starting value of 1 the score becomes
      </p>
      <Tex block>{'\\frac{\\hat q \\cdot \\hat k}{\\sqrt{d}} \\;=\\; \\frac{\\sqrt{d}\\,\\sqrt{d}\\,\\cos(\\hat q, \\hat k)}{\\sqrt{d}} \\;=\\; \\sqrt{d}\\,\\cos(\\hat q, \\hat k)'}</Tex>
      <p>
        The score no longer depends on how long the query and the key are, only on the angle between them,
        and it cannot leave the interval from <Tex>{'-\\sqrt{96}'}</Tex> to <Tex>{'\\sqrt{96}'}</Tex>, about
        ±9.8. The learned gains then change that. Raised or lowered together they stretch or shrink the interval, as
        a temperature of the softmax would, and set unevenly they also count some of the 96 directions for
        more than others. The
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
            <UntrainedSpread withNorms={d.qk_norm.untrained.score_std_with_norms} withoutNorms={d.qk_norm.untrained.score_std_without_norms} />
            <p>
              Both numbers can be worked out in advance. With the norms, two unrelated directions give a
              cosine with standard deviation <Tex>{'1/\\sqrt{d}'}</Tex>, and multiplying
              by <Tex>{'\\sqrt{d}'}</Tex> gives 1. Without them, the scale is whatever the initial weights
              happen to produce: each entry of a query is a sum of {d.shapes.hidden_size} inputs of RMS 1 times
              weights of standard deviation {d.qk_norm.untrained.weight_std.toFixed(2)}, which has standard
              deviation <Tex>{`${d.qk_norm.untrained.weight_std.toFixed(2)}\\sqrt{${d.shapes.hidden_size}} = ${(d.qk_norm.untrained.weight_std * Math.sqrt(d.shapes.hidden_size)).toFixed(3)}`}</Tex>.
              A key entry has the same, and the score’s spread is the product of the two
              scales, <Tex>{`${(d.qk_norm.untrained.weight_std * Math.sqrt(d.shapes.hidden_size)).toFixed(3)}^2 = ${(d.qk_norm.untrained.weight_std ** 2 * d.shapes.hidden_size).toFixed(2)}`}</Tex>.
              So the norms make the starting sharpness of attention independent of how the weights were
              initialised.
            </p>
            <TrainedScoresByBlock
              headDim={d.shapes.head_dim}
              limit={d.qk_norm.bound_with_unit_gains}
              untrainedSpread={d.qk_norm.untrained.score_std_with_norms}
              blocks={d.qk_norm.layers.map(l => ({
                block: l.layer, queryGain: l.query_gain_mean, keyGain: l.key_gain_mean, spread: l.score_std,
                spreadAtUnitGains: l.score_std_with_unit_gains, largestScore: l.score_max, largestWeight: l.largest_weight_mean,
              }))}
            />
            <p>
              Training raised the gains a little above 1 in every block, so some scores now exceed the
              unit-gain limit of {d.qk_norm.bound_with_unit_gains.toFixed(1)}, and the spread of the scores
              is {range(d.qk_norm.layers.map(l => l.score_std), v => v.toFixed(1))} where the untrained model had{' '}
              {d.qk_norm.untrained.score_std_with_norms.toFixed(1)}. The gains account for only part of that. With
              the trained weights and every gain set back to 1 the spread is
              still {range(d.qk_norm.layers.map(l => l.score_std_with_unit_gains), v => v.toFixed(1))}: the cosines
              between trained queries and keys are spread more widely than those of unrelated directions. The
              last panel says what that sharpness amounts to: on average the single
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
        Group the 96 numbers of a head into 48 pairs and read each pair as a point in the plane. In
        this section <Tex>{'i'}</Tex> numbers the pairs, no longer the positions. A token at
        position <Tex>{'m'}</Tex> has pair <Tex>{'i'}</Tex> of its query turned by the
        angle <Tex>{'m\\theta_i'}</Tex>, and a key at position <Tex>{'n'}</Tex> has its pair turned
        by <Tex>{'n\\theta_i'}</Tex>. A dot product of two turned vectors depends only on the difference of
        the two angles, which gives the property everything rests on:
      </p>
      <Tex block>{'\\langle R_m q,\\; R_n k \\rangle \\;=\\; \\sum_{i=1}^{48} \\lvert q_i \\rvert\\, \\lvert k_i \\rvert \\cos\\!\\big( (m-n)\\,\\theta_i + \\phi_i \\big), \\qquad \\theta_i = \\mathrm{base}^{-2(i-1)/d}'}</Tex>
      <p>
        Here <Tex>{'\\lvert q_i \\rvert'}</Tex> and <Tex>{'\\lvert k_i \\rvert'}</Tex> are the lengths of the
        two pairs and <Tex>{'\\phi_i'}</Tex> is the angle from the key’s pair to the query’s before any rotation, all three set by
        the content. Position enters only as <Tex>{'m - n'}</Tex>. Each pair turns at its own speed, the
        first by one radian per token and each later one more slowly, so that between them the pairs can
        tell apart both neighbouring tokens and tokens thousands of positions apart.
      </p>
      {data && <PairTurned pairs={data.rope.pairs} speed={data.rope.frequency[0]} />}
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
          question="The same two words, 3 positions apart, appear near the start of a text and again 1,000 positions later. Is the attention score between them the same both times? Answer for block 1 and for block 5."
          answer={{ kind: 'choice', options: ['Different in both blocks: far positions are rotated more', 'The same in both blocks: the score depends only on the distance', 'The same in block 1, in general different in block 5'], correct: 2 }}
          after={<RotationDials frequency={data.rope.frequency} />}
        >
          <p>
            The same in block 1 and, in general, different in block 5. At the later place every pair of both
            vectors has turned further, the fastest many times round and the slowest hardly at all. But in
            each pair the query and the key have turned on by the same angle, and the score only sees the angle between them. The figure that has opened below shows
            it with four of the 48 pairs. That settles block 1, where a query and a key are computed from
            the token’s own embedding and nothing else. From block 2 on they are computed from the stream,
            which by then holds what earlier attention layers have read, and that differs between the two
            places. Rotation makes position relative. It does not make two occurrences of a word the same.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<AttentionResult>
        command={RUN}
        result="attention.json"
        what="The same script checks the two properties numerically with the repository’s own rotation function, on random vectors at random positions, and reads the 48 speeds back out of the model’s table."
        hold
      >
        {d => (
          <>
            <RotationChecks
              trials={d.rope.checks.trials}
              lengthChange={d.rope.checks.length_change}
              smallMove={d.rope.checks.max_shift_small}
              largeMove={d.rope.checks.shift_large}
              small={{ table: d.rope.checks.score_change_shift_up_to_1500, exactAngles: d.rope.checks.score_change_shift_up_to_1500_exact_angles }}
              large={{ table: d.rope.checks.score_change_shift_30000, exactAngles: d.rope.checks.score_change_shift_30000_exact_angles }}
              speeds={d.rope.formula_max_relative_error}
            />
            <p>
              Scores are of order 1. Rotation preserves length to rounding error. The two checks with moved
              tokens are small but not at that level, and the second
              is {Math.round(d.rope.checks.score_change_shift_30000 / d.rope.checks.score_change_shift_up_to_1500)} times
              the first. Both have one cause. The table is built from angles held as 32-bit numbers, and a
              32-bit number near {n(d.rope.checks.shift_large)} is resolved only
              to {sig(2 ** (Math.floor(Math.log2(d.rope.checks.shift_large)) - 23), 1)} radians, more coarsely than one
              near {n(d.rope.checks.max_shift_small)}. With the same angles computed in 64 bits, both fall to rounding
              error. So the property is exact in the mathematics and approximate in the table, with an error that
              grows with position and is still small at the far end.
            </p>
          </>
        )}
      </Experiment>
      {data ? (
        <Predict
          id="attention-turns"
          question={`The pretraining default cuts every text at ${data.rope.pretraining_window} tokens. How many of the 48 rotation pairs complete at least one full turn within that window?`}
          answer={{ kind: 'choice', options: ['All 48', '30', `${data.rope.pairs_turning_fully_in_pretraining_window}`, '3'], correct: 2 }}
          after={
            <TurnPeriods
              wavelength={data.rope.wavelength}
              lengths={[
                { name: `the pretraining window, ${n(data.rope.pretraining_window)} tokens`, value: data.rope.pretraining_window },
                { name: `the fine-tuning window, ${n(data.rope.fine_tuning_window)} tokens`, value: data.rope.fine_tuning_window },
                { name: `the whole table, ${n(data.rope.table_positions)} positions`, value: data.rope.table_positions },
              ]}
            />
          }
        >
          <p>
            {data.rope.pairs_turning_fully_in_pretraining_window}. The fastest pair turns once
            every {sig(data.rope.wavelength[0])} tokens and the slowest once every {sig(data.rope.wavelength[data.rope.pairs - 1])},
            with the periods growing by a constant factor from pair to pair. The fine-tuning window
            of {data.rope.fine_tuning_window} tokens is long enough for {data.rope.pairs_turning_fully_in_fine_tuning_window} pairs,
            and even the whole table of {n(data.rope.table_positions)} positions for
            only {data.rope.pairs_turning_fully_in_table}. The other pairs cover part of a turn at most, and the slowest
            almost none: over the whole pretraining window the last pair turns
            by {sig(data.rope.pretraining_window * data.rope.frequency[data.rope.pairs - 1] * 180 / Math.PI)} of a degree.
            How much the model relies on such pairs is measured in the last section, where it is pushed past
            its training length.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Deeper title="Why the score depends only on the distance, in two lines">
        <p>
          Write pair <Tex>{'i'}</Tex> of the query as a complex number <Tex>{'q_i'}</Tex> and of the key
          as <Tex>{'k_i'}</Tex>. Turning by an angle is multiplying by a unit complex number, and the dot
          product of two points in the plane is the real part of one times the conjugate of the other. The
          upright <Tex>{'\\mathrm{i}'}</Tex> is the imaginary unit:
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
            In block 1. Removing any one of its heads raises the loss
            by {range(first.map(cost), v => v.toFixed(2))}, from a starting loss of {data.patterns.loss.toFixed(2)}.
            Of the {later.length} heads elsewhere, {laterAsCostly === 1 ? 'one reaches' : `${laterAsCostly} reach`} the
            lowest of those figures (the most costly adds {Math.max(...later.map(cost)).toFixed(2)}), and half
            of all {heads.length} heads add less than {median.toFixed(2)}. Setting an output to zero is a blunt
            test, since the rest of the model never saw a zero there. A milder one replaces the head’s output
            by its average over the sample’s texts, which keeps whatever is constant and removes only what
            depends on the text. It gives the same picture: {range(first.map(h => h.loss_increase_when_averaged), v => v.toFixed(2))} in
            block 1 and at most {Math.max(...later.map(h => h.loss_increase_when_averaged)).toFixed(2)} elsewhere.
            The table that has opened below has every head and both tests, with three other measures to
            switch between.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      {data && (
        <>
          <p>
            The table of all {heads.length} heads (it opens once the prediction above is answered) has other
            measures to switch between. They show a drift with depth more than they show distinct kinds of
            head. The heads of block 1 give about half of their attention to the token they are standing
            on ({range(first.map(h => h.to_itself), v => pct(v))}). In blocks 2 to 4 the token just before gets
            far more than its even share of {pct(data.patterns.uniform.to_previous_token)}, up
            to {pct(previous.to_previous_token)} for one head, although {early.filter(h => h.to_itself > h.to_previous_token).length} of
            the {early.length} heads there still give more to their own position than to the one before. And from
            block 5 on, a large share goes to the very first position, the start marker: averaged over a
            block’s heads it is {range(blockShare(1, 4), v => pct(v))} in blocks 1 to 4
            and {range(blockShare(5, depth), v => pct(v))} in blocks 5 to {depth}. These are measurements
            on {data.patterns.texts} texts of {data.patterns.tokens_each} tokens, and they describe where the
            weights fall, not what the heads compute.
          </p>
          <p>
            Attention to the start marker deserves a second look, because it seems wasteful. That
            position always holds the same token and can see nothing but itself, so at each depth its
            stream is the same vector in every text, and its key and its value in a given head are
            constants. A head that puts most of its weight there would seem to add a fixed vector to the
            stream and read little from the actual text. The weights overstate it. What a position
            contributes is its weight times its value, and in these heads the start marker’s value is short.
            Take the two heads that look at the start marker
            most, {sinks.map((h, i) => `${i ? ' and ' : ''}head ${h.head} of block ${h.layer} (${pct(h.to_start_marker)} of its attention)`).join('')}.
            After the output projection the start marker’s value has
            length {sinks.map(h => h.start_value_length.toFixed(2)).join(' and ')}, against an average
            of {sinks.map(h => h.other_value_length.toFixed(2)).join(' and ')} for the other positions. Split what
            each head writes into the part read from the start marker and the part read from the text. The
            squared length of the start marker’s part
            is {sinks.map(h => pct(h.start_part_share_of_output)).join(' and ')} of that of the whole output.
          </p>
          <StartMarkerParts
            heads={sinks.map(h => ({
              block: h.layer, head: h.head, toStartMarker: h.to_start_marker, removed: h.loss_increase_when_removed,
              withoutStartPart: h.loss_increase_without_start_part, withoutTextPart: h.loss_increase_without_text_part,
            }))}
          />
          <p>
            Dropping the start marker’s part costs almost nothing, and keeping only that part costs as much
            as removing the head. So these heads still write what they read from the text. The weight that
            goes to the start marker buys a contribution close to zero, which scales down everything else
            the head writes at that position. A study of BERT found the same habit with that model’s
            separator token and suggested it serves as a no-op, a place to look when the head has nothing
            to contribute<Cite id="clark2019" />. The short value is direct evidence for that reading here.
          </p>
          <p>
            Two cautions before reading more into the table. The start marker has just illustrated the
            first: a large weight is not evidence that the position mattered to the result. Attention
            weights often disagree with other measures of importance, and quite different weights can give
            the same output<Cite id="jain2019" />. And a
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
            The explorer shows single heads on two short sentences. Try any head of block 1, then
            head {previous.head} of block {previous.layer} (the one that looks most at the token before), then
            head {sinks[0].head} of block {sinks[0].layer}. In the English sentence the model goes on to
            predict “{data.maps[0].next.piece.trim()}” with probability {data.maps[0].next.p.toFixed(2)}.
            {data.maps[0].without_context && (
              <>
                {' '}That word is not taken from the first sentence alone. Given
                only “{data.maps[0].without_context.text}”, the model gives it {data.maps[0].without_context.p_of_same_token.toFixed(2)}
                {data.maps[0].without_context.top_piece === data.maps[0].next.piece ? ', already its first choice' : ''}.
                What the first sentence adds is the rise
                from {data.maps[0].without_context.p_of_same_token.toFixed(2)} to {data.maps[0].next.p.toFixed(2)}, and
                attention is the only route by which anything in it could have reached the last position.
              </>
            )}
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
          { at: 'if self.flash and (seq_len > 1)', text: 'The fused routine runs only when more than one position comes in, nothing is cached yet and no position is masked as padding. With the cache on, that is the first step, which takes the whole prompt. Every later step feeds one token and takes the written-out path, where the causal mask is added to the columns of the new positions only.' },
          { at: 'start_pos = past_key_values[0][0].shape[1]', text: 'How many positions are already cached, read off the length of the first stored tensor.' },
          { at: 'position_embeddings = (self.freqs_cos[start_pos', text: 'New tokens get the rotation rows of their true positions, not rows 0, 1, 2.' },
          { at: 'outputs = self.forward(input_ids[:, past_len:]', text: 'Only tokens not yet in the cache are fed in: the whole prompt on the first step, one token on every later step.' },
        ]}
      />
      {data && <CacheOfOneBlock layers={data.shapes.layers} keyHeads={data.shapes.key_value_heads} headDim={data.shapes.head_dim} />}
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
              The two runs agree to rounding error, although after the first step they do not share code:
              the uncached run uses the fused routine every time, and the cached run uses it once, for the
              prompt, and the written-out path for every token after. The price of the cache is
              memory, {n(d.shapes.cache_numbers_per_token)} numbers for every token of context. At the
              longest position the table allows, {n(d.rope.table_positions)}, that would
              be {(d.shapes.cache_numbers_per_token * d.rope.table_positions * 4 / 1e6).toFixed(0)} MB in 32-bit
              numbers for one conversation. How much time the cache saves is measured in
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
        absolute position, nothing stops a model from working out how far a token is from the beginning
        of the text: the first position always holds the start marker, attention can find it, and the
        rotation between the two encodes the distance. A model can therefore learn habits tied to
        particular positions.
      </p>
      <p>
        This one has, and the habit is traceable to lesson 2. A training text longer than the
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
            <EndMarkerByPosition
              texts={d.window_edge.texts}
              tokensEach={d.window_edge.tokens_each}
              models={d.window_edge.models.map(m => ({
                name: `${m.weights === 'released' ? 'released weights' : 'the run of lesson 7'}${m.rope_scaling ? ', stretch on' : ''}`,
                tone: m.rope_scaling ? STRETCHED : m.weights === 'released' ? AS_TRAINED : 'soft',
                dashed: m.weights !== 'released',
                from: m.curve_from, curve: m.curve, firstAboveHalf: m.first_position_above_half, peak: m.peak_probability, elsewhere: m.mean_probability_elsewhere,
              }))}
            />
            <p>
              In the middle of running text the released model becomes certain that the text is about to
              end: the probability of the end marker is above one half at
              positions {list(plateau(d.window_edge.models[0]))}. Nothing in the text says so. The model has
              learned where its training texts were cut. In the first {n(d.window_edge.texts_read)} texts
              of the pretraining file, cut at the default window, {pct(d.window_edge.share_with_end_marker_in_last_place, 1)} have
              their end marker in the last place, and the next most common place
              holds {pct(d.window_edge.largest_share_with_end_marker_elsewhere, 1)}. (Lesson 2 draws its
              texts from the whole file at random and finds a larger share cut.){' '}
              {laterPeaks(d.window_edge.models[0]).length > 0 && (
                <>Past that point the model is at positions it never trained on, and {laterPeaks(d.window_edge.models[0]).length === 1 ? 'a weaker peak follows at position' : 'weaker peaks follow at positions'}{' '}
                {list(laterPeaks(d.window_edge.models[0]))}, which this lesson does not explain.</>
              )}
            </p>
            <p>
              The position also says something about the released weights. With a window
              of <Tex>{'N'}</Tex> places the end marker of a cut text sits in place <Tex>{'N - 1'}</Tex>, counting
              from 0, and is predicted from place <Tex>{'N - 2'}</Tex>, the last place the loss grades. The two
              places after it are never graded, so the first position at which the end marker becomes likely
              is the one to read: <Tex>{'N - 2'}</Tex>. For the released model that
              is {d.window_edge.models[0].first_position_above_half}, which points to a window
              of {windowOf(d.window_edge.models[0])}, not today’s default of {d.window_edge.default_window}.{' '}
              {d.window_edge.models.some(m => m.weights !== 'released')
                ? (() => {
                    const own = d.window_edge.models.find(m => m.weights !== 'released')!;
                    return <>That reading makes a prediction that can be tested. A model trained with the default window should cross one half at position {d.window_edge.default_window - 2}. The course’s pretraining run in lesson 7 used the default, and {own.first_position_above_half === null ? 'its end-marker probability never crosses one half, which this reading did not predict' : `it crosses at position ${own.first_position_above_half} and stays above through position ${Math.max(...plateau(own))}`}.</>;
                  })()
                : <>That reading makes a prediction that can be tested: a model trained with the default window should cross one half at position {d.window_edge.default_window - 2}. The line for such a model appears here once the pretraining run of lesson 7 has been made and the script is run again.</>}
            </p>
          </>
        )}
      </Experiment>
      <p>
        So what does the model do with a text several times longer than anything it was trained on? A natural
        text of that length changes in content along the way, so the script builds a controlled one: a short
        passage repeated many times after a single start marker. Every copy has identical content. Any
        change in the loss from one copy to the next is then an effect of what is in the context and how
        far away it is, not of the text getting harder.
      </p>
      {data ? (
        <Predict
          id="attention-copies"
          question={`The passage has ${data.yarn.repeated_passage.passage_tokens} tokens and is repeated ${data.yarn.repeated_passage.copies} times. On copy 1 the model has never seen it. On copy ${data.yarn.repeated_passage.copies} it has seen it ${data.yarn.repeated_passage.copies - 1} times, but sits about ${n((data.yarn.repeated_passage.copies - 1) * data.yarn.repeated_passage.passage_tokens)} positions into the text. How does its loss on copy ${data.yarn.repeated_passage.copies} compare with copy 1?`}
          answer={{ kind: 'choice', options: ['Far lower: it can copy the answer from the context', 'About the same', 'Higher than on copy 1'], correct: 2 }}
          after={
            <LossByCopy
              runs={[
                { name: 'as trained', tone: AS_TRAINED, losses: data.yarn.repeated_passage.loss_off },
                { name: 'with the stretch switched on', tone: STRETCHED, losses: data.yarn.repeated_passage.loss_on },
              ]}
              passage={passageOf(data)}
            />
          }
        >
          <p>
            Higher: {data.yarn.repeated_passage.loss_off[data.yarn.repeated_passage.copies - 1].toFixed(2)} against{' '}
            {data.yarn.repeated_passage.loss_off[0].toFixed(2)}. The first copies go as hoped. The loss falls
            to {data.yarn.repeated_passage.loss_off[1].toFixed(2)} on copy 2 and {data.yarn.repeated_passage.loss_off[2].toFixed(2)} on
            copy 3, so the model does read the earlier copies.
            Copy {Math.ceil(windowOf(data.window_edge.models[0]) / data.yarn.repeated_passage.passage_tokens)} contains
            the position where training texts ended, and the certainty about an end marker costs it dearly
            there. After that the loss recovers, and from copy {risesFrom(data.yarn.repeated_passage.loss_off)} on it rises with every copy, until the model with the answer in its
            context {data.yarn.repeated_passage.copies - 1} times over does worse than it did with no context at
            all.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <p>
        The second curve in the figure that follows the prediction is the same model with one configuration flag set. The flag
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
          { at: 'inv_dim = lambda b:', text: 'The place in the list of pairs, counted from 0, where a pair would complete exactly b turns in 2,048 tokens. It usually falls between two pairs.' },
          { at: 'ramp = torch.clamp(', text: '0 for pairs that turn more than 32 times in 2,048 tokens, 1 for pairs that turn less than once, a straight line in between.' },
          { at: 'freqs = freqs * (1 - ramp + ramp / factor)', text: 'Ramp 0 keeps a pair’s speed. Ramp 1 divides it by 16.' },
        ]}
      />
      {data && <StretchBars ratio={data.yarn.frequency_ratio} wavelength={data.rope.wavelength} />}
      <p>
        The argument for the method runs as follows. The fast pairs encode the order of nearby tokens.
        They turned many times within the training window, the model has seen every angle they can take,
        and slowing them would blur neighbours together, so they are left alone. The slow pairs never
        completed a turn in training. Far past the window they reach angles the model has never met, but
        slowed {data ? data.yarn.settings.factor : 16} times they stay in the range it has seen: at 2,000 tokens such a pair shows
        the angle it used to show at {data ? n(2000 / data.yarn.settings.factor) : 125}. The pairs in between are slowed by an
        amount that rises from one group to the other. The two experiments below test this argument on the
        released model, first the flag as a whole and then one group of pairs at a time.
      </p>
      <Experiment<AttentionResult>
        command={RUN}
        result="attention.json"
        what="The script loads the same released weights into a model built with the flag on, and compares the two on the repeated passages and on ordinary short texts."
        hold
      >
        {d => {
          const r = d.yarn.repeated_passage;
          return (
            <>
              <StretchOffAndOn
                runs={[
                  { name: 'as trained', tone: AS_TRAINED, losses: r.loss_off },
                  { name: 'with the stretch switched on', tone: STRETCHED, losses: r.loss_on },
                ]}
                passage={passageOf(d)}
                ordinary={{ texts: d.yarn.ordinary_text.texts, lastPosition: d.yarn.ordinary_text.tokens_each - 1, losses: [d.yarn.ordinary_text.loss_off, d.yarn.ordinary_text.loss_on] }}
              />
              <p>
                With the stretch on, the loss keeps falling past the old edge and
                reaches {Math.min(...r.loss_on).toFixed(2)} on copy {r.loss_on.indexOf(Math.min(...r.loss_on)) + 1}. Then it
                rises again: on copy {r.copies} it is {r.loss_on[r.copies - 1].toFixed(2)},{' '}
                {(r.loss_on[r.copies - 1] / Math.min(...r.loss_on)).toFixed(1)} times its lowest value, where the
                unmodified model is at {r.loss_off[r.copies - 1].toFixed(2)}. The stretch postpones the decline and
                does not remove it. The spike at the window edge is gone as well, as the first figure of this
                section showed. The cost is in the second panel: on ordinary short text the stretched model is
                slightly worse.
              </p>
            </>
          );
        }}
      </Experiment>
      <p>
        The argument made claims about groups of pairs, and those can be tested one group at a time. The
        rotation speeds are not weights. They can be changed on a trained model without touching anything
        it has learned.
      </p>
      <Experiment<AttentionResult>
        command={RUN}
        result="attention.json"
        what="The script changes the rotation of some pairs of the released model and leaves the rest alone, in several ways, and repeats the measurements of this section each time. No weight is changed."
        hold
      >
        {d => {
          const r = d.yarn.repeated_passage;
          const t = (key: string) => d.yarn.pair_tests.find(p => p.key === key)!;
          const edgeCopy = Math.ceil(windowOf(d.window_edge.models[0]) / r.passage_tokens);
          const copy = (p: PairTest, c: number) => (p.key === 'as_trained' ? r.loss_off : p.loss_per_copy)?.[c - 1];
          const shown = (v: number | undefined) => (v === undefined ? 'not run' : v.toFixed(2));
          const gain = (key: string, c: number) => (copy(t('as_trained'), c) ?? NaN) - (copy(t(key), c) ?? NaN);
          const copies = Array.from({ length: r.copies }, (_, i) => i + 1);
          // The first copy from which the fully slowed pairs alone gain more than the partly slowed ones on every later copy.
          const fullLeadsFrom = copies.find(c => copies.filter(k => k >= c).every(k => gain('stretch_full_only', k) > gain('stretch_ramp_only', k)));
          const slowedBeatsStopped = (copy(t('stretch_full_only'), r.copies) ?? NaN) < (copy(t('slow_pairs_still'), r.copies) ?? NaN);
          const slowed = 1 - d.yarn.pair_test_settings.speed_when_slowed;
          const still = d.rope.pairs - d.rope.pairs_turning_fully_in_pretraining_window;
          const ramp = d.rope.pairs - d.yarn.pairs_unchanged - d.yarn.pairs_fully_stretched;
          const edgeAt = t('as_trained').end_marker_first_position_above_half;
          /** Each change to the rotation named in fewer words, for the rows and lines of a chart. */
          const inShort: Record<string, string> = {
            as_trained: 'As trained',
            slow_pairs_still: `${d.yarn.pairs_fully_stretched} slowest pairs stopped`,
            pairs_without_full_turn_still: `${still} pairs with no full turn stopped`,
            fast_pairs_still: `${d.rope.pairs_turning_fully_in_pretraining_window} fastest pairs stopped`,
            table_shifted: `Whole table moved on ${n(d.yarn.pair_test_settings.table_moved_by)} positions`,
            all_slowed_5_percent: `Every pair ${pct(slowed)} slower`,
            fastest_slowed_5_percent: `Only the ${d.yarn.pairs_unchanged} fastest pairs ${pct(slowed)} slower`,
            stretch_ramp_only: `Only the ${ramp} partly slowed pairs`,
            stretch_full_only: `Only the ${d.yarn.pairs_fully_stretched} fully slowed pairs`,
            stretch: 'The whole stretch',
          };
          const toneOf = (key: string) => (key === 'as_trained' ? AS_TRAINED : key === 'stretch' ? STRETCHED : SOME_PAIRS);
          const rows = (...keys: string[]): PairTestRow[] =>
            keys.map(t).map(p => ({
              name: inShort[p.key] ?? p.change, tone: toneOf(p.key), lossInsideWindow: p.loss_inside_window, lossOnOrdinaryText: p.ordinary_text_loss,
              endMarkerFrom: p.end_marker_first_position_above_half, endMarkerPeak: p.end_marker_highest_probability,
            }));
          /** The loss on every copy under one change, for the changes whose copies were scored. */
          const lossesByCopy = (key: string, more: Partial<CopyLosses> = {}): CopyLosses[] => {
            const losses = key === 'as_trained' ? r.loss_off : t(key).loss_per_copy;
            return losses ? [{ name: inShort[key], tone: toneOf(key), losses, ...more }] : [];
          };
          return (
            <>
              <PairsStopped rows={rows('as_trained', 'slow_pairs_still', 'pairs_without_full_turn_still', 'fast_pairs_still')} />
              <p>
                The figure above asks which pairs the model uses inside its window. Stopping
                the {d.yarn.pairs_fully_stretched} slowest pairs altogether, so that they carry no position at all,
                moves the loss there from {t('as_trained').loss_inside_window.toFixed(3)} to {t('slow_pairs_still').loss_inside_window.toFixed(3)}.
                Stopping all {still} pairs that never complete a turn in the window
                costs {(t('pairs_without_full_turn_still').loss_inside_window - t('as_trained').loss_inside_window).toFixed(2)}, and
                stopping the {d.rope.pairs_turning_fully_in_pretraining_window} fastest wrecks the model
                ({t('fast_pairs_still').loss_inside_window.toFixed(2)}). So inside its window this model reads position
                from its faster pairs, and more than half of the {d.rope.pairs} carry almost nothing that
                the loss can see. That is the price of the base. With a base
                of {n(d.rope.base)} the slowest pair needs {sig(d.rope.wavelength[d.rope.pairs - 1])} tokens for one turn, a
                range laid out for contexts far longer than this model’s, and at a window
                of {d.rope.pretraining_window} most of it goes unused.
              </p>
              <EndOfWindowCue rows={rows('as_trained', 'table_shifted', 'all_slowed_5_percent', 'fastest_slowed_5_percent')} />
              <p>
                The figure above is about the cue for the end of the window. Moving the whole table on
                by {n(d.yarn.pair_test_settings.table_moved_by)} positions changes nothing, as it should: only
                differences of angle reach the scores. Slowing every pair by {pct(slowed)} moves the first
                position from {edgeAt} to {t('all_slowed_5_percent').end_marker_first_position_above_half}, which is the
                same distance on a slower clock
                ({edgeAt} ÷ {d.yarn.pair_test_settings.speed_when_slowed} ≈ {edgeAt === null ? '' : (edgeAt / d.yarn.pair_test_settings.speed_when_slowed).toFixed(0)}).
                So the cue is a distance. The beginning of the text is the one fixed point in every text and
                the natural thing for it to be measured from, though the script does not test that. Slowing only
                the {d.yarn.pairs_unchanged} fastest pairs moves the cue just as far. Its place is read from the
                fastest pairs, whose angles repeat every {sig(d.rope.wavelength[0])} to {sig(d.rope.wavelength[d.yarn.pairs_unchanged - 1])} tokens,
                and not from the slow pairs that could tell far positions apart on their own.
              </p>
              <StretchTakenApart
                rows={rows('as_trained', 'stretch_ramp_only', 'stretch_full_only', 'stretch')}
                runs={[
                  ...lossesByCopy('as_trained'),
                  ...lossesByCopy('stretch_ramp_only'),
                  ...lossesByCopy('stretch_full_only', { dashed: true }),
                  ...lossesByCopy('stretch'),
                  ...lossesByCopy('slow_pairs_still', { name: `${inShort.slow_pairs_still} instead of slowed`, tone: 'soft', dashed: true }),
                ]}
                passage={passageOf(d)}
              />
              <p>
                The figure above takes the stretch apart. Its cost on ordinary text comes from
                the {ramp} partly slowed pairs: changing those alone gives {t('stretch_ramp_only').ordinary_text_loss.toFixed(3)},
                the whole stretch {t('stretch').ordinary_text_loss.toFixed(3)}, and the fully slowed pairs
                alone {t('stretch_full_only').ordinary_text_loss.toFixed(3)}. The low loss on copy {edgeCopy} comes from the
                same {ramp} pairs, and so does the disappearance of the end-of-window cue: the fastest pairs fix
                its exact place, but they are not enough to produce it once these pairs are changed. Far past the
                window both groups contribute: on copy {r.copies} the loss
                is {shown(copy(t('as_trained'), r.copies))} as trained, {shown(copy(t('stretch_ramp_only'), r.copies))} with
                only the partly slowed pairs changed, {shown(copy(t('stretch_full_only'), r.copies))} with only the fully
                slowed ones and {shown(copy(t('stretch'), r.copies))} with both.
              </p>
              <p>
                So the argument for the method holds here only in part. The slow pairs do cause harm far past
                the window, and slowing them removes part of it. But slowing them {d.yarn.settings.factor} times
                is {slowedBeatsStopped ? 'hardly' : 'no'} better than stopping them
                ({shown(copy(t('stretch_full_only'), r.copies))} against{' '}
                {shown(copy(t('slow_pairs_still'), r.copies))} on copy {r.copies}): the model was hardly using what
                they encode, so there was little distance information to preserve. And the flag’s cost on
                ordinary text, the loss of the end-of-window cue and its gain on the copies just past the
                window come from the partly slowed pairs, which the model does rely on inside its
                window (the difference between the second and third rows of this experiment’s first figure is made up of such pairs).
                {fullLeadsFrom === undefined ? null : <> Only from copy {fullLeadsFrom} on do the fully slowed
                pairs alone give the larger gain.</>} Why changing the speed of the partly slowed pairs helps
                on a repeated passage, this lesson does not establish.
              </p>
              <p>
                Some details of this implementation are worth knowing before relying on it.
                Of the {d.rope.pairs} pairs, {d.yarn.pairs_unchanged} keep their speed, {d.yarn.pairs_fully_stretched} are
                slowed the full {d.yarn.settings.factor} times and the rest lie on the ramp, with the boundaries
                worked out for a training length of {n(d.yarn.settings.original_max_position_embeddings)} tokens,
                several times this model’s real one. The ramp here is a straight line in the index of the pair,
                where the paper’s is a straight line in the number of turns a pair completes. The paper also
                multiplies the scores by a factor that grows with the stretch
                (by its rule, {((0.1 * Math.log(d.yarn.settings.factor) + 1) ** 2).toFixed(2)} for a stretch
                of {d.yarn.settings.factor}). The setting for it here, <code>attention_factor</code>, multiplies
                the queries and the keys alike and so enters the scores squared: the paper’s rule corresponds
                to a value of {(0.1 * Math.log(d.yarn.settings.factor) + 1).toFixed(2)}, and it is left
                at {d.yarn.settings.attention_factor.toFixed(1)}. The paper reports the method both with a short
                fine-tune at the longer length and without any, and for use without fine-tuning it proposes
                a stretch that is recomputed as the input grows. This repository applies one fixed stretch to
                every input, the option of which the paper warns that “the model may experience a performance
                discount at a length less than <Tex>{'L'}</Tex>”<Cite id="peng2024" />, <Tex>{'L'}</Tex> being the
                length the model was first trained for, which is the cost on
                ordinary text measured above. Last, the flag’s help text in <code>eval_llm.py</code> and the API
                server describes a stretch of 4 times, and the configured factor
                is {d.yarn.settings.factor}. The measurements above are tests on one model and one kind of
                text, not a claim that the flag makes this model good at long documents.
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
          Less than the weights suggest. The start marker’s value is the same vector in every text, but
          what a position contributes is its weight times its value, and in the heads measured above that
          value is much shorter than the values of other positions. Most of what such a head writes is
          still what it read from the text, scaled down by the weight that went to the start marker. A
          weight says where a head looked. Weight times value says what it wrote.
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
          distances inside its window, and beyond it the slow pairs reach angles that never occurred in
          training: stopping those pairs made the far copies of the repeated passage easier. And position
          is not hidden. A distance from the beginning of the text can be read from the rotation, and the
          model has learned habits tied to it, including where its training texts were cut.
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
              { id: 'su2021', why: 'RoPE. Section 3.1 states the requirement that the dot product depend on the two contents and the distance alone, Section 3.2 gives the rotation that meets it, and Section 3.4.1 derives it.' },
              { id: 'haviv2022', why: 'Shows that a causal model with no position signal still learns where it is, which is worth remembering whenever a scheme is called purely relative.' },
              { id: 'peng2024', why: 'YaRN. Argues that slow and fast rotation pairs should be treated differently when the context is extended, and describes both a fixed stretch and one that follows the length of the input.' },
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
