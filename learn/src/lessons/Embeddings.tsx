import modelSource from '@repo/model/model_minimind.py?raw';
import utilsSource from '@repo/trainer/trainer_utils.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import type { Tone } from '../figures';
import { LogitLens, NormPlayground, type LensPrompt } from './EmbeddingDemos';
import { BlockDrawing, LensByDepth, LensDrawing, MeanShareByBlock, NormGains, NormInvariance, ParameterBudget, RmsNormDrawing, RowLengths, StreamByDepth, TableUsedTwice, UpdateDirections, type BlockOnTheStream } from './EmbeddingsFigures';
import { ModelMap } from './OverviewFigures';
import './embeddings.css';

interface ResidualResult {
  parameters: {
    total: number; groups: { name: string; count: number; share: number }[]; tied: boolean; hidden_size: number; layers: number;
    intermediate_size: number; attention_heads: number; key_value_heads: number;
  };
  initial: { entry_std: number; mean_row_norm: number };
  residual: {
    texts: number; positions: number; final_stream_rms: number; final_start_marker_stream_rms: number;
    layers: {
      layer: number; stream_rms: number; attention_update_rms: number; feed_forward_update_rms: number; stream_after_attention_rms: number;
      mean_share: number; attention_cosine: number; feed_forward_cosine: number; start_marker_stream_rms: number;
    }[];
  };
  lens: LensPrompt[];
  lens_all_positions: {
    positions: number; share_of_positions_where_final_never_fell: number;
    by_depth: { after_block: number; agrees_with_final: number; mean_log_prob_of_final: number; share_of_positions_where_final_fell: number | null }[];
  };
  norms: { scale_up_change: number; scale_down_change: number; tiny_scale_change: number; shift_change: number; layer_norm_shift_change: number; unit_gain_output_rms: number; eps: number; gains: { name: string; mean: number; min: number; max: number }[] };
  embedding: {
    rows: number; width: number; lines_counted: number; tokens_counted: number; never_seen: number; mean_norm: number; norm_frequency_spearman: number;
    norm_frequency_spearman_all_tokens: number; shortest_row_norm: number; never_seen_mean_norm: number;
    bytes_no_valid_text_contains: { tokens: number; mean_norm: number; shortest: number; longest: number };
    most_frequent: { piece: string; occurrences: number; row_norm: number }[];
    depth_zero: { tokens_returning_themselves: number; lowest_self_probability: number };
    bands: { ranks: [number, number]; tokens: number; mean_norm: number; occurrences_min: number; occurrences_max: number }[];
    neighbours: { token: string; id: number; nearest: { piece: string; cosine: number }[] }[];
  };
}

const RUN = 'uv run --python .venv python learn/lab/residual.py';
const { Cite, Sources } = makeReferences(pickReferences([
  'bengio2003', 'mikolov2013', 'press2017', 'he2016', 'he2016identity', 'vaswani2017', 'radford2019', 'ba2016', 'zhang2019', 'xiong2020',
  'elhage2021', 'nostalgebraist2020', 'belrose2023',
]));

// English readings of the Chinese tokens that appear in the neighbour table.
const GLOSS: Record<string, string> = {
  猫: 'cat', 狗: 'dog', 鸟: 'bird', 动物: 'animal', 鱼: 'fish', 北京: 'Beijing', 京: 'capital', 中国: 'China', 阿里巴巴: 'Alibaba',
  江: 'river', 城市: 'city', 苹果: 'apple', 水果: 'fruit', 牛奶: 'milk', 谷: 'grain', 阿里巴巴集团: 'Alibaba Group',
};
const shown = (piece: string) => piece.replace(/ /g, '␣');
const pct = (share: number) => (share * 100).toFixed(1);
const listed = (items: (string | number)[]) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`);
/** The colour of a part of the model, the same as in the drawing of the model under the opening paragraph. */
const partTone = (group: string): Tone | null => (group.startsWith('Feed-forward') ? 'aqua' : group.startsWith('Attention projections') ? 'blue' : group.startsWith('Token embedding') ? 'orange' : null);
/** The parameter groups as parts of one whole, with the two groups of norms counted together. */
const budgetParts = (groups: ResidualResult['parameters']['groups']) => [
  ...groups.flatMap(g => { const tone = partTone(g.name); return tone ? [{ name: g.name, count: g.count, tone }] : []; }),
  { name: 'All the norms', count: groups.filter(g => !partTone(g.name)).reduce((sum, g) => sum + g.count, 0), tone: 'soft' as Tone },
];
const onTheStream = (layers: ResidualResult['residual']['layers']): BlockOnTheStream[] => layers.map(l => ({
  block: l.layer, streamOnEntry: l.stream_rms, attentionAdds: l.attention_update_rms, feedForwardAdds: l.feed_forward_update_rms,
  attentionCosine: l.attention_cosine, feedForwardCosine: l.feed_forward_cosine,
}));
/** The average gain of one of a block's two norms, in the order of the blocks. */
const blockGains = (gains: ResidualResult['norms']['gains'], norm: string) =>
  gains.filter(g => g.name.endsWith(`.${norm}`)).sort((a, b) => Number(a.name.split('.')[1]) - Number(b.name.split('.')[1])).map(g => g.mean);

export default function Embeddings() {
  const data = useResult<ResidualResult>('residual.json');
  const finalNorm = data?.norms.gains.find(g => g.name === 'norm');
  const finalGain = finalNorm?.mean;
  const last = data?.residual.layers[data.residual.layers.length - 1];
  // The last feed-forward update against the stream that layer reads, which is the stream after attention.
  const lastWrites = last ? last.feed_forward_update_rms / last.stream_after_attention_rms : NaN;
  // From block 2 on, the share of positions where a block lowered the final choice's log-probability.
  const fell = data?.lens_all_positions.by_depth.slice(2).map(d => d.share_of_positions_where_final_fell ?? 0) ?? [];
  const share = (group: string) => data?.parameters.groups.find(g => g.name.startsWith(group))?.share ?? 0;
  return (
    <>
      <header className="head">
        <h1>Embeddings, norms and the residual stream</h1>
        <div className="head__meta">
          <span>Lesson <b>3 of 14</b></span>
          <span>Reads <b>model/model_minimind.py</b></span>
          <span>Needs <b>the released pretrained weights and the pretraining file</b></span>
        </div>
      </header>
      <p className="lede">
        Between the token ids going in and the 6,400 scores coming out, the model keeps one vector of 768
        numbers per position. Every block reads that vector and adds something to it. This lesson is about
        the vector itself: where it starts, how it is kept well-scaled, and what can be read from it on the
        way.
      </p>
      <ModelMap lesson={3} />

      <h2 id="embedding">From an id to a vector</h2>
      <p>
        The first step involves no arithmetic. The embedding table is a matrix with one row per token, and
        looking up an id returns its row<Cite id="bengio2003" />. The last step uses the same matrix the
        other way round: the output layer scores each token by the dot product of its row with the final
        vector<Cite id="press2017" />.
      </p>
      {data && <TableUsedTwice rows={data.embedding.rows} width={data.embedding.width} blocks={data.parameters.layers} />}
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)' },
          { from: 'hidden_states = self.dropout(self.embed_tokens(input_ids))' },
          { from: 'self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)', lines: 2 },
        ]}
        notes={[
          { at: 'nn.Embedding(config.vocab_size, config.hidden_size)', text: 'A table of 6,400 rows and 768 columns. Each row is the learned vector of one token.' },
          { at: 'self.dropout(self.embed_tokens(input_ids))', text: 'The start of the stream. Dropout is 0 by default, so this is the row itself. Note what is absent: nothing about position is added here. Position enters inside attention, in lesson 4.' },
          { at: 'self.model.embed_tokens.weight = self.lm_head.weight', text: 'The input table and the output layer are made the same tensor. One set of numbers does both jobs and receives gradients from both.' },
        ]}
      />
      {data ? (
        <Predict
          id="embeddings-budget"
          question="The model has about 64 million parameters. Which part holds most of them?"
          answer={{ kind: 'choice', options: ['The embedding table', 'The attention layers', 'The feed-forward layers', 'They are split about equally'], correct: 2 }}
        >
          <p>
            The feed-forward layers, with {pct(share('Feed-forward'))}% of the total. Attention has{' '}
            {pct(share('Attention projections'))}% and the embedding table {pct(share('Token embedding'))}%. All the
            norms together are a rounding error (they include a third use of RMSNorm, on attention's queries
            and keys, which lesson 4 covers). Attention gets most of the attention in descriptions of the
            Transformer, but most of this model's parameters, and so most of its capacity, sit in its
            feed-forward layers.
          </p>
          <ParameterBudget total={data.parameters.total} parts={budgetParts(data.parameters.groups)} />
          <p>
            The split is more lopsided here than in the original design, for two reasons that later lessons
            explain. The feed-forward layer has three weight matrices of {data.parameters.hidden_size} ×{' '}
            {data.parameters.intermediate_size.toLocaleString('en')} where the classic one has two (lesson 5). And
            keys and values use {data.parameters.key_value_heads} heads against {data.parameters.attention_heads} for
            queries, which halves two of attention's four matrices (lesson 4).
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <p>
        Training gives the rows a geometry. Tokens used in similar contexts end up pointing in similar
        directions, the observation that made word vectors famous<Cite id="mikolov2013" />. The table
        below asks the released model which rows lie closest to a few tokens.
      </p>
      <Experiment<ResidualResult>
        command={RUN}
        result="residual.json"
        what="The script loads the released pretrained weights and probes them with hooks. This first table takes the embedding row of a token and lists the rows with the highest cosine similarity to it, leaving out pieces that are not printable on their own."
      >
        {d => (
          <div className="table-wrap">
            <table className="data data--text">
              <thead><tr><th>Token</th><th>Nearest rows, with cosine similarity</th></tr></thead>
              <tbody>
                {d.embedding.neighbours.map(n => (
                  <tr key={n.id}>
                    <td><code>{shown(n.token)}</code>{GLOSS[n.token] ? ` (${GLOSS[n.token]})` : ''}</td>
                    <td>
                      {n.nearest.filter(x => !x.piece.includes('\ufffd')).map((x, i) => (
                        <span key={i}>{i > 0 && ', '}<code>{shown(x.piece)}</code>{GLOSS[x.piece] ? ` (${GLOSS[x.piece]})` : ''} {x.cosine.toFixed(2)}</span>
                      ))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Experiment>
      <p>
        Read the rows one by one when you load the table. The Chinese tokens and the numerals behave as the
        claim says: their neighbours are related words. Not every row is that good. The neighbours of the English
        word “ cat” are unrelated fragments, although other English words in the table do well. The table
        does not show why: the cosines of that row are in the same range as those of rows that read well.
        English is a small minority of this model's training text, which may be part of it, but it does not
        separate this row from the English rows that came out better.
      </p>
      <p>
        Lesson 1 argued that rare tokens receive little informative training signal. It is tempting to look
        for that in the table directly: a row that is rarely updated should stay close to its small random
        starting value. The next measurement shows why that test fails here, and what it finds instead.
      </p>
      <Experiment<ResidualResult>
        command={RUN}
        result="residual.json"
        what="The same script counts how often each token occurs in a sample of pretraining text, sorts the vocabulary from most to least frequent, and reports the average length of the embedding rows in each band. It also builds a fresh, untrained model to see how long rows are before training."
      >
        {d => (
          <>
            <RowLengths
              before={d.initial.mean_row_norm}
              bands={d.embedding.bands.map(b => ({ ranks: b.ranks, occurrences: [b.occurrences_min, b.occurrences_max], length: b.mean_norm }))}
              singled={[
                { name: 'The shortest row of all', length: d.embedding.shortest_row_norm },
                { name: `${d.embedding.bytes_no_valid_text_contains.tokens} byte tokens no text can contain`, length: d.embedding.bytes_no_valid_text_contains.mean_norm },
                { name: `${d.embedding.never_seen.toLocaleString('en')} tokens absent from the sample`, length: d.embedding.never_seen_mean_norm },
                ...d.embedding.most_frequent.slice(0, 2).map((t, i) => ({ name: `“${t.piece}”, the ${i === 0 ? 'most' : 'second most'} frequent token`, length: t.row_norm })),
              ]}
            />
            <p>
              Before training every entry is drawn with a standard deviation of {d.initial.entry_std.toFixed(2)} (the
              transformers library's default, applied when the model calls <code>post_init()</code>), which
              makes every row about {d.initial.mean_row_norm.toFixed(2)} long. No row is still there. The shortest
              is {d.embedding.shortest_row_norm.toFixed(2)}. Even
              the {d.embedding.bytes_no_valid_text_contains.tokens} single-byte tokens that no text can contain
              (byte values that valid UTF-8 never uses) have rows{' '}
              {d.embedding.bytes_no_valid_text_contains.mean_norm.toFixed(2)} long on average,
              about {(d.embedding.bytes_no_valid_text_contains.mean_norm / d.initial.mean_row_norm).toFixed(1)} times
              their starting length. The {d.embedding.never_seen.toLocaleString('en')} tokens absent from
              the {d.embedding.tokens_counted.toLocaleString('en')} tokens of text counted here, most of them
              merely rare, average {d.embedding.never_seen_mean_norm.toFixed(2)}.
            </p>
            <p>
              The reason is the tied matrix. In its output role every row receives a gradient at every
              position, whether or not its token occurs: the push term of lesson 1. So row length cannot tell
              trained rows from untrained ones. It does vary with frequency, with a rank correlation
              of {d.embedding.norm_frequency_spearman.toFixed(2)} over the tokens that occur, but not in a simple
              way: the two most frequent tokens of all,{' '}
              {d.embedding.most_frequent.slice(0, 2).map((t, i) => <span key={i}>{i > 0 && ' and '}“{t.piece}” ({t.row_norm.toFixed(2)})</span>)},
              have rows as short as those of the tokens absent from the sample. Row length, then, is not a measure of how
              well a token has been learned. What a rare row lacks is not movement but informative
              movement: it is pushed at every position and pulled towards its own contexts only on the few
              occasions its token occurs.
            </p>
          </>
        )}
      </Experiment>

      <h2 id="stream">One stream, written to by every block</h2>
      <p>
        A block does not transform the vector and pass the result on. It computes an update and adds it.
        That is the residual connection<Cite id="he2016" />, and here it is in the repository, twice per
        block:
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[{ from: 'def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):', to: 'return hidden_states, present_key_value' }]}
        notes={[
          { at: 'residual = hidden_states', text: 'Keep the stream as it arrived.' },
          { at: 'self.input_layernorm(hidden_states), position_embeddings,', text: 'Attention does not read the stream directly. It reads a normalised copy. The stream itself is not normalised.' },
          { at: 'hidden_states += residual', text: 'The attention output is added to what arrived. Attention is the only place where a position receives information from other positions.' },
          { at: 'hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))', text: 'The same pattern for the feed-forward layer: read a normalised copy, add the result. It works on each position separately.' },
        ]}
      />
      {data && <BlockDrawing width={data.parameters.hidden_size} blocks={data.parameters.layers} />}
      <p>Writing <Tex>{'h_\\ell'}</Tex> for the stream after block <Tex>{'\\ell'}</Tex>, the whole model is a sum:</p>
      <Tex block>{'h_L \\;=\\; \\underbrace{e_{x}}_{\\text{embedding}} \\;+\\; \\sum_{\\ell=1}^{L} \\Big( \\mathrm{Attn}_\\ell\\big(\\mathrm{N}(h_{\\ell-1})\\big) + \\mathrm{FF}_\\ell\\big(\\mathrm{N}(h_{\\ell-1} + \\mathrm{Attn}_\\ell)\\big) \\Big)'}</Tex>
      <p>
        Here <Tex>{'\\mathrm{N}'}</Tex> stands for each sub-layer's own norm (two per block, each with its own
        gain; one more, the final norm, is applied to the total before the output layer), and <Tex>{'\\mathrm{Attn}_\\ell'}</Tex> inside the second term abbreviates the attention
        update just computed. Two sub-layers per block each contribute one term, and the output layer reads
        the total. Interpretability researchers call this running sum the residual
        stream<Cite id="elhage2021" />: every sub-layer reads from it and writes to it, and later blocks see
        everything earlier ones wrote. Nothing is overwritten in place, although a later update can cancel
        an earlier one by writing its opposite.
      </p>
      {data ? (
        <Predict
          id="embeddings-stream-growth"
          question="Every sub-layer reads a normalised copy of the stream. What happens to the size of the stream itself as it passes through the blocks?"
          answer={{ kind: 'choice', options: ['It stays about constant: the norms hold it in place', 'It grows from block to block', 'It shrinks towards zero'], correct: 1 }}
          after={
            <>
              <StreamByDepth blocks={onTheStream(data.residual.layers)} streamAtTheEnd={data.residual.final_stream_rms} />
              <UpdateDirections blocks={onTheStream(data.residual.layers)} />
            </>
          }
        >
          <p>
            It grows. The norms sit on the branches, not on the stream, so nothing holds the stream at a
            fixed size. Growth is still not automatic, since an update could cancel what is there. The
            first figure that has opened below measures what happens on real text.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      {data && (
        <>
          <p>
            Read the first figure from the left once it is open. The embedding, at 0, is a small vector. On entry to
            the last block, which is the point after block {data.residual.layers.length - 1}, the stream is about {Math.round(data.residual.layers[data.residual.layers.length - 1].stream_rms / data.residual.layers[0].stream_rms)} times
            larger, and the final feed-forward layer writes an update about as large as the stream it reads
            ({lastWrites.toFixed(2)} times its size). The
            numbers are root mean squares over {data.residual.positions.toLocaleString('en')} positions
            of {data.residual.texts} real texts. The first position of each text is left out: it always holds the
            start marker, and its stream behaves differently, growing
            to {data.residual.final_start_marker_stream_rms.toFixed(1)} by the end.
          </p>
          <p>
            Why does the stream grow? Because the updates point mostly sideways to it. The cosine between
            an update and the stream it is added to lies
            between {Math.min(...data.residual.layers.flatMap(l => [l.attention_cosine, l.feed_forward_cosine])).toFixed(2).replace('-', '−')} and{' '}
            {Math.max(...data.residual.layers.flatMap(l => [l.attention_cosine, l.feed_forward_cosine])).toFixed(2)} across
            all the sub-layers, and for exactly perpendicular vectors (cosine 0) squared sizes add. Several cosines are clearly
            negative: the feed-forward layers of
            blocks {listed(data.residual.layers.filter(l => l.feed_forward_cosine < -0.1).map(l => l.layer))}{data.residual.layers.some(l => l.attention_cosine < -0.1) && <>, and the attention
            of block {listed(data.residual.layers.filter(l => l.attention_cosine < -0.1).map(l => l.layer))},</>} partly
            remove what is already there.
          </p>
          <p>
            And why do the updates themselves grow with depth? Every reader of the stream looks at a
            normalised copy, so an update matters to later readers only in proportion to the stream's
            current size. One reading is that in a stream that has grown, a block must write more to be
            heard. The measurement shows only that the updates keep pace with the stream, not why. Measured
            against the stream it reads, which is the stream after attention has written to it, each
            feed-forward layer after the first writes
            between {Math.min(...data.residual.layers.slice(1).map(l => l.feed_forward_update_rms / l.stream_after_attention_rms)).toFixed(1)} and{' '}
            {Math.max(...data.residual.layers.slice(1).map(l => l.feed_forward_update_rms / l.stream_after_attention_rms)).toFixed(1)} times
            its size.
          </p>
        </>
      )}
      <Deeper title="Why an identity path keeps a deep network trainable">
        <p>
          Unroll the sum from any block <Tex>{'\\ell'}</Tex> to the end:{' '}
          <Tex>{'h_L = h_\\ell + \\sum_{k > \\ell} F_k(h_{k-1})'}</Tex>, where <Tex>{'F_k'}</Tex> is everything
          block <Tex>k</Tex> adds. Differentiating the loss with respect to <Tex>{'h_\\ell'}</Tex>:
        </p>
        <Tex block>{'\\frac{\\partial \\mathcal{L}}{\\partial h_\\ell} \\;=\\; \\frac{\\partial \\mathcal{L}}{\\partial h_L}\\left( I \\;+\\; \\frac{\\partial}{\\partial h_\\ell} \\sum_{k > \\ell} F_k(h_{k-1}) \\right)'}</Tex>
        <p>
          The identity term means the gradient at the output reaches every block unchanged, in addition to
          whatever arrives through the later blocks. Without the skip, the gradient would be a product with
          one Jacobian per later block and could shrink or blow up with depth. This is the analysis of the follow-up
          residual-network paper, which showed that signals propagate directly between any two blocks
          provided the skip path is a pure identity<Cite id="he2016identity" />.
        </p>
        <p>
          “Pure identity” is the reason the norms are inside the branches. The original residual network
          applied a nonlinearity after each addition, and the original Transformer applied its norm there:
          each sub-layer was followed by “layer normalization” of the sum<Cite id="vaswani2017" />. Both
          put something on the skip path. Moving the norm to the input of each branch leaves the stream
          untouched from embedding to output. GPT-2 made that move for language models, describing it as
          “similar to a pre-activation residual network”, and added one more norm after the last
          block<Cite id="radford2019" />. This repository has the same arrangement.
        </p>
      </Deeper>

      <h2 id="norm">Normalising without the mean</h2>
      <p>
        Since the stream grows, each sub-layer needs its input brought to a known scale. LayerNorm does it
        by subtracting the mean of the vector’s entries and dividing by their standard
        deviation<Cite id="ba2016" />. This repository uses the cheaper RMSNorm, which skips the mean and
        divides by the root mean square<Cite id="zhang2019" />:
      </p>
      <Tex block>{'\\mathrm{RMSNorm}(x) \\;=\\; g \\odot \\frac{x}{\\sqrt{\\tfrac{1}{d}\\sum_{i=1}^{d} x_i^2 + \\varepsilon}}'}</Tex>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[{ from: 'class RMSNorm(torch.nn.Module):', to: 'return (self.weight * self.norm(x.float())).type_as(x)' }]}
        notes={[
          { at: 'def __init__(self, dim: int, eps: float = 1e-5):', text: 'The default of 1e-5 is not the value the model runs with. Every norm of the model is built with rms_norm_eps from the config, which is 1e-6.' },
          { at: 'self.weight = nn.Parameter(torch.ones(dim))', text: 'The gain g: one learned multiplier per dimension, starting at 1. There is no bias.' },
          { at: 'return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)', text: 'Divide by the root mean square over the last dimension. After this every vector has RMS 1, whatever its size was, apart from the effect of eps on very small vectors, which the measurement below finds.' },
          { at: 'return (self.weight * self.norm(x.float())).type_as(x)', text: 'The division is done in 32-bit floats and the result cast back. Training runs in 16-bit precision (lesson 7), where squaring and averaging 768 numbers would lose accuracy.' },
        ]}
      />
      {data && <RmsNormDrawing width={data.parameters.hidden_size} eps={data.norms.eps} rmsAfterDividing={data.norms.unit_gain_output_rms} />}
      <NormPlayground />
      <p>
        The stage shows the trade, with the small ε and the gains left out. Both norms are unaffected by multiplying the vector by a positive number, which is the
        property that matters for a growing stream. Only LayerNorm is also unaffected by adding a constant
        to every entry. Whether that second invariance is worth its cost is an empirical question.
      </p>
      {data ? (
        <Predict
          id="embeddings-mean-share"
          question="Take the hidden vectors of this model on real text. What share of their squared size is accounted for by their mean, the part LayerNorm would remove and RMSNorm keeps?"
          answer={{ kind: 'choice', options: ['About half', 'About a tenth', 'Well under one percent'], correct: 2 }}
        >
          <p>
            Between {(Math.min(...data.residual.layers.map(l => l.mean_share)) * 100).toFixed(2)}% and{' '}
            {(Math.max(...data.residual.layers.map(l => l.mean_share)) * 100).toFixed(2)}%, depending on the
            block. That is what chance alone gives. The mean of a vector is its component along one
            particular direction out of {data.parameters.hidden_size}, the one with all entries equal, and a
            vector with no preference for that direction carries 1/{data.parameters.hidden_size}, or{' '}
            {(100 / data.parameters.hidden_size).toFixed(2)}%, of its squared size there. LayerNorm is RMSNorm
            applied after removing that single component, so on these vectors the two would agree almost
            exactly. Whether training also does as well without re-centring is a separate question; it is
            the RMSNorm paper's hypothesis, which its experiments support<Cite id="zhang2019" />.
          </p>
          <MeanShareByBlock shares={data.residual.layers.map(l => l.mean_share)} width={data.parameters.hidden_size} />
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<ResidualResult>
        command={RUN}
        result="residual.json"
        what="The same script checks the two invariances on the model’s own norm layer and reads out the gains it learned."
      >
        {d => (
          <>
            <NormInvariance
              scaled={[
                { name: '× 10', change: d.norms.scale_up_change },
                { name: '× 0.1', change: d.norms.scale_down_change },
                { name: '× 0.001', change: d.norms.tiny_scale_change },
              ]}
              shifted={[
                { name: 'RMSNorm', change: d.norms.shift_change, tone: 'blue' },
                { name: 'LayerNorm', change: d.norms.layer_norm_shift_change, tone: 'soft' },
              ]}
            />
            <p>
              The input multiplied by 0.001 is the small print. The ε inside the square root, {d.norms.eps.toExponential(0)} here,
              stops a division by zero, and it also means a vector whose entries are around a thousandth is
              no longer scaled all the way up to RMS 1. Its trace is already visible where the input is multiplied by 0.1:
              shrinking the input tenfold moves the output in the fourth decimal, where enlarging it tenfold
              moves nothing beyond rounding.
            </p>
            <NormGains
              beforeAttention={blockGains(d.norms.gains, 'input_layernorm')}
              beforeFeedForward={blockGains(d.norms.gains, 'post_attention_layernorm')}
              final={d.norms.gains.find(g => g.name === 'norm')?.mean ?? NaN}
              width={d.parameters.hidden_size}
            />
            <p>
              The learned gains stay close to 1 inside the blocks
              (from {Math.min(...d.norms.gains.filter(g => g.name !== 'norm').map(g => g.mean)).toFixed(2)} to{' '}
              {Math.max(...d.norms.gains.filter(g => g.name !== 'norm').map(g => g.mean)).toFixed(2)} on average),
              and the final norm, the one feeding the output layer, learned a larger
              one, {d.norms.gains.find(g => g.name === 'norm')?.mean.toFixed(2)}.
            </p>
          </>
        )}
      </Experiment>
      <Deeper title="Where the norm sits, and why this repository trains without a warm-up by default">
        <p>
          The original Transformer normalised after each addition (post-norm). This repository normalises
          before each sub-layer (pre-norm) and once more at the very end, since nothing else would bring the
          grown stream back to a fixed scale before the output layer:
        </p>
        <Code
          source={modelSource}
          file="model/model_minimind.py"
          show={[{ from: 'hidden_states = self.norm(hidden_states)' }, { from: 'logits = self.lm_head(hidden_states[:, slice_indices, :])' }]}
          notes={[
            { at: 'hidden_states = self.norm(hidden_states)', text: 'The one norm that is applied to the stream itself, after the last block.' },
            { at: 'logits = self.lm_head(hidden_states[:, slice_indices, :])', text: 'The output layer therefore always sees vectors of the same scale, however large the stream grew.' },
          ]}
        />
        <p>
          The choice has a consequence for training. A theoretical analysis of the two placements found
          that with post-norm the expected gradients near the output are large at initialisation, which is
          why such models need a learning-rate warm-up, and that with pre-norm the gradients are
          well-behaved from the start, so the warm-up can be removed<Cite id="xiong2020" />. The
          repository’s learning-rate schedule is consistent with that: its warm-up is an option that is
          switched off by default, so a run begins a hair below its maximum, with no ramp. That is weaker than
          showing pre-norm is what makes it safe. This trainer also clips
          gradients (lesson 7), the model is only eight blocks deep, and warm-up remains common practice in
          larger pre-norm models, partly for the optimiser's sake.
        </p>
        <p>
          One more thing the repository leaves out: GPT-2 shrinks the initial weights of the layers that
          write to the stream by <Tex>{'1/\\sqrt{N}'}</Tex>, with <Tex>{'N'}</Tex> the number of such
          layers, to account for how their contributions pile up<Cite id="radford2019" />. Here the model
          defines no initialisation of its own and takes the library default for every weight matrix.
        </p>
        <Code
          source={utilsSource}
          file="trainer/trainer_utils.py"
          show={[{ from: 'def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):', lines: 7 }]}
          notes={[
            { at: 'warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0', text: 'The number of warm-up steps. The trainers pass their --warmup_ratio option, whose default is 0, so by default there are none.' },
            { at: 'return lr * (0.1 + 0.45 * (1 + math.cos(angle)))', text: 'With no warm-up the angle is 0 at step 0, where the cosine is 1 and the factor is 0.1 + 0.9 = 1, the full learning rate. The loops count from step 1, so the first update is made a hair below that, with no ramp. The rate then decays to a tenth. Lesson 7 returns to this schedule.' },
          ]}
        />
      </Deeper>

      <h2 id="lens">Reading the stream before the end</h2>
      <p>
        If the output layer can read the stream after block 8, it can be pointed at the stream after any
        other block too: apply the final norm and the output layer to an intermediate vector and see which
        tokens it favours. Interpretability researchers call this the logit
        lens<Cite id="nostalgebraist2020" />. It is a diagnostic, not something the model does, but it makes
        the sum from earlier visible one term at a time.
      </p>
      {data && <LensDrawing blocks={data.parameters.layers} />}
      {data ? (
        <Predict
          id="embeddings-lens-zero"
          question="Point the output layer at the embedding itself, before any block has run. For the prompt “The capital of France is”, what does it predict?"
          answer={{ kind: 'choice', options: ['A very common token, such as “the”', 'The token it was just given, “is”', 'Nothing in particular: a nearly flat spread over the vocabulary'], correct: 1 }}
          after={<LogitLens prompts={data.lens} vocabulary={data.embedding.rows} />}
        >
          <p>
            The token it was just given, with a probability that rounds to 1. The embedding of “is” is a row of
            the shared matrix. The final norm rescales it and multiplies each of its entries by a learned
            gain, and the output layer scores every token by its dot product with the result. Were the gain
            one number for all entries, a row’s score against itself would be a multiple of its squared
            length, and another row could beat that only by being both close in direction and longer. The
            learned gains differ little{finalNorm ? <>, from {finalNorm.min.toFixed(2)} to {finalNorm.max.toFixed(2)}</> : null}, and
            in this model no row does: the script tries
            all {data.embedding.rows.toLocaleString('en')} tokens,
            and {data.embedding.depth_zero.tokens_returning_themselves.toLocaleString('en')} come back as themselves,
            the least certain with probability {data.embedding.depth_zero.lowest_self_probability.toFixed(3)}.
            Everything the model knows about what comes <em>next</em> has to be added by the blocks.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <p>
        Play each prompt in the stage that opens under the prediction. In all four, the token the model
        finally chooses takes the lead late, within the last three blocks, and before that the lens favours
        generic continuations. Late is not the same as sudden, though: in the Sunset and Seasons prompts the
        answer's probability climbs over three blocks.
      </p>
      {data && (
        <>
          <p>
            Four prompts prove little, so the script also applies the lens at
            all {data.lens_all_positions.positions.toLocaleString('en')} positions of the texts used for the stream
            figures and compares each depth with the model's final choice:
          </p>
          <LensByDepth
            positions={data.lens_all_positions.positions}
            depths={data.lens_all_positions.by_depth.map(d => ({ afterBlock: d.after_block, agrees: d.agrees_with_final, logProbability: d.mean_log_prob_of_final, fell: d.share_of_positions_where_final_fell }))}
          />
          <p>
            Both readings hold at once. The final choice becomes the lens's favourite late: two blocks
            before the end it leads at only {(data.lens_all_positions.by_depth[data.lens_all_positions.by_depth.length - 3].agrees_with_final * 100).toFixed(0)}%
            of positions. Yet its average log-probability rises at every block, so on average the answer is
            being assembled all the way through. A single position does not climb that smoothly. From block 2
            on, each block lowers the log-probability of the final choice
            at {(Math.min(...fell) * 100).toFixed(0)}% to {(Math.max(...fell) * 100).toFixed(0)}% of the positions,
            and at only {(data.lens_all_positions.share_of_positions_where_final_never_fell * 100).toFixed(0)}% of
            them does it never fall.
          </p>
        </>
      )}
      <p>
        One caution applies to everything in this section. The lens can only show what is already expressed
        in the output layer's coordinates. An intermediate stream may hold the same information in another
        form that later blocks translate, so a late arrival in the lens is not proof that the model had not
        worked the answer out earlier. A later study found the plain lens unreliable for this reason and
        proposed training a small translating map for each layer<Cite id="belrose2023" />.
      </p>
      {data && finalGain !== undefined && (
        <Deeper title="Why the lens returns the input token at depth zero, with numbers">
          <p>
            At depth zero the stream is the embedding row <Tex>{'e_i'}</Tex>. The final norm rescales it to
            RMS 1 and multiplies by its gain, and the output layer takes dot products with every row:
          </p>
          <Tex block>{'z_j \\;=\\; e_j \\cdot \\Big( g \\odot \\frac{e_i}{\\mathrm{rms}(e_i)} \\Big) \\;\\approx\\; \\bar{g}\\, \\sqrt{d}\\; \\lVert e_j \\rVert \\cos(e_i, e_j)'}</Tex>
          <p>
            using <Tex>{'\\mathrm{rms}(e_i) = \\lVert e_i \\rVert / \\sqrt{d}'}</Tex> and treating the gain as its
            average <Tex>{'\\bar g'}</Tex>. For “{shown(data.lens[0].last_token)}” the row has
            length {data.lens[0].last_token_row_norm.toFixed(2)}, the final gain averages {finalGain.toFixed(2)},
            and <Tex>{`\\sqrt{${data.parameters.hidden_size}} = ${Math.sqrt(data.parameters.hidden_size).toFixed(1)}`}</Tex>,
            so the formula puts the token’s own score
            at {(finalGain * Math.sqrt(data.parameters.hidden_size) * data.lens[0].last_token_row_norm).toFixed(1)}. The
            measured score is {data.lens[0].depth_zero_own_logit.toFixed(1)}, and the runner-up
            scores {data.lens[0].depth_zero_runner_up_logit.toFixed(1)}. A gap of that size in the exponent of a
            softmax leaves nothing for any other token.
          </p>
          <p>
            The same calculation shows what the blocks have to do. To make the model predict Paris, the sum
            of their updates must rotate the stream away from the row of “is” and towards the row of the
            answer, by an amount large enough to overcome that starting gap.
          </p>
        </Deeper>
      )}

      <h2 id="check">Check yourself</h2>
      <p>Answer each one aloud or on paper before opening it.</p>
      <Check question="The stream is never normalised inside the model, yet every sub-layer receives input of RMS about 1. How?">
        <p>
          Each sub-layer reads through its own norm: the block passes <code>input_layernorm(h)</code> to
          attention and <code>post_attention_layernorm(h)</code> to the feed-forward layer, and adds the
          result to the un-normalised <code>h</code>. Only after the last block is the stream itself
          normalised.
        </p>
      </Check>
      <Check question="What would break if the final norm before the output layer were removed?">
        <p>
          The output layer would see a stream whose scale varies with the position and the input. Since scores
          are dot products, a larger stream means sharper probabilities for no good reason, and the scale
          the output layer was trained for would no longer hold.
        </p>
      </Check>
      <Check question="RMSNorm is not invariant to adding a constant to every entry. Why does that cost little here?">
        <p>
          Because the mean of a hidden vector across its 768 entries is tiny compared with the vector:
          well under one percent of its squared size in this model. Removing it would barely change the
          result.
        </p>
      </Check>
      <Check question="Input and output embeddings are tied. Give one benefit and one constraint that follow.">
        <p>
          Benefit: the vocabulary is paid for once, not twice, and every row is trained as an output direction at every position and as an input wherever its token is read. Constraint: a token’s input vector and its output direction
          must be the same, which is exactly why the lens at depth zero predicts the input token.
        </p>
      </Check>
      <Check question="By default the repository’s schedule starts with no warm-up, a hair below the full learning rate. What makes that plausible, and what does it not prove?">
        <p>
          With the norm before each sub-layer the skip path is a pure identity and gradients are
          well-behaved at initialisation. The warm-up used with the original post-norm Transformer guards
          against large early gradients near the output, which this arrangement does not have. It does not
          prove that pre-norm removes every need for a warm-up: the trainer also clips gradients, the model
          is shallow, and larger pre-norm models commonly still warm up.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <p>The bracketed numbers above point here.</p>
      <Sources
        groups={[
          {
            title: 'Vectors for tokens',
            items: [
              { id: 'bengio2003', why: 'Introduces learning a vector for every word jointly with the model that predicts the next word. The embedding table in its original setting.' },
              { id: 'mikolov2013', why: 'The word2vec paper. The reason anyone expects nearby vectors to mean related words, shown at scale.' },
              { id: 'press2017', why: 'Argues the output matrix is itself a word embedding and should be tied to the input one.' },
            ],
          },
          {
            title: 'The residual path',
            items: [
              { id: 'he2016', why: 'Residual learning: layers that learn what to add to their input. Written for image networks; the idea is the same.' },
              { id: 'he2016identity', why: 'The follow-up that analyses why the skip must be a pure identity and moves normalisation and activation into the branch. Section 2 has the derivation used above.' },
            ],
          },
          {
            title: 'Normalisation and where to put it',
            items: [
              { id: 'vaswani2017', why: 'The original Transformer, with its norm after each addition. Section 3.1 describes the arrangement this repository departs from.' },
              { id: 'radford2019', why: 'GPT-2. One sentence of Section 2.3 describes the arrangement used here: the norm moved to the input of each sub-block, and one more norm after the last block.' },
              { id: 'ba2016', why: 'Layer normalisation: statistics from one example’s own activations, so it works for sequences of any length and at batch size one.' },
              { id: 'zhang2019', why: 'RMSNorm: drops the mean subtraction on the hypothesis that only the rescaling matters. Short, with the invariance analysis in Section 4.' },
              { id: 'xiong2020', why: 'Shows why the original placement needs warm-up and the pre-norm placement does not. The theory is at initialisation; the experiments carry it through training.' },
            ],
          },
          {
            title: 'Reading the stream (recent, and not from journals)',
            items: [
              { id: 'elhage2021', why: 'The source of the “residual stream” picture: layers that read from and write to one shared sum. An online article, and the standard reference for the term.' },
              { id: 'nostalgebraist2020', why: 'The blog post that introduced the logit lens, on GPT-2. Cited because it is where the method comes from.' },
              { id: 'belrose2023', why: 'Shows where the plain lens misleads and proposes a trained correction for each layer. Read it before drawing conclusions from any lens plot, this lesson’s included.' },
            ],
          },
        ]}
      />
    </>
  );
}
