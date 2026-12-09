import modelSource from '@repo/model/model_minimind.py?raw';
import utilsSource from '@repo/trainer/trainer_utils.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { LogitLens, NormPlayground, StreamLedger, type LensPrompt, type StreamRow } from './EmbeddingDemos';
import './embeddings.css';

interface ResidualResult {
  parameters: { total: number; groups: { name: string; count: number; share: number }[]; tied: boolean; hidden_size: number; layers: number };
  residual: { texts: number; tokens_each: number; layers: (StreamRow & { mean_share: number })[]; final_stream_rms: number };
  lens: LensPrompt[];
  norms: { scale_change: number; tiny_scale_change: number; shift_change: number; layer_norm_shift_change: number; unit_gain_output_rms: number; eps: number; gains: { name: string; mean: number; min: number; max: number }[] };
  embedding: {
    rows: number; width: number; lines_counted: number; tokens_counted: number; never_seen: number; mean_norm: number; norm_frequency_spearman: number;
    bands: { ranks: [number, number]; tokens: number; mean_norm: number; occurrences_min: number; occurrences_max: number }[];
    neighbours: { token: string; id: number; nearest: { piece: string; cosine: number }[] }[];
  };
}

const RUN = 'uv run --python .venv python learn/lab/residual.py';
const { Cite, Sources } = makeReferences(pickReferences([
  'bengio2003', 'mikolov2013', 'press2017', 'he2016', 'he2016identity', 'vaswani2017', 'ba2016', 'zhang2019', 'xiong2020',
]));

// English readings of the Chinese tokens that appear in the neighbour table.
const GLOSS: Record<string, string> = {
  猫: 'cat', 狗: 'dog', 鸟: 'bird', 动物: 'animal', 鱼: 'fish', 北京: 'Beijing', 京: 'capital', 中国: 'China', 阿里巴巴: 'Alibaba',
  江: 'river', 城市: 'city', 苹果: 'apple', 水果: 'fruit', 牛奶: 'milk', 谷: 'grain', 阿里巴巴集团: 'Alibaba Group',
};
const shown = (piece: string) => piece.replace(/ /g, '␣');
const pct = (share: number) => (share * 100).toFixed(1);

export default function Embeddings() {
  const data = useResult<ResidualResult>('residual.json');
  const finalGain = data?.norms.gains.find(g => g.name === 'norm')?.mean;
  return (
    <>
      <header className="head">
        <h1>Embeddings, norms and the residual stream</h1>
        <div className="head__meta">
          <span>Lesson <b>3 of 14</b></span>
          <span>Reads <b>model/model_minimind.py</b></span>
          <span>Needs <b>the released pretrained weights</b></span>
        </div>
      </header>
      <p className="lede">
        Between the token ids going in and the 6,400 scores coming out, the model keeps one vector of 768
        numbers per position. Every block reads that vector and adds something to it. This lesson is about
        the vector itself: where it starts, how it is kept well-scaled, and what can be read from it on the
        way.
      </p>

      <h2 id="embedding">From an id to a vector</h2>
      <p>
        The first step involves no arithmetic. The embedding table is a matrix with one row per token, and
        looking up an id returns its row<Cite id="bengio2003" />. The last step uses the same matrix the
        other way round: the output layer scores each token by the dot product of its row with the final
        vector<Cite id="press2017" />.
      </p>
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
          { at: 'self.model.embed_tokens.weight = self.lm_head.weight', text: 'The input table and the output layer are made the same tensor. One set of 4.9 million numbers does both jobs and receives gradients from both.' },
        ]}
      />
      {data ? (
        <Predict
          id="embeddings-budget"
          question="The model has about 64 million parameters. Which part holds most of them?"
          answer={{ kind: 'choice', options: ['The embedding table', 'The attention layers', 'The feed-forward layers', 'They are split about equally'], correct: 2 }}
        >
          <p>
            The feed-forward layers, with {pct(data.parameters.groups[0].share)}% of the total. Attention has{' '}
            {pct(data.parameters.groups[1].share)}% and the embedding table {pct(data.parameters.groups[2].share)}%.
            All the norms together are a rounding error. Attention gets most of the attention in
            descriptions of the Transformer, but most of what this model has learned is stored in its
            feed-forward layers, which lesson 5 opens up.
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
        what="The script loads the released pretrained weights and probes them with hooks. This first table takes the embedding row of a token and lists the six rows with the highest cosine similarity to it."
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
        Lesson 1 argued that rare tokens get little training signal. The embedding table lets you check:
        if a row is rarely updated it should stay near its small random starting value.
      </p>
      <Experiment<ResidualResult>
        command={RUN}
        result="residual.json"
        what="The same script counts how often each token occurs in 5,000 lines of pretraining text, sorts the vocabulary from most to least frequent, and reports the average length of the embedding rows in each band."
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Tokens ranked by frequency</th><th>Occurrences in the sample</th><th>Average row length</th></tr></thead>
                <tbody>
                  {d.embedding.bands.map(b => (
                    <tr key={b.ranks[0]}>
                      <td>{b.ranks[0].toLocaleString('en')} to {b.ranks[1].toLocaleString('en')}</td>
                      <td>{b.occurrences_min.toLocaleString('en')} to {b.occurrences_max.toLocaleString('en')}</td>
                      <td>{b.mean_norm.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p>
              The rarest band has the shortest rows, and across the vocabulary the rank correlation between
              frequency and row length is {d.embedding.norm_frequency_spearman.toFixed(2)}: a real effect,
              not a strong one. {d.embedding.never_seen.toLocaleString('en')} of the {d.embedding.rows.toLocaleString('en')} tokens
              did not occur at all in {d.embedding.tokens_counted.toLocaleString('en')} tokens of text.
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
      <p>Writing <Tex>{'h_\\ell'}</Tex> for the stream after block <Tex>{'\\ell'}</Tex>, the whole model is a sum:</p>
      <Tex block>{'h_L \\;=\\; \\underbrace{e_{x}}_{\\text{embedding}} \\;+\\; \\sum_{\\ell=1}^{L} \\Big( \\mathrm{Attn}_\\ell\\big(\\mathrm{N}(h_{\\ell-1})\\big) + \\mathrm{FF}_\\ell\\big(\\mathrm{N}(h_{\\ell-1} + \\mathrm{Attn}_\\ell)\\big) \\Big)'}</Tex>
      <p>
        Sixteen sub-layers each contribute one term, and the output layer reads the total. This is why the
        vector is called a stream: later blocks see everything earlier blocks wrote, and nothing is ever
        overwritten, only added to.
      </p>
      <Predict
        id="embeddings-stream-growth"
        question="Every sub-layer reads a normalised copy of the stream. What happens to the size of the stream itself as it passes through the eight blocks?"
        answer={{ kind: 'choice', options: ['It stays about constant: the norms hold it in place', 'It grows from block to block', 'It shrinks towards zero'], correct: 1 }}
      >
        <p>
          It grows. The norms sit on the branches, not on the stream, so nothing ever scales the stream
          back down, and each block adds to it. The figure below measures it on real text.
        </p>
      </Predict>
      {data ? <StreamLedger rows={data.residual.layers} finalRms={data.residual.final_stream_rms} /> : <NeedsResult command={RUN} />}
      <p>
        Read the figure from the top. The embedding is a small vector. By the last block the stream is
        many times larger, and the final feed-forward layer writes an update about as large as everything
        that came before it. The numbers are averages over {data ? data.residual.texts : 'a set of'} real
        texts.
      </p>
      <Deeper title="Why an identity path keeps a deep network trainable">
        <p>
          Unroll the sum from any block <Tex>{'\\ell'}</Tex> to the end:{' '}
          <Tex>{'h_L = h_\\ell + \\sum_{k > \\ell} F_k(h_{k-1})'}</Tex>, where <Tex>{'F_k'}</Tex> is everything
          block <Tex>k</Tex> adds. Differentiating the loss with respect to <Tex>{'h_\\ell'}</Tex>:
        </p>
        <Tex block>{'\\frac{\\partial \\mathcal{L}}{\\partial h_\\ell} \\;=\\; \\frac{\\partial \\mathcal{L}}{\\partial h_L}\\left( I \\;+\\; \\frac{\\partial}{\\partial h_\\ell} \\sum_{k > \\ell} F_k(h_{k-1}) \\right)'}</Tex>
        <p>
          The identity term means the gradient at the output reaches every block unchanged, in addition to
          whatever arrives through the later blocks. Without the skip, the gradient would be a product of
          eight Jacobians and could shrink or blow up with depth. This is the analysis of the follow-up
          residual-network paper, which showed that signals propagate directly between any two blocks
          provided the skip path is a pure identity<Cite id="he2016identity" />.
        </p>
        <p>
          “Pure identity” is the reason the norms are inside the branches. The original residual network
          applied a nonlinearity after each addition, and the original Transformer applied its norm there:
          each sub-layer was followed by “layer normalization” of the sum<Cite id="vaswani2017" />. Both
          put something on the skip path. Moving the norm to the input of each branch, as this repository
          does, leaves the stream untouched from embedding to output.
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
          { at: 'self.weight = nn.Parameter(torch.ones(dim))', text: 'The gain g: one learned multiplier per dimension, starting at 1. There is no bias.' },
          { at: 'return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)', text: 'Divide by the root mean square over the last dimension. After this every vector has RMS 1, whatever its size was.' },
          { at: 'return (self.weight * self.norm(x.float())).type_as(x)', text: 'The division is done in 32-bit floats and the result cast back. Training runs in 16-bit precision (lesson 7), where squaring and averaging 768 numbers would lose accuracy.' },
        ]}
      />
      <NormPlayground />
      <p>
        The stage shows the trade. Both norms are unaffected by multiplying the vector, which is the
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
            block. A vector in 768 dimensions with no reason to favour one sign has a mean close to zero
            already, so subtracting it would change almost nothing. This is the bet RMSNorm makes: the
            paper’s hypothesis is that the re-centring part of LayerNorm is dispensable.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<ResidualResult>
        command={RUN}
        result="residual.json"
        what="The same script checks the two invariances on the model’s own norm layer and reads out the gains it learned."
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data">
                <thead><tr><th>Change to the input</th><th>Largest change in the output</th></tr></thead>
                <tbody>
                  <tr><td>RMSNorm, input multiplied by 0.1 or 10</td><td>{d.norms.scale_change.toExponential(1)}</td></tr>
                  <tr><td>RMSNorm, 3 added to every entry</td><td>{d.norms.shift_change.toFixed(2)}</td></tr>
                  <tr><td>LayerNorm, 3 added to every entry</td><td>{d.norms.layer_norm_shift_change.toExponential(1)}</td></tr>
                  <tr><td>RMSNorm, input multiplied by 0.001</td><td>{d.norms.tiny_scale_change.toFixed(2)}</td></tr>
                </tbody>
              </table>
            </div>
            <p>
              The last row is the small print. The ε inside the square root, {d.norms.eps.toExponential(0)} here,
              stops a division by zero, and it also means a vector whose entries are around a thousandth is
              no longer scaled all the way up to RMS 1. The learned gains stay close to 1 inside the blocks
              (from {Math.min(...d.norms.gains.filter(g => g.name !== 'norm').map(g => g.mean)).toFixed(2)} to{' '}
              {Math.max(...d.norms.gains.filter(g => g.name !== 'norm').map(g => g.mean)).toFixed(2)} on average),
              and the final norm, the one feeding the output layer, learned a larger
              one, {d.norms.gains.find(g => g.name === 'norm')?.mean.toFixed(2)}.
            </p>
          </>
        )}
      </Experiment>
      <Deeper title="Where the norm sits, and why this repository needs no warm-up">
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
          repository’s learning-rate schedule agrees with that: it begins at its maximum on the first step.
        </p>
        <Code
          source={utilsSource}
          file="trainer/trainer_utils.py"
          show={[{ from: 'def get_lr(current_step, total_steps, lr):', lines: 2 }]}
          notes={[{ at: 'return lr*(0.1 + 0.45*(1 + math.cos(math.pi * current_step / total_steps)))', text: 'At step 0 the cosine is 1 and the factor is 0.1 + 0.9 = 1: the full learning rate, with no ramp. It then decays to a tenth. Lesson 7 returns to this schedule.' }]}
        />
      </Deeper>

      <h2 id="lens">Reading the stream before the end</h2>
      <p>
        If the output layer can read the stream after block 8, it can be pointed at the stream after any
        other block too: apply the final norm and the output layer to an intermediate vector and see which
        tokens it favours. Interpretability researchers call this the logit lens. It is a diagnostic, not
        something the model does, but it makes the sum from earlier visible one term at a time.
      </p>
      <Predict
        id="embeddings-lens-zero"
        question="Point the output layer at the embedding itself, before any block has run. For the prompt “The capital of France is”, what does it predict?"
        answer={{ kind: 'choice', options: ['A very common token, such as “the”', 'The token it was just given, “is”', 'Nothing in particular: a nearly flat spread over the vocabulary'], correct: 1 }}
      >
        <p>
          The token it was just given, with a probability that rounds to 1. The embedding of “is” is a row of
          the shared matrix, and the output layer scores every token by its dot product with that row. A
          row’s dot product with itself is its squared length, which beats its dot product with any other
          row by a wide margin, because rows in 768 dimensions are far from parallel. Everything the model
          knows about what comes <em>next</em> has to be added by the blocks.
        </p>
      </Predict>
      {data ? <LogitLens prompts={data.lens} /> : <NeedsResult command={RUN} />}
      <p>
        Play each prompt. The answer does not build up gradually from the first block. For most of the depth
        the favoured tokens are generic continuations, and the specific answer arrives in the last one or
        two blocks. Compare that with the stream figure above: those are the same blocks whose updates were
        largest.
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
            average <Tex>{'\\bar g'}</Tex>. For this model the rows have average
            length {data.embedding.mean_norm.toFixed(2)}, the final gain averages {finalGain.toFixed(2)}, and{' '}
            <Tex>{'\\sqrt{768} = 27.7'}</Tex>, so the token’s own score
            is about {(finalGain * Math.sqrt(768) * data.embedding.mean_norm).toFixed(0)}, while a token whose
            row has cosine 0.5 with it scores about half that. A gap of that size in the exponent of a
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
          The output layer would see a stream whose scale depends on depth and on the input. Since scores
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
          Benefit: the vocabulary is paid for once, 4.9 million parameters in place of 9.8 million, and
          every row is trained by both roles. Constraint: a token’s input vector and its output direction
          must be the same, which is exactly why the lens at depth zero predicts the input token.
        </p>
      </Check>
      <Check question="Why can this repository start training at the full learning rate?">
        <p>
          With the norm before each sub-layer the skip path is a pure identity and gradients are
          well-behaved at initialisation. The warm-up used with the original post-norm Transformer guards
          against large early gradients near the output, which this arrangement does not have.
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
              { id: 'ba2016', why: 'Layer normalisation: statistics from one example’s own activations, so it works for sequences of any length and at batch size one.' },
              { id: 'zhang2019', why: 'RMSNorm: drops the mean subtraction on the hypothesis that only the rescaling matters. Short, with the invariance analysis in Section 4.' },
              { id: 'xiong2020', why: 'Shows why the original placement needs warm-up and the pre-norm placement does not. The theory is at initialisation; the experiments carry it through training.' },
            ],
          },
        ]}
      />
    </>
  );
}
