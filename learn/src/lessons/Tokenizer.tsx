import trainTokenizer from '@repo/trainer/train_tokenizer.py?raw';
import modelSource from '@repo/model/model_minimind.py?raw';
import { Check, Code, Experiment, Note, Predict, Tex, useStored } from '../components';
import { BpeLab } from '../BpeLab';
import { Playground } from '../demos';
import { Deeper, makeReferences, type Reference } from '../theory';

interface TokenizerResult {
  vocab_size: number;
  special_tokens: number;
  byte_tokens: number;
  merges: number;
  texts: { name: string; lang: string; chars: number; bytes: number; tokens: number; chars_per_token: number; bytes_per_token: number; round_trip: boolean }[];
  rare: { text: string; tokens: { id: number; raw: string; decoded_alone: string; broken: boolean }[] };
  model_sizes: { vocab_size: number; total: number; embedding: number; embedding_share: number }[];
  init_loss: { measured: number; ln_vocab: number };
  chat: { text: string; tokens: { id: number; piece: string }[] };
}

// Numbered in the order of the reading list, as in a paper's bibliography. Each entry was checked
// against the paper's own page. Classic, canonical sources come first; a recent paper is cited only
// where no classic covers the point.
const REFERENCES: Reference[] = [
  { id: 'shannon1948', authors: 'Claude E. Shannon', year: 1948, title: 'A Mathematical Theory of Communication', venue: 'Bell System Technical Journal 27(3), 379–423', url: 'https://doi.org/10.1002/j.1538-7305.1948.tb01338.x' },
  { id: 'shannon1951', authors: 'Claude E. Shannon', year: 1951, title: 'Prediction and Entropy of Printed English', venue: 'Bell System Technical Journal 30(1), 50–64', url: 'https://doi.org/10.1002/j.1538-7305.1951.tb01366.x' },
  { id: 'zipf1949', authors: 'George Kingsley Zipf', year: 1949, title: 'Human Behavior and the Principle of Least Effort', venue: 'Addison-Wesley Press (book)' },
  { id: 'bengio2003', authors: 'Yoshua Bengio, Réjean Ducharme, Pascal Vincent and Christian Jauvin', year: 2003, title: 'A Neural Probabilistic Language Model', venue: 'Journal of Machine Learning Research 3, 1137–1155', url: 'https://www.jmlr.org/papers/v3/bengio03a.html' },
  { id: 'vaswani2017', authors: 'Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin', year: 2017, title: 'Attention Is All You Need', venue: 'NeurIPS 2017', url: 'https://arxiv.org/abs/1706.03762' },
  { id: 'press2017', authors: 'Ofir Press and Lior Wolf', year: 2017, title: 'Using the Output Embedding to Improve Language Models', venue: 'EACL 2017', url: 'https://arxiv.org/abs/1608.05859' },
  { id: 'gage1994', authors: 'Philip Gage', year: 1994, title: 'A New Algorithm for Data Compression', venue: 'C Users Journal 12(2), 23–38' },
  { id: 'sennrich2016', authors: 'Rico Sennrich, Barry Haddow and Alexandra Birch', year: 2016, title: 'Neural Machine Translation of Rare Words with Subword Units', venue: 'ACL 2016', url: 'https://arxiv.org/abs/1508.07909' },
  { id: 'radford2019', authors: 'Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei and Ilya Sutskever', year: 2019, title: 'Language Models are Unsupervised Multitask Learners', venue: 'OpenAI technical report (the GPT-2 paper)', url: 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf' },
  { id: 'kudo2018', authors: 'Taku Kudo', year: 2018, title: 'Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates', venue: 'ACL 2018', url: 'https://arxiv.org/abs/1804.10959' },
  { id: 'wu2016', authors: 'Yonghui Wu, Mike Schuster, Zhifeng Chen, Quoc V. Le, Mohammad Norouzi and 26 others', year: 2016, title: 'Google’s Neural Machine Translation System: Bridging the Gap between Human and Machine Translation', venue: 'arXiv preprint 1609.08144', url: 'https://arxiv.org/abs/1609.08144' },
  { id: 'zouhar2023', authors: 'Vilém Zouhar, Clara Meister, Juan Luis Gastaldi, Li Du, Tim Vieira, Mrinmaya Sachan and Ryan Cotterell', year: 2023, title: 'A Formal Perspective on Byte-Pair Encoding', venue: 'ACL 2023', url: 'https://arxiv.org/abs/2306.16837' },
  { id: 'bostrom2020', authors: 'Kaj Bostrom and Greg Durrett', year: 2020, title: 'Byte Pair Encoding is Suboptimal for Language Model Pretraining', venue: 'Findings of EMNLP 2020', url: 'https://arxiv.org/abs/2004.03720' },
  { id: 'xue2022', authors: 'Linting Xue, Aditya Barua, Noah Constant, Rami Al-Rfou, Sharan Narang, Mihir Kale, Adam Roberts and Colin Raffel', year: 2022, title: 'ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models', venue: 'TACL 2022', url: 'https://arxiv.org/abs/2105.13626' },
];
const { Cite, Sources } = makeReferences(REFERENCES);

const RUN = 'uv run --python .venv python learn/lab/tokenizer.py';
const ABOUT: Record<string, string> = {
  'Chinese 1': 'a paragraph on artificial intelligence',
  'Chinese 2': 'a paragraph on interstellar travel',
  'English 1': 'a paragraph on large language models',
  'English 2': 'a paragraph on sustainable energy',
  Mixed: 'Chinese and English sentences about Python',
};

export default function Tokenizer() {
  const [done, setDone] = useStored('done:tokenizer', false);
  return (
    <>
      <header className="head">
        <h1>The tokenizer</h1>
        <div className="head__meta">
          <span>Lesson <b>1 of 14</b></span>
          <span>Reads <b>trainer/train_tokenizer.py</b> and <b>model/tokenizer.json</b></span>
          <span>Needs <b>no downloads, no GPU</b></span>
        </div>
      </header>
      <p className="lede">
        A language model never sees text. It sees a list of integers, and it answers with a probability for
        every integer it knows. The tokenizer decides what those integers mean, and that decision fixes the
        size of the model's first and last layers, the length of every training sequence, and what the loss
        number means.
      </p>

      <h2 id="why">Why text becomes integers</h2>
      <p>
        The model is a function from a sequence of token ids to a distribution over the next id, the setup
        of the classic neural language model<Cite id="bengio2003" />. Two of its parts depend directly on the
        vocabulary size <Tex>V</Tex>. The embedding table{' '}
        <Tex>{'E \\in \\mathbb{R}^{V \\times d}'}</Tex> turns each id into a vector of width <Tex>d</Tex>, and
        the output layer turns the final hidden state <Tex>h_t</Tex> back into <Tex>V</Tex> scores:
      </p>
      <Tex block>{'p(x_{t+1} = i \\mid x_{\\le t}) = \\mathrm{softmax}(W h_t)_i, \\qquad W \\in \\mathbb{R}^{V \\times d}'}</Tex>
      <p>
        MiniMind ties the two, <Tex>{'W = E'}</Tex>, as the original Transformer
        did<Cite id="vaswani2017" />, so the vocabulary costs <Tex>{'V \\cdot d'}</Tex>{' '}
        parameters once. The choice of units is then a three-way trade:
      </p>
      <div className="table-wrap">
        <table className="data data--text">
          <thead>
            <tr><th>Unit</th><th>Vocabulary</th><th>Sequence length</th><th>Unknown input</th></tr>
          </thead>
          <tbody>
            <tr><td>Characters or bytes</td><td>tiny</td><td>very long</td><td>never</td></tr>
            <tr><td>Whole words</td><td>hundreds of thousands</td><td>short</td><td>every new word</td></tr>
            <tr><td>Subwords (BPE)</td><td>chosen by you</td><td>in between</td><td>never, if the base units are bytes</td></tr>
          </tbody>
        </table>
      </div>
      <p>
        Sequence length matters more than it looks. Attention costs <Tex>{'O(n^2 d)'}</Tex> per layer for{' '}
        <Tex>n</Tex> tokens<Cite id="vaswani2017" />, and the context window is counted in tokens, so a tokenizer that needs twice as
        many tokens for the same text quadruples the attention cost and halves how much text fits in context.
        Subword units keep frequent words as one token and spell rare words from pieces.
      </p>

      <h2 id="bpe">How byte-pair encoding learns its vocabulary</h2>
      <p>
        Byte-pair encoding (BPE) began in 1994 as a data-compression routine: replace the most frequent pair
        of neighbouring bytes with a single unused byte, and repeat<Cite id="gage1994" />. In 2016 it was
        adapted to split words for neural translation, merging characters where the original merged
        bytes<Cite id="sennrich2016" />. The tokenizer in this repository is a direct descendant. It starts
        from a base alphabet and grows the vocabulary greedily. One step is:
      </p>
      <ol>
        <li>Split the corpus into words, and each word into its current tokens.</li>
        <li>Count every pair of neighbouring tokens, weighted by how often the word occurs.</li>
        <li>Merge the most frequent pair <Tex>{'(a, b)'}</Tex> into one new token <Tex>ab</Tex>, everywhere.</li>
      </ol>
      <Tex block>{'(a^\\ast, b^\\ast) = \\arg\\max_{(a,b)} \\; \\mathrm{count}(a, b)'}</Tex>
      <p>
        Repeat until the vocabulary reaches the size you asked for. Each merge removes{' '}
        <Tex>{'\\mathrm{count}(a,b)'}</Tex> tokens from the corpus, so picking the most frequent pair is the
        greedy step towards the shortest encoding of the training text. The output is an ordered list of
        merges, and the order is the whole tokenizer: encoding new text replays the merges from first to last.
      </p>
      <Predict
        id="tokenizer-first-merge"
        question={<>The demo below trains on “the cat sat on the mat the cat ate the rat …”. The word “the” occurs six times. Which pair is merged first?</>}
        answer={{ kind: 'choice', options: ['t + h', 'h + e', 'a + t', 'space + t'], correct: 2 }}
      >
        <p>
          “a + t” wins with 16 occurrences, because it is shared by cat, sat, mat, rat, fat, hat, that and
          ate. “t + h” and “space + t” have 9 each. BPE counts pairs, not words: a fragment shared by many
          medium-frequency words beats the inside of one very frequent word. This is why BPE finds stems and
          suffixes without being told about morphology.
        </p>
      </Predict>
      <BpeLab />
      <p>
        Press Play and watch three things. The token count of the text falls with every merge, quickly at
        first and then more slowly. The vocabulary grows by exactly one each time. And later merges are
        built from earlier ones (“at”, then “cat”, then “␣cat”), which is why tiles get a deeper blue. Drag
        the timeline back to replay any step, and point at a pair to see every place it occurs. The ␣ symbol
        is a space: it belongs to the word that follows it, which the next section explains.
      </p>
      <Deeper title="Is the greedy merge the best possible one?">
        <p>
          The algorithm picks each merge for its immediate gain. That is not obviously the same as finding
          the best <em>sequence</em> of merges: an early merge uses up pairs that a better sequence might
          have needed. Neither the compression paper nor the translation paper states what BPE is
          optimising. A 2023 analysis supplies the missing objective<Cite id="zouhar2023" />. For a text <Tex>{'\\boldsymbol{x}'}</Tex> and a sequence of
          merges <Tex>{'\\boldsymbol{\\mu}'}</Tex>, define the <em>compression utility</em> as the number of
          tokens the merges save:
        </p>
        <Tex block>{'\\kappa_{\\boldsymbol{x}}(\\boldsymbol{\\mu}) = |\\boldsymbol{x}| - |\\mathrm{Apply}_{\\boldsymbol{\\mu}}(\\boldsymbol{x})|'}</Tex>
        <p>
          Training with a budget of <Tex>M</Tex> merges is then the search for the sequence of length{' '}
          <Tex>M</Tex> with the largest <Tex>{'\\kappa'}</Tex>. This is exactly the number the timeline in
          the demo plots: 97 minus the current token count. The authors prove that the greedy sequence is
          never far from the optimum <Tex>{'\\boldsymbol{\\mu}^\\star'}</Tex>:
        </p>
        <Tex block>{'\\frac{\\kappa_{\\boldsymbol{x}}(\\boldsymbol{\\mu}^{\\text{greedy}})}{\\kappa_{\\boldsymbol{x}}(\\boldsymbol{\\mu}^\\star)} \\;\\ge\\; \\frac{1}{\\sigma}\\left(1 - e^{-\\sigma}\\right)'}</Tex>
        <p>
          Here <Tex>{'\\sigma'}</Tex> is a curvature term of the optimal sequence. The paper estimates it
          empirically at about 2.5, which puts the bound near 0.37. The proof works because compression utility
          has diminishing returns (a form of submodularity), the same property behind the classical{' '}
          <Tex>{'1 - 1/e'}</Tex> guarantee for greedy selection.
        </p>
        <p>
          Two cautions on reading this result. A bound of 0.37 is a worst case, not a measurement of how far
          greedy BPE usually is from optimal. And the objective is compression, which is not the same as
          being easy for a language model to learn from: one study finds that BPE's greedy construction
          produces units that follow word structure less well than the main alternative
          does<Cite id="bostrom2020" />. That alternative is described further down.
        </p>
      </Deeper>

      <h2 id="bytes">Why the base units are bytes</h2>
      <p>
        If the base alphabet were Unicode characters, covering every possible string would take a base
        vocabulary of more than 130,000 symbols before a single merge, and any character left out would be
        unknown at inference. MiniMind uses the fix GPT-2 introduced<Cite id="radford2019" />: encode the
        text as UTF-8 and run BPE on the bytes. There are only 256 byte values, all 256 go into the
        vocabulary first, and every possible string is therefore encodable. The tokenizer has no “unknown”
        case at all.
      </p>
      <p>The price is paid in three places, and each shows up later in the course:</p>
      <ul>
        <li>A Chinese character is three bytes, so it is three tokens until merges rebuild it. Common characters get merged back; rare ones stay split.</li>
        <li>A token can end in the middle of a character. Decoded alone, it is not valid text.</li>
        <li>Nothing stops the model from emitting an invalid byte sequence. It has to learn UTF-8 from data.</li>
      </ul>
      <Note title="Reading the vocabulary file">
        The tokenizer file stores bytes as visible characters. Printable ASCII stays as it is, and the other
        byte values are shifted to code points from U+0100 upward. So a space (byte 0x20) is written{' '}
        <code>Ġ</code>, a newline is <code>Ċ</code>, and the Chinese full stop “。” (bytes E3 80 82) is stored
        as <code>ãĢĤ</code>. These are spellings of bytes, not text.
      </Note>
      <p>
        Before any merge is tried, a pre-tokenizer cuts the text into pieces with a fixed pattern: a run of
        letters, a run of digits, or a run of other symbols, each with its leading space attached. Merges
        never cross a piece boundary. Two consequences: a token never spans two English words, and “the” at
        the start of a sentence and “␣the” in the middle are different tokens. This rule also comes from GPT-2.
        Plain byte-level BPE was spending vocabulary on “dog.”, “dog!” and “dog?” as separate tokens, so its
        authors stopped merges from crossing character categories, with an exception for the
        space<Cite id="radford2019" />.
      </p>

      <h2 id="code">The code that builds it</h2>
      <p>
        The whole training setup fits in about 30 lines. The repository ships the result in{' '}
        <code>model/tokenizer.json</code> and advises against retraining, for a reason covered at the end.
      </p>
      <Code
        source={trainTokenizer}
        file="trainer/train_tokenizer.py"
        ranges={[[45, 47], [49, 50], [56, 73]]}
        expect="def train_tokenizer"
        notes={{
          46: 'An empty BPE model: no vocabulary and no merges yet.',
          47: 'The ByteLevel pre-tokenizer does both jobs from the last section: it cuts the text into pieces and maps every byte to a visible character. add_prefix_space=False means the first word of a text gets no artificial leading space.',
          50: 'Control tokens come first, so they get the lowest ids: 0 is <|endoftext|>, 1 is <|im_start|>, 2 is <|im_end|>. The list continues with vision and audio markers, the same names the Qwen tokenizer uses, which this text-only model never emits.',
          57: 'Tool-call and thinking tags are single tokens too. One id is far easier for the model to produce exactly than a tag spelled from several pieces.',
          62: 'Nine reserved slots, <|buffer1|> to <|buffer9|>, pad the control block to 36. A later version can give one a meaning without resizing the embedding table or shifting any existing id.',
          65: 'The target size, 6,400. The trainer stops merging when the vocabulary reaches it.',
          67: 'All 256 byte values enter the vocabulary before training, whether or not they occur in the data. This line is what makes unknown input impossible.',
          71: 'The merge loop itself, running in Rust inside the tokenizers library. It is the same loop as the demo above.',
          72: 'The decoder reverses the byte mapping: tokens to byte characters to bytes to UTF-8 text.',
        }}
      />
      <Predict
        id="tokenizer-merge-count"
        question="The vocabulary has 6,400 entries. 36 are control tokens and 256 are single bytes. How many merges did training learn?"
        answer={{ kind: 'number', value: 6108, tolerance: 0 }}
      >
        <p>
          6,400 − 36 − 256 = 6,108. Every entry that is not a control token or a single byte was created by
          exactly one merge, so <code>tokenizer.json</code> holds 6,108 merge rules. The first three it learned
          are worth reading: <code>ï + ¼</code>, <code>ä + ¸</code>, then <code>ï¼ + Į</code>. The first and
          third together are bytes EF BC 8C, the Chinese comma “，”. The fourth and fifth merges build “的”,
          the most frequent Chinese character (a particle roughly like “of”). “␣t”, “he” and “in” follow. The
          merge order is a frequency ranking of the training data.
        </p>
      </Predict>

      <h2 id="encode">Encoding new text</h2>
      <p>
        Encoding does not search for the longest match in the vocabulary. It replays training: cut the text
        into pieces, turn each piece into bytes, then repeatedly apply the earliest-learned merge that
        matches anywhere in the piece, until none applies. The playground below is that procedure running on
        the repository's real vocabulary and merge list.
      </p>
      <Playground />
      <p>Things worth trying:</p>
      <ul>
        <li>“Rare characters”: two characters become four tokens, none of which is a whole character.</li>
        <li>“A rare word”: the word is spelled from pieces, yet nothing is unknown.</li>
        <li>“A chat turn”: the control tokens are matched first and never split, then the rest goes through BPE.</li>
        <li>Type <code>the</code> and then <code> the</code> with a leading space, and compare the ids.</li>
      </ul>
      <Deeper title="The main alternative: a unigram language model">
        <p>
          BPE builds a vocabulary bottom-up from merge counts and then encodes by replaying rules. The other
          widely used method, implemented in the SentencePiece library, starts from a probabilistic
          model<Cite id="kudo2018" />. Assume each token of a segmentation{' '}
          <Tex>{'\\boldsymbol{x} = (x_1, \\ldots, x_M)'}</Tex> is drawn independently from a vocabulary{' '}
          <Tex>{'\\mathcal{V}'}</Tex>:
        </p>
        <Tex block>{'P(\\boldsymbol{x}) = \\prod_{i=1}^{M} p(x_i), \\qquad \\sum_{x \\in \\mathcal{V}} p(x) = 1'}</Tex>
        <p>
          A sentence <Tex>X</Tex> has many segmentations <Tex>{'\\mathcal{S}(X)'}</Tex>. Encoding picks the
          most probable one with the Viterbi algorithm, and training fits the token probabilities by
          maximising the likelihood of the corpus <Tex>D</Tex> summed over <em>all</em> segmentations, with
          EM:
        </p>
        <Tex block>{'\\mathcal{L} = \\sum_{s=1}^{|D|} \\log \\sum_{\\boldsymbol{x} \\in \\mathcal{S}(X^{(s)})} P(\\boldsymbol{x})'}</Tex>
        <p>
          The vocabulary itself is found top-down. Start from a large seed set of candidate substrings, fit
          the probabilities, score each token by how much <Tex>{'\\mathcal{L}'}</Tex> would drop without it,
          keep the best fraction (80% in the paper's example), and repeat until the target size is reached.
          Single characters are always kept, so nothing becomes unknown.
        </p>
        <div className="table-wrap">
          <table className="data data--text">
            <thead>
              <tr><th>&nbsp;</th><th>BPE</th><th>Unigram model</th></tr>
            </thead>
            <tbody>
              <tr><td>Builds the vocabulary</td><td>bottom-up, one merge at a time</td><td>top-down, pruning a large seed set</td></tr>
              <tr><td>Criterion</td><td>pair frequency</td><td>corpus likelihood</td></tr>
              <tr><td>Encoding</td><td>replay merges in order</td><td>most probable segmentation</td></tr>
              <tr><td>Other segmentations</td><td>none: one answer per text</td><td>can be sampled, with probabilities</td></tr>
            </tbody>
          </table>
        </div>
        <p>
          The last row was the paper's motivation: sampling a different segmentation of the same sentence on
          each pass acts as a regulariser. On quality, a direct comparison for pretraining found that the
          unigram method yields units closer to real word structure and matched or beat BPE on downstream
          tasks, in English and Japanese<Cite id="bostrom2020" />. That evidence is from masked language
          models, so it is suggestive for a causal model like MiniMind, not conclusive. The repository does
          not say why it chose BPE; the choice matches GPT-2 and the Qwen token layout it borrows.
        </p>
        <p>
          A third method, WordPiece, sits between the two. It grows the vocabulary by merging, as BPE does,
          but picks each merge by likelihood where BPE uses raw frequency. Google's neural translation
          system used it<Cite id="wu2016" />, and BERT adopted it later.
        </p>
      </Deeper>

      <h2 id="size">Why only 6,400 tokens</h2>
      <p>
        GPT-2 uses 50,257 tokens and Qwen about 151,000. MiniMind uses 6,400, and the reason is the size of
        the model. With tied weights the vocabulary costs <Tex>{'V \\cdot d'}</Tex> parameters, and here{' '}
        <Tex>{'d = 768'}</Tex>. Sharing one matrix between the input embedding and the output layer is itself
        a design decision with a paper behind it<Cite id="press2017" />.
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        ranges={[[12, 12], [14, 14], [18, 18], [30, 30]]}
        expect="def __init__(self, hidden_size=768"
        notes={{
          18: 'The model reads the vocabulary size from here. It must equal the tokenizer\'s size, or ids fall outside the embedding table.',
          30: 'The output layer reuses the embedding matrix, so the vocabulary is paid for once instead of twice.',
        }}
      />
      <Predict
        id="tokenizer-embedding-share"
        question="The model has about 64 million parameters. What percentage of them sit in the 6,400 × 768 embedding table?"
        answer={{ kind: 'number', value: 7.7, tolerance: 1.5, unit: '%' }}
      >
        <p>
          6,400 × 768 = 4.9 million, which is 7.7% of 63.9 million. Now do the same sum with GPT-2's
          vocabulary: 50,257 × 768 = 38.6 million, more than half of what the whole of MiniMind weighs today.
          A small model cannot afford a large vocabulary. The experiment below measures it on the real model
          class.
        </p>
      </Predict>
      <p>A small vocabulary is not free. The costs pull the other way:</p>
      <ul>
        <li><b>Longer sequences.</b> Fewer merges means more tokens for the same text, so less text fits in the context and attention costs more.</li>
        <li><b>Less meaning per token.</b> The model spends capacity assembling words from pieces before it can reason about them.</li>
      </ul>
      <p>And a large vocabulary has costs beyond parameters:</p>
      <ul>
        <li><b>Starved rows.</b> Token frequencies follow a long tail, the pattern known as Zipf's law<Cite id="zipf1949" />. A row of <Tex>E</Tex> gets a strong learning signal only on steps where its token appears, so rare tokens stay close to their random initial values on a small dataset.</li>
        <li><b>A wider softmax.</b> Every step computes and normalises <Tex>V</Tex> scores per position.</li>
      </ul>
      <p>
        No formula hands you the right size; the usual practice is to train with a few and compare. For
        scale, the GPT-2 paper describes 32,000 to 64,000 tokens as the range commonly used with
        BPE<Cite id="radford2019" />. MiniMind's 6,400 is a fifth of the low end.
      </p>
      <Deeper title="What trains a row of the embedding table">
        <p>
          “Starved rows” can be made exact. With tied weights the logits at position <Tex>t</Tex> are{' '}
          <Tex>{'z_t = E h_t'}</Tex>, the prediction is <Tex>{'p_t = \\mathrm{softmax}(z_t)'}</Tex>, and the
          loss for the true next token <Tex>{'y_t'}</Tex> is <Tex>{'-\\log p_t(y_t)'}</Tex>. Differentiating
          with respect to row <Tex>i</Tex> of <Tex>E</Tex> in its role as output layer gives
        </p>
        <Tex block>{'\\frac{\\partial \\mathcal{L}}{\\partial E_i} \\;=\\; \\sum_t \\big( p_t(i) - \\mathbb{1}[y_t = i] \\big)\\, h_t'}</Tex>
        <p>So a row receives three kinds of signal:</p>
        <ul>
          <li><b>A pull</b> towards <Tex>{'h_t'}</Tex> at every position where token <Tex>i</Tex> is the correct next token. This is what teaches the row its meaning, and it arrives once per occurrence.</li>
          <li><b>A push</b> away from <Tex>{'h_t'}</Tex> at every position, scaled by the probability <Tex>{'p_t(i)'}</Tex> the model gave it. For a rare token that probability soon becomes tiny, so the push fades.</li>
          <li><b>An input-side gradient</b> through the whole network, only at positions where token <Tex>i</Tex> appears in the context.</li>
        </ul>
        <p>
          Two of the three scale with how often the token occurs. Token frequencies in natural text are
          heavily skewed (Zipf's law: the <Tex>r</Tex>-th most common token occurs roughly in proportion to{' '}
          <Tex>{'1/r'}</Tex>), so with a vocabulary of 50,000 and a small corpus, a large share of the rows
          would get very few pulls. A 6,400-token vocabulary keeps far more of its rows busy.
        </p>
        <p>
          The formula is consistent with a finding of the weight-tying paper: the tied matrix evolves more like
          an output embedding than like an input embedding<Cite id="press2017" />. The output-side gradient
          touches every row at every position, while the input-side gradient touches only the rows present
          in the context, which would make the output role account for most of the updates.
        </p>
      </Deeper>
      <Experiment<TokenizerResult>
        command={RUN}
        result="tokenizer.json"
        what="The script builds the model at four vocabulary sizes and counts parameters, measures compression on five texts, and records a few facts used later on this page. It takes a few seconds and needs no GPU."
      >
        {data => (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr><th>Vocabulary size</th><th>Model parameters</th><th>In the embedding table</th><th>Share</th></tr>
              </thead>
              <tbody>
                {data.model_sizes.map(m => (
                  <tr key={m.vocab_size}>
                    <td>{m.vocab_size.toLocaleString('en')}</td>
                    <td>{(m.total / 1e6).toFixed(1)}M</td>
                    <td>{(m.embedding / 1e6).toFixed(1)}M</td>
                    <td>
                      <span className="barcell">
                        <span>{(m.embedding_share * 100).toFixed(1)}%</span>
                        <i style={{ width: `${m.embedding_share * 100}%` }} />
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Experiment>

      <h2 id="compression">Measuring a tokenizer</h2>
      <p>
        The usual quality number is compression: how much text one token carries. The README reports it as
        characters per token, about 1.5 to 1.7 for Chinese and 4 to 5 for English, which makes English look
        three times better served.
      </p>
      <Predict
        id="tokenizer-bytes-per-token"
        question="Measured in bytes per token instead of characters per token, which text does this tokenizer compress better?"
        answer={{ kind: 'choice', options: ['English, by a wide margin', 'Chinese, by a wide margin', 'About the same'], correct: 2 }}
      >
        <p>
          About the same: roughly 3.6 to 5 bytes per token for both. A Chinese character is three bytes, so
          1.68 characters per token is 5.02 bytes per token. BPE works on bytes and equalises bytes per
          token across languages. Characters per token mostly measures how many bytes a script spends on
          each character.
        </p>
      </Predict>
      <Experiment<TokenizerResult>
        command={RUN}
        result="tokenizer.json"
        what="The same script, second table. The five texts are the ones the repository's own tokenizer script uses for its compression test."
      >
        {data => (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr><th>Text</th><th>Characters</th><th>Bytes</th><th>Tokens</th><th>Chars / token</th><th>Bytes / token</th></tr>
              </thead>
              <tbody>
                {data.texts.map(t => (
                  <tr key={t.name}>
                    <td title={ABOUT[t.name]}>{t.name}<br /><small style={{ color: 'var(--muted)' }}>{ABOUT[t.name]}</small></td>
                    <td>{t.chars}</td>
                    <td>{t.bytes}</td>
                    <td>{t.tokens}</td>
                    <td>{t.chars_per_token.toFixed(2)}</td>
                    <td>{t.bytes_per_token.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Experiment>
      <p>
        This has a consequence for every loss curve in the course. Cross-entropy is reported per token, and a
        token is whatever the tokenizer says it is. To compare models with different tokenizers, convert to
        bits per byte, where <Tex>L</Tex> is the loss in nats per token and <Tex>{'\\bar{B}'}</Tex> the
        average bytes per token:
      </p>
      <Tex block>{'\\text{bits per byte} = \\frac{L}{\\bar{B} \\, \\ln 2}'}</Tex>
      <p>
        A loss of 2.0 at 4 bytes per token is 0.72 bits per byte. The same loss of 2.0 with a tokenizer that
        averages 2 bytes per token would be twice as bad a model.
      </p>
      <Deeper title="Why bits per byte is the comparable unit">
        <p>
          Cross-entropy has a physical meaning: it is a code length<Cite id="shannon1948" />. A model that assigns probability{' '}
          <Tex>p</Tex> to the token that actually comes next lets an arithmetic coder store that token in{' '}
          <Tex>{'-\\log_2 p'}</Tex> bits, so a model with average loss <Tex>L</Tex> nats per token
          compresses text to <Tex>{'L / \\ln 2'}</Tex> bits per token. Tokens are an arbitrary unit; bytes
          are not. Dividing by the bytes each token covers gives a number that can be compared across
          tokenizers, and against the 8 bits per byte of the raw file.
        </p>
        <p>
          Apply it to the untrained model. A uniform guess over 6,400 tokens costs{' '}
          <Tex>{'\\log_2 6400 = 12.6'}</Tex> bits per token. At the 4.04 bytes per token measured on the
          first English text, that is already
        </p>
        <Tex block>{'\\frac{12.6}{4.04} \\approx 3.1 \\text{ bits per byte}'}</Tex>
        <p>
          against 8 for raw bytes. A model that has learned nothing still “compresses” English to about 40%
          of its size, because the tokenizer did the work: BPE was a compression algorithm before it was a
          tokenizer<Cite id="gage1994" />. Everything training adds is measured from that baseline down, which
          is why a loss curve means little without knowing the tokenizer underneath it.
        </p>
        <p>
          Shannon ran the same measurement on people. In 1951 he had readers guess the next letter of
          printed English, and from how often they were right he estimated that context of up to 100 letters
          brings its entropy down to something of the order of one bit per
          letter<Cite id="shannon1951" />. A language model is that experiment with the reader replaced by a
          network, and bits per byte is the scale on which the two can be compared.
        </p>
      </Deeper>
      <Predict
        id="tokenizer-initial-loss"
        question="Before any training, the model's weights are random. What cross-entropy loss do you expect from it, in nats per token?"
        answer={{ kind: 'number', value: 8.76, tolerance: 0.4 }}
      >
        <p>
          A model that knows nothing should spread probability evenly over the vocabulary, and the loss of a
          uniform guess is <Tex>{'-\\ln(1/V) = \\ln 6400 = 8.76'}</Tex>. The script measured 8.90 on a fresh
          model: slightly above, because random weights are confidently wrong about a few tokens instead of
          perfectly uniform. Keep this number. In lesson 7 it is the first sanity check of a training run: a
          first loss far from 8.8 means a bug, not bad luck.
        </p>
      </Predict>

      <h2 id="special">Control tokens and the shape of a conversation</h2>
      <p>
        The model only ever continues a token sequence. A conversation is made into one by wrapping each
        turn in control tokens, a format called ChatML. The tokenizer carries a template that does the
        wrapping, written into its config by the lines below.
      </p>
      <Code
        source={trainTokenizer}
        file="trainer/train_tokenizer.py"
        ranges={[[81, 83], [105, 113]]}
        expect="for token_info in tokenizer_data.get('added_tokens', [])"
        notes={{
          83: 'Tool-call and thinking tags are single tokens but not marked special, so decode(..., skip_special_tokens=True) keeps them. They are part of what the model says, where <|im_start|> is only framing.',
          105: 'A turn starts with <|im_start|> (id 1) followed by the role.',
          107: 'A turn ends with <|im_end|> (id 2). Generation stops when the model emits it, so the model must learn to end its own turns.',
          110: 'Padding reuses <|endoftext|> (id 0). Padded positions are masked out of the loss, which lesson 2 covers.',
        }}
      />
      <Experiment<TokenizerResult>
        command={RUN}
        result="tokenizer.json"
        what="The same script, third part: a three-turn conversation after the chat template, shown token by token."
      >
        {data => (
          <>
            <div className="tokens">
              {data.chat.tokens.map((t, i) => (
                <span className={`tok${t.id < 36 ? ' tok--special' : ''}`} key={i}>
                  {t.piece.replace(/\n/g, '↵').replace(/ /g, '␣')}
                  <small>{t.id}</small>
                </span>
              ))}
            </div>
            <p>
              {data.chat.tokens.length} tokens. The outlined ones are single control tokens. Note the empty{' '}
              <code>&lt;think&gt;</code> block the template inserts before the answer: the model is trained
              to produce a reasoning section, which may be empty, before every reply.
            </p>
          </>
        )}
      </Experiment>

      <h2 id="streaming">A token is not always text</h2>
      <p>
        Chat interfaces print tokens as they arrive. With byte-level tokens that goes wrong whenever a token
        ends inside a character: the bytes so far are not valid UTF-8, and the decoder prints the replacement
        character “�”. The repository's fix is a small buffer.
      </p>
      <Code
        source={trainTokenizer}
        file="trainer/train_tokenizer.py"
        ranges={[[176, 185]]}
        expect="input_ids = model_inputs['input_ids']"
        notes={{
          180: 'Decode everything buffered so far, not the newest token alone.',
          181: 'Print only if the result contains no replacement character. Otherwise keep the tokens and wait for the bytes that complete the character.',
          185: 'After printing, the buffer is emptied.',
        }}
      />
      <Experiment<TokenizerResult>
        command={RUN}
        result="tokenizer.json"
        what="The same script, last part: a two-character word with rare characters (饕餮, a mythical beast), decoded one token at a time."
      >
        {data => (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr><th>Token id</th><th>Stored as</th><th>Decoded alone</th></tr>
              </thead>
              <tbody>
                {data.rare.tokens.map((t, i) => (
                  <tr key={i}>
                    <td>{t.id}</td>
                    <td><code>{t.raw}</code></td>
                    <td>{t.broken ? 'not valid text (�)' : t.decoded_alone}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Experiment>

      <h2 id="frozen">Why you should not retrain it</h2>
      <p>
        The first line of <code>train_tokenizer.py</code> warns against running it. A trained model's
        embedding row 1,968 has learned to mean “你好” (“hello”) because id 1,968 was that token in every
        training batch. Retrain the tokenizer on different data and the merge order changes, so the same id
        now names something else, and every released weight file becomes noise. The tokenizer is frozen for
        the same reason a file format is: everything downstream is written against it.
      </p>
      <p>
        The 6,400-token choice also has a limit worth stating plainly. The merges were learned from data that
        is mostly Chinese, so English is covered by fewer merges than a dedicated English tokenizer of this size
        would give it, and the playground shows long English words breaking into many pieces.
      </p>
      <p>
        Could the tokenizer be dropped altogether? ByT5 feeds raw bytes to a standard Transformer and
        reports results competitive with token-level models and more robust to noisy text, paid for with
        longer sequences<Cite id="xue2022" />. At MiniMind's size the trade goes the other way: with a 64M
        parameter budget and attention that costs the square of the sequence length, packing about four
        bytes into each token is the cheaper choice.
      </p>

      <h2 id="check">Check yourself</h2>
      <p>Answer each one aloud or on paper before opening it.</p>
      <Check question="Why can this tokenizer never meet an unknown character?">
        <p>
          It runs on UTF-8 bytes, and all 256 byte values are in the vocabulary before training starts
          (<code>initial_alphabet</code>, line 67). Any string is a byte sequence, so in the worst case it is
          encoded one byte per token.
        </p>
      </Check>
      <Check question="Two tokenizers are trained on the same data to the same size, but on different days with different library versions. Can a model trained with one use the other?">
        <p>
          Only if the merge lists are identical. The ids are positions in the merge order, and the embedding
          rows are bound to ids. Any difference in tie-breaking or data order shifts ids and scrambles the
          meaning of the embedding table.
        </p>
      </Check>
      <Check question="Your model reaches loss 1.9 and a colleague's reaches 2.4 with a tokenizer that has four times the vocabulary. Whose model is better?">
        <p>
          Unknown from these numbers. A larger vocabulary packs more bytes into each token, so each
          prediction is harder and worth more. Divide each loss by its tokenizer's bytes per token (and by
          ln 2) and compare bits per byte.
        </p>
      </Check>
      <Check question="Why are <think> and <tool_call> single tokens instead of ordinary text?">
        <p>
          As one id, the tag is one decision with one probability. Spelled from pieces it would take several
          correct predictions in a row, and code that parses the output would have to cope with
          near-misses. Reserving the ids also keeps user text from colliding with them by accident, since
          the tokenizer matches the exact strings before anything else.
        </p>
      </Check>
      <Check question="What would change in the model if the vocabulary were 32,000 instead of 6,400?">
        <p>
          The embedding table would grow from 4.9M to 24.6M parameters and the model from 63.9M to 83.6M,
          with 29% of it in the vocabulary. Sequences would get shorter, the starting loss would rise to
          ln 32000 = 10.4, and rare rows would need more data to train.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <p>
        The bracketed numbers above point here. The first two groups are the classics, the papers any
        account of this topic rests on. The last group is recent work, cited only where no classic answers
        the question.
      </p>
      <Sources
        groups={[
          {
            title: 'Foundations of language modelling',
            items: [
              { id: 'shannon1948', why: 'The origin of entropy as a code length, which is what turns a loss value into bits.' },
              { id: 'shannon1951', why: 'Shannon estimates the entropy of English by having people predict the next letter. It is the language-modelling experiment, run on humans.' },
              { id: 'zipf1949', why: 'The source of the rank-frequency law. The one fact this lesson takes from it: a few tokens are very common and most are rare.' },
              { id: 'bengio2003', why: 'The classic neural language model: a learned vector for every word and a softmax over the vocabulary, trained to predict the next word. Everything in this course descends from it.' },
              { id: 'vaswani2017', why: 'The Transformer. Two details matter for this lesson: Table 1 gives the per-layer cost of self-attention, and Section 3.4 shares one weight matrix between the embeddings and the output layer.' },
              { id: 'press2017', why: 'Shows that the output matrix is a valid word embedding and that tying it to the input embedding lowers perplexity. Its analysis of the update rules connects to “starved rows”.' },
            ],
          },
          {
            title: 'Subword tokenization',
            items: [
              { id: 'gage1994', why: 'The original algorithm, published as a compression routine in a programming magazine. Worth knowing for the lineage: tokenization inherited a compressor.' },
              { id: 'sennrich2016', why: 'The paper that brought BPE to neural models. Section 3.2 is one page and includes a minimal Python listing of the learning loop, the same loop the demo animates.' },
              { id: 'radford2019', why: 'Section 2.2, “Input Representation”, is half a page and gives the reasoning for both choices this repository copies: bytes as the base alphabet, and no merges across character categories.' },
              { id: 'kudo2018', why: 'The main alternative: segmentation as a latent variable under a unigram language model. The model and its training procedure take about a page and are worth reading in full.' },
              { id: 'wu2016', why: 'Google’s production translation system, which used WordPiece, the third common subword method and the one BERT adopted.' },
            ],
          },
          {
            title: 'Recent work, where the classics stop',
            items: [
              { id: 'zouhar2023', why: 'States the objective BPE had been optimising all along and proves the greedy algorithm is within a constant factor of optimal. Section 2 has the definitions; the proof rests on submodularity.' },
              { id: 'bostrom2020', why: 'The one direct comparison of BPE and the unigram method for pretraining. A short paper, with experiments on masked language models in English and Japanese; treat it as evidence, not as settled.' },
              { id: 'xue2022', why: 'The case for no tokenizer at all, with the costs measured in parameter count, training compute and inference speed.' },
            ],
          },
        ]}
      />

      <div className="done-row">
        <button className="btn" type="button" onClick={() => setDone(!done)}>
          {done ? 'Mark lesson 1 as not done' : 'Mark lesson 1 as done'}
        </button>
        <span className="empty">Lesson 2, on data and the training objective, is not written yet.</span>
      </div>
    </>
  );
}
