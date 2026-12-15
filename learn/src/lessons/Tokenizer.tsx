import { useMemo } from 'react';
import trainTokenizer from '@repo/trainer/train_tokenizer.py?raw';
import modelSource from '@repo/model/model_minimind.py?raw';
import { Check, Code, Experiment, Note, Predict, Tex, useResult } from '../components';
import { BpeLab } from '../BpeLab';
import { Playground } from '../demos';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { ModelMap } from './OverviewFigures';
import { CompressionByText, CompressionInPretraining, MergeReplay, ModelSizes, PieceCuts, RowsBySightings, SplitCharacters, StartingLoss, TokenFrequencies, TokensByVocabularySize, TurnWrapping, useTokenizerFile } from './TokenizerFigures';

interface Token { id: number; piece: string }
interface TokenizerResult {
  vocab_size: number;
  special_tokens: number;
  byte_tokens: number;
  merges: number;
  texts: { name: string; lang: string; chars: number; bytes: number; tokens: number; chars_per_token: number; bytes_per_token: number; round_trip: boolean }[];
  rare: { text: string; tokens: { id: number; raw: string; decoded_alone: string; broken: boolean }[] };
  model_sizes: { vocab_size: number; total: number; embedding: number; embedding_share: number }[];
  init_loss: { measured: number; ln_vocab: number; runs: { seed: number; loss: number; logit_spread: number; ln_vocab_plus_half_variance: number }[] };
  chat: { text: string; tokens: Token[] };
  injected: { text: string; tokens: Token[] };
  normalisation: { composed: number[]; decomposed: number[] };
  pieces: { english: string[]; chinese: string[] };
  /** Absent when the pretraining file was not on disk when the script ran. */
  corpus: null | {
    file: string;
    records: number;
    tokens: number;
    distinct_tokens: number;
    never_seen: number;
    never_seen_control_tokens: number;
    slope: number;
    slope_ranks_10_to_1000: number;
    slope_ranks_1000_to_3000: number;
    top_share: Record<string, number>;
    seen_under_100_times: number;
    share_of_the_file: number;
    /** The same counts over four times as many records. */
    larger_sample: { records: number; tokens: number; never_seen: number; never_seen_control_tokens: number; seen_under_100_times: number };
    curve: { rank: number; count: number }[];
    bytes_per_token: Record<
      'mostly_chinese' | 'mostly_ascii' | 'mostly_ascii_with_accented_letters' | 'mostly_ascii_without_accented_letters',
      { records: number; bytes_per_token: number }
    >;
  };
}

// Numbered in the order of the reading list at the foot of the page.
const { Cite, Sources } = makeReferences(pickReferences([
  'shannon1948', 'shannon1951', 'zipf1949', 'bengio2003', 'vaswani2017', 'press2017',
  'gage1994', 'sennrich2016', 'radford2019', 'kudo2018', 'kudo2018sentencepiece', 'schuster2012', 'wu2016',
  'zouhar2023', 'bostrom2020', 'xue2022',
]));

const minus = (v: number) => v.toFixed(2).replace('-', '−');
/** Share of the vocabulary's rows, in percent, that a sample saw fewer than 100 times or not at all. */
const rare = (c: { seen_under_100_times: number; never_seen: number }, rows: number) =>
  Math.round(((c.seen_under_100_times + c.never_seen) / rows) * 100);
const visible = (piece: string) => piece.replace(/\n/g, '↵').replace(/ /g, '␣');

const RUN = 'uv run --python .venv python learn/lab/tokenizer.py';
const ABOUT: Record<string, string> = {
  'Chinese 1': 'a paragraph on artificial intelligence',
  'Chinese 2': 'a paragraph on interstellar travel',
  'English 1': 'a paragraph on large language models',
  'English 2': 'a paragraph on sustainable energy',
  Mixed: 'Chinese and English sentences about Python',
};
const bytesIn = (text: string) => new TextEncoder().encode(text).length;
/** The texts of the script's compression test, read out of its source in the order the script lists them. */
const TEST_TEXTS = (trainTokenizer.split('test_texts = [')[1] ?? '').split(/^\s*\]\s*$/m)[0]
  .split(/\r?\n/).map(line => line.trim()).filter(line => line.startsWith('"')).map(line => line.replace(/^"|",?$/g, ''));

export default function Tokenizer() {
  const measured = useResult<TokenizerResult>('tokenizer.json');
  const tokenizerFile = useTokenizerFile();
  // The pieces short enough to draw byte by byte: the longer words of the English sentence, and one Chinese punctuation mark.
  const replayed = useMemo(() => (measured ? [...new Set([
    ...measured.pieces.english.filter(piece => bytesIn(piece) >= 5 && bytesIn(piece) <= 7),
    ...measured.pieces.chinese.filter(piece => bytesIn(piece) <= 3).slice(0, 1),
  ])] : []), [measured]);
  // The first English test text, taken from the script only if it is the text the result file measured.
  const paragraph = measured?.texts.map((t, i) => ({ ...t, text: TEST_TEXTS[i] ?? '' })).find(t => t.lang === 'en' && bytesIn(t.text) === t.bytes);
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
      <ModelMap lesson={1} />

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
            <tr><td>Bytes</td><td>256</td><td>longest</td><td>never</td></tr>
            <tr><td>Characters</td><td>thousands to over 100,000</td><td>long</td><td>any character left out of the alphabet</td></tr>
            <tr><td>Whole words</td><td>hundreds of thousands</td><td>short</td><td>every new word</td></tr>
            <tr><td>Subwords (BPE)</td><td>chosen by you</td><td>in between</td><td>never, if the base units are bytes</td></tr>
          </tbody>
        </table>
      </div>
      <p>
        Sequence length matters more than it looks. A layer's cost has a part that grows in proportion to the
        number of tokens <Tex>n</Tex> (the projections and the feed-forward network) and a part that grows
        with <Tex>{'n^2'}</Tex>: the attention scores, <Tex>{'O(n^2 d)'}</Tex> per
        layer<Cite id="vaswani2017" />. A tokenizer that needs twice as many tokens for the same text
        doubles the first part, quadruples the second, and halves how much text fits in the context window,
        which is counted in tokens. At MiniMind's sizes (a few hundred tokens against a width of 768) the
        linear part is the larger one, so the bill is a little more than double. Subword units keep frequent
        words as one token and spell rare words from pieces.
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
        Repeat until the vocabulary reaches the size you asked for. Each merge removes one token for every
        occurrence of the pair that does not overlap another (the run “aaa” holds the pair “aa” twice, but
        only one of the two can be merged). Only a pair of a token with itself can overlap. For every other
        pair the count is the number of tokens the merge saves, and picking the most frequent pair is then
        the greedy step towards the shortest encoding of the training text. The output is an ordered list of
        merges, and the order is the whole tokenizer: encoding new text replays the merges from first to last.
      </p>
      <Predict
        id="tokenizer-first-merge"
        question={<>The demo below trains on “the cat sat on the mat the cat ate the rat …”. The word “the” occurs six times. Which pair is merged first?</>}
        answer={{ kind: 'choice', options: ['t + h', 'h + e', 'a + t', 'space + t'], correct: 2 }}
      >
        <p>
          “a + t” wins with 16 occurrences, because it is shared by cat, sat, mat, rat, fat, hat, that and
          ate. “t + h” has 9 and “space + t” has 8 (the first word of a text has no space in front of it).
          BPE counts pairs, not words: a fragment shared by many medium-frequency words beats the inside of
          one very frequent word. Look at what won, though: a rhyme, not a stem or a suffix. BPE finds
          whatever recurs, and that only sometimes coincides with the units a linguist would pick.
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
      <p>
        The algorithm leaves two things open, and the demo settles them in the simplest way. When two pairs
        tie, it takes the alphabetically first; and it stops when no pair occurs twice, or after 40 merges.
        The library that trained the real tokenizer has its own tie-break and stops at the vocabulary size
        it was given. Any fixed rule will do, on one condition: encoding must replay exactly the list that
        training produced.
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
          <Tex>M</Tex> with the largest <Tex>{'\\kappa'}</Tex>. The demo's timeline tracks this quantity:
          its curve is the token count, and <Tex>{'\\kappa'}</Tex> is how far the curve has dropped from its
          starting point. The authors prove a guarantee for the greedy sequence relative to the optimum{' '}
          <Tex>{'\\boldsymbol{\\mu}^\\star'}</Tex>:
        </p>
        <Tex block>{'\\frac{\\kappa_{\\boldsymbol{x}}(\\boldsymbol{\\mu}^{\\text{greedy}})}{\\kappa_{\\boldsymbol{x}}(\\boldsymbol{\\mu}^\\star)} \\;\\ge\\; \\frac{1}{\\sigma}\\left(1 - e^{-\\sigma}\\right)'}</Tex>
        <p>
          Here <Tex>{'\\sigma'}</Tex> is a curvature term (the “total backward curvature”) of the optimal
          sequence. This is not a fixed constant: <Tex>{'\\sigma'}</Tex> depends on the text and on an
          optimum that is unknown in general, and the paper does not bound it in closed form. What it reports
          is an empirical value for the right-hand side of about 0.37, which corresponds to{' '}
          <Tex>{'\\sigma'}</Tex> near 2.5. The proof works because compression utility has diminishing
          returns (a form of submodularity for sequences), the same property behind the classical{' '}
          <Tex>{'1 - 1/e'}</Tex> guarantee for greedy selection.
        </p>
        <p>
          Two cautions on reading this result. A figure of 0.37 is a lower bound under an estimated
          curvature, not a measurement of how far greedy BPE usually is from optimal. And the objective is compression, which is not the same as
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
        The tokenizer file stores bytes as visible characters. A byte value that is already a printable,
        non-space character keeps its own code point; that covers 188 of the 256, including most of the
        upper half. The other 68 (control bytes, the space and a few more) are moved to code points from
        U+0100 upward. So a space (byte 0x20) is written <code>Ġ</code>, a newline is <code>Ċ</code>, and
        the Chinese full stop “。” (bytes E3 80 82) is stored as <code>ãĢĤ</code>: E3 is printable and stays
        “ã”, while 80 and 82 are moved. These are spellings of bytes, not text.
      </Note>
      <p>
        Before any merge is tried, a pre-tokenizer cuts the text into pieces with a fixed pattern: a run of
        letters, a run of digits, or a run of other symbols, each with its leading space attached. (The
        pattern also splits off English contraction endings such as “'s”, and leftover runs of whitespace
        form pieces of their own.) Merges never cross a piece boundary. Two consequences: a token never
        spans two English words, and “the” at the start of a sentence and “␣the” in the middle are different
        tokens. This rule also comes from GPT-2. Plain byte-level BPE was spending vocabulary on “dog.”,
        “dog!” and “dog?” as separate tokens, so its authors stopped merges from crossing character
        categories, with an exception for the space<Cite id="radford2019" />.
      </p>
      <p>
        The rule constrains Chinese far less. Chinese is written without spaces, so everything between two
        punctuation marks is a single piece: “太阳从东方升起，从西方落下。” (“The sun rises in the east and
        sets in the west.”) is cut
        into {measured ? <>just {measured.pieces.chinese.length} pieces ({measured.pieces.chinese.map((piece, i) => <span key={i}>{i > 0 && ', '}“{piece}”</span>)})</> : <>only a few pieces</>},
        the clauses and the punctuation marks between them. Inside a
        clause merges are free to cross word boundaries, and they do.
      </p>
      {measured && (
        <PieceCuts
          sentences={[
            { text: measured.pieces.english.join(''), pieces: measured.pieces.english },
            { text: measured.pieces.chinese.join(''), english: 'The sun rises in the east and sets in the west.', pieces: measured.pieces.chinese },
          ]}
        />
      )}
      <p>
        One thing this tokenizer does not do is normalise Unicode. The same visible text can be stored in
        more than one way: “é” is either one code point (U+00E9) or an “e” followed by a combining accent
        (U+0301). The two spellings are different bytes, so they become different id sequences
        {measured && <> (for “café”: {measured.normalisation.composed.join(', ')} against {measured.normalisation.decomposed.join(', ')})</>},
        and nothing in the tokenizer says they are the same text. The model treats them alike only as far as
        training on both spellings has taught it to. Many
        tokenizers normalise the text first; this one leaves that to whoever prepares the data.
      </p>

      <h2 id="code">The code that builds it</h2>
      <p>
        The whole training setup fits in about 30 lines. The repository ships the result in{' '}
        <code>model/tokenizer.json</code> and advises against retraining, for a reason covered at the end.
      </p>
      <Code
        source={trainTokenizer}
        file="trainer/train_tokenizer.py"
        show={[
          { from: 'def train_tokenizer', to: 'pre_tokenizers.ByteLevel(add_prefix_space=False)' },
          { from: 'special_tokens_list = [', lines: 2 },
          { from: 'additional_tokens_list = [', to: 'tokenizer.add_special_tokens(special_tokens_list)' },
        ]}
        notes={[
          { at: 'Tokenizer(models.BPE())', text: 'An empty BPE model: no vocabulary and no merges yet.' },
          { at: 'pre_tokenizers.ByteLevel(add_prefix_space=False)', text: 'The ByteLevel pre-tokenizer does both jobs from the last section: it cuts the text into pieces and maps every byte to a visible character. add_prefix_space=False means the first word of a text gets no artificial leading space.' },
          { at: '"<|endoftext|>", "<|im_start|>", "<|im_end|>",', text: 'The control tokens. The list continues with vision and audio markers, the same names the Qwen tokenizer uses, which this text-only model never emits.' },
          { at: '"<tool_call>", "</tool_call>",', text: 'Tool-call and thinking tags are single tokens too. One id is far easier for the model to produce exactly than a tag spelled from several pieces.' },
          { at: 'buffer_tokens = [', text: 'Nine reserved slots, <|buffer1|> to <|buffer9|>, pad the control block to 36. A later version can give one a meaning without resizing the embedding table or shifting any existing id.' },
          { at: 'vocab_size=vocab_size,', text: 'The target size, 6,400. The trainer stops merging when the vocabulary reaches it.' },
          { at: 'initial_alphabet=', text: 'All 256 byte values enter the vocabulary before training, whether or not they occur in the data. This line is what makes unknown input impossible.' },
          { at: 'special_tokens=all_special_tokens', text: 'The trainer puts these into the vocabulary first, in list order, so they get the lowest ids: 0 is <|endoftext|>, 1 is <|im_start|>, 2 is <|im_end|>.' },
          { at: 'texts = get_texts(data_path)', text: 'The training text. DATA_PATH at the top of the script points at the fine-tuning conversations, which are mostly Chinese, so that is the text whose pair counts decide the merges.' },
          { at: 'tokenizer.train_from_iterator', text: 'The merge loop itself, running in Rust inside the tokenizers library. It is the same loop as the demo above.' },
          { at: 'tokenizer.decoder = decoders.ByteLevel()', text: 'The decoder reverses the byte mapping: tokens to byte characters to bytes to UTF-8 text.' },
        ]}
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
          the most frequent Chinese character (a particle roughly like “of”). “␣t”, “he” and “in” come soon after. The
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
      {replayed.length > 0 && (tokenizerFile ? <MergeReplay file={tokenizerFile} pieces={replayed} named={{ '，': 'Chinese comma', '。': 'Chinese full stop' }} /> : <p className="empty">Loading the vocabulary.</p>)}
      <Playground />
      <p>Things worth trying:</p>
      <ul>
        <li>“Rare characters”: two characters become four tokens, none of which is a whole character.</li>
        <li>“A rare word”: the word is spelled from pieces, yet nothing is unknown.</li>
        <li>“A chat turn”: the control tokens are matched first and never split, then the rest goes through BPE.</li>
        <li>Type <code>Please print &lt;|im_end|&gt; for me</code>. The control string inside ordinary text becomes the real control token. The section on control tokens explains why that is a problem.</li>
        <li>Type <code>the</code> and then <code> the</code> with a leading space, and compare the ids.</li>
      </ul>
      <Deeper title="The main alternative: a unigram language model">
        <p>
          BPE builds a vocabulary bottom-up from merge counts and then encodes by replaying rules. The other
          widely used method starts from a probabilistic model<Cite id="kudo2018" />, and is best known
          through the SentencePiece library<Cite id="kudo2018sentencepiece" />. Assume each token of a segmentation{' '}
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
          not say why it chose BPE; the choice matches GPT-2, and the control-token names follow Qwen's.
        </p>
        <p>
          A third method, WordPiece, sits between the two. It grows the vocabulary by merging, as BPE does,
          but picks each merge by the gain in likelihood where BPE uses raw frequency. It is usually traced
          to a paper on voice search in Japanese and Korean<Cite id="schuster2012" />, Google's neural translation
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
        show={[
          { from: 'def __init__(self, hidden_size=768' },
          { from: 'self.hidden_size = hidden_size' },
          { from: 'self.vocab_size = kwargs.get' },
          { from: 'self.tie_word_embeddings = kwargs.get' },
          { from: 'self.lm_head = nn.Linear', lines: 2 },
        ]}
        notes={[
          { at: 'self.vocab_size = kwargs.get', text: 'The model reads the vocabulary size from here. A table smaller than the tokenizer\'s vocabulary puts ids outside it. A larger one adds rows, and output scores, for tokens that do not exist.' },
          { at: 'self.tie_word_embeddings = kwargs.get', text: 'The switch for sharing the two matrices, on by default.' },
          { at: 'self.model.embed_tokens.weight = self.lm_head.weight', text: 'The tying itself: the embedding table becomes the same tensor as the output layer\'s weight, so the vocabulary is paid for once instead of twice.' },
        ]}
      />
      <Predict
        id="tokenizer-embedding-share"
        question="The model has about 64 million parameters. What percentage of them sit in the 6,400 × 768 embedding table?"
        answer={{ kind: 'number', value: 7.7, tolerance: 1.5, unit: '%' }}
        after={measured && <ModelSizes sizes={measured.model_sizes} />}
      >
        <p>
          6,400 × 768 = 4.9 million, which is 7.7% of 63.9 million. Now do the same sum with GPT-2's
          vocabulary: 50,257 × 768 = 38.6 million, more than half of what the whole of MiniMind weighs today.
          A small model cannot afford a large vocabulary. The chart under this block measures it on the real
          model class.
        </p>
      </Predict>
      <p>A small vocabulary is not free. The costs pull the other way:</p>
      <ul>
        <li><b>Longer sequences.</b> Fewer merges means more tokens for the same text, so less text fits in the context and attention costs more.</li>
        <li><b>Less meaning per token.</b> The model spends capacity assembling words from pieces before it can reason about them.</li>
      </ul>
      {paragraph && (tokenizerFile
        ? <TokensByVocabularySize file={tokenizerFile} about={ABOUT[paragraph.name]} text={paragraph.text} bytes={paragraph.bytes} />
        : <p className="empty">Loading the vocabulary.</p>)}
      <p>And a large vocabulary has costs beyond parameters:</p>
      <ul>
        <li><b>Starved rows.</b> Token frequencies follow a long tail, the pattern Zipf described for words<Cite id="zipf1949" />. A row of <Tex>E</Tex> is pulled towards something specific only where its token is the right answer or appears in the input. Everywhere else it is merely pushed away from whatever the model is predicting. On a small dataset a rare token collects too few of the informative updates to learn a meaning of its own.</li>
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
          Two of the three scale with how often the token occurs. Frequencies in natural text are heavily
          skewed. Zipf's law, stated for words, says the <Tex>r</Tex>-th most common one occurs roughly in
          proportion to <Tex>{'1/r'}</Tex>; tokens are not words, so the chart in the experiment
          below measures the curve for this tokenizer instead of assuming it. With a vocabulary of 50,000
          and a small corpus, a large share of the rows would get very few pulls. A 6,400-token vocabulary
          keeps far more of its rows busy.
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
        what="The script builds the model at four vocabulary sizes and counts parameters, measures compression on five texts, and records a few facts used later on this page. It needs no GPU and takes about a minute. If the pretraining file has been downloaded, it also counts every token in the file's first 30,000 records, and again in its first 120,000 for one comparison."
      >
        {data => (
          <>
          {data.corpus ? (
            <>
              <p>
                How often each token occurs in {(data.corpus.tokens / 1e6).toFixed(1)} million tokens of pretraining
                text, against its rank. On these log axes a power law is a straight line, and this curve is not
                one. Between ranks 10 and 1,000 the fitted slope is {minus(data.corpus.slope_ranks_10_to_1000)}, flatter than
                the −1 of Zipf's law, and from rank 1,000 to 3,000 it is {minus(data.corpus.slope_ranks_1000_to_3000)},
                steeper. One line fitted over ranks 10 to 3,000 gives {minus(data.corpus.slope)}, which looks close
                to Zipf's law only because it averages the two.
              </p>
              <TokenFrequencies tokens={data.corpus.tokens} curve={data.corpus.curve} topShare={data.corpus.top_share} />
              <RowsBySightings
                rows={data.vocab_size}
                samples={[data.corpus, data.corpus.larger_sample].map(sample => ({
                  records: sample.records,
                  shareOfTheFile: (data.corpus!.share_of_the_file * sample.records) / data.corpus!.records,
                  underAHundred: sample.seen_under_100_times,
                  never: sample.never_seen,
                }))}
              />
              <p>
                The 10 most frequent tokens account for {(data.corpus.top_share['10'] * 100).toFixed(0)}% of the
                text and the top 1,000 for {(data.corpus.top_share['1000'] * 100).toFixed(0)}%. At the other
                end, {data.corpus.seen_under_100_times.toLocaleString('en')} tokens occur between 1 and 99 times in
                this sample, in which the most frequent one occurs {data.corpus.curve[0].count.toLocaleString('en')} times,
                and {data.corpus.never_seen} of the {data.vocab_size.toLocaleString('en')} do not occur in it.
                Together that is {rare(data.corpus, data.vocab_size)}% of the rows, but the figure measures the
                sample as much as the rows. The {data.corpus.records.toLocaleString('en')} records
                are {(data.corpus.share_of_the_file * 100).toFixed(1)}% of the file, so a token seen 99 times here
                is expected about {(Math.round(99 / data.corpus.share_of_the_file / 100) * 100).toLocaleString('en')} times
                in one pass over all of it. In {data.corpus.larger_sample.records.toLocaleString('en')} records the
                same two counts are {data.corpus.larger_sample.seen_under_100_times.toLocaleString('en')} and{' '}
                {data.corpus.larger_sample.never_seen}, or {rare(data.corpus.larger_sample, data.vocab_size)}% of the
                rows. And {data.corpus.larger_sample.never_seen_control_tokens} of the absent tokens are control
                tokens, whose written form is in none of these records.
              </p>
            </>
          ) : <p className="empty">The pretraining file was not on disk when the script ran, so its tokens were not counted.</p>}
          </>
        )}
      </Experiment>

      <h2 id="compression">Measuring a tokenizer</h2>
      <p>
        The usual quality number is compression: how much text one token carries. The README reports it as
        characters per token, about 1.5 to 1.7 for Chinese and 4 to 5 for English (the experiment below finds a
        somewhat wider spread on the script's own five texts), which makes English look three times better
        served.
      </p>
      <Predict
        id="tokenizer-bytes-per-token"
        question="Take the five test texts of the repository's tokenizer script. Measured in bytes per token instead of characters per token, which language does this tokenizer compress better?"
        answer={{ kind: 'choice', options: ['English, by a wide margin', 'Chinese, by a wide margin', 'About the same'], correct: 2 }}
      >
        <p>
          About the same: roughly 3.6 to 5 bytes per token for both. A Chinese character is three bytes, so
          {(t => (t ? <> the first Chinese text, {t.chars} characters in {t.tokens} tokens, is {(t.chars / t.tokens).toFixed(2)} characters per token and {(t.bytes / t.tokens).toFixed(2)} bytes per token</> : <> characters per token times three is bytes per token</>))(measured?.texts.find(t => t.lang === 'zh'))}. Characters per token mostly measures how many
          bytes a script spends on each character, and most of the apparent gap is that. What is left
          depends on the text. The second figure of the experiment below shows it on the pretraining file, where Chinese
          comes out somewhat ahead, as you would expect from merges learned on mostly Chinese data.
        </p>
      </Predict>
      <Experiment<TokenizerResult>
        command={RUN}
        result="tokenizer.json"
        what="The same script, second part. The five texts are the ones the repository's own tokenizer script uses for its compression test."
        hold
      >
        {data => (
          <>
          <CompressionByText texts={data.texts} about={ABOUT} />
          {data.corpus && (
            <CompressionInPretraining
              records={data.corpus.records}
              chinese={data.corpus.bytes_per_token.mostly_chinese}
              ascii={data.corpus.bytes_per_token.mostly_ascii}
              accented={data.corpus.bytes_per_token.mostly_ascii_with_accented_letters}
              unaccented={data.corpus.bytes_per_token.mostly_ascii_without_accented_letters}
            />
          )}
          {data.corpus && (
            <p>
              On the first {data.corpus.records.toLocaleString('en')} pretraining records: the{' '}
              {data.corpus.bytes_per_token.mostly_chinese.records.toLocaleString('en')} that are almost entirely
              Chinese average {data.corpus.bytes_per_token.mostly_chinese.bytes_per_token.toFixed(2)} bytes per
              token, and the {data.corpus.bytes_per_token.mostly_ascii.records} that are almost entirely ASCII
              average {data.corpus.bytes_per_token.mostly_ascii.bytes_per_token.toFixed(2)}. The second group is
              small and mixed. {data.corpus.bytes_per_token.mostly_ascii_with_accented_letters.records} of its
              records carry the accented letters of French or Spanish (they are translation exercises), and
              this vocabulary compresses those worst,
              at {data.corpus.bytes_per_token.mostly_ascii_with_accented_letters.bytes_per_token.toFixed(2)} bytes
              per token. The other {data.corpus.bytes_per_token.mostly_ascii_without_accented_letters.records},
              mostly English, average {data.corpus.bytes_per_token.mostly_ascii_without_accented_letters.bytes_per_token.toFixed(2)}.
              Read the figures of groups this small as rough.
            </p>
          )}
          </>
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
          printed English, counted how many guesses each letter took, and from those counts estimated that
          context of up to 100 letters brings the entropy down to something of the order of one bit per
          letter<Cite id="shannon1951" />. A language model is that experiment with the reader replaced by a
          network, and bits per byte is the scale on which the two can be compared.
        </p>
      </Deeper>
      <Predict
        id="tokenizer-initial-loss"
        question="Before any training, the model's weights are random. What cross-entropy loss do you expect from it, in nats per token?"
        answer={{ kind: 'number', value: 8.76, tolerance: 0.4 }}
        after={measured && <StartingLoss runs={measured.init_loss.runs} uniform={measured.init_loss.ln_vocab} vocabulary={measured.vocab_size} />}
      >
        <p>
          A model that knows nothing should spread probability evenly over the vocabulary, and the loss of a
          uniform guess is <Tex>{'-\\ln(1/V) = \\ln 6400 = 8.76'}</Tex>. A fresh model lands a little above
          that{measured && <>: {measured.init_loss.runs.map(r => r.loss.toFixed(2)).join(', ')} on {measured.init_loss.runs.length} random seeds</>}.
          The excess has a clean explanation. Random weights do not give equal logits; they give logits
          scattered around zero with some spread <Tex>s</Tex>
          {measured && <> (measured here: {measured.init_loss.runs[0].logit_spread.toFixed(2)})</>}. The loss
          at one position is <Tex>{'\\log \\sum_j e^{z_j} - z_y'}</Tex>. For roughly Gaussian logits the first
          term is <Tex>{'\\ln V + s^2/2'}</Tex>, because the average of <Tex>{'e^{z}'}</Tex> is{' '}
          <Tex>{'e^{s^2/2}'}</Tex>, and the second term averages to zero, because the right answer's logit is
          as random as any other. So the expected starting loss is <Tex>{'\\ln V + s^2/2'}</Tex>
          {measured && <>, which comes to {measured.init_loss.runs[0].ln_vocab_plus_half_variance.toFixed(2)}</>}.
          The runs scatter around it because each is averaged over one short text.
        </p>
        <p>
          Keep this number. In lesson 7 it is the first sanity check of a training run: a first loss far
          from 8.8 or 8.9 means a bug, not bad luck.
        </p>
      </Predict>

      <h2 id="special">Control tokens and the shape of a conversation</h2>
      <p>
        The model only ever continues a token sequence. A conversation is made into one by wrapping each
        turn in control tokens, a format called ChatML. The tokenizer carries a template that does the
        wrapping. It is one long Jinja string, stored under <code>chat_template</code> a few lines below
        the ones shown here and too long to read comfortably in place; the drawing and the experiment after the code show
        what it produces. The lines shown name the tokens it relies on.
      </p>
      <Code
        source={trainTokenizer}
        file="trainer/train_tokenizer.py"
        show={[
          { from: "for token_info in tokenizer_data.get('added_tokens', [])", lines: 3 },
          { from: '"bos_token": "<|im_start|>"', to: '"unk_token": "<|endoftext|>"' },
        ]}
        notes={[
          { at: "token_info['special'] = False", text: 'Tool-call and thinking tags are single tokens but not marked special, so decode(..., skip_special_tokens=True) keeps them. They are part of what the model says, where <|im_start|> is only framing.' },
          { at: '"bos_token"', text: 'The begin token is <|im_start|> (id 1). The template opens every turn with it, followed by the role name.' },
          { at: '"eos_token"', text: 'The end token is <|im_end|> (id 2). The template closes every turn with it, and generation stops when the model emits it, so the model must learn to end its own turns.' },
          { at: '"pad_token"', text: 'Padding reuses <|endoftext|> (id 0). Padded positions are masked out of the loss, which lesson 2 covers.' },
          { at: '"unk_token"', text: 'An unknown token is named, also id 0, but nothing can ever be mapped to it: every byte is in the vocabulary.' },
        ]}
      />
      {measured && <TurnWrapping chat={measured.chat} />}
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
                  {visible(t.piece)}
                  <small>{t.id}</small>
                </span>
              ))}
            </div>
            <p>
              {data.chat.tokens.length} tokens. The outlined ones are single control tokens. Note the empty{' '}
              <code>&lt;think&gt;</code> block before the answer. The template writes one into every assistant
              turn that has no reasoning text; nothing in this conversation asked for it. During fine-tuning
              the data loader deletes the empty block from 80% of the samples, so the model learns replies
              both with and without it. Lesson 2 reads that code.
            </p>
          </>
        )}
      </Experiment>
      <p>
        One property of this design is a security problem. The tokenizer finds control tokens by plain
        string matching, before anything else and wherever they occur. If text typed by a user contains the
        characters <code>&lt;|im_end|&gt;</code>, they are encoded as the real control token:
      </p>
      {measured && (
        <div className="tokens">
          {measured.injected.tokens.map((t, i) => (
            <span className={`tok${t.id < 36 ? ' tok--special' : ''}`} key={i}>
              {visible(t.piece)}
              <small>{t.id}</small>
            </span>
          ))}
        </div>
      )}
      <p>
        So a user message can close its own turn and open a forged system turn, and the model cannot tell
        the difference, because after tokenization there is none. This is the mechanism behind one family
        of prompt-injection attacks. The defence belongs in the serving code: strip or escape control
        strings in untrusted text before the template is applied. The repository's chat and server scripts
        pass user text to the template as it is, which is fine for a teaching model on your own machine and
        not for anything exposed to other people.
      </p>

      <h2 id="streaming">A token is not always text</h2>
      <p>
        Chat interfaces print tokens as they arrive. With byte-level tokens that goes wrong whenever a token
        ends inside a character: the bytes so far are not valid UTF-8, and the decoder prints the replacement
        character “�”. The fix is to hold tokens back until they decode cleanly. The repository's
        tokenizer script demonstrates the idea in a short test loop:
      </p>
      <Code
        source={trainTokenizer}
        file="trainer/train_tokenizer.py"
        show={[{ from: "input_ids = model_inputs['input_ids']", lines: 10 }]}
        notes={[
          { at: 'current_decode = tokenizer.decode(token_cache)', text: 'Decode everything buffered so far, not the newest token alone.' },
          { at: 'not in current_decode', text: 'Print only if the result contains no replacement character. Otherwise keep the tokens and wait for the bytes that complete the character.' },
          { at: '            token_cache = []', text: 'After printing, the buffer is emptied.' },
        ]}
      />
      <p>
        That loop only prints a test. When the model actually generates, <code>eval_llm.py</code> and the
        API server hand <code>generate</code> a <code>TextStreamer</code> from the transformers library,
        which works on the same principle: it decodes a growing buffer of tokens and prints only the part
        that is safely complete.
      </p>
      <Experiment<TokenizerResult>
        command={RUN}
        result="tokenizer.json"
        what="The same script, last part: a two-character word with rare characters (饕餮, a mythical beast), decoded one token at a time."
      >
        {data => <SplitCharacters text={data.rare.text} gloss="a mythical beast" tokens={data.rare.tokens} />}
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
          (the <code>initial_alphabet</code> argument). Any string is a byte sequence, so in the worst case it is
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
          near-misses. The price is the injection problem described above: the tokenizer turns the literal
          string into the control id wherever it appears, user text included.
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
              { id: 'zipf1949', why: 'The source of the rank-frequency law for words. This lesson measures the same curve for tokens instead of assuming it.' },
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
              { id: 'kudo2018sentencepiece', why: 'The library through which most projects use the unigram method. It works on raw text, spaces included, so it needs no language-specific word splitter.' },
              { id: 'schuster2012', why: 'The paper WordPiece is usually traced to, on voice search in Japanese and Korean. It is listed for the record of where the method comes from. This lesson takes nothing else from it.' },
              { id: 'wu2016', why: 'Google’s production translation system, which made WordPiece widely known. BERT adopted it later.' },
            ],
          },
          {
            title: 'Recent work, where the classics stop',
            items: [
              { id: 'zouhar2023', why: 'States the objective BPE had been optimising all along and bounds how far the greedy algorithm can fall short of the best merge sequence, in terms of a curvature quantity. Section 2 has the definitions; the proof rests on submodularity.' },
              { id: 'bostrom2020', why: 'A direct comparison of BPE and the unigram method for pretraining. A short paper, with experiments on masked language models in English and Japanese; treat it as evidence, not as settled.' },
              { id: 'xue2022', why: 'The case for no tokenizer at all, with the costs measured in parameter count, training compute and inference speed.' },
            ],
          },
        ]}
      />

    </>
  );
}
