import datasetSource from '@repo/dataset/lm_dataset.py?raw';
import modelSource from '@repo/model/model_minimind.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { LengthExplorer, MaskView, ShiftView, type Histogram, type LabelledToken } from './DataDemos';
import { ConversationContents, ConversationToExample, CostOfTheCut, LengthsAgainstTheLimit, LineToExample, LossAtOnePosition, LossesByComputation, ShiftedPairs, WhatOneLengthCosts, type WeightsAtTheCut } from './DataFigures';
import { ModelMap } from './OverviewFigures';
import './data.css';

interface DataResult {
  pretraining: {
    file_lines: number; sample: number; max_length: number; length_median: number; length_p90: number; length_max: number;
    truncated_share: number; tokens_lost_share: number; padding_share: number; histogram: Histogram;
    example: { text: string; length: number; graded_positions: number; padding_positions: number; tokens: LabelledToken[] };
  };
  fine_tuning: {
    file_lines: number; sample: number; max_length: number; length_median: number; length_p90: number;
    truncated_share: number; padding_share: number; supervised_share_of_positions: number; supervised_share_of_real_tokens: number;
    with_tools_share: number; with_reasoning_share: number; multi_turn_share: number; histogram: Histogram;
    example: { conversation: { role: string; content: string }[]; tokens: LabelledToken[] };
  };
  shift: {
    examples: number; examples_truncated: number; model_loss: number; by_hand_loss: number; no_shift_loss: number;
    random_target_loss: number; padding_counted_loss: number; padding_only_loss: number; per_example_mean_loss: number;
    prediction_entropy: number; end_marker_loss: { after_a_cut: number; at_a_real_ending: number };
    /** At the last place of the window, on cut rows; the second set of weights is absent until lesson 7's run exists. */
    label_after_a_cut: { lines: number; rows_cut: number; released_weights: AtTheLimit | null; weights_pretrained_on_this_machine: AtTheLimit | null };
    positions_total: number; positions_counted: number; perplexity: number; text_bytes: number; bits_per_byte: number; uniform_loss: number;
  };
}

interface AtTheLimit { end_marker_loss: number; next_token_of_the_text_loss: number; rows_where_the_end_marker_is_the_top_prediction: number }

const RUN = 'uv run --python .venv python learn/lab/data.py';
const { Cite, Sources } = makeReferences(pickReferences([
  'shannon1948', 'cover2006', 'shannon1951', 'bengio2003', 'vaswani2017', 'williams1989', 'bengio2015', 'radford2018',
]));

const pct = (share: number) => Math.round(share * 1000) / 10;
const atTheCut = (name: string, w: AtTheLimit): WeightsAtTheCut => ({ name, endMarker: w.end_marker_loss, nextToken: w.next_token_of_the_text_loss, rowsWhereTheEndMarkerIsFirst: w.rows_where_the_end_marker_is_the_top_prediction });
/** The size of the vocabulary, from the loss of a blind guess over it, which the script stores as its logarithm. */
const vocabularyOf = (d: DataResult) => Math.round(Math.exp(d.shift.uniform_loss));
// The two rates in the signatures of pre_processing_chat and post_processing_chat in dataset/lm_dataset.py.
const ADD_SYSTEM_RATIO = 0.2;
const EMPTY_THINK_RATIO = 0.2;

// An English reading of the conversation the script picks (seeded, so it is the same every run).
const GLOSS_FOR = '你有没有想过，如果每天只能在三个时间点做一件事';
const GLOSS = [
  ['user', 'Have you ever thought about which three times of day you would pick if you could only do one thing at each, and why? How would that choice affect your life?'],
  ['assistant', 'If I could only do one thing at three times of day, I would pick: 6:00 in the morning, for an efficient start (exercise, meditation or reading); 3:00 in the afternoon, for deep work or study; 8:00 in the evening, to relax and reflect. This improves time management, though balance still matters.'],
  ['user', 'What did you enjoy doing most today?'],
  ['assistant', 'As an AI assistant I have no personal preferences, but I can help with tasks such as answering questions, giving information and helping with study. If you need help, just tell me!'],
];

export default function Data() {
  const data = useResult<DataResult>('data.json');
  const local = data?.shift.label_after_a_cut.weights_pretrained_on_this_machine;
  const released = data?.shift.label_after_a_cut.released_weights;
  return (
    <>
      <header className="head">
        <h1>Data and the objective</h1>
        <div className="head__meta">
          <span>Lesson <b>2 of 14</b></span>
          <span>Reads <b>dataset/lm_dataset.py</b> and the loss in <b>model/model_minimind.py</b></span>
          <span>Needs <b>the two training files and the released pretrained weights</b></span>
        </div>
      </header>
      <p className="lede">
        Every training stage up to lesson 9 minimises the same quantity: how surprised the model is by the
        next token. What changes from stage to stage is which text it sees and which positions are
        counted. Lesson 10 keeps that quantity and adds a second term to it. This lesson follows one line of a data file until it becomes a number in the loss.
      </p>
      <ModelMap lesson={2} />

      <h2 id="objective">One objective: predict the next token</h2>
      <p>
        A text is a sequence of tokens <Tex>{'x_1, \\ldots, x_T'}</Tex>. Any joint distribution over such
        sequences can be written as a product of next-token distributions, with no approximation:
      </p>
      <Tex block>{'p(x_1, \\ldots, x_T) = \\prod_{t=1}^{T} p(x_t \\mid x_1, \\ldots, x_{t-1})'}</Tex>
      <p>
        So a model that outputs <Tex>{'p_\\theta(x_t \\mid x_{<t})'}</Tex> for every prefix defines a
        distribution over whole texts. Training picks the parameters that make the training texts most
        probable, which is the same as minimising the average negative log-probability of each true next
        token<Cite id="bengio2003" />:
      </p>
      <Tex block>{'\\mathcal{L}(\\theta) = -\\frac{1}{N} \\sum_{t} \\log p_\\theta(x_t \\mid x_{<t})'}</Tex>
      <p>
        This is the cross-entropy loss, <Tex>N</Tex> is the number of positions that are counted, and the
        sum runs over those positions only. Almost everything in this lesson is about which positions those
        are. The loss is in nats per token, the unit lesson 1 converted to bits per byte.
      </p>
      {data ? <LossAtOnePosition vocabulary={vocabularyOf(data)} /> : <NeedsResult command={RUN} />}
      <p>
        One term of the product is never trained. The first token has no prefix, so nothing predicts it and{' '}
        <Tex>{'p(x_1)'}</Tex> is not modelled. That costs nothing here, because every example starts with the
        same start marker.
      </p>
      <Deeper title="Why maximum likelihood is the right objective">
        <p>
          Suppose text comes from some true distribution <Tex>{'p^\\ast'}</Tex>. The expected loss of a model{' '}
          <Tex>{'p_\\theta'}</Tex> splits into two parts:
        </p>
        <Tex block>{'\\mathbb{E}_{x \\sim p^\\ast}\\big[-\\log p_\\theta(x)\\big] \\;=\\; \\underbrace{H(p^\\ast)}_{\\text{entropy of the language}} \\;+\\; \\underbrace{\\mathrm{KL}(p^\\ast \\,\\|\\, p_\\theta)}_{\\ge\\, 0}'}</Tex>
        <p>
          Here <Tex>{'x'}</Tex> is a whole text, so both terms are in nats per text. Divided by the average
          number of counted tokens in a text, they are in the units of the loss above. The first term does
          not depend on the model, so minimising cross-entropy is exactly minimising the
          KL divergence from the truth to the model<Cite id="cover2006" />. The same split says the loss has
          a floor: no model's expected loss on new text can go below the entropy of the language itself, a
          limit that goes back to Shannon's source-coding theorem<Cite id="shannon1948" />. His estimate for
          printed English, about one bit per letter given long context<Cite id="shannon1951" />, is an
          estimate of that floor.
        </p>
        <p>
          The words “on new text” matter. On a finite training file the floor is a different one, and far lower: a
          model that memorises the file is left uncertain only where two of its texts share a beginning and
          then part ways, as every text does at its first token. The trainers have no held-out set, but they log
          each batch’s loss before they learn from it. In the first epoch that is a loss on new text, as far
          as the file does not repeat itself, and the floor of the language applies to its average. From the
          second epoch on, the texts have been seen and the loss can go below it.
        </p>
        <p>
          The direction of the KL matters whenever the model cannot match the truth exactly, which in
          practice is always. <Tex>{'\\mathrm{KL}(p^\\ast \\| p_\\theta)'}</Tex> grows without bound as the
          model's probability for something that does occur approaches zero, and penalises only mildly the
          probability it spends on text that never occurs. Forced to choose, a model trained this way
          spreads its probability over everything plausible in preference to committing to a few sharp
          modes. Lesson 6 looks at what that means for sampling.
        </p>
        <p>
          Exponentiating the loss gives <em>perplexity</em>, <Tex>{'e^{\\mathcal{L}}'}</Tex>: the size of a
          uniform choice that would be equally hard. A loss of <Tex>{'\\ln 6400'}</Tex> is a perplexity of
          6,400, a blind guess over the vocabulary.
        </p>
      </Deeper>

      <h2 id="pretraining-example">What one pretraining example is</h2>
      <p>
        The pretraining file has one JSON object per line with a single field, <code>text</code>. The class
        below turns a line into the two tensors the trainer needs. It is nine lines long and makes four
        decisions.
      </p>
      <Code
        source={datasetSource}
        file="dataset/lm_dataset.py"
        show={[
          { from: 'class PretrainDataset(Dataset):' },
          { from: 'def __getitem__(self, index):', to: 'return input_ids, labels' },
        ]}
        notes={[
          { at: 'max_length=self.max_length - 2', text: 'Long texts are cut. Two places are held back for the markers added on the next line, so the result never exceeds the maximum length.' },
          { at: '[self.tokenizer.bos_token_id] + tokens', text: 'A start and an end marker are added. They are the chat markers <|im_start|> (id 1) and <|im_end|> (id 2), reused here. A text that was cut still gets an end marker, which for that text is a wrong label. The section on length measures how often that happens and what it costs.' },
          { at: 'self.tokenizer.pad_token_id] * (self.max_length - len(tokens))', text: 'Short texts are padded on the right, with id 0, up to the maximum length. Every example in every batch has the same length; there is no grouping by length.' },
          { at: 'labels[input_ids == self.tokenizer.pad_token_id] = -100', text: 'The labels are a copy of the inputs, with padding replaced by −100. That value is the “ignore” index of PyTorch’s cross-entropy, so padding never counts towards the loss.' },
        ]}
      />
      {data ? (
        <LineToExample
          text={data.pretraining.example.text}
          textTokens={data.pretraining.example.length - 2}
          maxLength={data.pretraining.max_length}
          ids={{
            start: data.pretraining.example.tokens[0].id,
            end: data.pretraining.example.tokens[data.pretraining.example.length - 1].id,
            padding: data.pretraining.example.tokens[data.pretraining.example.length].id,
          }}
        />
      ) : <NeedsResult command={RUN} />}
      <p>
        Notice what is missing. The labels are the same tokens as the inputs, not the inputs moved along by
        one, and no attention mask is built. Both are handled elsewhere, and both are worth understanding.
      </p>
      {data ? (
        <ShiftView
          tokens={data.pretraining.example.tokens}
          whole={{ graded: data.pretraining.example.graded_positions, padding: data.pretraining.example.padding_positions }}
        />
      ) : <NeedsResult command={RUN} />}
      <p>
        The example in the stage is a real line from the file, a Chinese sentence followed by its English
        translation. Step through it: at every position the model has a different prefix and a different
        target, so one text of <Tex>T</Tex> tokens is <Tex>{'T - 1'}</Tex> training examples. They are all
        computed in a single forward pass.
      </p>

      <h2 id="shift">The shift by one</h2>
      <p>
        The pairing of position <Tex>t</Tex> with token <Tex>{'t + 1'}</Tex> happens inside the model's{' '}
        <code>forward</code>, in two slices.
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[{ from: 'def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0', to: 'return MoeCausalLMOutputWithPast' }]}
        notes={[
          { at: 'logits = self.lm_head(hidden_states[:, slice_indices, :])', text: 'One row of 6,400 scores for every position: the model’s prediction of what follows that position.' },
          { at: 'x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()', text: 'The shift. Predictions drop their last position, which has nothing after it to predict. Labels drop their first position, which nothing predicts. What remains lines up prediction t with token t + 1.' },
          { at: 'ignore_index=-100', text: 'All positions of all examples are flattened into one long list and averaged. Positions whose label is −100 are skipped, and they are also left out of the count the sum is divided by.' },
        ]}
      />
      <p>
        One forward pass can grade every position because of the attention mask inside each layer: position{' '}
        <Tex>t</Tex> is only allowed to look at positions up to <Tex>t</Tex>. The original Transformer paper
        states the two ingredients together: the mask, “combined with fact that the output embeddings are
        offset by one position, ensures that the predictions for position <Tex>i</Tex> can depend only on the
        known outputs at positions less than <Tex>i</Tex>”<Cite id="vaswani2017" />. Lesson 4 opens up that
        mask.
      </p>
      <p>
        The same mask explains the missing attention mask for padding. Padding sits at the right-hand end,
        and no real token can look to its right, so padding cannot influence any prediction that is graded.
        The padded positions do compute something, but their labels are −100.
      </p>
      {data ? (
        <ShiftedPairs
          tokens={data.pretraining.example.tokens}
          length={data.pretraining.example.length}
          maxLength={data.pretraining.max_length}
          counted={data.pretraining.example.graded_positions}
          skipped={data.pretraining.example.padding_positions}
          vocabulary={vocabularyOf(data)}
        />
      ) : <NeedsResult command={RUN} />}
      {data ? (
        <Predict
          id="data-no-shift"
          question="Suppose the shift is left out by mistake, so that each position’s prediction is compared with the token at that same position. The model has just been given that token as input. What loss does a trained model get?"
          answer={{ kind: 'choice', options: ['Close to zero: it can copy the token it was just given', 'About the same as the correct loss', 'Worse than a blind guess over the whole vocabulary'], correct: 2 }}
        >
          <p>
            On {data.shift.examples} examples the released pretrained model scores {data.shift.model_loss.toFixed(2)} with
            the shift and {data.shift.no_shift_loss.toFixed(2)} without it. A blind guess over 6,400 tokens
            would score {data.shift.uniform_loss.toFixed(2)}.
          </p>
          <p>
            The reason is not that the token just read is specially unlikely. A trained model is sharp: it
            puts nearly all of its probability on a handful of plausible continuations (its predictions here
            have an average entropy of {data.shift.prediction_entropy.toFixed(2)} nats, the spread of an even
            choice among about {Math.round(Math.exp(data.shift.prediction_entropy))} tokens). Any token outside
            that handful gets far less than 1 in 6,400, and the token just read is usually outside it. A
            token picked at random does worse still, {data.shift.random_target_loss.toFixed(2)}. The model
            was never scored on reproducing the token it has just read, only on the one that follows.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<DataResult>
        command={RUN}
        result="data.json"
        what="The script takes a small batch of pretraining examples, runs the released pretrained model on them, and computes the loss several ways: as the model reports it, by hand with the two slices, without the shift, against a random target, and with padding counted."
        hold
      >
        {d => (
          <>
            <LossesByComputation
              examples={d.shift.examples}
              vocabulary={vocabularyOf(d)}
              blindGuess={d.shift.uniform_loss}
              model={d.shift.model_loss}
              byHand={d.shift.by_hand_loss}
              withoutTheShift={d.shift.no_shift_loss}
              randomTarget={d.shift.random_target_loss}
              paddingCounted={d.shift.padding_counted_loss}
              positions={{ counted: d.shift.positions_counted, total: d.shift.positions_total }}
            />
            <p>
              {d.shift.positions_counted.toLocaleString('en')} of the {d.shift.positions_total.toLocaleString('en')} pairs of token and target
              in these {d.shift.examples} examples are counted; the rest are padding. The correct loss is a perplexity
              of {d.shift.perplexity.toFixed(2)}. In lesson 1's unit it is {d.shift.bits_per_byte.toFixed(2)} bits per
              byte, over the {d.shift.text_bytes.toLocaleString('en')} bytes of text the model was graded on (the cost
              of predicting each end marker is included; tails cut off by the maximum length are not, since the
              model never saw them).
            </p>
            <p>
              Counting padding changes the number a great deal. The model was never graded at these positions,
              so nothing taught it what to predict there: the padding targets alone
              cost {d.shift.padding_only_loss.toFixed(2)} nats each on average, not far from
              the {d.shift.uniform_loss.toFixed(2)} of a blind guess. A run that
              trained with padding counted would drift the other way, because padding after padding is
              trivially easy to learn and would pull the average down. Either way, a loss curve from a run that counted padding is not comparable with one that did not.
            </p>
            <p>
              Three things about this number are easy to miss. The average is over tokens, not over examples:
              every counted position weighs the same, so long examples weigh more (averaging within each
              example first gives {d.shift.per_example_mean_loss.toFixed(2)}). It is measured on lines of the
              training file, and the repository's trainers print nothing else. And it comes from{' '}
              {d.shift.examples} examples, so its last decimals carry no meaning; what the chart establishes is
              that its first two bars agree exactly.
            </p>
          </>
        )}
      </Experiment>
      <Deeper title="Teacher forcing, and what it costs">
        <p>
          During training the model always reads the true prefix, never its own earlier predictions. The
          technique is older than Transformers. In recurrent networks it meant replacing a unit’s actual
          output with the target value in the computations that follow, and the 1989 paper that analysed it
          gave it its name: “We call this technique teacher forcing”<Cite id="williams1989" />.
        </p>
        <p>
          It buys two things. Every position has a well-defined target regardless of how bad the model
          currently is, and with a causal mask all positions are trained at once instead of one step at a
          time. The cost is a mismatch. At generation time the model does read its own output, which it was
          never trained to do. The paper that proposed a remedy put the problem this way: the “discrepancy
          between training and inference can yield errors that can accumulate quickly along the generated
          sequence”<Cite id="bengio2015" />. Its remedy, scheduled sampling, gradually feeds the model its
          own predictions during training.
        </p>
        <p>
          The trainers in this repository use plain teacher forcing throughout pretraining and fine-tuning.
          The reinforcement-learning stages in lessons 12 and 13 are the first place where the model is
          trained on text it generated itself.
        </p>
      </Deeper>

      <h2 id="fine-tuning-example">What one fine-tuning example is</h2>
      <p>
        Fine-tuning data is conversations. A conversation becomes text through the chat template from
        lesson 1, and the text becomes tokens as before. The objective does not change. The only new idea is
        in the labels: the model is graded on the assistant’s turns and on nothing else.
      </p>
      <Predict
        id="data-header-graded"
        question="Each assistant turn is wrapped as “<|im_start|>assistant”, the reply, then “<|im_end|>”. Which of the two markers does the loss count?"
        answer={{ kind: 'choice', options: ['Both markers', 'Only the end marker', 'Neither marker'], correct: 1 }}
      >
        <p>
          Only the end marker. Grading starts after the header and runs through “&lt;|im_end|&gt;” and the
          newline that follows it. The asymmetry mirrors how the model is used: the template writes the
          header to ask for a reply, and the model must produce the end marker itself to say the reply is
          over. A model fine-tuned without the end marker in its labels would not know when to stop.
        </p>
      </Predict>
      <Code
        source={datasetSource}
        file="dataset/lm_dataset.py"
        show={[
          { from: 'class SFTDataset(Dataset):' },
          { from: "self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\\n'", lines: 2 },
          { from: 'def generate_labels(self, input_ids):', to: 'return labels' },
        ]}
        notes={[
          { at: "self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant", text: 'The token ids of “<|im_start|>assistant” plus a newline: the header that opens every assistant turn. The mask is found by searching the token sequence for this pattern.' },
          { at: "self.eos_id = tokenizer(f'{tokenizer.eos_token}", text: 'The ids of “<|im_end|>” plus a newline, which close a turn.' },
          { at: 'labels = [-100] * len(input_ids)', text: 'Start with everything ignored. System text, user text and padding all stay at −100.' },
          { at: 'if input_ids[i:i + len(self.bos_id)] == self.bos_id:', text: 'An assistant header was found. Grading starts just after it, so the header itself is not graded: at inference it is supplied by the template, not produced by the model.' },
          { at: 'for j in range(start, min(end + len(self.eos_id), self.max_length)):', text: 'Everything up to and including the end marker is graded. Including the marker is what teaches the model to stop.' },
        ]}
      />
      {data ? <MaskView tokens={data.fine_tuning.example.tokens} /> : <NeedsResult command={RUN} />}
      {data && data.fine_tuning.example.conversation[0].content.startsWith(GLOSS_FOR) && (
        <details className="check">
          <summary>The conversation in English</summary>
          <div>
            {GLOSS.map(([role, text], i) => <p key={i}><b>{role}:</b> {text}</p>)}
            <p className="empty">A reading added for this course. The first line is a system prompt inserted at random by the code shown further down: “You are minimind, a small but useful language model.”</p>
          </div>
        </details>
      )}
      <p>
        Switch the stage between the two rules. Under the fine-tuning rule the user’s question is context
        only: the model conditions on it and is graded on the answer, so what is being fitted is{' '}
        <Tex>{'p_\\theta(\\text{answer} \\mid \\text{conversation so far})'}</Tex>. If user turns were graded
        too, the model would also be trained to write the user’s side of the conversation. Tool use, the
        subject of lesson 13, follows the same rule: tool definitions and tool results arrive inside system
        and user turns and are context only, while the assistant's tool calls are graded.
      </p>
      <p>Two functions in the same file change the text at random before it is tokenised:</p>
      <Code
        source={datasetSource}
        file="dataset/lm_dataset.py"
        show={[
          { from: 'def pre_processing_chat(', lines: 3 },
          { from: "if conversations[0].get('role') != 'system':", to: "return [{'role': 'system'" },
          { from: 'def post_processing_chat(', to: 'return prompt_content' },
        ]}
        notes={[
          { at: "if any(conv.get('tools') for conv in conversations)", text: 'Conversations that define tools are returned untouched.' },
          { at: 'if random.random() < add_system_ratio:', text: 'Of the rest, one in five (the 0.2 in the signature above) gets a system prompt drawn from a list of ten, five in Chinese and five in English, so the model learns to cope with a system turn being present or absent.' },
          { at: 'remove_empty_think = random.random() > empty_think_ratio', text: 'The template always writes a think block, empty when there is no reasoning. Four times in five the empty block is deleted. The fifth is kept for a reason: at inference the template ends the prompt with an empty think block unless thinking is switched on, so the model must have seen replies that follow one.' },
        ]}
      />
      {data ? (
        <ConversationToExample
          maxLength={data.fine_tuning.max_length}
          paddingId={data.pretraining.example.tokens[data.pretraining.example.length].id}
          systemPromptShare={ADD_SYSTEM_RATIO}
          emptyThinkDeletedShare={1 - EMPTY_THINK_RATIO}
        />
      ) : <NeedsResult command={RUN} />}
      {data ? (
        <Predict
          id="data-supervised-share"
          question="Leaving padding aside, what percentage of the tokens in the fine-tuning data are graded?"
          answer={{ kind: 'number', value: pct(data.fine_tuning.supervised_share_of_real_tokens), tolerance: 10, unit: '%' }}
        >
          <p>
            {pct(data.fine_tuning.supervised_share_of_real_tokens)}% in a random sample of {data.fine_tuning.sample.toLocaleString('en')} conversations.
            The assistant’s replies are much longer than the questions, and about{' '}
            {Math.round(data.fine_tuning.with_reasoning_share * 100)}% of the conversations carry a written-out
            reasoning section that is graded as well. Masking the user’s side removes a small share of the
            training signal; its purpose is what the model learns to do, not efficiency.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}

      <h2 id="length">Length, truncation and padding</h2>
      <p>
        Both dataset classes force every example to one fixed length. That single number, the maximum
        length, sets a trade. Make it small and long examples lose their tails. Make it large and short
        examples are mostly padding, which costs compute and memory without contributing to the loss.
      </p>
      {data ? (
        <Predict
          id="data-padding-share"
          question={`Pretraining uses a maximum length of ${data.pretraining.max_length} tokens. What percentage of the positions in a batch is padding?`}
          answer={{ kind: 'number', value: pct(data.pretraining.padding_share), tolerance: 8, unit: '%' }}
          after={
            <LengthExplorer
              pretraining={data.pretraining.histogram}
              fineTuning={data.fine_tuning.histogram}
              defaults={{ pretraining: data.pretraining.max_length, fineTuning: data.fine_tuning.max_length }}
            />
          }
        >
          <p>
            {pct(data.pretraining.padding_share)}%, measured on {data.pretraining.sample.toLocaleString('en')} random
            lines. At the same setting {pct(data.pretraining.truncated_share)}% of the examples are longer than{' '}
            {data.pretraining.max_length} tokens and are cut. Both costs are being paid at once, which is what a fixed length does to a
            wide length distribution. The explorer below lets you move the limit.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <p>
        The explorer that opens under the prediction counts the cut examples exactly and estimates the
        padding share from the histogram's bins; the exact values at the trainers' defaults are in the
        result below.
      </p>
      <Experiment<DataResult>
        command={RUN}
        result="data.json"
        what="The same script draws a random sample of lines from each training file and measures them with the repository’s own dataset classes."
        hold
      >
        {d => {
          const pre = d.pretraining, fine = d.fine_tuning;
          const files = [
            {
              name: 'Pretraining', maxLength: pre.max_length, median: pre.length_median, ninetieth: pre.length_p90, cut: pre.truncated_share, lines: pre.file_lines, sampled: pre.sample,
              parts: [
                { name: 'real tokens, all graded but the first of each text', value: 1 - pre.padding_share, tone: 'blue' as const },
                { name: 'padding', value: pre.padding_share, tone: 'soft' as const },
              ],
            },
            {
              name: 'Fine-tuning', maxLength: fine.max_length, median: fine.length_median, ninetieth: fine.length_p90, cut: fine.truncated_share, lines: fine.file_lines, sampled: fine.sample,
              parts: [
                { name: `graded (${pct(fine.supervised_share_of_real_tokens)}% of the real tokens)`, value: fine.supervised_share_of_positions, tone: 'blue' as const },
                { name: 'real tokens that are not graded', value: 1 - fine.padding_share - fine.supervised_share_of_positions, tone: 'aqua' as const },
                { name: 'padding', value: fine.padding_share, tone: 'soft' as const },
              ],
            },
          ];
          return (
            <>
              <LengthsAgainstTheLimit files={files} />
              <WhatOneLengthCosts files={files} />
              <ConversationContents sampled={fine.sample} withTools={fine.with_tools_share} withReasoning={fine.with_reasoning_share} withSeveralReplies={fine.multi_turn_share} />
            </>
          );
        }}
      </Experiment>
      {data && (
        <p>
          Truncation costs more than the count of cut examples suggests. The long examples are very long, so
          at a limit of {data.pretraining.max_length} about {Math.round(data.pretraining.tokens_lost_share * 100)}%
          of all the tokens in the pretraining sample lie beyond it and are never seen. And each cut example
          ends in an end marker it did not earn. In the batch from the earlier experiment,{' '}
          {data.shift.examples_truncated} of the {data.shift.examples} examples were cut, and predicting the end
          marker cost {data.shift.end_marker_loss.after_a_cut.toFixed(1)} nats on those against{' '}
          {data.shift.end_marker_loss.at_a_real_ending.toFixed(1)} at a real ending. Those are the released
          weights, and at this place they are surprised by an ending in mid-sentence. Training on that label
          teaches something false, and what it teaches is a position. The script reads it off
          the {data.shift.label_after_a_cut.rows_cut} cut rows among the first{' '}
          {data.shift.label_after_a_cut.lines} sampled lines, at the last place of the window.
          {local && (
            <>
              {' '}The course’s pretraining run in lesson 7 used this dataset code, and its weights have
              learned the label completely: they give the end marker {local.end_marker_loss.toFixed(2)} nats
              there (it is their first choice in {local.rows_where_the_end_marker_is_the_top_prediction} of
              the {data.shift.label_after_a_cut.rows_cut} rows) and the token the text really continues
              with {local.next_token_of_the_text_loss.toFixed(1)}. Wherever the end marker is its first choice, that model,
              decoding greedily, ends the text at its {data.pretraining.max_length}th token.
            </>
          )}
          {released && (
            <>
              {' '}The released weights learned such a position too, only not this one. They give the end
              marker {released.end_marker_loss.toFixed(1)} nats there and the true
              token {released.next_token_of_the_text_loss.toFixed(1)}, but lesson 4 finds them just as certain of
              an ending a little further on, which points to training texts cut at a slightly longer window.
            </>
          )}
          {' '}Lesson 8 meets the habit again, because it fine-tunes from the weights of lesson 7.
        </p>
      )}
      {data && (
        <CostOfTheCut
          maxLength={data.pretraining.max_length}
          sampled={data.pretraining.sample}
          tokensLost={data.pretraining.tokens_lost_share}
          vocabulary={vocabularyOf(data)}
          blindGuess={data.shift.uniform_loss}
          batch={{ examples: data.shift.examples, cut: data.shift.examples_truncated, afterACut: data.shift.end_marker_loss.after_a_cut, atARealEnding: data.shift.end_marker_loss.at_a_real_ending }}
          rowsCut={data.shift.label_after_a_cut.rows_cut}
          weights={[
            ...(released ? [atTheCut('the released weights', released)] : []),
            ...(local ? [atTheCut('the weights the course pretrained in lesson 7', local)] : []),
          ]}
        />
      )}
      <p>
        Padding to one fixed length is the simplest scheme and the easiest to read, which suits a
        repository meant for learning. Two common ways to waste less are to pad each batch only to its own
        longest example, or to group examples of similar length into the same batch. Neither changes the
        loss; both change how much of the GPU’s work is thrown away. For pretraining on plain text the usual
        scheme avoids both costs at once: join all the documents into one long token stream and cut it into
        blocks of equal length, so nothing is padded and no tail is lost, at the price of blocks that begin
        and end in mid-document.
      </p>

      <h2 id="stages">One loss, four stages</h2>
      <p>
        The two dataset classes build and cut their text in their own ways, as the sections above showed.
        What they hand the loss differs in one thing only, which labels are −100. Everything downstream is
        shared: the
        same <code>forward</code>, the same shift, the same cross-entropy. This two-stage recipe, a
        language-modelling objective on plain text followed by further training on the task, is the one
        set out in the first GPT paper<Cite id="radford2018" />, whose pretraining objective is the formula
        at the top of this page. The second stage differs, though. That paper trained a new classification
        layer on labelled examples and kept the language-modelling loss only as an auxiliary term. Here the
        second stage keeps next-token prediction itself and changes only the text and the positions that
        count.
      </p>
      <div className="table-wrap">
        <table className="data data--text">
          <thead><tr><th>Stage</th><th>Text</th><th>Positions counted</th></tr></thead>
          <tbody>
            <tr><td>Pretraining (lesson 7)</td><td>plain text</td><td>every real token after the start marker</td></tr>
            <tr><td>Fine-tuning (lesson 8)</td><td>conversations through the chat template</td><td>assistant turns, with their end markers</td></tr>
            <tr><td>LoRA (lesson 9)</td><td>conversations, same class</td><td>assistant turns</td></tr>
            <tr><td>Distillation (lesson 10)</td><td>conversations, same class</td><td>assistant turns, plus a second loss against a teacher</td></tr>
          </tbody>
        </table>
      </div>
      <p>
        Lesson 10 adds a term to this loss and from lesson 11 on the loss itself changes. Until then, when a
        loss curve moves, the two questions to
        ask are the ones from this lesson: what text was it, and which positions were counted.
      </p>

      <h2 id="check">Check yourself</h2>
      <p>Answer each one aloud or on paper before opening it.</p>
      <Check question="The dataset returns labels identical to the inputs. Where does “predict the next token” come from?">
        <p>
          From two slices in the model’s <code>forward</code>: predictions drop their last position and
          labels drop their first, so prediction <Tex>t</Tex> is compared with token <Tex>{'t + 1'}</Tex>.
          The causal attention mask guarantees prediction <Tex>t</Tex> was computed without seeing that token.
        </p>
      </Check>
      <Check question="Padding tokens are fed to the model with no attention mask. Why does that not corrupt training?">
        <p>
          Padding is on the right and attention only looks left, so no graded position can see it. The
          padded positions produce predictions, but their labels are −100 and cross-entropy skips them.
        </p>
      </Check>
      <Check question="Why is the user’s text not graded during fine-tuning?">
        <p>
          The goal is the conditional distribution of the reply given the conversation. Grading the user’s
          turns would train the model to produce them as well. The user’s text still shapes every gradient,
          because the graded positions attend to it.
        </p>
      </Check>
      <Check question="Two runs report losses of 1.8 and 2.6 on the same data. Name two bookkeeping differences that could explain it without either model being better.">
        <p>
          One may be counting padding or ungraded turns in its average, and they may use different maximum
          lengths, so different amounts of each text are seen. A different tokenizer would be a third
          (lesson 1): loss is per token.
        </p>
      </Check>
      <Check question="What does the end marker being inside the graded span have to do with generation?">
        <p>
          Generation stops when the model emits the end marker. It can only learn to emit it if predicting
          it is part of the loss. The header is outside the span for the opposite reason: it is always
          supplied, never predicted.
        </p>
      </Check>

      <h2 id="sources">Sources</h2>
      <p>The bracketed numbers above point here.</p>
      <Sources
        groups={[
          {
            title: 'The objective',
            items: [
              { id: 'shannon1948', why: 'Entropy as the smallest average code length a source allows. The reason expected loss on new text has a floor.' },
              { id: 'cover2006', why: 'The standard textbook. Chapter 2 defines entropy and relative entropy (the KL divergence); chapter 5 shows that coding with the wrong distribution costs the entropy plus the divergence, the split used on this page.' },
              { id: 'shannon1951', why: 'An estimate of that floor for English, obtained by having people predict the next letter.' },
              { id: 'bengio2003', why: 'Next-word prediction by maximum likelihood with a neural network, in its best-known early form. The paper conditions on a fixed window of previous words and adds a weight penalty; otherwise its objective is the one on this page.' },
              { id: 'vaswani2017', why: 'Section 3.1 states in one sentence why one forward pass can grade every position: the mask, together with outputs offset by one.' },
            ],
          },
          {
            title: 'Training on the truth, generating from your own output',
            items: [
              { id: 'williams1989', why: 'Names teacher forcing and reports where it was needed. Written for recurrent networks; the idea carried over unchanged.' },
              { id: 'bengio2015', why: 'States the train-and-inference mismatch clearly in its first page and proposes scheduled sampling as a remedy.' },
            ],
          },
          {
            title: 'Pretrain, then fine-tune',
            items: [
              { id: 'radford2018', why: 'The first GPT paper. Section 3.1 is the pretraining objective used here; the rest shows what a second, supervised stage adds.' },
            ],
          },
        ]}
      />
    </>
  );
}
