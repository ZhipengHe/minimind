import modelSource from '@repo/model/model_minimind.py?raw';
import { Check, Code, Experiment, NeedsResult, Predict, Tex, useResult } from '../components';
import { pickReferences } from '../references';
import { Deeper, makeReferences } from '../theory';
import { SamplerBench, nextTokenDistribution, type Bench, type DefaultSet } from './DecodingDemos';
import './decoding.css';

type PerPrompt = (number | null)[];
interface Strategy {
  name: string; group: 'main' | 'temperature' | 'top_p' | 'top_k'; value?: number; replies: number;
  loss: number; repeated_share: number; loss_by_prompt: PerPrompt; repeated_share_by_prompt: PerPrompt;
  ended: number; shorter_than_window: number; median_length: number; overlap_between_samples: number | null;
}
interface SetShape extends DefaultSet {
  median_size: number; size_at_90_percent: number; largest_size: number; one_candidate: number;
  same_as_top_p_alone_only: number; same_as_top_k_alone_only: number; same_as_either: number; same_as_neither: number;
  token_outside_candidates: number;
}
interface Shape {
  positions: number; entropy_bits: number; top_probability: number; top_probability_above_0_9: number; mass_outside_top_50: number; sets: SetShape[];
}
interface PenaltyRow {
  mode: string; penalty: number; loss: number; repeated_share: number; loss_by_prompt: PerPrompt; repeated_share_by_prompt: PerPrompt;
  ended: number; median_length: number; ended_with_end_marker_spared?: number; median_length_with_end_marker_spared?: number;
}
interface DecodingResult {
  defaults: { generate: { temperature: number; top_p: number; top_k: number; repetition_penalty: number; max_new_tokens: number }; sets: DefaultSet[] };
  sizes: { prompts: number; short_prompts: number; samples_per_prompt: number; longest_reply: number; window: number; prompt_limit: number };
  filter_check_max_error: number;
  reference: { replies: number; loss: number; repeated_share: number; loss_by_prompt: PerPrompt; repeated_share_by_prompt: PerPrompt };
  strategies: Strategy[];
  distribution: { window: number; reference_replies: Shape; own_replies: Shape };
  penalty: {
    end_marker_in_every_prompt: boolean; sparing_check_max_error: number; share_of_penalised_scores_that_are_positive: number;
    share_of_steps_with_a_positive_end_marker_score: number; rows: PenaltyRow[];
  };
  stopping: { prompts: number; cap: number; reference_median_length: number; rows: { name: string; replies: number; ended: number; median_length: number }[] };
  display: { question: string; samples: { setting: string; replies: { text: string; ended: boolean }[] }[] }[];
  bench: Bench;
}

const RUN = 'uv run --python .venv python learn/lab/decoding.py';
const { Cite, Sources } = makeReferences(pickReferences(['hinton2015', 'fan2018', 'holtzman2020', 'keskar2019']));

const n = (v: number) => v.toLocaleString('en');
const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const f2 = (v: number) => v.toFixed(2);
const perplexity = (loss: number) => Math.exp(loss).toLocaleString('en', { maximumSignificantDigits: 3 });
const times = (v: number) => `${v.toLocaleString('en', { maximumSignificantDigits: 2 })} times`;
/** Which of three options a value falls in: below the first bound, below the second, or above. */
const bucket = (v: number, low: number, high: number) => (v < low ? 0 : v < high ? 1 : 2);
/** The mean of a minus b over the prompts that have both, with its standard error. */
function paired(a: PerPrompt, b: PerPrompt) {
  const d = a.flatMap((v, i) => (v === null || b[i] === null || b[i] === undefined ? [] : [v - (b[i] as number)]));
  const mean = d.reduce((s, v) => s + v, 0) / d.length;
  const se = Math.sqrt(d.reduce((s, v) => s + (v - mean) ** 2, 0) / (d.length - 1) / d.length);
  return { mean, se, prompts: d.length };
}
const signed = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;
const gap = (g: { mean: number; se: number }, digits = 2) => `${signed(g.mean, digits)} ± ${g.se.toFixed(digits)}`;
const gapPct = (g: { mean: number; se: number }) => `${signed(g.mean * 100, 1)} ± ${(g.se * 100).toFixed(1)} points`;
const short = (name: string) => name.replace(/^Defaults of /, '').replace(/:.*$/, '');
const find = (d: DecodingResult, start: string) => d.strategies.find(s => s.name.startsWith(start))!;

function StrategyRows({ rows, label }: { rows: Strategy[]; label: (s: Strategy) => string }) {
  return (
    <>
      {rows.map(s => (
        <tr key={s.name}>
          <td>{label(s)}</td>
          <td>{f2(s.loss)}</td>
          <td>{perplexity(s.loss)}</td>
          <td>{pct(s.repeated_share, 1)}</td>
          <td>{s.overlap_between_samples === null ? 'one reply only' : pct(s.overlap_between_samples, 1)}</td>
        </tr>
      ))}
    </>
  );
}
const STRATEGY_HEAD = (first: string) => (
  <thead>
    <tr><th>{first}</th><th>Loss per token</th><th>Perplexity</th><th>Repeated 4-token sequences</th><th>Shared between two replies</th></tr>
  </thead>
);

export default function Decoding() {
  const data = useResult<DecodingResult>('decoding.json');
  const own = data?.defaults.generate;
  const greedy = data && find(data, 'Greedy');
  const plain = data && find(data, 'Plain sampling');
  const firstShape = data?.distribution.reference_replies.sets[0];
  return (
    <>
      <header className="head">
        <h1>Decoding and sampling</h1>
        <div className="head__meta">
          <span>Lesson <b>6 of 14</b></span>
          <span>Reads <b>model/model_minimind.py</b></span>
          <span>Needs <b>the released fine-tuned weights</b></span>
        </div>
      </header>
      <p className="lede">
        Everything so far ends in {data ? n(data.bench.vocabulary.length) : '6,400'} scores, one per token. A
        reply needs one token, then another. Nothing in the weights says how to pick. That is decided by about
        twenty lines of <code>generate()</code> and four numbers the caller may set, and the same weights
        write different text under different numbers. This lesson reads those lines and measures what each
        number does to the released chat model’s replies.
      </p>

      <h2 id="loop">The loop</h2>
      <p>
        Training, in lesson 2, scored every position of a text in one pass, because the text already existed.
        Writing has no text yet. The model runs on the prompt, the scores at the last position are turned into
        one token, that token is appended, and the model runs again. Each new token is conditioned on tokens
        the model chose itself, which training never showed it.
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[{ from: 'def generate(self, inputs=None', to: 'return input_ids' }]}
        notes={[
          { at: 'def generate(self, inputs=None', text: 'The four numbers of this lesson are in the signature: temperature, top_p, top_k and repetition_penalty. do_sample switches between drawing a token at random and always taking the most probable one.' },
          { at: 'input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)', text: 'Several replies to one prompt are rows of one batch. Each row draws its own tokens, so the rows drift apart.' },
          { at: 'for _ in range(max_new_tokens):', text: 'One pass of the loop per new token. The default cap is 8,192 tokens, far more than the 768 the fine-tuning trainer cuts its conversations to. Lesson 4 measured what the pretrained weights do at the edge of the window they were trained with.' },
          { at: 'outputs = self.forward(input_ids[:, past_len:]', text: 'Lesson 4’s cache at work. After the first pass past_len is the length already processed, so only the newest token is fed in.' },
          { at: 'logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]', text: 'Only the last position’s scores matter. The model also scored every earlier position, and those scores are thrown away.' },
          { at: 'next_token = torch.multinomial(', text: 'The choice itself. torch.multinomial draws one index with the given probabilities, and torch.argmax takes the largest score.' },
          { at: 'if eos_token_id is not None: next_token = torch.where(finished', text: 'A row that has already ended keeps receiving the end marker, whatever was drawn for it, while the other rows of the batch go on.' },
          { at: 'input_ids = torch.cat([input_ids, next_token], dim=-1)', text: 'The chosen token joins the sequence and becomes input to every later step. A choice cannot be taken back.' },
          { at: 'if finished.all(): break', text: 'The loop ends early only when every row has produced the end marker. Otherwise it runs to the cap.' },
        ]}
      />
      <p>
        Between the model’s scores and <code>next_token</code> there are five steps, always in this order:
        divide by the temperature, apply the repetition penalty, keep the <Tex>{'k'}</Tex> largest, keep the
        smallest leading group whose probability passes <Tex>{'p'}</Tex>, and draw. The rest of the lesson
        takes them one at a time, starting with the choice that uses none of them.
      </p>

      <h2 id="greedy">Always the most probable token</h2>
      <p>
        With <code>do_sample=False</code> the loop takes the largest score at every step. It is the obvious
        thing to do with a model trained to give the right token a high probability, it needs no settings,
        and it gives the same reply every time. The trouble with it is a finding about text, not about this
        code. Holtzman and colleagues compared text written by people with text decoded from GPT-2 Large and
        headed one section “Natural Language Does Not Maximize Probability”: “the per-token probability of
        natural text is, on average, much lower than text generated by beam search”<Cite id="holtzman2020" />.
        In their table the human text has a perplexity of 12.38 under the model and greedy text 1.50, and
        the column headed “Repetition %” reads 0.28 for the human text and 73.66 for greedy.
      </p>
      <p>
        The same comparison can be run here, with one difference that matters. The reference replies below
        are the replies stored in the fine-tuning file. The repository describes much of that file as
        written by other language models, and this model was trained on it. So the reference is text the
        model has seen, not fresh human writing, and its loss is a training loss.
      </p>
      {data && greedy ? (
        <Predict
          id="decoding-greedy"
          question={<>Take {data.sizes.prompts} questions whose reference reply is at least {data.sizes.window} tokens long, and let the model write {data.sizes.longest_reply} tokens for each, always taking the most probable token. In a reply, count the 4-token sequences that already occurred earlier in the same reply. Compared with the first {data.sizes.window} tokens of the reference replies, the greedy replies repeat themselves…</>}
          answer={{ kind: 'choice', options: ['less, or up to twice as much', '2 to 10 times as much', 'more than 10 times as much'], correct: bucket(greedy.repeated_share / data.reference.repeated_share, 2, 10) }}
        >
          <p>
            {times(greedy.repeated_share / data.reference.repeated_share)} as
            much: {pct(greedy.repeated_share, 1)} of the 4-token sequences in a greedy reply are repeats,
            against {pct(data.reference.repeated_share, 1)} in the reference replies. The table below has the
            rest.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<DecodingResult>
        command={RUN}
        result="decoding.json"
        what={<>Replies to {data?.sizes.prompts ?? 'a few dozen'} questions from the fine-tuning file, each cut to its first {data?.sizes.window ?? 128} tokens. Every reply comes from the repository’s own <code>generate()</code>. A random setting writes {data?.sizes.samples_per_prompt ?? 'several'} replies per question. “Loss per token” is the model’s own cross-entropy on the reply, in nats, and perplexity is its exponential. “Repeated” is the share of a reply’s 4-token sequences that occurred earlier in that reply. “Shared” is the overlap of 4-token sequences between two replies to one question.</>}
      >
        {d => {
          const main = d.strategies.filter(s => s.group === 'main' && !s.name.startsWith('Plain sampling'));
          const mostRepeats = Math.max(d.reference.repeated_share, ...main.map(s => s.repeated_share));
          const g = find(d, 'Greedy');
          const [first, chat, server] = d.defaults.sets.map(s => find(d, `Defaults of ${s.where}`));
          const repeatGap = paired(g.repeated_share_by_prompt, d.reference.repeated_share_by_prompt);
          const lossGap = paired(g.loss_by_prompt, d.reference.loss_by_prompt);
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  {STRATEGY_HEAD('Reply written by')}
                  <tbody>
                    <tr>
                      <td>The fine-tuning file (reference)</td>
                      <td>{f2(d.reference.loss)}</td>
                      <td>{perplexity(d.reference.loss)}</td>
                      <td>{pct(d.reference.repeated_share, 1)}</td>
                      <td>one reply only</td>
                    </tr>
                    <StrategyRows rows={main} label={s => s.name} />
                  </tbody>
                </table>
              </div>
              <p>
                Greedy replies are the most probable text in the table: a perplexity
                of {perplexity(g.loss)} against {perplexity(d.reference.loss)} for the reference replies,
                which the model was trained on (a difference in loss of {gap(lossGap)} over
                the {lossGap.prompts} questions, mean and standard error).
                They {g.repeated_share >= mostRepeats ? 'are also the most repetitive text in the table' : 'also repeat more than the reference replies'} ({gapPct(repeatGap)} against
                the reference). The direction is the one
                Holtzman and colleagues report. The sizes cannot be set side by side. The paper’s table does
                not say how its repetition column is counted, and the setups differ: their model continued
                the opening of a document for up to 200 tokens, and this one answers a question
                in {d.sizes.window}.
              </p>
              <p>
                The three rows of defaults are three places in this repository that call the same function
                with different numbers, and they do not write the same kind of text.
                Between <code>{first.name.replace('Defaults of ', '')}</code> and <code>{chat.name.replace('Defaults of ', '')}</code> the
                loss differs by {gap(paired(chat.loss_by_prompt, first.loss_by_prompt))} and the repeated share
                by {gapPct(paired(chat.repeated_share_by_prompt, first.repeated_share_by_prompt))}.
                Between <code>{first.name.replace('Defaults of ', '')}</code> and <code>{server.name.replace('Defaults of ', '')}</code> the
                loss differs by {gap(paired(server.loss_by_prompt, first.loss_by_prompt))} and the repeated share
                by {gapPct(paired(server.repeated_share_by_prompt, first.repeated_share_by_prompt))}. A
                difference smaller than about twice its standard error is not established by this many
                questions.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="temperature">Temperature</h2>
      <p>
        Sampling means drawing the next token at random with the model’s probabilities. The temperature
        reshapes those probabilities first. Each score is divided by a number <Tex>{'T'}</Tex> before the
        softmax:
      </p>
      <Tex block>{'p_i \\;=\\; \\frac{\\exp(z_i / T)}{\\sum_j \\exp(z_j / T)}'}</Tex>
      <p>
        Hinton, Vinyals and Dean, who used the same formula to soften a teacher’s outputs (lesson 10), give
        its reading in two short sentences: <Tex>{'T'}</Tex> “is a temperature that is normally set to 1”,
        and “Using a higher value for T produces a softer probability distribution over
        classes”<Cite id="hinton2015" />. Dividing every score by <Tex>{'T'}</Tex> is the same as raising
        every probability to the power <Tex>{'1/T'}</Tex> and rescaling so that they sum to one:
      </p>
      <Tex block>{'p_i \\;\\propto\\; \\big(p_i^{(T=1)}\\big)^{1/T}'}</Tex>
      <p>
        At <Tex>{'T = 1'}</Tex> nothing changes. Below 1 the power is above 1, so large probabilities grow
        at the expense of small ones, and as <Tex>{'T'}</Tex> goes to zero all of the probability collects on
        the largest score: greedy decoding is the limit. Above 1 the distribution flattens towards equal
        chances for all {data ? n(data.bench.vocabulary.length) : '6,400'} tokens. The order of the tokens
        never changes. Only how much the first is preferred to the rest does.
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[
          { from: 'if do_sample and not 0 < temperature < math.inf', lines: 1 },
          { from: 'logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]', lines: 1 },
        ]}
        notes={[
          { at: 'if do_sample and not 0 < temperature < math.inf', text: 'A temperature of zero would divide by zero, so it is refused. The API server (lesson 14) accepts zero from a client and turns it into do_sample=False.' },
          { at: 'logits = outputs.logits[:, -1] / temperature', text: 'One division. In greedy mode the scores are left as they are, which changes nothing: dividing by a positive number does not change which score is largest.' },
        ]}
      />
      {data && plain ? (
        <Predict
          id="decoding-own-text"
          question={<>At temperature 1 with nothing cut, a reply is a sample from exactly the distributions training fitted. Score such replies with the model itself. Compared with its loss on the reference replies ({f2(data.reference.loss)} nats per token), its loss on its own samples is…</>}
          answer={{ kind: 'choice', options: ['lower by more than 0.2 nats', 'within 0.2 nats', 'higher by more than 0.2 nats'], correct: bucket(plain.loss - data.reference.loss, -0.2, 0.2) }}
        >
          <p>
            {f2(plain.loss)} nats per token, {gap(paired(plain.loss_by_prompt, data.reference.loss_by_prompt))} against
            the reference over the same questions. The section after the table looks at what that number
            is and why it is higher.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<DecodingResult>
        command={RUN}
        result="decoding.json"
        what={<>The same questions and measures as above, with nothing cut (top-k and top-p off) and only the temperature changed.</>}
      >
        {d => {
          const rows = d.strategies.filter(s => s.group === 'temperature');
          const low = rows[0], high = rows[rows.length - 1];
          const sky = d.display[0];
          return (
            <>
              <div className="table-wrap">
                <table className="data data--heads">
                  {STRATEGY_HEAD('Temperature')}
                  <tbody><StrategyRows rows={rows} label={s => String(s.value)} /></tbody>
                </table>
              </div>
              <p>
                The two ends fail in opposite ways. At {low.value} the replies repeat themselves more
                ({pct(low.repeated_share, 1)}) and two replies to one question share {pct(low.overlap_between_samples ?? 0, 1)} of
                their 4-token sequences. At {high.value} almost nothing repeats, and the model’s own loss on
                what it wrote is {f2(high.loss)} nats per token, a perplexity of {perplexity(high.loss)}: it
                is writing text that it would itself call very unlikely. Here is what that looks like for
                one question, “{sky.question}”, with replies cut after 60 tokens.
              </p>
              <div className="replies">
                {sky.samples.map(group => (
                  <div className="replies__group" key={group.setting}>
                    <h4>{group.setting}</h4>
                    {group.replies.map((r, i) => <p key={i}>{r.text}{!r.ended && <span className="replies__cut"> (cut here)</span>}</p>)}
                  </div>
                ))}
              </div>
            </>
          );
        }}
      </Experiment>

      <h2 id="tail">Cutting the tail: top-k and top-p</h2>
      <p>
        Temperature 1 is the honest setting, in the sense that it samples what the model learned. Its
        loss in the table has an exact meaning. A token drawn from a distribution has, on average, a loss
        equal to that distribution’s entropy, so the loss of temperature-1 samples under the model that
        drew them measures how unsure the model is along its own text.
        {data && plain && <> Here that is {f2(plain.loss)} nats per token. Along the reference replies the model’s uncertainty averages {f2(data.distribution.reference_replies.entropy_bits * Math.LN2)} nats ({f2(data.distribution.reference_replies.entropy_bits)} bits), close to its loss of {f2(data.reference.loss)} there. So the model is not surprised by its own samples in any unfair sense. It is less sure of what comes next while reading its own samples than while reading the text it was trained on.</>}
      </p>
      <p>
        The explanation Holtzman and colleagues gave for GPT-2 is the tail. At every step a few tokens are
        plausible and thousands are not, and each of those thousands has a small probability that the
        model has little reason to have got right. Draw from the tail once and the text has left the kind
        of context the model was trained on, and every later step is conditioned on that. In their
        words, “In this work we show that the “unreliable tail” is to blame”<Cite id="holtzman2020" />.
        Lowering the temperature shrinks the tail, and sharpens every choice among the plausible tokens
        as well. The two rules below remove the tail and leave the rest alone. Whether the tail is what
        matters for this model is measured after the code.
      </p>
      <p>
        <b>Top-k</b> keeps the <Tex>{'k'}</Tex> highest-scoring tokens and gives the others no chance. A
        well-known early use is in story generation: “We randomly sample from the k=10 most likely
        candidates from this distribution”, because “Completely random sampling can introduce very unlikely
        words, which can damage generation”<Cite id="fan2018" />. Its weakness is that <Tex>{'k'}</Tex> is
        fixed while the number of plausible tokens is not. Where one token is nearly certain, 50 candidates
        let 49 poor ones in. Where hundreds of continuations are reasonable, 50 cut good ones off.
      </p>
      <p>
        <b>Top-p</b>, or nucleus sampling, fixes a share of probability where top-k fixes a count. Sort the
        tokens by probability and keep the shortest leading group whose probabilities sum to at
        least <Tex>{'p'}</Tex>, in the paper’s words “selecting the highest probability tokens whose
        cumulative probability mass exceeds the pre-chosen threshold p”<Cite id="holtzman2020" />. The group
        is small where the model is sure and large where it is not.
      </p>
      <Tex block>{'V^{(p)} \\;=\\; \\text{the smallest set of top-ranked tokens with} \\sum_{i \\in V^{(p)}} p_i \\;\\ge\\; p'}</Tex>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[{ from: 'if do_sample and top_k > 0:', lines: 6 }]}
        notes={[
          { at: 'if do_sample and top_k > 0:', text: 'Both rules apply only when sampling. A top_k of 0 switches the first off, and a top_p of 1.0 the second.' },
          { at: 'logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float(\'inf\')', text: 'Find the k-th largest score and set everything below it to minus infinity, which the softmax turns into a probability of exactly zero. Scores tied with the k-th all stay.' },
          { at: 'sorted_logits, sorted_indices = torch.sort(logits, descending=True)', text: 'Top-p runs after top-k, on what top-k left. Its probabilities are those of the surviving tokens, rescaled to sum to one, and the scores were already divided by the temperature. So the group top-p keeps depends on all three numbers.' },
          { at: 'mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p', text: 'The running total of probability down the sorted list. The mask is true from the first token at which the total passes p.' },
          { at: 'logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float(\'inf\')', text: 'The mask is shifted one place to the right before it is used, so the token that takes the total past p is kept. Without the shift the kept group would sum to less than p, and a single token above p would leave nothing at all. scatter puts the mask back into vocabulary order.' },
        ]}
      />
      {data && firstShape && own ? (
        <Predict
          id="decoding-one-candidate"
          question={<>Take the model’s scores at every position of the reference replies and apply the defaults of <code>generate()</code>: temperature {own.temperature}, top-k {own.top_k}, top-p {own.top_p}. At what share of positions is exactly one token left to draw from?</>}
          answer={{ kind: 'choice', options: ['Under 15% of positions', '15% to 40%', 'More than 40%'], correct: bucket(firstShape.one_candidate, 0.15, 0.4) }}
        >
          <p>
            {pct(firstShape.one_candidate)}. At those positions sampling and greedy decoding are the same
            thing. The randomness of a reply is spent at the other positions, and there are fewer of them
            than the word “sampling” suggests.
          </p>
        </Predict>
      ) : <NeedsResult command={RUN} />}
      <Experiment<DecodingResult>
        command={RUN}
        result="decoding.json"
        what={<>The model’s distributions at the first {data?.distribution.window ?? 128} positions of each reference reply, and of one reply per question written with the defaults of <code>generate()</code>. Then the candidates that each of the repository’s three sets of defaults leaves at the positions of the reference replies. The script’s copy of the filter was compared with what <code>generate()</code> really sampled from.</>}
      >
        {d => {
          const ref = d.distribution.reference_replies, mine = d.distribution.own_replies;
          const s0 = ref.sets[0];
          return (
            <>
              <div className="table-wrap">
                <table className="data data--long">
                  <thead><tr><th>Positions of</th><th>Uncertainty (bits)</th><th>Probability of the top token</th><th>Top token above 90%</th><th>Probability outside the top 50</th></tr></thead>
                  <tbody>
                    <tr><td>the reference replies</td><td>{f2(ref.entropy_bits)}</td><td>{pct(ref.top_probability)}</td><td>{pct(ref.top_probability_above_0_9)}</td><td>{pct(ref.mass_outside_top_50, 1)}</td></tr>
                    <tr><td>the model’s own replies</td><td>{f2(mine.entropy_bits)}</td><td>{pct(mine.top_probability)}</td><td>{pct(mine.top_probability_above_0_9)}</td><td>{pct(mine.mass_outside_top_50, 1)}</td></tr>
                  </tbody>
                </table>
              </div>
              <div className="table-wrap">
                <table className="data data--heads">
                  <thead>
                    <tr><th>Defaults of</th><th>T, top-k, top-p</th><th>Median candidates</th><th>9 in 10 positions have at most</th><th>Largest</th><th>One candidate</th><th>Reference token cut</th></tr>
                  </thead>
                  <tbody>
                    {ref.sets.map(s => (
                      <tr key={s.where}>
                        <td><code>{s.where.replace('scripts/', '')}</code></td><td>{s.temperature}, {s.top_k}, {s.top_p}</td><td>{s.median_size}</td><td>{s.size_at_90_percent}</td><td>{s.largest_size}</td>
                        <td>{pct(s.one_candidate)}</td><td>{pct(s.token_outside_candidates, 1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                The script’s filter and the probabilities <code>generate()</code> sampled from differ by at
                most {d.filter_check_max_error.toExponential(0)}, so the counts describe the real function.
                Most positions are close to decided before any rule is applied: the top token has more than
                90% at {pct(ref.top_probability_above_0_9)} of positions, and on average only {pct(ref.mass_outside_top_50, 1)} of
                the probability lies outside the top 50. The candidate sets are small accordingly. Under the
                defaults of <code>{s0.where}</code> the median position has {s0.median_size} candidate{s0.median_size === 1 ? '' : 's'},
                nine positions in ten have at most {s0.size_at_90_percent}, and the largest set anywhere
                has {s0.largest_size}{s0.largest_size < s0.top_k ? <>, below the top-k limit of {s0.top_k}</> : <>, the top-k limit</>}.
              </p>
              <p>
                So which rule does the work? At {pct(s0.same_as_top_p_alone_only)} of positions the candidates
                are exactly what top-p alone would leave, and
                at {pct(s0.same_as_top_k_alone_only + s0.same_as_either)} what top-k alone would leave. At the
                remaining {pct(s0.same_as_neither)} the two interact: top-k removes some tail first, the
                survivors’ probabilities are rescaled upwards, and top-p then needs fewer tokens to
                reach {s0.top_p}. With these defaults top-p does most of the deciding, and top-k
                is {s0.same_as_top_k_alone_only + s0.same_as_either === 0 ? 'never the rule that decides alone' : 'rarely the rule that decides alone'}.
              </p>
              <p>
                The last column is the price. At {pct(s0.token_outside_candidates, 1)} of positions, the token
                that the reference reply actually has next is not among the candidates, so this setting
                could not have written that reply. A filter trades the tail’s nonsense against the tail’s
                legitimate surprises, and it cannot tell the two apart.
              </p>
            </>
          );
        }}
      </Experiment>
      <Experiment<DecodingResult>
        command={RUN}
        result="decoding.json"
        what={<>Each rule alone, at temperature 1: top-p with top-k off, then top-k with top-p off. The last row of each table is plain sampling.</>}
      >
        {d => {
          const byP = d.strategies.filter(s => s.group === 'top_p');
          const byK = d.strategies.filter(s => s.group === 'top_k');
          const plainRow = find(d, 'Plain sampling');
          /** The two neighbouring settings whose losses lie on either side of the reference replies' loss. */
          const around = (rows: Strategy[]) => {
            const i = rows.findIndex((r, k) => k > 0 && (rows[k - 1].loss - d.reference.loss) * (r.loss - d.reference.loss) <= 0);
            return i < 0 ? null : [rows[i - 1], rows[i]];
          };
          const widest = byK[byK.length - 2];
          const farTail = paired(widest.loss_by_prompt, plainRow.loss_by_prompt);
          const whole = paired(plainRow.loss_by_prompt, d.reference.loss_by_prompt);
          const pAround = around(byP), kAround = around(byK);
          return (
            <>
              <div className="table-wrap">
                <table className="data data--heads">
                  {STRATEGY_HEAD('Top-p')}
                  <tbody><StrategyRows rows={byP} label={s => (s.value === 1 ? '1.0 (off)' : String(s.value))} /></tbody>
                </table>
              </div>
              <div className="table-wrap">
                <table className="data data--heads">
                  {STRATEGY_HEAD('Top-k')}
                  <tbody><StrategyRows rows={byK} label={s => (s.value === 0 ? '0 (off)' : String(s.value))} /></tbody>
                </table>
              </div>
              <p>
                Both rules move the text along the same line as temperature did: cut more, and the loss
                falls while repetition and the overlap between replies rise. Part of that fall is
                arithmetic. A rule that only ever lets high-probability tokens through produces text
                with a low loss whether or not the text is better, so a lower loss in these tables is
                not by itself a sign of better writing.
              </p>
              <p>
                How much of the distance between plain sampling and the reference replies is the far
                tail? Top-k {widest.value} removes all but {widest.value} of the {n(d.bench.vocabulary.length)} tokens
                at every step, and changes the loss by {gap(farTail)} against plain sampling over the
                same questions. The whole distance from plain sampling to the reference replies
                is {gap(whole)}. For this model, then, the tokens beyond the top {widest.value} account
                for {pct(Math.abs(farTail.mean / whole.mean))} of it, and the rest lies in how the
                probability is spread among the top {widest.value}. The tail in the paper’s sense is
                real here, and it is the smaller part.
              </p>
              <p>
                Holtzman and colleagues argue for choosing the setting by where the text lands, not by
                pushing the loss down: “we argue that the optimal generation strategy should produce text
                which has a perplexity close to that of the gold text”<Cite id="holtzman2020" />. With
                the reference replies’ {f2(d.reference.loss)} as the target, that
                {pAround ? <> falls between top-p {pAround[0].value} ({f2(pAround[0].loss)}) and {pAround[1].value} ({f2(pAround[1].loss)})</> : <> lies outside the top-p values tried</>}
                {kAround ? <>, and between top-k {kAround[0].value} ({f2(kAround[0].loss)}) and {kAround[1].value} ({f2(kAround[1].loss)})</> : <>, and outside the top-k values tried</>}.
                Bear in mind what the target is in this lesson: a loss on text the model was trained on,
                which is lower than its loss on new text would be.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="bench">Try the four numbers</h2>
      <p>
        The figure below holds the model’s real scores at three places in a greedy reply, one where many
        continuations are open, one in between and one that is nearly settled. It repeats the arithmetic
        of <code>generate()</code> in the browser. Move one control at a time and watch which tokens stay
        and how the probability is shared among them, then draw.
      </p>
      {data ? <SamplerBench bench={data.bench} sets={data.defaults.sets} /> : <NeedsResult command={RUN} />}
      {data && (
        <p>
          Things worth trying. Lower the temperature with both cuts off and watch the tail drain into the
          first few tokens without any token being removed. Then set the temperature back to 1 and lower
          top-p: now tokens are removed, and the survivors keep their proportions. At the nearly settled
          place almost any setting leaves one candidate, which is the prediction above seen from the
          inside. The figure’s arithmetic was compared with the script’s at the defaults
          of <code>{data.defaults.sets[0].where}</code>: it
          counts {data.bench.positions.map(p => nextTokenDistribution(p.logits, p.seen, { ...data.defaults.sets[0], penalty: 1 }).candidates).join(', ')} candidates
          at the three places, and the script {data.bench.positions.map(p => p.check.candidates).join(', ')}.
          With a penalty of 1.2 the most probable token is the same in
          both at {data.bench.positions.filter(p => nextTokenDistribution(p.logits, p.seen, { ...data.defaults.sets[0], penalty: 1.2 }).top === p.check.with_penalty_1_2_top_token).length} of
          the {data.bench.positions.length} places.
        </p>
      )}

      <h2 id="penalty">The repetition penalty</h2>
      <p>
        Greedy and low-temperature replies repeat themselves. The fourth number attacks that directly: lower
        the score of every token that has already appeared. The idea is from the CTRL paper, which describes
        it as a new sampling scheme: “This penalized sampling works by discounting the scores of previously
        generated tokens”, and reports that “using a greedy sampling and θ≈1.2 yields a good balance
        between truthful generation and lack of repetition”<Cite id="keskar2019" />. In the paper the score
        of a token already generated is divided by <Tex>{'\\theta'}</Tex>.
      </p>
      <Code
        source={modelSource}
        file="model/model_minimind.py"
        show={[{ from: 'if repetition_penalty != 1.0:', lines: 3 }]}
        notes={[
          { at: 'if repetition_penalty != 1.0:', text: 'Off by default: generate() has 1.0, and no caller in the repository sets another value. The penalty is not guarded by do_sample, so it also changes greedy decoding.' },
          { at: 'seen = torch.unique(input_ids[i]); score = logits[i, seen];', text: 'seen is every distinct token id in the sequence so far, and the sequence starts with the prompt. A token counts once however often it occurred. A positive score is divided by the penalty and a negative one multiplied, so both move down.' },
        ]}
      />
      <p>
        Three things in these lines differ from the sentence quoted from the paper, and each has a
        consequence that can be measured.
      </p>
      <ul>
        <li>
          <b>The sign.</b> Dividing a negative score by 1.2 would raise it. The two-branch rule here avoids
          that, and it is the same rule as in the Hugging Face <code>transformers</code> library’s repetition
          penalty. It makes the penalty depend on where zero is. A softmax does not care: add the same
          constant to all scores and no probability changes. The penalty does care, because the constant
          decides which scores are positive.
          {data && <> At the positions of the reference replies, {pct(data.penalty.share_of_penalised_scores_that_are_positive)} of the scores the penalty would touch are positive.</>}
        </li>
        <li>
          <b>The prompt counts.</b> <code>input_ids</code> holds the whole conversation, so the words of the
          question are penalised in the answer. Asked about “the sky”, the model is pushed away from
          writing “sky”.
        </li>
        <li>
          <b>The end marker is in the prompt.</b> The chat template closes the user’s turn with the same
          end marker that closes a reply{data && data.penalty.end_marker_in_every_prompt ? ' (it is in every prompt of this experiment)' : ''}. From
          the first step, then, the penalty lowers the score of the token that ends the reply.
          {data && <> At {pct(data.penalty.share_of_steps_with_a_positive_end_marker_score)} of the steps measured that score is positive, so the penalty divides it.</>}
        </li>
      </ul>
      <Experiment<DecodingResult>
        command={RUN}
        result="decoding.json"
        what={<>Greedy decoding and the defaults of <code>generate()</code> at four penalties. Loss and repetition are measured on the {data?.sizes.prompts ?? ''} questions with long reference replies, as before. Whether a reply ends within {data?.stopping.cap ?? 128} tokens is measured on {data?.stopping.prompts ?? ''} other questions whose reference reply is short. “End marker spared” repeats the run with the end marker’s score scaled the other way before the penalty, which leaves that one score as the model gave it.</>}
      >
        {d => {
          const rows = d.penalty.rows;
          const g = rows.filter(r => r.mode === 'Greedy');
          const base = g[0], strongest = g[g.length - 1];
          const at12 = g.find(r => r.penalty === 1.2) ?? g[1];
          const sampled = rows.filter(r => r.mode !== 'Greedy');
          const replies = (mode: string) => d.stopping.rows.find(r => r.name.startsWith(mode))?.replies ?? d.stopping.prompts;
          /** How many more replies end when the end marker alone is spared, for one row. */
          const saved = (r: PenaltyRow) => Math.round(((r.ended_with_end_marker_spared ?? r.ended) - r.ended) * replies(r.mode));
          const stoppingLine = (r: PenaltyRow) => <>{pct(r.ended)} of replies end at a penalty of {r.penalty}, and {pct(r.ended_with_end_marker_spared ?? r.ended)} when the end marker is spared ({saved(r)} replies of {replies(r.mode)})</>;
          return (
            <>
              <div className="table-wrap">
                <table className="data data--heads">
                  <thead>
                    <tr><th>Mode</th><th>Penalty</th><th>Loss per token</th><th>Repeated 4-token sequences</th><th>Replies that end</th><th>with the end marker spared</th></tr>
                  </thead>
                  <tbody>
                    {rows.map(r => (
                      <tr key={`${r.mode}${r.penalty}`}>
                        <td>{short(r.mode)}</td><td>{r.penalty === 1 ? '1.0 (off)' : r.penalty}</td><td>{f2(r.loss)}</td><td>{pct(r.repeated_share, 1)}</td>
                        <td>{pct(r.ended)}</td><td>{r.ended_with_end_marker_spared === undefined ? '—' : pct(r.ended_with_end_marker_spared)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                The penalty does what it is for. In greedy mode the repeated share falls
                from {pct(base.repeated_share, 1)} to {pct(at12.repeated_share, 1)} at a penalty
                of {at12.penalty} ({gapPct(paired(at12.repeated_share_by_prompt, base.repeated_share_by_prompt))} over
                the questions). It is paid for in the model’s own currency: the loss on what it writes rises
                from {f2(base.loss)} to {f2(at12.loss)} at {at12.penalty} and to {f2(strongest.loss)} at {strongest.penalty},
                because the model is now kept from tokens it rates highly, the useful repeats included. A
                reply about Rayleigh scattering has to say “light” more than once.
              </p>
              <p>
                The sparing check agrees with <code>generate()</code> to
                within {d.penalty.sparing_check_max_error.toExponential(0)}, so the last column isolates the
                end marker’s share of the effect. At the strongest penalty the effect is large. In greedy
                mode {stoppingLine(strongest)}. With the defaults
                of <code>generate()</code>, {stoppingLine(sampled[sampled.length - 1])}. Most of the
                replies that fail to stop at that setting fail because the penalty holds the end marker
                down, and not because of what it does to the rest of the text. At the mildest penalty
                there is little to see: in greedy mode {stoppingLine(g[1])}, and with the
                defaults, {stoppingLine(sampled[1])}. A difference of a few replies is not established
                by this many.
              </p>
              <p>
                These {d.stopping.prompts} questions were picked because their reference reply is short, so
                the columns say whether a reply stops, and nothing about how long a reply ought to be.
              </p>
            </>
          );
        }}
      </Experiment>

      <h2 id="stopping">Stopping</h2>
      <p>
        A reply ends in one of two ways. The model draws the end marker, which is a token like any other
        with a score like any other, or the loop reaches <code>max_new_tokens</code> and the text is cut
        wherever it happens to be. Ending is therefore subject to everything above. A filter can remove the
        end marker from the candidates, a high temperature can draw it early by accident, and the penalty
        lowers it from the first step.
      </p>
      <Experiment<DecodingResult>
        command={RUN}
        result="decoding.json"
        what={<>The {data?.stopping.prompts ?? ''} questions that were picked for a short reference reply, no penalty, and a cap of {data?.stopping.cap ?? 128} tokens. Because of how the questions were picked, the table says whether a reply ends, and nothing about how long it should be.</>}
      >
        {d => (
          <>
            <div className="table-wrap">
              <table className="data data--long">
                <thead><tr><th>Way of choosing</th><th>Replies</th><th>End before the cap</th></tr></thead>
                <tbody>
                  {d.stopping.rows.map(r => <tr key={r.name}><td>{r.name}</td><td>{r.replies}</td><td>{pct(r.ended)}</td></tr>)}
                </tbody>
              </table>
            </div>
            <p>
              Between {pct(Math.min(...d.stopping.rows.map(r => r.ended)))} and {pct(Math.max(...d.stopping.rows.map(r => r.ended)))} of
              the replies stop by themselves, depending on the setting. The rest reach the cap and are cut
              wherever they are. As the repository ships, the cap is not what stops a
              reply: <code>generate()</code> allows {n(d.defaults.generate.max_new_tokens)} new tokens by default and so
              does <code>eval_llm.py</code>, whose help text for the option adds a warning, in Chinese, that
              the number is not the length of text the model can really handle. A reply that never draws
              the end marker would run on well past the 768 tokens that fine-tuning cuts its conversations
              to.
            </p>
          </>
        )}
      </Experiment>

      <h2 id="defaults">Three sets of defaults</h2>
      <p>
        One more thing the code shows that no formula would. This repository calls <code>generate()</code> from
        three places with three different sets of numbers:
      </p>
      {data ? (
        <div className="table-wrap">
          <table className="data data--text">
            <thead><tr><th>Where</th><th>Temperature</th><th>Top-k</th><th>Top-p</th><th>Repetition penalty</th></tr></thead>
            <tbody>
              {data.defaults.sets.map(s => <tr key={s.where}><td><code>{s.where}</code></td><td>{s.temperature}</td><td>{s.top_k}</td><td>{s.top_p}</td><td>{data.defaults.generate.repetition_penalty} (off)</td></tr>)}
            </tbody>
          </table>
        </div>
      ) : <NeedsResult command={RUN} />}
      <p>
        The first row is the function’s signature. The second is the command-line chat script, which
        passes its own temperature and top-p and inherits top-k. The third is the API server, which takes
        temperature and top-p from the request and falls back to its own defaults. The first table of this
        lesson has a row for each. The practical point is for lesson 14 and for any comparison between
        models: a reply is a property of the weights and the decoding settings together, and a
        comparison that does not fix the settings compares both at once.
      </p>

      <Deeper title="What about beam search?">
        <p>
          Beam search keeps several partial replies alive and extends the ones with the highest total
          probability, looking for the single most probable text. It is the standard for translation, where
          there is a right answer to find. For open-ended text it makes the problem of this lesson worse,
          not better: it is a stronger search for high probability, and “maximization-based decoding methods
          such as beam search lead to degeneration”<Cite id="holtzman2020" />. Fan and colleagues made the
          same choice for stories: “We find this sampling strategy substantially more effective than beam
          search”<Cite id="fan2018" />. This repository has no beam search. Its <code>generate()</code> is
          greedy or sampled, and nothing else.
        </p>
      </Deeper>

      <h2 id="check">Check yourself</h2>
      <Check question="generate() is called with temperature 0.5, top_k 50 and top_p 0.85. In which order are the three applied, and would the result differ if top-p ran before the temperature?">
        <p>
          Temperature first, then top-k, then top-p. The order matters for top-p, because it adds up
          probabilities and those depend on the temperature: at 0.5 the distribution is sharper, the running
          total passes 0.85 sooner, and fewer tokens are kept. Applied before the temperature, top-p would
          keep the larger group of the unsharpened distribution. Top-k keeps the same tokens either way,
          since dividing by a positive number does not change their order.
        </p>
      </Check>
      <Check question="Why does greedy decoding give the same reply every time, and sampling at temperature 0.01 almost always the same reply?">
        <p>
          Greedy takes the largest score, and the scores are a fixed function of the weights and the text
          so far. At temperature 0.01 every score is multiplied by 100 before the softmax, so a gap of 0.1
          between the two best tokens becomes a gap of 10 and the second has a chance of about one in
          twenty thousand. It is still sampling, and where two scores are nearly tied it can still go
          either way.
        </p>
      </Check>
      <Check question="A position has one token at 96% and the rest spread thinly. What do top-k 50 and top-p 0.85 each leave?">
        <p>
          Top-k leaves 50 candidates, of which 49 share the remaining few percent. Top-p leaves one, because
          the first token alone already passes 0.85. This is the case the fixed count handles badly and the
          probability threshold handles well.
        </p>
      </Check>
      <Check question="The repetition penalty is set to 1.2 and the user asks a question containing the word “temperature”. What happens to that word in the reply, and why?">
        <p>
          Its tokens are in <code>input_ids</code> from the start, so their scores are lowered at every
          step of the reply, exactly as if the model had already written them. The rule penalises whatever
          is in the sequence, and the sequence begins with the prompt. The same holds for the end marker
          that closes the user’s turn.
        </p>
      </Check>
      <Check question="Two people report different quality for the same released weights. Name three things in this lesson that could explain it without either being wrong.">
        <p>
          They may have used different entry points with different defaults (the function, the chat script
          and the server do not agree). One may have sampled and the other decoded greedily, for example by
          sending temperature 0 to the server. And with sampling, two runs differ by chance unless the
          random seed is fixed, so one reply each is not a comparison.
        </p>
      </Check>

      <Sources
        groups={[
          {
            title: 'Why not the most probable text',
            items: [
              { id: 'holtzman2020', why: 'The paper to read for this lesson. It shows that text people write is far less probable under a model than what maximisation finds, traces the failure of plain sampling to the tail, and proposes top-p. Its Table 1 is the model for the first table here.' },
            ],
          },
          {
            title: 'The four numbers',
            items: [
              { id: 'hinton2015', why: 'States the softmax with a temperature in one equation and one sentence. The paper is about distillation and returns in lesson 10.' },
              { id: 'fan2018', why: 'A well-known use of top-k sampling, with k = 10, and a plain statement of why neither beam search nor unrestricted sampling served for stories.' },
              { id: 'keskar2019', why: 'Section 4.1 introduces the repetition penalty as “penalized sampling” and recommends 1.2 with greedy decoding. Compare its one formula with the three lines in generate().' },
            ],
          },
        ]}
      />
    </>
  );
}
