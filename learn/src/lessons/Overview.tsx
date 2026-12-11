import type { CSSProperties, ReactNode } from 'react';
import { pickReferences } from '../references';
import { makeReferences } from '../theory';
import { lessonList } from './list';
import './overview.css';

const { Cite, Sources } = makeReferences(pickReferences([
  'vaswani2017', 'radford2018', 'hu2022', 'hinton2015', 'rafailov2023', 'schulman2017', 'shao2024', 'yao2023',
]));

/** The address of a lesson, by its number. */
const to = (lesson: number) => `#/${lessonList[lesson].slug}`;

/** One row of a figure: what it is and which lesson reads it, what it does, and what it holds or writes. */
function Step({ lesson, name, side, children }: { lesson?: number; name: string; side?: ReactNode; children: ReactNode }) {
  return (
    <li className="ov-step">
      <span className="ov-step__name">
        {lesson ? <a href={to(lesson)}>{name}</a> : name}
        {lesson && <span className="ov-step__lesson">Lesson {lesson}</span>}
      </span>
      <span>
        {children}
        {side && <span className="ov-step__side">{side}</span>}
      </span>
    </li>
  );
}

/** A count of parameters with its share of the model drawn as a bar. */
function Share({ millions, share }: { millions: string; share: number }) {
  return (
    <>
      <span className="ov-bar" aria-hidden="true" style={{ '--share': share } as CSSProperties}><span /></span>
      {millions} million parameters, {Math.round(share * 100)}%
    </>
  );
}

const writes = (file: string) => <>Writes <code>{file}</code></>;

export default function Overview() {
  return (
    <>
      <header className="head">
        <h1>Overview</h1>
        <div className="head__meta">
          <span>Covers <b>lessons 1 to 14</b></span>
          <span>Needs <b>no downloads, no GPU</b></span>
        </div>
      </header>
      <p className="lede">
        This course follows one small language model, 63.9 million parameters, from a text file to a chat
        model that calls tools. It reads the code in this repository that builds and trains the model, and
        runs that code again to see what each part does. This page walks the whole path once, quickly, so
        that every lesson has a place on it.
      </p>

      <h2 id="model">The model is one function</h2>
      <p>
        A language model is one function. A list of integers goes in, each standing for a piece of text
        called a token. For every position in the list, 6,400 scores come out, one for each token the
        model knows, saying how likely that token is to come next. Chat, tool calls and every training
        stage below are built around this one function, and lessons 1 to 6 read it from the first line to
        the last. Its design is the Transformer<Cite id="vaswani2017" />, in the decoder-only form the
        GPT models use.
      </p>
      <figure className="ov-fig">
        <ol className="ov-list">
          <Step lesson={1} name="Tokenizer" side="No parameters">
            Cuts the text into tokens and replaces each token by its number, an id from 0 to 6,399.
          </Step>
          <Step lesson={3} name="Embedding" side={<Share millions="4.9" share={0.077} />}>
            Looks up a row of 768 numbers for each id. From here to the last step, every position carries
            768 numbers.
          </Step>
          <li className="ov-group">
            <span className="ov-group__label">8 blocks, one after another, each with both steps</span>
            <ol className="ov-list">
              <Step lesson={4} name="Attention" side={<Share millions="14.2" share={0.221} />}>
                Each position reads what the positions before it hold. This is the only step in which
                positions exchange anything.
              </Step>
              <Step lesson={5} name="Feed-forward" side={<Share millions="44.8" share={0.701} />}>
                Each position works alone on what it has gathered.
              </Step>
            </ol>
          </li>
          <Step lesson={3} name="Output layer" side="No parameters of its own">
            Turns the 768 numbers at each position into 6,400 scores, one per token. It reuses the
            embedding table for this.
          </Step>
        </ol>
        <div className="ov-uses">
          <span className="ov-uses__label">Then one of two things is done with the scores</span>
          <p>
            <b>Training (<a href={to(2)}>lesson 2</a>)</b>
            The scores at each position are compared with the token that really came next. The mismatch,
            averaged over the positions, is one number: the loss.
          </p>
          <p>
            <b>Generating (<a href={to(6)}>lesson 6</a>)</b>
            One token is drawn from the scores at the last position and appended to the list, and the
            function runs again. A reply is this loop.
          </p>
        </div>
        <figcaption>
          One pass through the model at its default size. The parameter counts for attention and
          feed-forward are totals over the 8 blocks. The 14,592 parameters not shown (0.02%) belong to
          the normalisation steps, which lessons 3 and 4 cover.
        </figcaption>
      </figure>
      <p>
        Two things about this picture are worth holding on to. The model has no notion of a question, an
        answer or a tool: it only ever continues a list of tokens, and a conversation is a list written in
        a fixed format. And nothing in the code above knows any language. Everything the model can do is
        in the values of its 63.9 million parameters, which is why the rest of the course is about how
        those values are set.
      </p>

      <h2 id="stages">Training sets the parameters, one stage at a time</h2>
      <p>
        Training never changes the function’s code. A stage loads the parameters from a file, shows the
        model some data, measures how wrong its output is, moves the parameters a small step in the
        direction that makes it less wrong, and repeats. At the end it writes the parameters to a new
        file, and the next stage starts from that file. The first two stages are the recipe of the first
        GPT paper<Cite id="radford2018" />: learn the language from plain text, then learn the task.
      </p>
      <figure className="ov-fig">
        <ol className="ov-list">
          <Step name="Random numbers">
            Every parameter starts as a random number, and the scores say nothing yet.
          </Step>
          <Step lesson={7} name="Pretraining" side={writes('pretrain_768.pth')}>
            Reads plain text and learns to predict the next token of it. Afterwards the model continues
            any text it is given.
          </Step>
          <Step lesson={8} name="Fine-tuning" side={writes('full_sft_768.pth')}>
            Reads conversations and learns to predict the assistant’s side of them. Afterwards the model
            answers a question and stops. This file is the chat model.
          </Step>
          <li className="ov-group">
            <span className="ov-group__label">Five stages that each start again from the chat model</span>
            <ul className="ov-list">
              <Step lesson={9} name="LoRA" side={writes('lora_medical_768.pth')}>
                Leaves the chat model’s parameters alone and trains a small add-on beside them, here on
                medical questions.
              </Step>
              <Step lesson={10} name="Distillation" side={writes('full_dist_768.pth')}>
                Trains on the conversations again, with a second model’s predictions as an extra target.
              </Step>
              <Step lesson={11} name="DPO" side={writes('dpo_768.pth')}>
                Trains on pairs of replies to the same question, one marked as the better.
              </Step>
              <Step lesson={12} name="PPO and GRPO" side={<>Write <code>ppo_actor_768.pth</code> and <code>grpo_768.pth</code></>}>
                The model writes replies itself, and a second model gives each reply a score.
              </Step>
              <Step lesson={13} name="Agentic RL" side={writes('agent_768.pth')}>
                The model writes replies that may ask for a program to be run, and the whole exchange
                gets one score.
              </Step>
            </ul>
          </li>
        </ol>
        <figcaption>
          The stages in the order the course takes them, with the file each trainer writes by default.
          The five at the bottom do not build on one another.
        </figcaption>
      </figure>
      <p>
        <a href={to(14)}>Lesson 14</a> trains nothing. It asks how good the finished model is, measures
        how far a benchmark score moves when nothing in the model changes, and reads the small server
        that lets another program talk to the model.
      </p>

      <h2 id="signal">What each stage is told</h2>
      <p>
        The stages share the model, and most of them share the loop. What sets them apart is the data and,
        above all, how much the data says about what the right output was.
      </p>
      <div className="table-wrap">
        <table className="data data--text ov-table">
          <thead>
            <tr><th>Stage</th><th>Default data file</th><th>What the model is told</th><th>Default learning rate</th></tr>
          </thead>
          <tbody>
            <tr>
              <td>Pretraining</td>
              <td><code>pretrain_t2t_mini.jsonl</code><br />1,270,238 lines of plain text</td>
              <td>The right next token, at every position</td>
              <td>5e-4</td>
            </tr>
            <tr>
              <td>Fine-tuning</td>
              <td><code>sft_t2t_mini.jsonl</code><br />905,718 conversations</td>
              <td>The right next token, in the assistant’s turns only</td>
              <td>1e-5</td>
            </tr>
            <tr>
              <td>LoRA<Cite id="hu2022" /></td>
              <td><code>lora_medical.jsonl</code><br />25,276 conversations</td>
              <td>The same as fine-tuning</td>
              <td>1e-4, on the add-on only</td>
            </tr>
            <tr>
              <td>Distillation<Cite id="hinton2015" /></td>
              <td><code>sft_t2t_mini.jsonl</code><br />the fine-tuning file again</td>
              <td>The right next token, and beside it the score a teacher model gives to every token</td>
              <td>5e-6</td>
            </tr>
            <tr>
              <td>DPO<Cite id="rafailov2023" /></td>
              <td><code>dpo.jsonl</code><br />17,166 pairs of replies</td>
              <td>Which of two whole replies is the better one</td>
              <td>4e-8</td>
            </tr>
            <tr>
              <td>PPO<Cite id="schulman2017" /> and GRPO<Cite id="shao2024" /></td>
              <td><code>rlaif.jsonl</code><br />19,502 lines</td>
              <td>One score for each reply the model wrote</td>
              <td>3e-7</td>
            </tr>
            <tr>
              <td>Agentic RL<Cite id="yao2023" /></td>
              <td><code>agent_rl.jsonl</code><br />39,988 lines</td>
              <td>One score for a whole exchange, tool calls included</td>
              <td>3e-7</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        Read the third column from top to bottom and the information thins out. Pretraining is told the
        right answer at every token. Fine-tuning is told it for part of the text. DPO is told one thing
        about two replies of any length, and the last two stages get a single number for everything the
        model wrote. Lessons 7 to 10 train against a right answer at each position, and lessons 11 to 13
        train without one. The lesson list is divided at the same place: Training above it, Alignment and
        serving below.
      </p>
      <p>
        The fourth column tells the same story from the other side. Pretraining moves parameters that
        hold nothing yet and uses the largest learning rate. Every later stage that changes the model’s
        own parameters uses one between 50 and 12,500 times smaller, so as not to undo what the model
        already does. Lessons 11 and 12 measure what steps that small change.
      </p>

      <h2 id="runs">What was run, and what it cost</h2>
      <p>
        Two kinds of parameter files appear in the lessons, and every result says which kind it came from.
        The repository’s author publishes files written by these stages; they are the released weights.
        The others were trained on this machine for the course, with the repository’s own trainers.
        Lessons 9 to 13 work from the released chat model, not from the file lesson 8 wrote.
      </p>
      <div className="table-wrap">
        <table className="data data--text ov-table">
          <thead>
            <tr><th>Lessons</th><th>What they run</th><th>Downloads first needed here</th><th>GPU time of the training runs</th></tr>
          </thead>
          <tbody>
            <tr>
              <td>1</td>
              <td>The tokenizer</td>
              <td>None</td>
              <td>None</td>
            </tr>
            <tr>
              <td>2 to 6</td>
              <td>Measurements on the released weights</td>
              <td>The released weights, 1.37&nbsp;GB<br />The pretraining file, 1.24&nbsp;GB<br />The fine-tuning file, 1.74&nbsp;GB</td>
              <td>None</td>
            </tr>
            <tr>
              <td>7</td>
              <td>1 pretraining run from random numbers, one pass over the file</td>
              <td>None</td>
              <td>2.3 hours</td>
            </tr>
            <tr>
              <td>8</td>
              <td>1 fine-tuning run from lesson 7’s file, one pass over the file</td>
              <td>None</td>
              <td>8.7 hours</td>
            </tr>
            <tr>
              <td>9</td>
              <td>8 training runs</td>
              <td><code>lora_medical.jsonl</code> and <code>lora_identity.jsonl</code><br />0.03&nbsp;GB together</td>
              <td>1.7 hours</td>
            </tr>
            <tr>
              <td>10</td>
              <td>7 training runs</td>
              <td>None</td>
              <td>3.4 hours</td>
            </tr>
            <tr>
              <td>11</td>
              <td>5 training runs</td>
              <td><code>dpo.jsonl</code><br />0.05&nbsp;GB</td>
              <td>1.9 hours</td>
            </tr>
            <tr>
              <td>12</td>
              <td>7 training runs</td>
              <td><code>rlaif.jsonl</code><br />0.02&nbsp;GB<br />The model that gives the scores, 3.40&nbsp;GB</td>
              <td>5.3 hours</td>
            </tr>
            <tr>
              <td>13</td>
              <td>1 training run</td>
              <td><code>agent_rl.jsonl</code><br />0.08&nbsp;GB</td>
              <td>3.7 hours</td>
            </tr>
            <tr>
              <td>14</td>
              <td>Measurements on the released chat model</td>
              <td>None</td>
              <td>None</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        In all, about 27 hours of GPU time and about 8 GB of downloads. The GPU is one RTX 4500 Ada with
        24 GB of memory, and the hours are time on the clock. Other programs shared the card during the
        two long runs and the fine-tuning run was interrupted twice, so those two figures are longer than
        the card needs. Both trainers make two passes over their file by default; the runs here made one.
      </p>
      <p>
        None of it has to be repeated to read the course. The measurements of every lesson are saved with
        the pages, so each lesson shows its numbers without a download or a GPU. A lesson’s script writes
        those measurements, and running it again replaces them with your own.
      </p>

      <h2 id="lessons">How a lesson is built</h2>
      <p>
        Every lesson takes one part of the repository and does three things with it. It reads the code,
        shown as it stands in the file, with a note on each line that matters. Before the main results it
        asks for a prediction. Then it shows what a script measured, and the script is in{' '}
        <code>learn/lab/</code> to be run again:
      </p>
      <pre className="command"><code>uv run --python .venv python learn/lab/tokenizer.py</code></pre>
      <p>
        The model was trained mostly on Chinese text, so it writes Chinese; wherever a page shows its
        output, an English reading stands beside it. Bracketed numbers point to the papers a claim rests
        on, listed at the end of each lesson. The course is a personal study of a fork
        of <code>jingyaogong/minimind</code> and is not that project’s own tutorial.
      </p>

      <h2 id="sources">Sources</h2>
      <p>The bracketed numbers above point here. Each lesson has its own, longer list.</p>
      <Sources
        groups={[
          {
            title: 'The model and the first two stages',
            items: [
              { id: 'vaswani2017', why: 'The Transformer. Lessons 3 to 5 read this repository’s version of its parts.' },
              { id: 'radford2018', why: 'The first GPT paper: pretrain on plain text by next-token prediction, then train further on the task. Lessons 7 and 8 follow it.' },
            ],
          },
          {
            title: 'The stages that start from the chat model',
            items: [
              { id: 'hu2022', why: 'LoRA, the method of lesson 9.' },
              { id: 'hinton2015', why: 'Distillation, the method of lesson 10.' },
              { id: 'rafailov2023', why: 'DPO, the method of lesson 11.' },
              { id: 'schulman2017', why: 'PPO, one of the two trainers of lesson 12.' },
              { id: 'shao2024', why: 'Introduces GRPO, the other trainer of lesson 12.' },
              { id: 'yao2023', why: 'Reasoning, acting and observing in one growing context, the shape of the exchange lesson 13 trains on.' },
            ],
          },
        ]}
      />
    </>
  );
}
