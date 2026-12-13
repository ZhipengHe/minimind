import { pickReferences } from '../references';
import { makeReferences } from '../theory';
import { Costs, ModelMap, Rates, Signals, TrainingPath, to } from './OverviewFigures';
import { course, courseAt, downloadAt, downloads, minimind, minimindAt, short } from '../versions';
import './overview.css';

const { Cite, Sources } = makeReferences(pickReferences([
  'vaswani2017', 'radford2018', 'hu2022', 'hinton2015', 'rafailov2023', 'schulman2017', 'shao2024', 'yao2023',
]));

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
        This is a course on how a language model is built and trained, taught from working code. The
        code is MiniMind, an open-source project that builds a small language model and trains it from
        scratch. The course reads that code one part at a time and runs it again to see what each part
        does.
      </p>

      <h2 id="minimind">MiniMind, and what this course does with it</h2>
      <p>
        <a href={minimind.repository} target="_blank" rel="noreferrer">MiniMind</a> is a repository on
        GitHub, written by jingyaogong. It holds everything it takes to make a chat model: a tokenizer,
        the model, a trainer for every stage of training, and a small server for talking to the result.
        The model and every training loop are written out in PyTorch; the <code>transformers</code> library
        supplies the tokenizer and the base class the model is saved and loaded through. Its author also publishes the training data and the trained model. The model is small on
        purpose, 63.9 million parameters, so that one GPU can train it and its code is short enough to
        read in full.
      </p>
      <p>
        This course is one reader’s study of that code. It is not MiniMind’s own tutorial. It follows
        the one model from a text file to a chat model that calls tools: lessons 1 to 6 read how the
        model turns text into the next token, lessons 7 to 13 run the training stages one by one, and
        lesson 14 measures the result and serves it. It assumes you can read Python and know how a
        neural network is trained by gradient descent. It assumes nothing about language models.
      </p>
      <p>
        Two repositories on GitHub are named on these pages. MiniMind’s
        is <a href={minimind.repository} target="_blank" rel="noreferrer">{minimind.name}</a>, and
        wherever a lesson says “the repository” or “this repository”, it means MiniMind’s code. The
        course’s own pages, scripts and measurements are kept in a copy of that repository,{' '}
        <a href={courseAt()} target="_blank" rel="noreferrer">{course.name}</a>, in its
        folder <code>learn/</code>. The rest of this page walks the whole path once, so that every
        lesson has a place on it.
      </p>

      <h2 id="model">The model is one function</h2>
      <p>
        A language model is one function. A list of integers goes in, each standing for a piece of text
        called a token. For every position in the list, 6,400 scores come out, one for each token the
        model knows, saying how likely that token is to come next. Chat, tool calls and every training
        stage below are built around this one function, and lessons 1 to 6 follow it from the text going
        in to the token coming out. Its design is the Transformer<Cite id="vaswani2017" />, in the
        decoder-only form the GPT models use, where each position sees only itself and what came before it.
      </p>
      <ModelMap />
      <p>
        The model has no notion of a question, an answer or a tool: it only ever continues a list of
        tokens, and a conversation is a list written in a fixed format. And no part of the drawing knows
        any language. Everything the model can do is in the values of its 63.9 million parameters, which
        is why the rest of the course is about how those values are set.
      </p>

      <h2 id="stages">Training sets the parameters, one stage at a time</h2>
      <p>
        Training never changes the function’s code. A stage shows the model some data, measures how wrong
        its output is, moves parameters a small step in the direction that makes it less wrong, and
        repeats. At the end it writes the parameters to a file, and every stage after the first starts
        from a file an earlier stage wrote. The first two stages are the recipe of the first GPT
        paper<Cite id="radford2018" />: learn the language from plain text, then learn the task.
      </p>
      <TrainingPath />
      <p>
        The five later stages are separate ends, not a chain. Each has a paper behind it: LoRA, low-rank
        adaptation<Cite id="hu2022" />; distillation<Cite id="hinton2015" />; DPO, direct preference
        optimisation<Cite id="rafailov2023" />; PPO, proximal policy
        optimisation<Cite id="schulman2017" />, and GRPO, group relative policy
        optimisation<Cite id="shao2024" />, two methods of reinforcement learning (RL); and the loop of
        replies and tool calls that lesson 13 trains with a reward<Cite id="yao2023" />.{' '}
        <a href={to(14)}>Lesson 14</a> trains nothing. It asks how good the released chat model is,
        measures how far a benchmark result moves when nothing in the model changes, and reads the small
        server that lets another program talk to the model.
      </p>

      <h2 id="signal">What each stage is told</h2>
      <p>
        The stages share the model, and most of them share the same training steps. What sets them apart
        is the data and, above all, how much the stage is told about what the right output was.
      </p>
      <Signals />
      <p>
        The figure splits the stages in two. In the first four the model is told the right answer at
        every token it is graded on, and distillation adds a teacher’s probabilities to that. In the last
        three it is told far less: DPO gives one judgment about two replies of any length, and the two
        reward stages give a single number for everything the model wrote. So lessons 7 to 10 train
        against a right answer at each position they count, and lessons 11 to 13 train without one. The
        lesson list is divided at the same place: Training above it, Alignment and serving below.
      </p>
      <Rates />
      <p>
        The learning rate sets how far one step may move the parameters. Pretraining starts from
        parameters that hold nothing yet and uses the largest rate. LoRA’s is nearly as large, because
        the add-on it trains is new as well. Every stage that changes parameters an earlier stage has
        trained uses a rate between 50 and 12,500 times smaller than pretraining’s. DPO’s is the
        smallest, and its trainer’s help text gives the reason: to avoid forgetting. Lessons 11 and 12
        measure what steps that small change.
      </p>

      <h2 id="runs">What was run, and what it cost</h2>
      <p>
        Two kinds of parameter files appear in the lessons, and every result says which kind it came from.
        MiniMind’s author publishes files written by these stages; they are the released weights.
        The others were trained for the course, on the one GPU named below, with MiniMind’s trainers.
        Lessons 1 to 6 and lesson 14 train nothing and need no GPU. Lessons 7 and 8
        train the model from random numbers. Lessons 9 to 13 take the released chat model as their
        starting point or, for the small models trained in lesson 10, as their teacher, and none of them
        uses the file lesson 8 wrote.
      </p>
      <Costs />
      <p>
        The GPU is one RTX 4500 Ada with 24 GB of memory, and the hours are time on the clock. These are
        not the hours of a full default run of every trainer. The pretraining run and the fine-tuning run
        each made one pass over their file, where the trainers make two by default. The fine-tuning run
        shared the card with other programs and was interrupted twice, so its 8.7 hours is more than the
        card needs. The runs of lessons 10, 12 and 13 are much shorter than a default run: lesson 10
        reads 96,000 of the 905,718 conversations once, where the default is six passes over all of them,
        and lessons 12 and 13 each train on 400 conversations of their file. Each lesson says what it
        cut. Lesson 14 also fetches two benchmark test sets, which the downloads above do not count.
      </p>
      <p>
        None of it has to be repeated to read the course. The measurements of every lesson are saved with
        the pages, so each lesson shows its numbers without a download or a GPU. A lesson’s script writes
        those measurements, and running it again replaces them with your own.
      </p>

      <h2 id="lessons">How a lesson is built</h2>
      <p>
        Every lesson takes one part of MiniMind’s code and does three things with it. It reads the code,
        shown as it stands in the file, with a note on each line that matters. Before the main results it
        asks for a prediction. Then it shows what a script measured, and the script is in{' '}
        <code>learn/lab/</code> to be run again:
      </p>
      <pre className="command"><code>uv run --python .venv python learn/lab/tokenizer.py</code></pre>
      <p>
        The header of each lesson says what its script needs. Where a file is missing, the script leaves
        out the measurements that depend on it: lesson 1’s script counts tokens in the pretraining file
        only when that file has been downloaded, and lesson 2’s scores the model that lesson 7 trains only
        once that model exists.
      </p>
      <p>
        The lessons are meant to be read in order: each starts where the one before stopped. The model
        was trained mostly on Chinese text, so it writes Chinese; wherever a page shows its output, an
        English reading stands beside it.
      </p>

      <h2 id="versions">What the course reads, and at which version</h2>
      <p>
        The course is the folder <code>learn/</code> on the branch <code>{course.branch}</code> of{' '}
        <a href={courseAt()} target="_blank" rel="noreferrer">{course.name}</a> on GitHub, the course’s
        copy of MiniMind’s repository. The pages are
        in <a href={courseAt('learn/src/lessons')} target="_blank" rel="noreferrer">learn/src/lessons</a>,
        the scripts in <a href={courseAt('learn/lab')} target="_blank" rel="noreferrer">learn/lab</a>, and
        the measurements the scripts wrote
        in <a href={courseAt('learn/public/results')} target="_blank" rel="noreferrer">learn/public/results</a>.
      </p>
      <p>
        The code, the data and the weights come from elsewhere, and each has one fixed version here.
        MiniMind’s code is on GitHub, and the first row of the table names its commit, which was made
        on {minimind.date}. Every excerpt in the lessons shows a file as it stands at that commit, and
        the file name above an excerpt opens that file there. The other rows are downloads from Hugging
        Face, each at the revision the course fetched.
      </p>
      <div className="table-wrap">
        <table className="data data--text ov-versions">
          <thead>
            <tr><th>What</th><th>Repository</th><th>Version</th></tr>
          </thead>
          <tbody>
            <tr>
              <td>MiniMind’s code: the model, the trainers and the scripts the lessons read</td>
              <td><a href={minimindAt()} target="_blank" rel="noreferrer">{minimind.name}</a></td>
              <td className="ov-version">commit <code>{short(minimind.commit)}</code></td>
            </tr>
            {downloads.map(d => (
              <tr key={d.name}>
                <td>{d.what}</td>
                <td><a href={downloadAt(d)} target="_blank" rel="noreferrer">{d.name}</a></td>
                <td className="ov-version">revision <code>{short(d.revision)}</code></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2 id="sources">Sources</h2>
      <p>The bracketed numbers above point here. Each lesson has its own, longer list.</p>
      <Sources
        groups={[
          {
            title: 'The model and the first two stages',
            items: [
              { id: 'vaswani2017', why: 'The Transformer. Lessons 3 to 5 read MiniMind’s version of its parts.' },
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
