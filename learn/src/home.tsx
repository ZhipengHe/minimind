import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';
import './home.css';
import { lessonList, readDone, type LessonEntry } from './lessons/list';

// What each group of lessons asks for before its experiments can run. The sizes are those of the
// files on disk, and the hours are the recorded lengths of this machine's own training runs
// (out/runs/<name>/run.json), added up per lesson.
const needs: Record<LessonEntry['group'], { download: string; gpuTime: string }> = {
  'The model': {
    download: 'From lesson 2, two training files (1.2 GB and 1.7 GB) and the released weights.',
    gpuTime: 'None.',
  },
  Training: {
    download: 'Two small data files for lesson 9.',
    gpuTime: 'About 16 hours on this machine’s RTX 4500 Ada: pretraining 2.3 h, fine-tuning 8.7 h, LoRA 1.7 h, distillation 3.4 h. Fine-tuning shared the GPU with other jobs.',
  },
  'Alignment and serving': {
    download: 'A 3.4 GB reward model for lessons 12 and 13, and one small data file for each of lessons 11 to 13.',
    gpuTime: 'About 11 hours: DPO 1.9 h, PPO and GRPO 5.3 h, tool use 3.7 h. Lesson 14 runs on the CPU.',
  },
};

function Home() {
  const [done, setDone] = useState(readDone);

  // The back button restores this page as it was left, so the done marks are read again when it shows.
  useEffect(() => {
    const refresh = () => setDone(readDone());
    window.addEventListener('pageshow', refresh);
    return () => window.removeEventListener('pageshow', refresh);
  }, []);

  // The button opens the first lesson not marked done, or lesson 1 when none or all are.
  const next = lessonList.findIndex(l => !done.has(l.slug));
  const started = done.size > 0 && next !== -1;
  const target = lessonList[Math.max(0, next)];
  const groups = [...new Set(lessonList.map(l => l.group))];

  return (
    <>
      <header className="bar">
        <span className="bar__logo">
          <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="2" y="2.5" width="20" height="5.5" rx="2.75" /><rect x="2" y="9.25" width="14" height="5.5" rx="2.75" /><rect x="2" y="16" width="8" height="5.5" rx="2.75" /></svg>
          MiniMind Workbook
        </span>
        <span className="bar__spacer" />
        <span className="bar__progress">{done.size} of {lessonList.length} lessons done</span>
      </header>
      <main className="home">
        <div className="home__head">
          <div>
            <h1>LLM training course for ML researchers</h1>
            <p className="home__lead">Fourteen lessons take one 64M-parameter model from its tokenizer to reinforcement learning. You read each part of the code, then run it.</p>
          </div>
          <a className="btn" href={`lessons/#/${target.slug}`}>{started ? `Continue lesson ${next + 1}` : 'Start lesson'}</a>
        </div>

        <nav className="home__lessons" aria-label="Lessons">
          {groups.map(group => {
            const entries = lessonList.filter(l => l.group === group);
            return (
              <section key={group}>
                <h2>{group}</h2>
                <ol start={lessonList.indexOf(entries[0]) + 1}>
                  {entries.map(l => (
                    <li key={l.slug}>
                      <a className="home__lesson" href={`lessons/#/${l.slug}`}>
                        <span className="home__num">{String(lessonList.indexOf(l) + 1).padStart(2, '0')}</span>
                        <span className="home__title">{l.title}</span>
                        {done.has(l.slug) && <span className="home__done">Done</span>}
                        <span className="home__covers">{l.covers}</span>
                      </a>
                    </li>
                  ))}
                </ol>
                <dl className="home__needs">
                  <div><dt>Download</dt><dd>{needs[group].download}</dd></div>
                  <div><dt>GPU time</dt><dd>{needs[group].gpuTime}</dd></div>
                </dl>
              </section>
            );
          })}
        </nav>

        <p className="home__source">A personal study workbook on a fork of <a href="https://github.com/jingyaogong/minimind">jingyaogong/minimind</a> (<a href="https://github.com/jingyaogong/minimind/blob/master/LICENSE">Apache 2.0</a>), not the official tutorial.</p>
      </main>
    </>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Home />
  </StrictMode>,
);
