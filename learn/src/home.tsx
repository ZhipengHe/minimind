import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';
import './home.css';
import { lessonList, readDone } from './lessons/list';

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
              </section>
            );
          })}
        </nav>

        <section className="home__setup" aria-labelledby="setup">
          <h2 id="setup">Before you start</h2>
          <dl>
            <div>
              <dt>Downloads</dt>
              <dd>None for lesson 1. From lesson 2 you need the two training files, 1.2 GB and 1.7 GB, and the released weights. Later lessons add five small data files, under 0.1 GB each, and lessons 12 and 13 a 3.4 GB reward model.</dd>
            </div>
            <div>
              <dt>GPU and time</dt>
              <dd>One GPU is enough, and lesson 1 needs none. The repository estimates 1.2 hours of pretraining and 1.1 hours of fine-tuning on an RTX 3090. On this setup&rsquo;s RTX 4500 Ada, pretraining took 2.3 hours. Fine-tuning took 8.7 hours, with other jobs running on the same GPU.</dd>
            </div>
            <div>
              <dt>Left out</dt>
              <dd>Multi-GPU training, collecting and cleaning data, and serving at scale. The training data is mostly Chinese, so each text comes with English beside it.</dd>
            </div>
            <div>
              <dt>Source</dt>
              <dd>A personal study workbook on a fork of <a href="https://github.com/jingyaogong/minimind">jingyaogong/minimind</a> (<a href="https://github.com/jingyaogong/minimind/blob/master/LICENSE">Apache 2.0</a>), not the official tutorial. Its README lists every dataset and released model.</dd>
            </div>
          </dl>
        </section>
      </main>
    </>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Home />
  </StrictMode>,
);
