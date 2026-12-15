import { StrictMode, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import 'katex/dist/katex.min.css';
import './styles.css';
import Changes from './ChangesPage';
import { lessons } from './lessons';
import { readDone } from './lessons/list';
import { author, courseAt, licences, minimind, minimindAt } from './versions';

const slugFromHash = () => window.location.hash.replace(/^#\/?/, '').split('#')[0] || lessons[0].slug;
/** The heading a link names after its page, as in #/attention#cache. */
const sectionFromHash = () => document.getElementById(window.location.hash.replace(/^#\/?/, '').split('#')[1] ?? '');

function App() {
  const [slug, setSlug] = useState(slugFromHash);
  const [done, setDone] = useState(readDone);
  const [menu, setMenu] = useState(false);
  const [headings, setHeadings] = useState<{ id: string; text: string }[]>([]);
  const [active, setActive] = useState('');
  const shown = useRef(slug);

  useEffect(() => {
    // A link to a section of the page being read moves to that section. Any other link opens its
    // page at the top, and the page finds its own section once it is drawn.
    const onHash = () => {
      const next = slugFromHash(), section = next === shown.current ? sectionFromHash() : null;
      setSlug(next);
      setMenu(false);
      if (section) section.scrollIntoView();
      else window.scrollTo(0, 0);
    };
    const onProgress = () => setDone(readDone());
    window.addEventListener('hashchange', onHash);
    window.addEventListener('workbook-progress', onProgress);
    return () => { window.removeEventListener('hashchange', onHash); window.removeEventListener('workbook-progress', onProgress); };
  }, []);

  // The overview is first in the list and is not counted, so a lesson's place in the list is its number.
  const index = Math.max(0, lessons.findIndex(l => l.slug === slug));
  const lesson = lessons[index];
  // The list of changes is a page of the site but not a lesson: it has no number and no place in the list.
  const onChanges = slug === 'changes';
  const Page = onChanges ? Changes : lesson.page;
  const count = lessons.length - 1;

  // The rail on the right lists the lesson's own h2 headings and marks the section being read:
  // the last heading that has passed under the bar, none above the first one, and the last one
  // at the end of the page, where a short closing section can never reach the bar.
  useEffect(() => {
    document.title = `${onChanges ? 'Changes' : `${index === 0 ? '' : `${index}. `}${lesson.title}`}: MiniMind Workbook`;
    const found = [...document.querySelectorAll<HTMLElement>('.article h2[id]')];
    setHeadings(found.map(h => ({ id: h.id, text: h.textContent ?? '' })));
    // A link that names a section opens there. Results arrive after the first drawing and lengthen
    // the page above the section, so it is found again until the reader moves or a few seconds pass.
    shown.current = slug;
    const section = sectionFromHash(), article = document.querySelector('.article');
    const settle = new ResizeObserver(() => section?.scrollIntoView());
    const release = () => settle.disconnect();
    const moves = ['wheel', 'touchstart', 'keydown', 'pointerdown'] as const;
    let settled = 0;
    if (section && article) {
      section.scrollIntoView();
      settle.observe(article);
      for (const move of moves) window.addEventListener(move, release, { once: true, passive: true });
      settled = window.setTimeout(release, 4000);
    }
    const line = (parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 88) + 8;
    let frame = 0;
    const mark = () => {
      frame = 0;
      let current = '';
      for (const h of found) if (h.getBoundingClientRect().top <= line) current = h.id;
      const atEnd = window.scrollY > 0 && window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
      if (atEnd && found.length > 0) current = found[found.length - 1].id;
      setActive(current);
    };
    const onMove = () => { if (frame === 0) frame = requestAnimationFrame(mark); };
    mark();
    window.addEventListener('scroll', onMove, { passive: true });
    window.addEventListener('resize', onMove);
    return () => {
      cancelAnimationFrame(frame); window.removeEventListener('scroll', onMove); window.removeEventListener('resize', onMove);
      release(); window.clearTimeout(settled);
      for (const move of moves) window.removeEventListener(move, release);
    };
  }, [slug]);

  const previous = index > 0 ? lessons[index - 1] : null;
  const following = index < lessons.length - 1 ? lessons[index + 1] : null;
  const toggleDone = () => {
    const next = new Set(done);
    if (!next.delete(lesson.slug)) next.add(lesson.slug);
    setDone(next);
    try {
      localStorage.setItem(`done:${lesson.slug}`, JSON.stringify(next.has(lesson.slug)));
    } catch {
      /* storage unavailable: the mark lasts until the page is closed */
    }
  };

  const groups = [...new Set(lessons.map(l => l.group))];
  return (
    <>
      <header className="bar">
        <a className="bar__logo" href={`#/${lessons[0].slug}`}>
          <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="2" y="2.5" width="20" height="5.5" rx="2.75" /><rect x="2" y="9.25" width="14" height="5.5" rx="2.75" /><rect x="2" y="16" width="8" height="5.5" rx="2.75" /></svg>
          MiniMind Workbook
        </a>
        <span className="bar__crumb">{onChanges ? 'Changes' : index === 0 ? lesson.title : `Lesson ${index} of ${count}: ${lesson.title}`}</span>
        <span className="bar__spacer" />
        <span className="bar__progress">{done.size} of {count} lessons done</span>
        <a className="bar__repo" href={courseAt('learn')} target="_blank" rel="noreferrer" aria-label="The source of this course on GitHub">
          <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" /></svg>
          <span>Course source</span>
        </a>
        <button className="bar__menu" type="button" aria-expanded={menu} aria-controls="lesson-list" onClick={() => setMenu(!menu)}>
          Lessons
        </button>
      </header>
      <div className="shell">
        <nav className="side" id="lesson-list" aria-label="Lessons" data-open={menu}>
          {groups.map(group => (
            <div key={group}>
              {group !== lessons[0].group && <div className="side__group">{group}</div>}
              {lessons.filter(l => l.group === group).map(l => {
                const n = lessons.indexOf(l);
                const inner = (
                  <>
                    <span className="side__num">{String(n).padStart(2, '0')}</span>
                    <span>{l.title}</span>
                    <span className={`side__state${done.has(l.slug) ? ' side__state--done' : ''}`}>
                      {done.has(l.slug) ? 'Done' : l.page ? '' : 'Not written'}
                    </span>
                  </>
                );
                return l.page ? (
                  <a className="side__item" key={l.slug} href={`#/${l.slug}`} aria-current={l.slug === slug ? 'page' : undefined}>{inner}</a>
                ) : (
                  <div className="side__item side__item--soon" key={l.slug}>{inner}</div>
                );
              })}
            </div>
          ))}
        </nav>
        <main className="main">
          <article className="article">
            {Page ? <Page /> : (
              <>
                <div className="head"><h1>{lesson.title}</h1></div>
                <p className="lede">This lesson is not written yet. It will read <code>{lesson.reads}</code>.</p>
                <p><a className="btn" href={`#/${lessons[1].slug}`}>Open lesson 1</a></p>
              </>
            )}
            {Page && !onChanges && (
              <footer className="done-row">
                {index > 0 && (
                  <button className="btn" type="button" aria-pressed={done.has(lesson.slug)} onClick={toggleDone}>
                    {done.has(lesson.slug) ? `Lesson ${index} is marked done` : `Mark lesson ${index} as done`}
                  </button>
                )}
                <nav className="done-row__nav" aria-label="Neighbouring lessons">
                  {previous && <a href={`#/${previous.slug}`}>{index === 1 ? 'Back to the overview' : `Back to lesson ${index - 1}: ${previous.title}`}</a>}
                  {following && (following.page
                    ? <a href={`#/${following.slug}`}>On to lesson {index + 1}: {following.title}</a>
                    : <span className="empty">Lesson {index + 1}, {following.title}, is not written yet.</span>)}
                </nav>
              </footer>
            )}
          </article>
          <aside className="toc" aria-label="On this page">
            {headings.length > 0 && <div className="toc__title">On this page</div>}
            {headings.map(h => (
              <a
                key={h.id}
                href={`#/${slug}#${h.id}`}
                aria-current={active === h.id ? 'true' : undefined}
                onClick={e => { e.preventDefault(); document.getElementById(h.id)?.scrollIntoView(); }}
              >
                {h.text}
              </a>
            ))}
          </aside>
        </main>
      </div>
      <footer className="colophon">
        <div className="colophon__about">
          <a className="bar__logo" href={`#/${lessons[0].slug}`}>
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="2" y="2.5" width="20" height="5.5" rx="2.75" /><rect x="2" y="9.25" width="14" height="5.5" rx="2.75" /><rect x="2" y="16" width="8" height="5.5" rx="2.75" /></svg>
            MiniMind Workbook
          </a>
          <p>A course on how a small language model is built and trained, read from the code of MiniMind.</p>
        </div>
        <div>
          <h2>Built on MiniMind</h2>
          <p>
            The model, the training code, the data and the released weights are the work of jingyaogong and
            the contributors of MiniMind. This course studies their code and is not MiniMind’s own tutorial.
          </p>
          <ul>
            <li><a href={minimind.repository} target="_blank" rel="noreferrer">MiniMind on GitHub</a></li>
            <li><a href={minimindAt()} target="_blank" rel="noreferrer">The code as the lessons read it, {minimind.date}</a></li>
          </ul>
        </div>
        <div>
          <h2>This course</h2>
          <ul>
            <li><a href={courseAt('learn')} target="_blank" rel="noreferrer">Source on GitHub</a></li>
            <li><a href="#/changes">Changes</a></li>
            <li><a href={licences.code.link} target="_blank" rel="noreferrer">Licence</a></li>
            <li><a href={author.home} target="_blank" rel="noreferrer">{author.name}, the author</a></li>
          </ul>
        </div>
        <p className="colophon__terms">
          <span>
            © 2026 {author.name}. Text and figures under <a href={licences.text.link} target="_blank" rel="license noreferrer">{licences.text.name}</a>,
            code under <a href={licences.code.link} target="_blank" rel="noreferrer">{licences.code.name}</a>.
          </span>
          <span>Written with Claude, an AI assistant.</span>
        </p>
      </footer>
    </>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
