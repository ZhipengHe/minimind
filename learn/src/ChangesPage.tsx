import { Fragment } from 'react';
import { changeDates, kinds, type Kind } from './changes';
import { lessonList } from './lessons/list';
import { minimind, short } from './versions';

const written = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });

/** A page's name as the lesson list gives it: the overview by its title, a lesson by its number too. */
function pageName(slug: string) {
  const place = lessonList.findIndex(l => l.slug === slug);
  return place > 0 ? `Lesson ${place}: ${lessonList[place].title}` : lessonList[0].title;
}

export default function Changes() {
  return (
    <>
      <header className="head">
        <h1>Changes</h1>
      </header>
      {changeDates.map(day => (
        <Fragment key={`${day.date}-${day.minimind.commit}`}>
          <h2 id={`${day.date}-${short(day.minimind.commit)}`}>
            <time dateTime={day.date}>{written.format(new Date(day.date))}</time>
            {changeDates.filter(other => other.date === day.date).length > 1 && <>, at MiniMind {short(day.minimind.commit)}</>}
          </h2>
          <p className="changes__reads">
            Reads MiniMind at commit{' '}
            <a href={`${minimind.repository}/tree/${day.minimind.commit}`} target="_blank" rel="noreferrer"><code>{short(day.minimind.commit)}</code></a>{' '}
            of {day.minimind.date}
          </p>
          <dl className="changes__kinds">
            {(Object.keys(kinds) as Kind[]).filter(kind => day.changes.some(c => c.kind === kind)).map(kind => (
              <Fragment key={kind}>
                <dt>{kinds[kind]}</dt>
                <dd>
                  <ul>
                    {day.changes.filter(c => c.kind === kind).map(c => (
                      <li key={c.text}>
                        {c.page && <><a href={`#/${c.page}`}>{pageName(c.page)}</a>. </>}
                        {c.text}
                      </li>
                    ))}
                  </ul>
                </dd>
              </Fragment>
            ))}
          </dl>
        </Fragment>
      ))}
    </>
  );
}
