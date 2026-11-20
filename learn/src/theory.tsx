import { useEffect, useId, useState, type ReactNode } from 'react';

// The research layer of a lesson: numbered citations that open in place, optional
// "going deeper" blocks for theory that would interrupt the main thread, and a
// reading list at the end. Each lesson decides how much of each it needs.

export interface Reference {
  id: string;
  authors: string;
  year: number;
  title: string;
  venue: string;
  /** Left out when the paper has no stable public page. */
  url?: string;
}

export interface SourceGroup {
  title: string;
  items: { id: string; why: ReactNode }[];
}

/** Bind a lesson's reference list, in citation order, to its citation and reading-list components. */
export function makeReferences(list: Reference[]) {
  const number = new Map(list.map((r, i) => [r.id, i + 1]));
  const byId = new Map(list.map(r => [r.id, r]));
  const get = (id: string) => {
    const ref = byId.get(id);
    if (!ref) throw new Error(`Unknown reference "${id}"`);
    return ref;
  };

  /** A numbered marker. Pressing it shows the reference beside the claim it supports. */
  function Cite({ id }: { id: string }) {
    const ref = get(id);
    const n = number.get(id)!;
    const card = useId();
    const mark = useId();
    return (
      <span className="cite">
        <button type="button" className="cite__mark" id={mark} data-cite={id} popoverTarget={card} aria-label={`Source ${n}: ${ref.authors}, ${ref.year}`}>
          [{n}]
        </button>
        <span popover="auto" id={card} className="cite__card">
          <span className="cite__who">{ref.authors} ({ref.year})</span>
          <span className="cite__title">{ref.title}</span>
          <span className="cite__venue">{ref.venue}</span>
          <span className="cite__links">
            {ref.url && <a href={ref.url} target="_blank" rel="noreferrer">Open the paper</a>}
            <button
              type="button"
              onClick={() => {
                document.getElementById(card)?.hidePopover();
                document.getElementById(`source-${id}`)?.scrollIntoView({ block: 'center' });
              }}
            >
              See why it is on the reading list
            </button>
          </span>
        </span>
      </span>
    );
  }

  /** The reading list: every cited paper, grouped by the question it answers, with what to read it for. */
  function Sources({ groups }: { groups: SourceGroup[] }) {
    // Back-references, as in a paper's bibliography: for each source, the sections that cite it.
    // They are read from the rendered page, so they stay right when the text is edited.
    const [uses, setUses] = useState<Record<string, { anchor: string; section: string }[]>>({});
    useEffect(() => {
      const headings = [...document.querySelectorAll<HTMLElement>('.article h2')];
      const found: Record<string, { anchor: string; section: string }[]> = {};
      for (const el of document.querySelectorAll<HTMLElement>('.article [data-cite]')) {
        let section = '';
        for (const h of headings) {
          if (h.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING) section = h.textContent ?? '';
        }
        const list = (found[el.dataset.cite!] ??= []);
        if (!list.some(use => use.section === section)) list.push({ anchor: el.id, section });
      }
      setUses(found);
    }, []);
    const goTo = (anchor: string) => {
      const el = document.getElementById(anchor);
      if (!el) return;
      // A citation may sit inside a closed "going deeper" block: open it first.
      for (let d = el.closest('details'); d; d = d.parentElement?.closest('details') ?? null) d.open = true;
      el.scrollIntoView({ block: 'center' });
      el.classList.add('cite__mark--found');
      el.addEventListener('blur', () => el.classList.remove('cite__mark--found'), { once: true });
      el.focus({ preventScroll: true });
    };
    return (
      <div className="sources">
        {groups.map(group => (
          <section key={group.title}>
            <h3>{group.title}</h3>
            <ol>
              {group.items.map(({ id, why }) => {
                const ref = get(id);
                return (
                  <li key={id} id={`source-${id}`}>
                    <span className="sources__n">[{number.get(id)}]</span>
                    <div>
                      <p className="sources__ref">
                        {ref.authors} ({ref.year}).{' '}
                        {ref.url ? <a href={ref.url} target="_blank" rel="noreferrer">{ref.title}</a> : ref.title}. <span>{ref.venue}.</span>
                      </p>
                      <p className="sources__why">{why}</p>
                      {uses[id] && (
                        <p className="sources__back">
                          <span>Cited in</span>
                          {uses[id].map(use => (
                            <button type="button" key={use.anchor} onClick={() => goTo(use.anchor)}>
                              <span aria-hidden="true">↑ </span>{use.section}
                            </button>
                          ))}
                        </p>
                      )}
                    </div>
                  </li>
                );
              })}
            </ol>
          </section>
        ))}
      </div>
    );
  }

  return { Cite, Sources };
}

/** Theory that is worth having but not needed to follow the lesson. Closed until asked for. */
export function Deeper({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="deeper">
      <summary>
        <span className="deeper__icon" aria-hidden="true">
          <svg viewBox="0 0 16 16"><path d="M6 3.5 10.5 8 6 12.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
        </span>
        <span className="deeper__kind">Going deeper</span>
        <span className="deeper__title">{title}</span>
      </summary>
      <div className="deeper__body">{children}</div>
    </details>
  );
}
