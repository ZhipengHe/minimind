// Code excerpts are addressed by text, not by line number. A lesson says "show from the
// line containing X to the line containing Y" and "this note belongs to the line containing Z";
// the line numbers on screen are derived from the file as it is today. When upstream moves
// code, excerpts follow it, and when an anchor disappears the problem is reported instead of
// a note silently pointing at the wrong line.

export interface Span {
  /** Text on the first line to show. Searched from the end of the previous span. */
  from: string;
  /** Text on the last line to show (searched from `from`). Without it, `lines` decides. */
  to?: string;
  /** Number of lines to show when `to` is not given. Defaults to 1. */
  lines?: number;
}

export interface NoteSpec {
  /** Text that identifies the line. It must match exactly one shown line. */
  at: string;
  text: string;
}

export interface Excerpt {
  /** 1-based, inclusive line ranges. */
  ranges: [number, number][];
  /** Notes keyed by 1-based line number. */
  notes: Record<number, string>;
  problems: string[];
}

/** Every problem found while rendering, for the check script (`pnpm check`). */
export const excerptProblems: string[] = [];

const short = (s: string) => (s.length > 60 ? `${s.slice(0, 57)}...` : s);

export function resolveExcerpt(source: string, file: string, show: Span[], notes: NoteSpec[] = []): Excerpt {
  const lines = source.split(/\r?\n/);
  const problems: string[] = [];
  const ranges: [number, number][] = [];
  let cursor = 0;
  for (const span of show) {
    const start = lines.findIndex((line, i) => i >= cursor && line.includes(span.from));
    if (start < 0) {
      problems.push(`${file}: no line after line ${cursor} contains "${short(span.from)}"`);
      continue;
    }
    let end = start + (span.lines ?? 1) - 1;
    if (span.to !== undefined) {
      const to = span.to;
      end = lines.findIndex((line, i) => i >= start && line.includes(to));
      if (end < 0) {
        problems.push(`${file}: no line after line ${start + 1} contains "${short(to)}"`);
        end = start;
      }
    }
    end = Math.min(end, lines.length - 1);
    ranges.push([start + 1, end + 1]);
    cursor = end + 1;
  }
  const shown = ranges.flatMap(([a, b]) => Array.from({ length: b - a + 1 }, (_, k) => a + k));
  const placed: Record<number, string> = {};
  for (const note of notes) {
    const hits = shown.filter(n => lines[n - 1].includes(note.at));
    if (hits.length !== 1) {
      problems.push(`${file}: note anchor "${short(note.at)}" matches ${hits.length} shown lines, expected exactly 1`);
      continue;
    }
    if (placed[hits[0]] !== undefined) {
      problems.push(`${file}: two notes on line ${hits[0]}`);
      continue;
    }
    placed[hits[0]] = note.text;
  }
  excerptProblems.push(...problems);
  return { ranges, notes: placed, problems };
}
