// What changed in the course, as a returning reader needs to know it, newest date first.
// An entry is written in the same change that alters the pages. Each date keeps the MiniMind
// commit the course read on that day as written here, so an old entry never changes when the
// course moves to a newer MiniMind.

/** The kinds of change, in the order a date lists them. */
export const kinds = {
  corrected: 'Corrected',
  minimind: 'MiniMind version',
  added: 'Added',
  site: 'Site',
} as const;

export type Kind = keyof typeof kinds;

export interface Change {
  kind: Kind;
  /** The slug of the page the change is on, when it is on one page. */
  page?: string;
  text: string;
}

export interface ChangeDate {
  /** The day the change reached the site, as YYYY-MM-DD. */
  date: string;
  /** MiniMind as the course read it on that day. */
  minimind: { commit: string; date: string };
  changes: Change[];
}

export const changeDates: ChangeDate[] = [
  {
    date: '2026-12-13',
    minimind: { commit: '96de8920ad12d888fb5c1c8ab4a42065f4c2ed98', date: '26 November 2026' },
    changes: [
      { kind: 'added', text: 'First public version: the Overview and lessons 1 to 14.' },
      { kind: 'added', page: 'overview', text: 'A new opening section says what MiniMind is, what the course does with it, and which of the two GitHub repositories is which.' },
      { kind: 'site', text: 'Every page ends with a footer that credits MiniMind and states the licences: CC BY 4.0 for text and figures, Apache-2.0 for code.' },
      { kind: 'site', text: 'This list of changes.' },
    ],
  },
];
