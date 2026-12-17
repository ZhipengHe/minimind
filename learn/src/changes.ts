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
  /** The day the change reached the site, as YYYY-MM-DD. Two entries may share a day when MiniMind's commit differs. */
  date: string;
  /** MiniMind as the course read it on that day. */
  minimind: { commit: string; date: string };
  changes: Change[];
}

export const changeDates: ChangeDate[] = [
  {
    date: '2026-12-17',
    minimind: { commit: '5a183a6b30fe963f71696cc2b8a2365b5c7cfa22', date: '13 December 2026' },
    changes: [
      { kind: 'corrected', page: 'data', text: 'The high loss on padding is explained by its positions never being graded, not by padding never being a target. The floor of the language is said to hold for the loss logged in a first epoch, and the entropy formula says that it is per text.' },
      { kind: 'corrected', page: 'attention', text: 'Over 1,000 positions the fast rotation pairs turn many times and the slowest hardly at all, where the page said that every pair turns by a large amount. The share of the start marker is named as a ratio of squared lengths.' },
      { kind: 'corrected', page: 'pretraining', text: 'A weight moves by about the learning rate when its gradients agree in sign and are also of similar size.' },
      { kind: 'corrected', page: 'policy-gradients', text: 'The mean over a completion’s tokens is named as a second reason why the average update is not exactly the gradient of the expected reward, and the missing lower limit of the weight as a fourth difference from the CISPO paper’s formula.' },
      { kind: 'corrected', page: 'agentic-rl', text: 'Raising the probability of one token lowers the others at its place taken together, not each of them.' },
    ],
  },
  {
    date: '2026-12-15',
    minimind: { commit: '5a183a6b30fe963f71696cc2b8a2365b5c7cfa22', date: '13 December 2026' },
    changes: [
      { kind: 'minimind', text: 'The trainers now write one 16-bit weight file at a save, and no second copy in checkpoints/. Lessons 7 and 9 describe a save as it now is. No measurement changed.' },
      { kind: 'corrected', page: 'overview', text: 'The opening says which parts the transformers library supplies, and the section on how a lesson is built says what a script does when a file from another lesson is missing.' },
      { kind: 'corrected', page: 'tokenizer', text: 'A merge is said to replace only the occurrences of a pair that do not overlap, which matters for a pair of a token with itself, and two ranges are stated exactly: ranks 10 to 1,000, and tokens seen 1 to 99 times.' },
      { kind: 'corrected', page: 'data', text: 'The floor a memorising model reaches, and what a model that puts the end marker first does to a text, are stated with their conditions.' },
      { kind: 'corrected', page: 'embeddings', text: 'The answer on reading the stream through the output layer includes the final normalisation, and the learning rate is described as starting just below its maximum, with no ramp.' },
      { kind: 'corrected', page: 'attention', text: 'The attention formula sums over the positions a token may read, and the loss on a repeated passage is described copy by copy as measured.' },
      { kind: 'corrected', page: 'feed-forward', text: 'The gap between two sign rates is reported without an error the data cannot support, and the note on gradient sizes says what AdamW does to them.' },
      { kind: 'corrected', page: 'decoding', text: 'The table of defaults has a row for the chat page in scripts/web_demo.py, and the probability demo draws all its bars on one scale.' },
      { kind: 'corrected', page: 'pretraining', text: 'The account of the early loss by Adam’s running average is given as likely, with what it leaves out, and the number of texts in the last update is exact.' },
      { kind: 'corrected', page: 'fine-tuning', text: 'The overlap between questions and the pretraining file is described as what was searched for, the first 60 characters of a question, which can err both ways.' },
      { kind: 'corrected', page: 'lora', text: 'The product BA is zero when either matrix is zero, and not only then. The two prices are compared with the limits of their errors stated.' },
      { kind: 'corrected', page: 'distillation', text: 'The rule of the squared temperature is given with the derivation Hinton and co-authors print, and the student trained with no loss on the labels is named as that.' },
      { kind: 'corrected', page: 'dpo', text: 'A loss of ln 2 on held-back pairs is no longer read as the policy staying close to the reference, and the length of a reply stays in the change of the gap.' },
      { kind: 'corrected', page: 'policy-gradients', text: 'Of the three differences from the CISPO paper, only the cap is without effect at a ratio of 1. The logged reference term and the fixed spread of the advantages are stated with their conditions.' },
      { kind: 'corrected', page: 'agentic-rl', text: 'The training log is read as fitting two kinds of rollout, not as showing them, and a difference in reward smaller than its error is not called equality.' },
      { kind: 'corrected', page: 'serving', text: 'An accuracy at the level of guessing is not read as a model ignoring the question, scores carry their unit, and the agreement of the two model classes is stated for the inputs tested.' },
      { kind: 'corrected', text: 'Runs are described as the course’s or the lesson’s, with the card they ran on, where pages said “this machine”.' },
      { kind: 'corrected', text: 'Three entries of the reference lists: the venue of Zouhar and co-authors, and the author order of Aghajanyan and co-authors and of Rafailov and co-authors as their venues print it.' },
      { kind: 'site', text: 'A link to a section of a page, opened in a new tab, lands on that section.' },
      { kind: 'site', text: 'A code excerpt that shows several ranges of a file links each range to its own lines.' },
    ],
  },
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
