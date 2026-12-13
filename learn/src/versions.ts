// What the course describes, and at which version. Every link to the code, the data and the
// weights is built from this file. `pnpm check` fails when a repository file outside learn/
// differs from `minimind.commit`, so the lessons cannot quote one version and name another.

/** The course itself: the folder learn/ on one branch of a fork of MiniMind. */
export const course = {
  name: 'ZhipengHe/minimind',
  repository: 'https://github.com/ZhipengHe/minimind',
  branch: 'learn',
};

/** Who wrote the course. */
export const author = { name: 'Zhipeng He', home: 'https://zhipenghe.me' };

/** The terms of reuse: one licence for the lesson text and figures, one for the code. */
export const licences = {
  text: { name: 'CC BY 4.0', link: 'https://creativecommons.org/licenses/by/4.0/' },
  code: { name: 'Apache-2.0', link: `${course.repository}/blob/${course.branch}/learn/LICENSE.md` },
};

/** MiniMind's code as the lessons quote it and the scripts run it. */
export const minimind = {
  name: 'jingyaogong/minimind',
  repository: 'https://github.com/jingyaogong/minimind',
  commit: '96de8920ad12d888fb5c1c8ab4a42065f4c2ed98',
  date: '26 November 2026',
};

export interface Download {
  what: string;
  /** The repository's name on Hugging Face. */
  name: string;
  /** The revision the files on this machine were fetched at. */
  revision: string;
  dataset?: boolean;
}

export const downloads: Download[] = [
  { what: 'The training data', name: 'jingyaogong/minimind_dataset', revision: '312afb4f76391145c6902f765bb51691c09a12f5', dataset: true },
  { what: 'The released weights', name: 'jingyaogong/minimind-3-pytorch', revision: 'edba70ec15e06bc4280fbb96ac3383d73a7eab91' },
  { what: 'The released chat model in the format of the transformers library, for lesson 14', name: 'jingyaogong/minimind-3', revision: 'f92512d4cd6142fa9acc0d6022375049a8974bf6' },
  { what: 'The reward model of lessons 12 and 13', name: 'internlm/internlm2-1_8b-reward', revision: '25f3593492ab4625ce00fce8c5e67802d6e702ca' },
];

/** The first seven characters, which is how GitHub and Hugging Face print a version. */
export const short = (id: string) => id.slice(0, 7);

/** A folder of the course on GitHub. */
export const courseAt = (path = '') => `${course.repository}/tree/${course.branch}${path && `/${path}`}`;

/** A file of MiniMind at the commit the course describes, at a range of lines when one is given. */
export const minimindAt = (file = '', lines?: [number, number]) =>
  file
    ? `${minimind.repository}/blob/${minimind.commit}/${file}${lines ? `#L${lines[0]}${lines[1] > lines[0] ? `-L${lines[1]}` : ''}` : ''}`
    : `${minimind.repository}/tree/${minimind.commit}`;

export const downloadAt = (d: Download) => `https://huggingface.co/${d.dataset ? 'datasets/' : ''}${d.name}/tree/${d.revision}`;
