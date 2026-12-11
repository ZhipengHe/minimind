import type { ComponentType } from 'react';
import AgenticRl from './AgenticRl';
import Attention from './Attention';
import Data from './Data';
import Decoding from './Decoding';
import Embeddings from './Embeddings';
import FeedForward from './FeedForward';
import Distillation from './Distillation';
import Dpo from './Dpo';
import PolicyGradients from './PolicyGradients';
import Serving from './Serving';
import FineTuning from './FineTuning';
import Lora from './Lora';
import Overview from './Overview';
import Pretraining from './Pretraining';
import Tokenizer from './Tokenizer';
import { lessonList, type LessonEntry } from './list';

export interface Lesson extends LessonEntry {
  /** Set once the lesson is written; the others show in the list without a link. */
  page?: ComponentType;
}

const pages: Record<string, ComponentType> = {
  overview: Overview,
  tokenizer: Tokenizer,
  data: Data,
  embeddings: Embeddings,
  attention: Attention,
  'feed-forward': FeedForward,
  decoding: Decoding,
  pretraining: Pretraining,
  'fine-tuning': FineTuning,
  lora: Lora,
  distillation: Distillation,
  dpo: Dpo,
  'policy-gradients': PolicyGradients,
  'agentic-rl': AgenticRl,
  serving: Serving,
};

export const lessons: Lesson[] = lessonList.map(entry => ({ ...entry, page: pages[entry.slug] }));
