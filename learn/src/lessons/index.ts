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
import Pretraining from './Pretraining';
import Tokenizer from './Tokenizer';

export interface Lesson {
  slug: string;
  title: string;
  group: 'The model' | 'Training' | 'Alignment and serving';
  /** The repository file the lesson reads most. */
  reads: string;
  /** Set once the lesson is written; the others show in the list without a link. */
  page?: ComponentType;
}

export const lessons: Lesson[] = [
  { slug: 'tokenizer', title: 'Tokenizer', group: 'The model', reads: 'trainer/train_tokenizer.py', page: Tokenizer },
  { slug: 'data', title: 'Data and the objective', group: 'The model', reads: 'dataset/lm_dataset.py', page: Data },
  { slug: 'embeddings', title: 'Embeddings, norms and the residual stream', group: 'The model', reads: 'model/model_minimind.py', page: Embeddings },
  { slug: 'attention', title: 'Attention and RoPE', group: 'The model', reads: 'model/model_minimind.py', page: Attention },
  { slug: 'feed-forward', title: 'Feed-forward and MoE', group: 'The model', reads: 'model/model_minimind.py', page: FeedForward },
  { slug: 'decoding', title: 'Decoding and sampling', group: 'The model', reads: 'model/model_minimind.py', page: Decoding },
  { slug: 'pretraining', title: 'Pretraining', group: 'Training', reads: 'trainer/train_pretrain.py', page: Pretraining },
  { slug: 'fine-tuning', title: 'Supervised fine-tuning', group: 'Training', reads: 'trainer/train_full_sft.py', page: FineTuning },
  { slug: 'lora', title: 'LoRA', group: 'Training', reads: 'model/model_lora.py', page: Lora },
  { slug: 'distillation', title: 'Distillation', group: 'Training', reads: 'trainer/train_distillation.py', page: Distillation },
  { slug: 'dpo', title: 'Preference tuning with DPO', group: 'Alignment and serving', reads: 'trainer/train_dpo.py', page: Dpo },
  { slug: 'policy-gradients', title: 'PPO, GRPO and CISPO', group: 'Alignment and serving', reads: 'trainer/train_grpo.py', page: PolicyGradients },
  { slug: 'agentic-rl', title: 'Tool use with agentic RL', group: 'Alignment and serving', reads: 'trainer/train_agent.py', page: AgenticRl },
  { slug: 'serving', title: 'Evaluation and serving', group: 'Alignment and serving', reads: 'eval_llm.py', page: Serving },
];
