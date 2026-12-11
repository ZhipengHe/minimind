// The overview and the fourteen lessons in training order, without their pages, so a page can
// name and link another lesson without loading it. The overview comes first, so a lesson's
// place in this list is its number.
export interface LessonEntry {
  slug: string;
  title: string;
  group: 'Overview' | 'The model' | 'Training' | 'Alignment and serving';
  /** The repository file the lesson reads most. */
  reads: string;
}

export const lessonList: LessonEntry[] = [
  { slug: 'overview', title: 'Overview', group: 'Overview', reads: 'the whole repository' },
  { slug: 'tokenizer', title: 'Tokenizer', group: 'The model', reads: 'trainer/train_tokenizer.py' },
  { slug: 'data', title: 'Data and the objective', group: 'The model', reads: 'dataset/lm_dataset.py' },
  { slug: 'embeddings', title: 'Embeddings, norms and the residual stream', group: 'The model', reads: 'model/model_minimind.py' },
  { slug: 'attention', title: 'Attention and RoPE', group: 'The model', reads: 'model/model_minimind.py' },
  { slug: 'feed-forward', title: 'Feed-forward and MoE', group: 'The model', reads: 'model/model_minimind.py' },
  { slug: 'decoding', title: 'Decoding and sampling', group: 'The model', reads: 'model/model_minimind.py' },
  { slug: 'pretraining', title: 'Pretraining', group: 'Training', reads: 'trainer/train_pretrain.py' },
  { slug: 'fine-tuning', title: 'Supervised fine-tuning', group: 'Training', reads: 'trainer/train_full_sft.py' },
  { slug: 'lora', title: 'LoRA', group: 'Training', reads: 'model/model_lora.py' },
  { slug: 'distillation', title: 'Distillation', group: 'Training', reads: 'trainer/train_distillation.py' },
  { slug: 'dpo', title: 'Preference tuning with DPO', group: 'Alignment and serving', reads: 'trainer/train_dpo.py' },
  { slug: 'policy-gradients', title: 'PPO, GRPO and CISPO', group: 'Alignment and serving', reads: 'trainer/train_grpo.py' },
  { slug: 'agentic-rl', title: 'Tool use with agentic RL', group: 'Alignment and serving', reads: 'trainer/train_agent.py' },
  { slug: 'serving', title: 'Evaluation and serving', group: 'Alignment and serving', reads: 'eval_llm.py' },
];

/** The lessons the reader has marked done, as kept in this browser. */
export function readDone(): Set<string> {
  const done = new Set<string>();
  try {
    for (const l of lessonList) if (localStorage.getItem(`done:${l.slug}`) === 'true') done.add(l.slug);
  } catch {
    /* storage unavailable: nothing is marked */
  }
  return done;
}
