// The fourteen lessons in training order, without their pages, so the contents page can list
// them without loading any lesson.
export interface LessonEntry {
  slug: string;
  title: string;
  group: 'The model' | 'Training' | 'Alignment and serving';
  /** The repository file the lesson reads most. */
  reads: string;
  /** One line on what the lesson covers, shown on the contents page. */
  covers: string;
}

export const lessonList: LessonEntry[] = [
  { slug: 'tokenizer', title: 'Tokenizer', group: 'The model', reads: 'trainer/train_tokenizer.py', covers: 'Byte-pair encoding, and why 6,400 entries are enough.' },
  { slug: 'data', title: 'Data and the objective', group: 'The model', reads: 'dataset/lm_dataset.py', covers: 'Shifted labels, padding, and the loss mask.' },
  { slug: 'embeddings', title: 'Embeddings, norms and the residual stream', group: 'The model', reads: 'model/model_minimind.py', covers: 'Tied weights, RMSNorm, the residual stream.' },
  { slug: 'attention', title: 'Attention and RoPE', group: 'The model', reads: 'model/model_minimind.py', covers: 'Rotary positions, grouped queries, the KV cache.' },
  { slug: 'feed-forward', title: 'Feed-forward and MoE', group: 'The model', reads: 'model/model_minimind.py', covers: 'Gated layers and routing between four experts.' },
  { slug: 'decoding', title: 'Decoding and sampling', group: 'The model', reads: 'model/model_minimind.py', covers: 'Temperature, top-k, top-p, repetition penalty.' },
  { slug: 'pretraining', title: 'Pretraining', group: 'Training', reads: 'trainer/train_pretrain.py', covers: 'The loop, the schedule, mixed precision.' },
  { slug: 'fine-tuning', title: 'Supervised fine-tuning', group: 'Training', reads: 'trainer/train_full_sft.py', covers: 'Chat turns, and loss on the answer only.' },
  { slug: 'lora', title: 'LoRA', group: 'Training', reads: 'model/model_lora.py', covers: 'Low-rank updates beside frozen weights.' },
  { slug: 'distillation', title: 'Distillation', group: 'Training', reads: 'trainer/train_distillation.py', covers: 'A student that learns from soft labels.' },
  { slug: 'dpo', title: 'Preference tuning with DPO', group: 'Alignment and serving', reads: 'trainer/train_dpo.py', covers: 'Chosen against rejected answers, no reward model.' },
  { slug: 'policy-gradients', title: 'PPO, GRPO and CISPO', group: 'Alignment and serving', reads: 'trainer/train_grpo.py', covers: 'Policy gradients with a judge model as reward.' },
  { slug: 'agentic-rl', title: 'Tool use with agentic RL', group: 'Alignment and serving', reads: 'trainer/train_agent.py', covers: 'Multi-turn rollouts that call tools.' },
  { slug: 'serving', title: 'Evaluation and serving', group: 'Alignment and serving', reads: 'eval_llm.py', covers: 'Chat in the terminal and behind an API.' },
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
