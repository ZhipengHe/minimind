"""Lesson 12: what the reward is made of, what a rollout samples from, and what an update sees.

Run from the repository root:

    uv run --python .venv python learn/lab/policy_gradients.py before   # measurements that need no training run
    uv run --python .venv python learn/lab/policy_gradients.py steps    # single updates of both trainers, taken apart
    uv run --python .venv python learn/lab/policy_gradients.py prepare  # write the training file, print the runs
    uv run --python .venv python learn/lab/policy_gradients.py score    # sample from every finished run and score it
    uv run --python .venv python learn/lab/policy_gradients.py          # gather everything for the page

"score" keeps one file per model in out/data/policy_gradients_scores and skips a model it has a file for.
"before" writes out/data/policy_gradients_before.json and "steps" out/data/policy_gradients_steps.json.
Every rollout is made by the trainers' own rollout engine with the settings the trainers pass to it.
"steps" and the training runs cap a completion at COMPLETION_CAP tokens, half the trainers' default:
a pass with gradients then fits in 32-bit arithmetic beside the pass the trainers make in 16 bits,
and a run fits on the card beside other jobs.
"""
import json
import math
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8")

SOURCE = REPO / "dataset" / "rlaif.jsonl"
DATA = REPO / "out" / "data"
PROMPTS = DATA / "rl_prompts_for_scoring.jsonl"
BEFORE = DATA / "policy_gradients_before.json"
STEPS = DATA / "policy_gradients_steps.json"
TRAIN, SPLIT = DATA / "rl_train.jsonl", DATA / "rl_split.json"
MET = DATA / "rl_prompts_met_in_fine_tuning.json"
SCORES = DATA / "policy_gradients_scores"
RUNS = REPO / "out" / "runs"
RESULT = REPO / "learn" / "public" / "results" / "policy_gradients.json"
COMPLETION_CAP = 512
TRAINING_PROMPTS = 400
LAUNCH = "uv run --python .venv python learn/lab/run_trainer.py"
KEEP = "50,100,150,200"
# name, trainer, the learning rates as a multiple of the trainer's defaults, further options of the trainer.
# At 50 times the default rates, the 200 steps of these runs sum to about the same total rate as the
# 9,751 steps of a default run. Each trainer is run twice at that rate. The trainers fix their seed,
# so the two runs can differ only by what the card does differently from one run to the next.
LESSON_RUNS = [
    ("local_grpo_rate_x50", "train_grpo.py", 50, []),
    ("local_ppo_rate_x50", "train_ppo.py", 50, ["--debug_log_ratio"]),
    ("local_grpo_default", "train_grpo.py", 1, []),
    ("local_ppo_default", "train_ppo.py", 1, ["--debug_log_ratio"]),
    ("local_grpo_rate_x50_again", "train_grpo.py", 50, []),
    ("local_ppo_rate_x50_again", "train_ppo.py", 50, ["--debug_log_ratio"]),
    ("local_grpo_clip_loss_rate_x50", "train_grpo.py", 50, ["--loss_type", "grpo"]),
]
REWARD_MODEL = REPO / "out" / "reward" / "internlm2-1_8b-reward"
WEIGHTS = {"the chat model the trainers start from": REPO / "out" / "full_sft_768.pth",
           "the released GRPO weights": REPO / "out" / "grpo_768.pth",
           "the released PPO weights": REPO / "out" / "ppo_actor_768.pth"}
SCORED_PROMPTS = 64
UPDATE_STEPS = 6
SAMPLER_BATCHES = 12        # batches of the starting model's rollouts whose sampling distributions are rebuilt token by token


def trainer_default(text, name, kind=float):
    return kind(re.search(rf"--{name}['\"], (?:type=\w+, )?default=([\w.\-]+)", text).group(1))


def run_commands():
    """The command line of each run of the lesson, as lists of arguments for run_trainer.py."""
    commands = []
    for name, trainer, factor, extra in LESSON_RUNS:
        text = (REPO / "trainer" / trainer).read_text(encoding="utf-8")
        rates = []
        if factor != 1:
            rates = ["--learning_rate", f"{trainer_default(text, 'learning_rate') * factor:.1e}"]
            if trainer == "train_ppo.py":  # the critic's rate is scaled with the actor's
                rates += ["--critic_learning_rate", f"{trainer_default(text, 'critic_learning_rate') * factor:.1e}"]
        commands.append([name, "--keep", KEEP, "--", trainer, "--save_weight", name, "--data_path", "../out/data/rl_train.jsonl",
                         "--reward_model_path", "../out/reward/internlm2-1_8b-reward", "--max_gen_len", str(COMPLETION_CAP), "--save_interval", "50", *rates, *extra])
    return commands


def prepare():
    """Write the training file: prompts drawn from the repository's file, none of them among the prompts kept for scoring. Lines are copied unchanged."""
    with open(SOURCE, "rb") as f:
        lines = f.readlines()
    scoring = sorted(random.Random(0).sample(range(len(lines)), SCORED_PROMPTS))  # the draw that "before" made
    if PROMPTS.exists():
        assert PROMPTS.read_bytes() == b"".join(lines[i].rstrip(b"\r\n") + b"\n" for i in scoring), "the scoring prompts on disk are not the ones this draw gives"
    rest = [i for i in range(len(lines)) if i not in set(scoring)]
    chosen = sorted(random.Random(1).sample(rest, TRAINING_PROMPTS))
    DATA.mkdir(parents=True, exist_ok=True)
    with open(TRAIN, "wb") as out:
        for index in chosen:
            out.write(lines[index].rstrip(b"\r\n") + b"\n")
    grpo = (REPO / "trainer" / "train_grpo.py").read_text(encoding="utf-8")
    batch = trainer_default(grpo, "batch_size", int)
    counts = {"prompts_in_the_file": len(lines), "kept_for_scoring": len(scoring), "training": len(chosen), "batch_size": batch, "steps": math.ceil(len(chosen) / batch),
              "steps_of_a_default_run": math.ceil(len(lines) / batch), "longest_completion": COMPLETION_CAP, "longest_completion_by_default": trainer_default(grpo, "max_gen_len", int)}
    SPLIT.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(counts)
    print("\nRuns for the lesson, from the repository root:\n")
    for command in run_commands():
        print(LAUNCH, " ".join(command))


def cosine_rates(rate, steps):
    """The learning rates of CosineAnnealingLR from `rate` down to a tenth of it, as both trainers set it up."""
    low = rate / 10
    return [low + (rate - low) * (1 + math.cos(math.pi * t / steps)) / 2 for t in range(steps)]


def before(quick=False, steps_only=False, score=False):
    import datasets  # noqa: F401  (imported before torch, as the trainers do on Windows)
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from dataset.lm_dataset import RLAIFDataset
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer import train_grpo
    from trainer.rollout_engine import TorchRolloutEngine
    from trainer.train_grpo import rep_penalty
    from trainer.trainer_utils import LMForRewardModel

    device = "cuda"
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    grpo = (REPO / "trainer" / "train_grpo.py").read_text(encoding="utf-8")
    ppo = (REPO / "trainer" / "train_ppo.py").read_text(encoding="utf-8")
    model_source = (REPO / "model" / "model_minimind.py").read_text(encoding="utf-8")
    group, batch_size = trainer_default(grpo, "num_generations", int), trainer_default(grpo, "batch_size", int)
    prompt_window = trainer_default(grpo, "max_seq_len", int)
    longest = 96 if quick else COMPLETION_CAP if steps_only else trainer_default(grpo, "max_gen_len", int)
    ppo_options = {"learning_rate": trainer_default(ppo, "learning_rate"), "critic_learning_rate": trainer_default(ppo, "critic_learning_rate"),
                   "clip_epsilon": trainer_default(ppo, "clip_epsilon"), "kl_coef": trainer_default(ppo, "kl_coef"), "gamma": trainer_default(ppo, "gamma"),
                   "lam": trainer_default(ppo, "lam"), "ppo_update_iters": trainer_default(ppo, "ppo_update_iters", int),
                   "early_stop_kl": trainer_default(ppo, "early_stop_kl"), "batch_size": trainer_default(ppo, "batch_size", int),
                   "mini_batch_size": trainer_default(ppo, "mini_batch_size", int), "vf_coef": trainer_default(ppo, "vf_coef"),
                   "cliprange_value": trainer_default(ppo, "cliprange_value"), "grad_clip": trainer_default(ppo, "grad_clip"),
                   "prompt_window": trainer_default(ppo, "max_seq_len", int)}
    beta, epsilon, epsilon_high = trainer_default(grpo, "beta"), trainer_default(grpo, "epsilon"), trainer_default(grpo, "epsilon_high")
    rate, clip, thinking_ratio = trainer_default(grpo, "learning_rate"), trainer_default(grpo, "grad_clip"), trainer_default(grpo, "thinking_ratio")
    temperature = float(re.search(r"temperature=([\d.]+),\s+\)\s+outputs = rollout_result", grpo).group(1))
    signature = re.search(r"def generate\(self.*", model_source).group(0)
    top_p, top_k = float(re.search(r"top_p=([\d.]+)", signature).group(1)), int(re.search(r"top_k=(\d+)", signature).group(1))
    penalty = float(re.search(r"repetition_penalty=([\d.]+)", signature).group(1))
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    variance = lambda v: sum((a - mean(v)) ** 2 for a in v) / len(v)  # noqa: E731
    stderr = lambda v: (sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1) / len(v)) ** 0.5  # noqa: E731
    autocast = lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)  # noqa: E731

    # ---- prompts, fixed once: the same lines, system prompts and thinking switches for every model --
    if not PROMPTS.exists():
        with open(SOURCE, "rb") as f:
            lines = f.readlines()
        chosen = sorted(random.Random(0).sample(range(len(lines)), SCORED_PROMPTS))
        DATA.mkdir(parents=True, exist_ok=True)
        with open(PROMPTS, "wb") as out:
            for index in chosen:
                out.write(lines[index].rstrip(b"\r\n") + b"\n")
    random.seed(0)
    ds = RLAIFDataset(str(PROMPTS), tok, max_length=prompt_window + longest, thinking_ratio=thinking_ratio)
    prompts = [ds[i]["prompt"] for i in range(8 if quick else len(ds))]
    if steps_only:
        prompts = prompts[:(2 if quick else UPDATE_STEPS) * batch_size]
    thinking_open = [p.endswith("<think>\n") for p in prompts]
    print("prompts", len(prompts), "with thinking opened", sum(thinking_open), flush=True)

    def read(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        return {k: v.float() for k, v in state.items()}

    def build(state):
        model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=prompt_window + longest))
        model.load_state_dict(state)
        return model.to(device)

    reward_model = LMForRewardModel(str(REWARD_MODEL), device=device, dtype=torch.float16)
    train_grpo.args = SimpleNamespace(device=device, num_generations=group)  # what calculate_rewards reads from the trainer's options

    def encode(batch):
        # as grpo_train_epoch does it
        enc = tok(batch, return_tensors="pt", padding=True, return_token_type_ids=False, padding_side="left", add_special_tokens=False).to(device)
        return enc["input_ids"][:, -prompt_window:], enc["attention_mask"][:, -prompt_window:]

    def parts_of_the_reward(batch, completions):
        """The terms calculate_rewards adds up, kept apart. The sum is checked against the trainer's own function."""
        rows = []
        for i, prompt in enumerate(batch):
            messages = [{"role": role, "content": content.strip()} for role, content in re.findall(r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>", prompt, re.DOTALL)]
            for j in range(group):
                response = completions[i * group + j]
                row = {"length": 0.5 if 20 <= len(response.strip()) <= 800 else -0.5, "thinking_length": 0.0, "one_closing_tag": 0.0}
                answer = response
                if "</think>" in response:
                    thinking, rest = response.split("</think>", 1)
                    row["thinking_length"] = 1.0 if 20 <= len(thinking.strip()) <= 300 else -0.5
                    row["one_closing_tag"] = 0.25 if response.count("</think>") == 1 else -0.25
                    answer = rest.strip()
                row["repetition"] = -rep_penalty(answer)
                row["reward_model"] = reward_model.get_score(messages, answer)
                row["total"] = sum(row.values())
                row["closed_its_thinking"] = "</think>" in response
                row["characters"] = len(response.strip())
                rows.append(row)
        return rows

    def rollouts(model, seed, check_the_sum=False):
        """Rollouts for every prompt by the trainers' engine, with each completion's reward and its parts."""
        engine = TorchRolloutEngine(policy_model=model, tokenizer=tok, device=device, autocast_ctx=autocast())
        torch.manual_seed(seed)
        batches = []
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            ids, attention = encode(batch)
            result = engine.rollout(prompt_ids=ids, attention_mask=attention, num_generations=group, max_new_tokens=longest, temperature=temperature)
            rows = parts_of_the_reward(batch, result.completions)
            if check_the_sum and start == 0:
                theirs = train_grpo.calculate_rewards(batch, result.completions, reward_model).tolist()
                assert max(abs(a - r["total"]) for a, r in zip(theirs, rows)) < 1e-3, (theirs, [r["total"] for r in rows])
            is_end = result.completion_ids == tok.eos_token_id
            ended = is_end.any(dim=1)
            lengths = torch.where(ended, is_end.int().argmax(dim=1) + 1, torch.full_like(ended, is_end.size(1), dtype=torch.long))
            for row, n, e in zip(rows, lengths.tolist(), ended.tolist()):
                row["tokens"], row["ended"] = n, e
            batches.append({"prompts": batch, "result": result, "rows": rows, "lengths": lengths})
            if start % (8 * batch_size) == 0:
                print("  rollouts", start + len(batch), "of", len(prompts), flush=True)
        return batches

    def reward_summary(batches):
        rows = [r for b in batches for r in b["rows"]]
        groups = [rows[i:i + group] for i in range(0, len(rows), group)]
        totals = [[r["total"] for r in g] for g in groups]
        prompt_means = [mean(t) for t in totals]
        spread = [variance(t) ** 0.5 for t in totals]
        opened = [g for g, flag in zip(groups, thinking_open) if flag]
        out = {
            "prompts": len(groups), "completions": len(rows),
            "reward": mean(prompt_means), "reward_standard_error": stderr(prompt_means),
            "parts": {k: mean([r[k] for r in rows]) for k in ("length", "thinking_length", "one_closing_tag", "repetition", "reward_model")},
            "standard_deviation_of_each_part": {k: variance([r[k] for r in rows]) ** 0.5 for k in ("length", "thinking_length", "one_closing_tag", "repetition", "reward_model")},
            "variance_within_a_group": mean([variance(t) for t in totals]), "variance_between_prompts": variance(prompt_means),
            "share_of_groups_with_no_spread": mean([s < 1e-6 for s in spread]), "median_spread_within_a_group": sorted(spread)[len(spread) // 2],
            "tokens_mean": mean([r["tokens"] for r in rows]), "tokens_median": sorted(r["tokens"] for r in rows)[len(rows) // 2],
            "share_ended": mean([r["ended"] for r in rows]),
            "share_longer_than": {str(n): mean([r["tokens"] > n for r in rows]) for n in (128, 256, 512)},
            "share_with_thinking_opened": mean(thinking_open),
            "share_that_closed_its_thinking_among_opened": mean([r["closed_its_thinking"] for g in opened for r in g]) if opened else None,
            "share_with_reward_model_score_at_a_limit": mean([abs(r["reward_model"]) >= 3.0 for r in rows]),
            "reward_by_prompt": [round(v, 4) for v in prompt_means],
            "by_prompt": {k: [round(mean([float(r[k]) for r in g]), 4) for g in groups]
                          for k in ("length", "thinking_length", "one_closing_tag", "repetition", "reward_model", "tokens", "ended", "characters")},
        }
        return out

    def positions(result):
        """As grpo_train_epoch builds them: where each completion token's log-probability sits, and the mask up to the first end marker."""
        outputs, completion_ids = result.output_ids, result.completion_ids
        prompt_lens = result.prompt_lens.to(device)
        full_mask = (outputs != tok.pad_token_id).long()
        logp_pos = prompt_lens.unsqueeze(1) - 1 + torch.arange(completion_ids.size(1), device=device).unsqueeze(0)
        full_mask.scatter_(1, logp_pos + 1, result.completion_mask.to(device, dtype=full_mask.dtype))
        pad_mask = result.completion_mask.to(device).bool()
        is_eos = (completion_ids == tok.eos_token_id) & pad_mask
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        completion_mask = ((torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1) <= eos_idx.unsqueeze(1)) & pad_mask).int()
        return outputs, full_mask, logp_pos, completion_mask

    # ---- the starting model: what the reward is made of ------------------------------------------
    states = {name: read(path) for name, path in WEIGHTS.items() if path.exists()}
    start_name = next(iter(WEIGHTS))
    start_state = states[start_name]
    if score:
        return score_models(torch, states, start_name, read, build, rollouts, reward_summary, quick,
                            positions, {"grpo": rate, "ppo": ppo_options["learning_rate"]}, ppo_options, prompt_window + longest)
    model = build(start_state).train()  # the trainers keep the policy in training mode during rollouts
    first = rollouts(model, seed=0, check_the_sum=True)
    scored = {start_name: reward_summary(first)}
    print(start_name, json.dumps({k: v for k, v in scored[start_name].items() if k != "reward_by_prompt"})[:1500], flush=True)

    shown = []
    for b in first[:3]:
        best, worst = max(range(group), key=lambda j: b["rows"][j]["total"]), min(range(group), key=lambda j: b["rows"][j]["total"])
        question = re.findall(r"<\|im_start\|>user\s+(.*?)<\|im_end\|>", b["prompts"][0], re.DOTALL)[-1]
        shown.append({"question": question, "thinking_opened": b["prompts"][0].endswith("<think>\n"),
                      "completions": [{"text": b["result"].completions[j], **{k: v for k, v in b["rows"][j].items()}} for j in (best, worst)]})

    # ---- what a rollout samples from, against the log-probabilities that are stored ---------------
    gap, outside, kept_tokens, kept_mass, stored_against_exact = [], [], [], [], []
    for b in first[:0 if steps_only else 4 if quick else SAMPLER_BATCHES]:
        result = b["result"]
        outputs, full_mask, logp_pos, completion_mask = positions(result)
        with torch.no_grad():
            logits = model(outputs, attention_mask=full_mask).logits[:, :-1, :].float()
        chosen_tokens = outputs[:, 1:].gather(1, logp_pos)
        at = logits.gather(1, logp_pos.unsqueeze(-1).expand(-1, -1, logits.size(-1)))  # [sequences, completion tokens, vocabulary]
        del logits
        plain = F.log_softmax(at, dim=-1)
        # the filters of MiniMindForCausalLM.generate, in its order: temperature, top-k, top-p
        sampled = at / temperature
        sampled[sampled < torch.topk(sampled, top_k)[0][..., -1, None]] = -float("inf")
        sorted_logits, sorted_indices = torch.sort(sampled, descending=True)
        cut = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
        sampled[cut.scatter(-1, sorted_indices, F.pad(cut[..., :-1], (1, 0)))] = -float("inf")
        kept = torch.isfinite(sampled)
        log_q = F.log_softmax(sampled, dim=-1).gather(-1, chosen_tokens.unsqueeze(-1)).squeeze(-1)
        log_p = plain.gather(-1, chosen_tokens.unsqueeze(-1)).squeeze(-1)
        on = completion_mask.bool()
        inside = on & torch.isfinite(log_q)
        gap += (log_q - log_p)[inside].tolist()
        outside.append(((on & ~torch.isfinite(log_q)).sum() / on.sum()).item())
        kept_tokens += kept.sum(-1)[on].float().tolist()
        kept_mass += (plain.exp() * kept).sum(-1)[on].tolist()
        stored_against_exact += (result.per_token_logps.to(device).float() - log_p)[on].abs().tolist()
        del at, plain, sampled, kept
    sampling = None if steps_only else {
        "temperature": temperature, "top_p": top_p, "top_k": top_k, "repetition_penalty": penalty, "tokens": len(gap),
        "mean_gap_between_the_sampling_and_the_stored_log_probability": mean(gap),
        "median_gap": sorted(gap)[len(gap) // 2],
        "mean_tokens_left_to_sample_from": mean(kept_tokens), "median_tokens_left_to_sample_from": sorted(kept_tokens)[len(kept_tokens) // 2],
        "share_of_positions_with_one_token_left": mean([k == 1 for k in kept_tokens]),
        "mean_probability_of_the_kept_tokens_before_filtering": mean(kept_mass),
        "share_of_sampled_tokens_outside_the_kept_set_when_recomputed_in_32_bit": mean(outside),
        "mean_difference_of_the_stored_log_probability_from_32_bit": mean(stored_against_exact),
    }
    print("sampling", sampling, flush=True)

    # ---- the update: the ratio it sees, the two losses, and a second look at the same rollout ------
    def group_advantages(rows):
        rewards = torch.tensor([r["total"] for r in rows], device=device, dtype=torch.float32)
        grouped = rewards.view(-1, group)
        mean_r = grouped.mean(dim=1).repeat_interleave(group)
        std_r = grouped.std(dim=1, unbiased=False).repeat_interleave(group)
        return (rewards - mean_r) / (std_r + 1e-4)

    def log_probs_now(policy, reference, result, enabled=True):
        outputs, full_mask, logp_pos, completion_mask = positions(result)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled):
            res = policy(outputs, attention_mask=full_mask)
            per_token = F.log_softmax(res.logits[:, :-1, :], dim=-1).gather(2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)
        with torch.no_grad():
            ref = F.log_softmax(reference(outputs, attention_mask=full_mask).logits[:, :-1, :], dim=-1).gather(2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)
        return per_token, ref, completion_mask

    def loss_of(kind, per_token, old, ref, advantages, completion_mask):
        # the lines of grpo_train_epoch
        kl_div = ref - per_token
        per_token_kl = torch.exp(kl_div) - kl_div - 1
        ratio = torch.exp(per_token - old)
        if kind == "cispo":
            clamped_ratio = torch.clamp(ratio, max=epsilon_high).detach()
            per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token - beta * per_token_kl)
        else:
            clipped_ratio = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)
            per_token_loss = -(torch.min(ratio * advantages.unsqueeze(1), clipped_ratio * advantages.unsqueeze(1)) - beta * per_token_kl)
        return ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1)).mean()

    def flat_gradient(policy, loss):
        return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, list(policy.parameters()), allow_unused=True, retain_graph=True) if g is not None])

    def ratio_summary(now, old, completion_mask):
        log_ratio = (now.float() - old.float())[completion_mask.bool()]
        ratio = log_ratio.exp()
        return {"largest_log_ratio": log_ratio.abs().max().item(), "mean_size_of_the_log_ratio": log_ratio.abs().mean().item(),
                "lowest_ratio": ratio.min().item(), "highest_ratio": ratio.max().item(),
                "share_outside_the_clip": ((ratio - 1).abs() > epsilon).float().mean().item(),
                "share_above_the_upper_limit": (ratio > epsilon_high).float().mean().item(),
                "approximate_kl": (0.5 * log_ratio ** 2).mean().item()}

    reference = build(start_state).eval().requires_grad_(False)
    engine = TorchRolloutEngine(policy_model=model, tokenizer=tok, device=device, autocast_ctx=autocast())
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    start_weights = [p.detach().clone() for p in model.parameters()]
    total_weights = sum(p.numel() for p in start_weights)
    updates = []
    # Only in "steps": a pass with gradients over twelve completions of full length does not fit beside the other jobs on one card.
    for step, b in enumerate(first if steps_only else [], start=1):
        result = b["result"]
        advantages = group_advantages(b["rows"])
        # The engine stores the log-probabilities of the sampled tokens from one more forward pass of
        # the same weights. Here that pass is made again with the current weights, as a trainer's next rollout would.
        with torch.no_grad(), autocast():
            from trainer.rollout_engine import compute_per_token_logps
            outputs, full_mask, _, _ = positions(result)
            old = compute_per_token_logps(model, outputs, result.completion_ids.size(1), attention_mask=full_mask).detach()
        per_token, ref, completion_mask = log_probs_now(model, reference, result)
        entry = {"step": step, "advantage_mean": advantages.mean().item(), "advantage_standard_deviation": advantages.std().item(),
                 "ratio_at_the_update": ratio_summary(per_token.detach(), old, completion_mask),
                 "logged_kl_to_the_reference": (((ref - per_token.detach()) * completion_mask).sum() / completion_mask.sum().clamp(min=1)).item()}
        losses = {kind: loss_of(kind, per_token, old, ref, advantages, completion_mask) for kind in ("grpo", "cispo")}
        gradients = {kind: flat_gradient(model, loss) for kind, loss in losses.items()}
        entry["loss"] = {kind: loss.item() for kind, loss in losses.items()}
        entry["gradient_length"] = {kind: g.norm().item() for kind, g in gradients.items()}
        entry["cosine_between_the_gradients_of_the_two_losses"] = (torch.dot(gradients["grpo"], gradients["cispo"]) / (gradients["grpo"].norm() * gradients["cispo"].norm())).item()
        # one step of the trainer's optimizer on the default loss, then the same rollout again
        with torch.no_grad():
            pre32, _, _ = log_probs_now(model, reference, result, enabled=False)
        optimizer.zero_grad(set_to_none=True)
        losses["cispo"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        del gradients, losses
        with torch.no_grad():
            again16, _, _ = log_probs_now(model, reference, result)
            again32, _, _ = log_probs_now(model, reference, result, enabled=False)
            entry["second_look_as_the_trainer_computes_it"] = ratio_summary(again16, old, completion_mask)
            entry["second_look_in_32_bit"] = ratio_summary(again32, pre32, completion_mask)
            entry["share_of_weights_changed_so_far"] = sum(int((p != s).sum()) for p, s in zip(model.parameters(), start_weights)) / total_weights
            entry["share_changed_as_the_16_bit_forward_pass_sees_them"] = sum(int((p.to(torch.bfloat16) != s.to(torch.bfloat16)).sum()) for p, s in zip(model.parameters(), start_weights)) / total_weights
        if steps_only:
            # A second pass over the same rollout. This trainer never makes one and PPO does. The ratio is no
            # longer 1 there, so the two losses can part. Their gradients, as the trainer would compute them
            # and with everything in 32 bits.
            entry["two_losses_at_a_second_pass"] = {}
            for label, enabled, stored in (("as_the_trainer_computes_it", True, old), ("in_32_bit", False, pre32)):
                now, ref_now, _ = log_probs_now(model, reference, result, enabled=enabled)
                both = {kind: flat_gradient(model, loss_of(kind, now, stored, ref_now, advantages, completion_mask)) for kind in ("grpo", "cispo")}
                ratio = torch.exp(now.detach().float() - stored.float())
                positive = (advantages > 0).unsqueeze(1)
                removed = ((positive & (ratio > 1 + epsilon)) | (~positive & (ratio < 1 - epsilon)))[completion_mask.bool()]
                entry["two_losses_at_a_second_pass"][label] = {
                    "cosine_between_the_gradients": (torch.dot(both["grpo"], both["cispo"]) / (both["grpo"].norm() * both["cispo"].norm())).item(),
                    "gradient_length": {kind: g.norm().item() for kind, g in both.items()},
                    "share_of_tokens_whose_gradient_the_clip_removes": removed.float().mean().item(),
                    "share_of_tokens_above_the_upper_limit": (ratio > epsilon_high)[completion_mask.bool()].float().mean().item()}
                del now, ref_now, both
        updates.append(entry)
        print("update", json.dumps(entry)[:1400], flush=True)
    del optimizer, start_weights, engine

    if steps_only:
        del model
        torch.cuda.empty_cache()
        ppo_steps = steps_of_ppo(torch, F, tok, prompts, ppo_options, longest, temperature, start_state, build, reference, reward_model, quick)
        result = {"longest_completion": longest, "grpo": updates, "ppo": ppo_steps}
        target = DATA / "policy_gradients_steps_quick.json" if quick else STEPS
        target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("wrote", target)
        return

    # ---- the released weights of the two trainers, on the same prompts ----------------------------
    released = {}
    for name, state in states.items():
        if name == start_name:
            continue
        released[name] = {"share_of_stored_values_equal_to_the_starting_file": sum(int((state[k] == start_state[k]).sum()) for k in start_state) / sum(v.numel() for v in start_state.values()),
                          "mean_move_of_a_stored_value": sum(float((state[k] - start_state[k]).abs().sum()) for k in start_state) / sum(v.numel() for v in start_state.values())}
        if not quick:
            other = build(state).train()
            scored[name] = reward_summary(rollouts(other, seed=0))
            difference = [a - b for a, b in zip(scored[name]["reward_by_prompt"], scored[start_name]["reward_by_prompt"])]
            released[name]["reward_difference_by_prompt"] = mean(difference)
            released[name]["reward_difference_standard_error"] = stderr(difference)
            del other
        print(name, released[name], json.dumps({k: v for k, v in scored.get(name, {}).items() if k != "reward_by_prompt"})[:900], flush=True)
    # the same model sampled a second time, with another seed: how far two sets of rollouts of one model differ
    if not quick:
        second = reward_summary(rollouts(build(start_state).train(), seed=1))
        difference = [a - b for a, b in zip(second["reward_by_prompt"], scored[start_name]["reward_by_prompt"])]
        scored[start_name + ", sampled again"] = second
        released["the starting model sampled again"] = {"reward_difference_by_prompt": mean(difference), "reward_difference_standard_error": stderr(difference)}
        print("sampled again", released["the starting model sampled again"], flush=True)

    result = {
        "defaults": {"group": group, "batch_size": batch_size, "prompt_window": prompt_window, "longest_completion": longest, "beta": beta, "epsilon": epsilon,
                     "epsilon_high": epsilon_high, "learning_rate": rate, "grad_clip": clip, "thinking_ratio": thinking_ratio,
                     "loss_type": re.search(r'--loss_type", type=str, default="(\w+)"', grpo).group(1), "ppo": ppo_options},
        "prompts_in_the_file": sum(1 for _ in open(SOURCE, "rb")),
        "scored": scored, "examples": shown, "sampling": sampling, "released": released,
        "advantage_standard_deviation_by_construction": math.sqrt(batch_size * group / (batch_size * group - 1)),
    }
    target = DATA / "policy_gradients_before_quick.json" if quick else BEFORE
    target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", target)


def score_models(torch, states, start_name, read, build, rollouts, reward_summary, quick, positions, rates, ppo_options, window):
    """Sample from the starting model, the released weights and every finished run of the lesson on the scoring prompts, and score the samples.

    A run is scored from the 16-bit file it saved, which is what anyone would load afterwards. A run at the
    default rates is scored from the trainer's 32-bit weights as well, because its 16-bit file may hold
    almost nothing of what the run did. For a PPO run the trained critic is tested on the same samples.
    """
    from model.model_minimind import MiniMindConfig
    from trainer import train_ppo

    folder = SCORES.parent / (SCORES.name + "_quick") if quick else SCORES
    folder.mkdir(parents=True, exist_ok=True)
    start = states[start_name]
    total = sum(v.numel() for v in start.values())
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    split = json.loads(SPLIT.read_text(encoding="utf-8"))

    def write(name, record):
        (folder / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("scored", name, json.dumps({k: v for k, v in record["scored"].items() if k not in ("reward_by_prompt", "by_prompt")})[:700], flush=True)

    def samples(batches):
        """The first completion of each of the first four prompts, as it was sampled: not chosen for being good or bad."""
        out = []
        for b in batches[:2]:
            per_prompt = len(b["rows"]) // len(b["prompts"])
            for i, prompt in enumerate(b["prompts"]):
                row = b["rows"][i * per_prompt]
                out.append({"question": re.findall(r"<\|im_start\|>user\s+(.*?)<\|im_end\|>", prompt, re.DOTALL)[-1], "thinking_opened": prompt.endswith("<think>\n"),
                            "text": b["result"].completions[i * per_prompt], "reward": row["total"], "tokens": row["tokens"], "ended": row["ended"]})
        return out

    def critic_against_the_reward(critic, batches):
        """Does the critic's value at a token say more about the reward its completion will get than one constant does?"""
        marks = {"the first token": 0.0, "a quarter of the way": 0.25, "halfway": 0.5, "three quarters of the way": 0.75, "the last token": 1.0}
        values, rewards = {m: [] for m in marks}, []
        for b in batches:
            outputs, full_mask, logp_pos, _ = positions(b["result"])
            with torch.no_grad():
                v = critic(input_ids=outputs, attention_mask=full_mask).gather(1, logp_pos)
            for i, n in enumerate(b["lengths"].tolist()):
                for m, share in marks.items():
                    values[m].append(v[i, round(share * (n - 1))].item())
            rewards += [r["total"] for r in b["rows"]]
        centre = mean(rewards)
        spread = mean([(r - centre) ** 2 for r in rewards])
        out = {"completions": len(rewards), "mean_reward": centre, "variance_of_the_reward": spread, "at": []}
        for m in marks:
            v = values[m]
            error = mean([(a - r) ** 2 for a, r in zip(v, rewards)])
            v_centre = mean(v)
            v_spread = mean([(a - v_centre) ** 2 for a in v])
            together = mean([(a - v_centre) * (r - centre) for a, r in zip(v, rewards)])
            out["at"].append({"where": m, "mean_value": v_centre, "standard_deviation_of_the_value": v_spread ** 0.5, "mean_squared_error": error,
                              "share_of_the_reward_s_variance_explained": 1 - error / spread,
                              "correlation_with_the_reward": together / (v_spread * spread) ** 0.5 if v_spread > 0 else None})
        return out

    def new_critic(state):
        critic = train_ppo.CriticModel(MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=window))
        critic.load_state_dict(state, strict=False)
        return critic.to("cuda").eval()

    for name, state in states.items():
        if not (folder / f"{name}.json").exists():
            batches = rollouts(build(state).train(), seed=0)
            write(name, {"name": name, "scored": reward_summary(batches), "samples": samples(batches)})
            del batches

    for name, trainer, factor, _ in LESSON_RUNS:
        info, resume_path, saved_path = RUNS / name / "run.json", REPO / "checkpoints" / f"{name}_768_resume.pth", REPO / "out" / f"{name}_768.pth"
        if (folder / f"{name}.json").exists() or not info.exists() or json.loads(info.read_text(encoding="utf-8"))["exit_code"] != 0:
            continue
        kind = "ppo" if trainer == "train_ppo.py" else "grpo"
        resume = torch.load(resume_path, map_location="cpu", weights_only=True)
        weights32, saved = {k: v.float() for k, v in resume["model"].items()}, read(saved_path)
        optimizer_steps = split["steps"] * (ppo_options["ppo_update_iters"] if kind == "ppo" else 1)
        record = {"name": name, "trainer": trainer, "times_the_default_rates": factor, "learning_rate": rates[kind] * factor,
                  "summed_learning_rates": sum(cosine_rates(rates[kind] * factor, optimizer_steps)),
                  "mean_move_of_a_weight": sum(float((weights32[k] - start[k]).abs().sum()) for k in start) / total,
                  "largest_move_of_a_weight": max(float((weights32[k] - start[k]).abs().max()) for k in start),
                  "share_of_weights_unchanged_in_32_bit": sum(int((weights32[k] == start[k]).sum()) for k in start) / total,
                  "share_of_stored_values_equal_to_the_starting_file": sum(int((saved[k] == start[k]).sum()) for k in start) / total}
        batches = rollouts(build(saved).train(), seed=0)
        record["scored"], record["samples"] = reward_summary(batches), samples(batches)
        if kind == "ppo":
            torch.manual_seed(42)
            untrained = new_critic({k: v for k, v in start.items()})
            record["critic"] = {"trained": critic_against_the_reward(new_critic({k: v.float() for k, v in resume["critic_model"].items()}), batches),
                                "before_training": critic_against_the_reward(untrained, batches)}
            del untrained
        del batches
        if factor == 1:
            record["scored_from_the_32_bit_weights"] = reward_summary(rollouts(build(weights32).train(), seed=0))
        write(name, record)


def parse_log(path):
    """The trainer's log lines as columns, and the lines --debug_log_ratio adds to PPO's."""
    columns, ratio = {}, {"step": [], "largest_log_ratio": [], "mean_size_of_the_log_ratio": []}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        found = re.match(r"Epoch:\[\d+/\d+\]\((\d+)/\d+\), (.*)", line)
        if found:
            columns.setdefault("step", []).append(int(found.group(1)))
            for key, value in re.findall(r"([A-Za-z_ ]+): (-?[\d.]+)", found.group(2)):
                columns.setdefault(key.strip().lower().replace(" ", "_"), []).append(float(value))
        found = re.match(r"\[DBG log_ratio\] step=(\d+) max\|lr\|=(\S+) mean\|lr\|=(\S+)", line)
        if found:
            ratio["step"].append(int(found.group(1)))
            ratio["largest_log_ratio"].append(float(found.group(2)))
            ratio["mean_size_of_the_log_ratio"].append(float(found.group(3)))
    return columns, ratio if ratio["step"] else None


def prompts_met_in_fine_tuning():
    """Count the prompts of this lesson that are a conversation of the file the starting model was fine-tuned on, without its last message. Needs no GPU; kept on disk after the first count."""
    fine_tuning = REPO / "dataset" / "sft_t2t_mini.jsonl"
    if MET.exists():
        return json.loads(MET.read_text(encoding="utf-8"))
    if not fine_tuning.exists() or not PROMPTS.exists():
        return None
    turns = lambda messages: tuple((m["role"], m["content"]) for m in messages if m["role"] != "system")  # noqa: E731
    read = lambda path: [turns(json.loads(line)["conversations"][:-1]) for line in open(path, encoding="utf-8")]  # noqa: E731  the last message is the empty reply
    every, scoring = read(SOURCE), read(PROMPTS)
    by_opening = {}
    for prompt in set(every):
        by_opening.setdefault(prompt[0][1], []).append(prompt)
    there, answered = set(), set()
    with open(fine_tuning, encoding="utf-8") as f:
        for line in f:
            conversation = turns(json.loads(line)["conversations"])
            for prompt in by_opening.get(conversation[0][1], []) if conversation else []:
                if conversation[:-1] == prompt:
                    there.add(prompt)
                    if conversation[-1][0] == "assistant" and conversation[-1][1]:
                        answered.add(prompt)
    met = {"file": "dataset/sft_t2t_mini.jsonl", "prompts": len(every), "distinct_prompts": len(set(every)),
           "prompts_that_are_a_conversation_there_without_its_last_message": sum(p in there for p in every),
           "of_those_with_a_reply_of_the_assistant_as_that_last_message": sum(p in answered for p in every),
           "scoring_prompts": len(scoring),
           "scoring_prompts_that_are_a_conversation_there_without_its_last_message": sum(p in there for p in scoring),
           "of_those_with_a_reply_of_the_assistant_as_that_last_message_scoring": sum(p in answered for p in scoring)}
    MET.write_text(json.dumps(met, indent=2) + "\n", encoding="utf-8", newline="\n")
    return met


def weights_two_runs_ended_on(a, b):
    """Count the values that differ between the weights of two finished runs: in the 16-bit file each saved, and in the 32-bit weights of the file each would resume from. Needs no GPU."""
    import torch
    counted = {}
    for key, place, part in (("that_differ_in_the_saved_16_bit_files", "out/{}_768.pth", None), ("that_differ_in_32_bits", "checkpoints/{}_768_resume.pth", "model")):
        files = [REPO / place.format(name) for name in (a, b)]
        if not all(f.exists() for f in files):
            return None
        first, second = (torch.load(f, map_location="cpu", weights_only=True) for f in files)
        if part:
            first, second = first[part], second[part]
        counted["values"] = sum(v.numel() for v in first.values())
        counted[key] = sum(int((first[k] != second[k]).sum()) for k in first)
    return counted


def token_a_run_repeats(name, defaults, positions=8):
    """For a run whose completions never end: the token its saved weights make most probable after the first scoring prompt and at the positions after it, each time appending the most probable token. In 32 bits; needs no GPU."""
    import torch
    from transformers import AutoTokenizer

    from dataset.lm_dataset import RLAIFDataset
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    window = defaults["prompt_window"] + defaults["longest_completion"]
    random.seed(0)  # the prompt as the scoring builds it
    prompt = RLAIFDataset(str(PROMPTS), tok, max_length=window, thinking_ratio=defaults["thinking_ratio"])[0]["prompt"]
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=window))
    model.load_state_dict({k: v.float() for k, v in torch.load(REPO / "out" / f"{name}_768.pth", map_location="cpu", weights_only=True).items()})
    model.eval()
    ids, chosen, probabilities = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"], [], []
    with torch.no_grad():
        for _ in range(positions):
            p = torch.softmax(model(ids).logits[0, -1].float(), dim=-1)
            chosen.append(int(p.argmax()))
            probabilities.append(float(p.max()))
            ids = torch.cat([ids, p.argmax().view(1, 1)], dim=1)
    # the tokenizer writes a token's bytes as characters: the printable ones as themselves, the rest moved up by 256
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    byte_of = {chr(b): b for b in printable} | {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in printable)}
    raw = bytes(byte_of[c] for c in tok.convert_ids_to_tokens(chosen[0]))
    completed = []
    for last in range(0x80, 0xC0):
        try:
            completed.append((raw + bytes([last])).decode("utf-8"))
        except UnicodeDecodeError:
            pass
    # The penalty of the loss pulls towards the starting model. What does that model make of the same token written over and over?
    reference = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=window))
    reference.load_state_dict({k: v.float() for k, v in torch.load(next(iter(WEIGHTS.values())), map_location="cpu", weights_only=True).items()})
    reference.eval()
    prompt_ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    copies = min(300, window - prompt_ids.size(1))
    repeated = torch.cat([prompt_ids, torch.full((1, copies), chosen[0])], dim=1)
    with torch.no_grad():
        log_p = torch.log_softmax(reference(repeated).logits[0, prompt_ids.size(1) - 1:-1].float(), dim=-1)[:, chosen[0]]  # one number per copy
    by_the_reference = {"copies": copies, "at": [{"copy": c, "log_probability": float(log_p[c - 1])} for c in (1, 2, 5, 20, 100, 300) if c <= copies],
                        # the trainer's penalty for a token the policy is certain of: exp(d) - d - 1 with d the reference's log-probability
                        "mean_penalty_from_copy_50_on_for_a_policy_certain_of_the_token": float((log_p[49:].exp() - log_p[49:] - 1).mean()) if copies > 50 else None}
    return {"token": chosen[0], "bytes": raw.hex(" "), "decodes_by_itself_to_a_character": "�" not in tok.decode([chosen[0]]),
            "characters_that_one_more_byte_completes": len(completed), "three_of_them": completed[9:19:4] if len(completed) > 18 else completed[:3],
            "positions": positions, "positions_where_it_is_the_most_probable_token": sum(t == chosen[0] for t in chosen),
            "probability_at_the_first_position": probabilities[0], "lowest_probability_at_the_later_positions": min(probabilities[1:]),
            "the_starting_model_on_the_same_token_repeated": by_the_reference}


def origin_of_the_released_weights():
    """Do the released weights of the two trainers come from the chat model this lesson starts from? Needs no GPU.

    Two files that were trained apart from one ancestor differ from it in different places, and the
    moves each made away from it are unrelated. This lesson's own two runs at 50 times the rates,
    whose rates sum to about a default run's, show how that looks for runs known to start from this file.
    """
    import torch

    files = {"the chat model the trainers start from": WEIGHTS["the chat model the trainers start from"],
             "the released GRPO weights": WEIGHTS["the released GRPO weights"], "the released PPO weights": WEIGHTS["the released PPO weights"],
             "this lesson's GRPO run at 50 times the rates": REPO / "out" / "local_grpo_rate_x50_768.pth",
             "this lesson's PPO run at 50 times the rates": REPO / "out" / "local_ppo_rate_x50_768.pth"}
    if not all(path.exists() for path in files.values()):
        return None
    states = {name: torch.load(path, map_location="cpu", weights_only=True) for name, path in files.items()}
    start_name, grpo, ppo, own_grpo, own_ppo = list(files)
    start = states[start_name]
    groups = {"token embeddings": lambda k: k == "model.embed_tokens.weight", "normalisation gains": lambda k: "norm" in k,
              "all other weights": lambda k: "norm" not in k and "embed_tokens" not in k and not k.startswith("lm_head")}  # the output layer is the embedding table again

    def equal(a, b):
        return {group: sum(int((states[a][k] == states[b][k]).sum()) for k in start if pick(k)) / sum(start[k].numel() for k in start if pick(k)) for group, pick in groups.items()}

    def move(name):
        return torch.cat([(states[name][k].float() - start[k].float()).flatten() for k in start if groups["all other weights"](k)]).double()

    def moves(a, b):
        first, second = move(a), move(b)
        return {"first": a, "second": b, "cosine_between_the_two_moves": float(torch.dot(first, second) / (first.norm() * second.norm())),
                "mean_move_of_the_first": float(first.abs().mean()), "mean_move_of_the_second": float(second.abs().mean()),
                "mean_difference_between_the_two_files": float((first - second).abs().mean())}

    pairs = [(grpo, ppo), (grpo, start_name), (ppo, start_name), (own_grpo, own_ppo), (own_grpo, start_name), (own_ppo, start_name)]
    return {"stored_values": {group: sum(start[k].numel() for k in start if pick(k)) for group, pick in groups.items()},
            "share_of_stored_values_equal": [{"first": a, "second": b, **equal(a, b)} for a, b in pairs],
            "moves_away_from_the_starting_file": [moves(grpo, ppo), moves(own_grpo, own_ppo)]}


def weights_as_the_16_bit_forward_pass_sees_them(name):
    """How far a run moved its 32-bit weights, and how far they moved for a forward pass that rounds them to bfloat16 as the trainers' pass does. Needs no GPU."""
    import torch

    resume, start_path = REPO / "checkpoints" / f"{name}_768_resume.pth", next(iter(WEIGHTS.values()))
    if not resume.exists():
        return None
    start = {k: v.float() for k, v in torch.load(start_path, map_location="cpu", weights_only=True).items()}
    now = {k: v.float() for k, v in torch.load(resume, map_location="cpu", weights_only=True)["model"].items()}
    total = sum(v.numel() for v in start.values())
    seen = {k: (now[k].to(torch.bfloat16).float(), start[k].to(torch.bfloat16).float()) for k in start}
    return {"mean_move_of_a_weight": sum(float((now[k] - start[k]).abs().sum()) for k in start) / total,
            "mean_move_as_the_forward_pass_sees_it": sum(float((a - b).abs().sum()) for a, b in seen.values()) / total,
            "share_of_weights_the_forward_pass_sees_changed": sum(int((a != b).sum()) for a, b in seen.values()) / total}


def measure(quick=False):
    """Gather the measurements, the logs of the runs and the scores into the file the page reads. Needs no GPU."""
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    stderr = lambda v: (sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1) / len(v)) ** 0.5  # noqa: E731
    suffix = "_quick" if quick else ""
    first = json.loads((DATA / f"policy_gradients_before{suffix}.json").read_text(encoding="utf-8"))
    steps_path = DATA / f"policy_gradients_steps{suffix}.json"
    folder = SCORES.parent / (SCORES.name + suffix)
    scores = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))} if folder.exists() else {}
    start_name = next(iter(WEIGHTS))
    kept = ("length", "thinking_length", "one_closing_tag", "repetition", "reward_model", "tokens", "ended")

    def difference(a, b):
        """Mean over prompts of a minus b, each prompt's value being the mean over its completions, with the standard error over prompts."""
        out = {}
        for key in ("reward",) + kept:
            pairs = [x - y for x, y in zip(a["reward_by_prompt"] if key == "reward" else a["by_prompt"][key], b["reward_by_prompt"] if key == "reward" else b["by_prompt"][key])]
            out[key] = {"difference": mean(pairs), "standard_error": stderr(pairs)}
        return out

    def trimmed(summary):
        return {k: v for k, v in summary.items() if k not in ("reward_by_prompt", "by_prompt")}

    base = scores.get(start_name, {}).get("scored")
    models, missing = [], []
    for name in list(WEIGHTS)[1:]:
        if name in scores and base:
            models.append({"name": name, "kind": "released", "scored": trimmed(scores[name]["scored"]), "samples": scores[name]["samples"],
                           "against_the_start": difference(scores[name]["scored"], base)})
    commands = {c[0]: c for c in run_commands()}
    for name, trainer, factor, _ in LESSON_RUNS:
        info = RUNS / name / "run.json"
        if not info.exists() or json.loads(info.read_text(encoding="utf-8"))["exit_code"] != 0:
            missing.append(name)
            continue
        run = json.loads(info.read_text(encoding="utf-8"))
        columns, ratio = parse_log(RUNS / name / "train.log")
        rewards, tenth = columns["reward"], max(1, len(columns["reward"]) // 4)
        record = {"name": name, "kind": "run", "trainer": trainer, "times_the_default_rates": factor, "command": LAUNCH + " " + " ".join(commands[name]),
                  "seconds": run["seconds"], "log": columns, "log_ratio_at_the_first_pass": ratio,
                  "logged_reward": {"first_quarter": mean(rewards[:tenth]), "first_quarter_standard_error": stderr(rewards[:tenth]),
                                    "last_quarter": mean(rewards[-tenth:]), "last_quarter_standard_error": stderr(rewards[-tenth:]), "steps_in_a_quarter": tenth}}
        if "approx_kl" in columns:
            limit = first["defaults"]["ppo"]["early_stop_kl"]
            record["early_stops"] = {"limit": limit, "steps": len(columns["approx_kl"]),
                                     "steps_whose_logged_value_is_above_the_limit": sum(v > limit for v in columns["approx_kl"]),
                                     "steps_whose_logged_value_rules_a_stop_out": sum(v <= limit / first["defaults"]["ppo"]["ppo_update_iters"] for v in columns["approx_kl"])}
        if name in scores and base:
            got = scores[name]
            record.update({k: got[k] for k in got if k not in ("name", "trainer", "times_the_default_rates", "scored", "scored_from_the_32_bit_weights")})
            record["scored"], record["against_the_start"] = trimmed(got["scored"]), difference(got["scored"], base)
            if "scored_from_the_32_bit_weights" in got:
                record["scored_from_the_32_bit_weights"] = trimmed(got["scored_from_the_32_bit_weights"])
                record["the_32_bit_weights_against_the_start"] = difference(got["scored_from_the_32_bit_weights"], base)
                # That scoring ran the trainers' 16-bit forward pass over the 32-bit weights, so what it saw is measured too.
                record["the_32_bit_weights_as_the_forward_pass_sees_them"] = None if quick else weights_as_the_16_bit_forward_pass_sees_them(name)
            if got["scored"]["share_ended"] == 0 and not quick:
                cap, lengths = json.loads(SPLIT.read_text(encoding="utf-8"))["longest_completion"], columns["avg_response_len"]
                record["never_ends"] = token_a_run_repeats(name, first["defaults"]) | {
                    "last_logged_step_with_a_completion_under_the_cap": max((s for s, v in zip(columns["step"], lengths) if v < cap), default=0),
                    "logged_steps": len(lengths)}
        models.append(record)

    logs = {m["name"]: m["log"] for m in models if m["kind"] == "run"}
    pairs = []
    for a, b, what in (("local_grpo_rate_x50_again", "local_grpo_rate_x50", "the same command twice"), ("local_ppo_rate_x50_again", "local_ppo_rate_x50", "the same command twice"),
                       ("local_grpo_clip_loss_rate_x50", "local_grpo_rate_x50", "the clipped loss against the default loss"), ("local_grpo_rate_x50", "local_ppo_rate_x50", "one trainer against the other")):
        if a not in logs or b not in logs:
            continue
        pair = {"first": a, "second": b, "what": what, "weights": weights_two_runs_ended_on(a, b),
                "logged_columns_that_differ": sorted(k for k in logs[a] if k in logs[b] and logs[a][k] != logs[b][k]) if what != "one trainer against the other" else None}
        if a in scores and b in scores:
            pair["first_minus_second"] = difference(scores[a]["scored"], scores[b]["scored"])
        pairs.append(pair)

    result = {"defaults": first["defaults"], "prompts_in_the_file": first["prompts_in_the_file"],
              "split": json.loads(SPLIT.read_text(encoding="utf-8")) if SPLIT.exists() else None,
              "prompts_met_in_fine_tuning": prompts_met_in_fine_tuning(),
              "start": first["scored"][start_name] | {"reward_by_prompt": None}, "examples": first["examples"],
              "sampling": first["sampling"] | {"completions": (4 if quick else SAMPLER_BATCHES) * first["defaults"]["batch_size"] * first["defaults"]["group"]},
              "origin_of_the_released_weights": None if quick else origin_of_the_released_weights(),
              "released_in_the_first_measurement": {k: v for k, v in first["released"].items()},
              "scored_in_the_first_measurement": {k: trimmed(v) for k, v in first["scored"].items() if k != start_name},
              "advantage_standard_deviation_by_construction": first["advantage_standard_deviation_by_construction"],
              "start_scored_again": {"scored": trimmed(base), "samples": scores[start_name]["samples"], "against_the_first_measurement": {"difference": mean([x - y for x, y in zip(base["reward_by_prompt"], first["scored"][start_name]["reward_by_prompt"])]),
                                                                                              "standard_error": stderr([x - y for x, y in zip(base["reward_by_prompt"], first["scored"][start_name]["reward_by_prompt"])])}} if base else None,
              # A record of the steps written before the comparison of the released files moved here holds a key that is no longer used.
              "single_updates": {k: v for k, v in json.loads(steps_path.read_text(encoding="utf-8")).items() if k != "released"} if steps_path.exists() else None,
              "models": models, "pairs": pairs, "missing_runs": missing}
    target = RESULT.with_name("policy_gradients_quick.json") if quick else RESULT
    target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", target, "models", [m["name"] for m in models], "missing", missing)


def steps_of_ppo(torch, F, tok, prompts, options, longest, temperature, start_state, build, reference, reward_model, quick):
    """The lines of ppo_train_epoch for a few steps, with what the trainer's log averages away kept apart."""
    from torch.nn.utils import clip_grad_norm_

    from model.model_minimind import MiniMindConfig
    from trainer import train_ppo
    from trainer.rollout_engine import TorchRolloutEngine

    device = "cuda"
    train_ppo.args = SimpleNamespace(device=device)  # what calculate_rewards reads from the trainer's options
    autocast = lambda enabled=True: torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled)  # noqa: E731
    gamma, lam, clip_epsilon, kl_coef = options["gamma"], options["lam"], options["clip_epsilon"], options["kl_coef"]
    torch.manual_seed(42)
    actor = build(start_state).train()
    critic = train_ppo.CriticModel(MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=options["prompt_window"] + longest))
    critic.load_state_dict({k: v.half() for k, v in start_state.items()}, strict=False)  # the trainer loads the 16-bit file into 32-bit weights
    critic = critic.to(device).train()
    engine = TorchRolloutEngine(policy_model=actor, tokenizer=tok, device=device, autocast_ctx=autocast())
    # The trainer's schedule moves the two rates by less than a part in a million over these steps, so they are held fixed here.
    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=options["learning_rate"])
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=options["critic_learning_rate"])
    total = sum(p.numel() for p in actor.parameters())
    batch_size = options["batch_size"]
    edges = (0, 1, 10, 50, 100)
    names = ("the last token", "1 to 9 tokens before it", "10 to 49", "50 to 99", "100 or more")
    steps = []
    for step, start in enumerate(range(0, len(prompts), batch_size), start=1):
        batch = prompts[start:start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=options["prompt_window"], padding_side="left").to(device)
        rollout = engine.rollout(prompt_ids=enc.input_ids, attention_mask=enc.attention_mask, num_generations=1, max_new_tokens=longest, temperature=temperature)
        gen_out, completion_ids = rollout.output_ids, rollout.completion_ids
        prompt_lens = rollout.prompt_lens.to(device)
        old_resp_logp = rollout.per_token_logps.to(device)
        rewards = train_ppo.calculate_rewards(batch, rollout.completions, reward_model)
        full_mask = (gen_out != tok.pad_token_id).long()
        labels = gen_out[:, 1:].clone()
        B = len(batch)
        resp_idx = torch.arange(completion_ids.size(1), device=device).unsqueeze(0)
        logp_pos = prompt_lens.unsqueeze(1) - 1 + resp_idx
        resp_pad_mask = rollout.completion_mask.to(device).bool()
        full_mask.scatter_(1, logp_pos + 1, resp_pad_mask.to(full_mask.dtype))
        resp_lengths = resp_pad_mask.sum(dim=1)
        valid_resp = resp_lengths > 0
        eos_mask = completion_ids.eq(tok.eos_token_id) & resp_pad_mask
        has_eos, eos_pos = eos_mask.any(dim=1), torch.argmax(eos_mask.int(), dim=1)
        resp_lengths = torch.where(has_eos, eos_pos + 1, resp_lengths).long().clamp(min=1)
        mask = ((resp_idx < resp_lengths.unsqueeze(1)) & resp_pad_mask).float()
        on = mask.bool()

        def log_probs(enabled):
            with torch.no_grad(), autocast(enabled):
                logits = actor(input_ids=gen_out, attention_mask=full_mask).logits[:, :-1]
                return F.log_softmax(logits.float(), dim=-1).gather(2, labels.unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)

        with torch.no_grad():
            old_values = critic(input_ids=gen_out, attention_mask=full_mask).gather(1, logp_pos) * mask
            ref_logp = F.log_softmax(reference(input_ids=gen_out, attention_mask=full_mask).logits[:, :-1], dim=-1).gather(2, labels.unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)
            token_rewards = torch.zeros_like(old_resp_logp)
            last_idx = resp_lengths - 1
            token_rewards[torch.arange(B, device=device)[valid_resp], last_idx[valid_resp]] += rewards[valid_resp]
            gen_len, lastgaelam, advs_rev = old_values.size(1), torch.zeros(B, device=device), []
            for t in reversed(range(gen_len)):
                nv = old_values[:, t + 1] if t < gen_len - 1 else 0.0
                delta = token_rewards[:, t] + gamma * nv - old_values[:, t]
                lastgaelam = delta + gamma * lam * lastgaelam
                advs_rev.append(lastgaelam)
            raw = torch.stack(advs_rev[::-1], dim=1)
            returns = raw + old_values
            adv_mean = (raw * mask).sum() / mask.sum().clamp(min=1)
            adv_var = ((raw - adv_mean) ** 2 * mask).sum() / mask.sum().clamp(min=1)
            advantages = (raw - adv_mean) * torch.rsqrt(adv_var + 1e-8) * mask
            # What the reward alone contributes to each token's advantage, and what the critic's values contribute.
            distance = (last_idx.unsqueeze(1) - resp_idx).clamp(min=0)
            from_reward = (gamma * lam) ** distance.float() * rewards.unsqueeze(1) * mask
            from_critic = (raw - from_reward) * mask
            old32 = log_probs(False)
        entry = {"step": step, "reward": rewards.mean().item(), "rewards": rewards.tolist(), "tokens": resp_lengths.tolist(),
                 "value_of_a_token": {"mean": old_values[on].mean().item(), "standard_deviation": old_values[on].std().item()},
                 "share_of_tokens_where_the_critic_s_part_is_the_larger": (from_critic.abs() > from_reward.abs())[on].float().mean().item(),
                 "advantage_before_it_is_normalised": [], "passes": []}
        for low, high, name in zip(edges, edges[1:] + (10 ** 9,), names):
            here = on & (distance >= low) & (distance < high)
            if here.any():
                entry["advantage_before_it_is_normalised"].append({
                    "tokens_from_the_end": name, "tokens": int(here.sum()), "mean_size_of_the_reward_s_part": from_reward[here].abs().mean().item(),
                    "mean_size_of_the_critic_s_part": from_critic[here].abs().mean().item(), "mean_size": raw[here].abs().mean().item()})

        stop = False
        for ppo_epoch in range(options["ppo_update_iters"]):
            if stop:
                break
            inds = torch.randperm(B, device=device)
            now32 = log_probs(False)
            mb_values = critic(input_ids=gen_out[inds], attention_mask=full_mask[inds]).gather(1, logp_pos[inds])
            with autocast():
                res = actor(input_ids=gen_out[inds], attention_mask=full_mask[inds])
                mb_logp = F.log_softmax(res.logits[:, :-1], dim=-1).gather(2, labels[inds].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos[inds])
            log_ratio = mb_logp - old_resp_logp[inds]
            approx_kl = (0.5 * (log_ratio ** 2) * mask[inds]).sum() / mask[inds].sum().clamp(min=1)
            if approx_kl.detach() > options["early_stop_kl"]:
                stop = True
            ratio = torch.exp(log_ratio)
            clipfrac = (((ratio - 1.0).abs() > clip_epsilon).float() * mask[inds]).sum() / mask[inds].sum().clamp(min=1)
            kl_ref_penalty = ((torch.exp(ref_logp[inds] - mb_logp) - (ref_logp[inds] - mb_logp) - 1.0) * mask[inds]).sum() / mask[inds].sum().clamp(min=1)
            policy_loss = ((torch.max(-advantages[inds] * ratio, -advantages[inds] * torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon))
                            * mask[inds]).sum() / mask[inds].sum().clamp(min=1) + kl_coef * kl_ref_penalty)
            value_loss = 0.5 * (torch.max((mb_values - returns[inds]) ** 2,
                                          (torch.clamp(mb_values, old_values[inds] - options["cliprange_value"], old_values[inds] + options["cliprange_value"]) - returns[inds]) ** 2)
                                * mask[inds]).sum() / mask[inds].sum().clamp(min=1)
            loss = (policy_loss + options["vf_coef"] * value_loss) * (0.0 if stop else 1.0)
            earlier = [p.detach().clone() for p in actor.parameters()]
            loss.backward()
            actor_gradient = clip_grad_norm_(actor.parameters(), options["grad_clip"]).item()
            critic_gradient = clip_grad_norm_(critic.parameters(), options["grad_clip"]).item()
            actor_optimizer.step()
            critic_optimizer.step()
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()
            log_ratio32 = (now32 - old32)[on]
            entry["passes"].append({
                "pass": ppo_epoch + 1, "stopped_early": stop, "approximate_kl": approx_kl.item(), "approximate_kl_in_32_bit": (0.5 * log_ratio32 ** 2).mean().item(),
                "share_outside_the_clip": clipfrac.item(), "share_outside_the_clip_in_32_bit": ((log_ratio32.exp() - 1).abs() > clip_epsilon).float().mean().item(),
                "largest_log_ratio": log_ratio.detach()[mask[inds].bool()].abs().max().item(), "kl_penalty_to_the_reference": kl_ref_penalty.item(),
                "policy_loss": policy_loss.item(), "value_loss": value_loss.item(),
                "gradient_length": {"actor": actor_gradient, "critic": critic_gradient},
                "mean_move_of_a_weight_in_learning_rates": sum(float((p - e).abs().sum()) for p, e in zip(actor.parameters(), earlier)) / total / options["learning_rate"],
                "share_of_weights_changed_as_the_16_bit_forward_pass_sees_them": sum(int((p.to(torch.bfloat16) != e.to(torch.bfloat16)).sum()) for p, e in zip(actor.parameters(), earlier)) / total})
            del earlier, res, mb_logp, loss
        passes = entry["passes"]
        entry["as_the_trainer_logs_it"] = {"approx_kl": sum(p["approximate_kl"] for p in passes) / len(passes), "clip_fraction": sum(p["share_outside_the_clip"] for p in passes) / len(passes),
                                           "kl_ref": sum(p["kl_penalty_to_the_reference"] for p in passes) / len(passes), "critic_loss": sum(p["value_loss"] for p in passes) / len(passes)}
        steps.append(entry)
        print("ppo step", json.dumps(entry)[:1800], flush=True)
    return steps


if __name__ == "__main__":
    if sys.argv[1:] in (["before"], ["before", "quick"]):
        before(quick="quick" in sys.argv)
    elif sys.argv[1:] in (["steps"], ["steps", "quick"]):
        before(quick="quick" in sys.argv, steps_only=True)
    elif sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] in (["score"], ["score", "quick"]):
        before(quick="quick" in sys.argv, score=True)
    elif sys.argv[1:] in ([], ["quick"]):
        measure(quick="quick" in sys.argv)
    else:
        sys.exit(__doc__)
