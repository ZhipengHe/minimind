"""Lesson 11: what a run of preference tuning changes, and what three kinds of rounding do to it.

Run from the repository root:

    uv run --python .venv python learn/lab/dpo.py prepare   # split the pairs, print the runs
    uv run --python .venv python learn/lab/dpo.py           # measure, after the runs

The first command holds a part of the preference pairs back and writes a training file for the
runs. The second reads whatever runs exist under out/runs/ and writes
learn/public/results/dpo.json.
"""
import json
import math
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8")

SOURCE = REPO / "dataset" / "dpo.jsonl"
DATA = REPO / "out" / "data"
TRAIN, HELD_OUT, SPLIT = DATA / "dpo_train.jsonl", DATA / "dpo_heldout.jsonl", DATA / "dpo_split.json"
CONVERSATIONS = DATA / "distill_heldout.jsonl"  # fine-tuning conversations, written by lesson 10's script
HELD_OUT_SIZE = 1000
LAUNCH = "uv run --python .venv python learn/lab/run_trainer.py"
KEEP = "500,1000,2000,4000"
# name, the learning rate as a multiple of the trainer's default
LESSON_RUNS = [
    ("local_dpo_default", 1),
    ("local_dpo_default_again", 1),
    ("local_dpo_rate_x10", 10),
    ("local_dpo_rate_x100", 100),
    ("local_dpo_rate_x1000", 1000),
]

RUNS = REPO / "out" / "runs"
OUT = REPO / "learn" / "public" / "results" / "dpo.json"
DENSE = REPO / "out" / "full_sft_768.pth"
NEW_TOKENS = 64
FIRST_STEPS = 20
QUESTIONS = [("What is the capital of France?", None), ("How do plants make their food?", None), ("中国的首都是哪里？", "What is the capital of China?")]
LOG_LINE = re.compile(r"Epoch:\[\d+/\d+\]\((\d+)/\d+\), loss: ([\d.]+), dpo_loss: ([\d.]+)")


def trainer_default(text, name, kind=float):
    return kind(re.search(rf"--{name}['\"], (?:type=\w+, )?default=([\w.\-]+)", text).group(1))


def prepare():
    """Hold a random part of the pairs back and write the rest as the training file. Lines are copied unchanged."""
    trainer = (REPO / "trainer" / "train_dpo.py").read_text(encoding="utf-8")
    batch, rate = trainer_default(trainer, "batch_size", int), trainer_default(trainer, "learning_rate")
    with open(SOURCE, "rb") as f:
        lines = f.readlines()
    held = set(random.Random(0).sample(range(len(lines)), HELD_OUT_SIZE))
    identical = chinese = 0
    DATA.mkdir(parents=True, exist_ok=True)
    with open(HELD_OUT, "wb") as h, open(TRAIN, "wb") as t:
        for index, line in enumerate(lines):
            pair = json.loads(line)
            identical += pair["chosen"][-1]["content"] == pair["rejected"][-1]["content"]
            chinese += any("一" <= c <= "鿿" for c in pair["chosen"][0]["content"])
            (h if index in held else t).write(line.rstrip(b"\r\n") + b"\n")
    train = len(lines) - len(held)
    counts = {"pairs_in_the_file": len(lines), "held_out": len(held), "training": train, "batch_size": batch, "steps": math.ceil(train / batch),
              "pairs_whose_two_replies_are_identical": identical, "pairs_with_a_chinese_question": chinese}
    SPLIT.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(counts)
    print("\nRuns for the lesson, from the repository root:\n")
    for name, factor in LESSON_RUNS:
        extra = "" if factor == 1 else f" --learning_rate {rate * factor:.0e}"
        print(f"{LAUNCH} {name} --keep {KEEP} -- train_dpo.py --save_weight {name} --data_path ../out/data/dpo_train.jsonl --save_interval 500{extra}")


def measure(quick=False):
    import datasets  # noqa: F401  (imported before torch, as the trainers do on Windows)
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from dataset.lm_dataset import DPODataset, SFTDataset, post_processing_chat
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.train_dpo import dpo_loss, logits_to_log_probs
    from trainer.trainer_utils import get_lr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    trainer = (REPO / "trainer" / "train_dpo.py").read_text(encoding="utf-8")
    window, beta0, rate0 = trainer_default(trainer, "max_seq_len", int), trainer_default(trainer, "beta"), trainer_default(trainer, "learning_rate")
    clip, batch_size = trainer_default(trainer, "grad_clip"), trainer_default(trainer, "batch_size", int)
    beta_of_the_function = float(re.search(r"def train_epoch\(.*beta=([\d.]+)\)", trainer).group(1))
    conversation_window = trainer_default((REPO / "trainer" / "train_full_sft.py").read_text(encoding="utf-8"), "max_seq_len", int)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    stderr = lambda v: (sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1) / len(v)) ** 0.5  # noqa: E731
    softplus = lambda z: max(z, 0.0) + math.log1p(math.exp(-abs(z)))  # noqa: E731

    # ---- pairs, rendered the same way for every model --------------------------------------------
    # The trainer removes the empty thinking block from four pairs in five at random. Here that
    # choice is fixed (it is removed), so every model is scored on identical tokens.
    def asked(sample):
        """What a pair asks: everything before its two replies."""
        return json.dumps([(m["role"], m["content"]) for m in sample["chosen"][:-1]], ensure_ascii=False)

    def pairs(path, count, leave_out=(), sampled_with_seed=None):
        """The first pairs of a file, or a random sample of it. The source file is sorted by language, so its first lines are all English."""
        ds = DPODataset(str(path), tok, max_length=window)
        count = min(count, len(ds))
        order = range(count) if sampled_with_seed is None else sorted(random.Random(sampled_with_seed).sample(range(len(ds)), count))
        rows = []
        for index in order:
            sample, row = ds.samples[index], {}
            if leave_out and asked(sample) in leave_out:
                continue
            for side in ("chosen", "rejected"):
                text = post_processing_chat(tok.apply_chat_template([dict(m) for m in sample[side]], tokenize=False, add_generation_prompt=False), remove_empty_think=True)
                ids = tok(text, truncation=True, max_length=window, padding="max_length")["input_ids"]
                mask = ds.generate_loss_mask(ids)
                row[side] = (ids[:-1], ids[1:], mask[1:])
                row[f"{side}_tokens"] = sum(mask[1:])
                row[f"{side}_is_cut"] = ids[-1] != tok.pad_token_id
            row["question"], row["chosen_text"], row["rejected_text"] = sample["chosen"][0]["content"], sample["chosen"][-1]["content"], sample["rejected"][-1]["content"]
            rows.append(row)
        return rows

    # The file repeats questions, so a held-back pair can ask what a training pair asks. Those pairs are not scored.
    with open(TRAIN, encoding="utf-8") as f:
        asked_in_training = {asked(json.loads(line)) for line in f}
    with open(HELD_OUT, encoding="utf-8") as f:
        held_back_and_asked_in_training = sum(asked(json.loads(line)) in asked_in_training for line in f)
    held = pairs(HELD_OUT, 48 if quick else HELD_OUT_SIZE, leave_out=asked_in_training)
    seen = pairs(TRAIN, 48 if quick else 500, sampled_with_seed=1)  # a random sample, so it is alike the held-back pairs in language and length
    first_batches = pairs(TRAIN, 48 if quick else FIRST_STEPS * batch_size)  # the file's first lines, for the steps made below
    chinese = lambda rows: mean([any("一" <= c <= "鿿" for c in r["question"]) for r in rows])  # noqa: E731
    scored_sets = {label: {"pairs": len(rows), "share_with_a_chinese_question": chinese(rows),
                           "chosen_tokens_mean": mean([r["chosen_tokens"] for r in rows]), "rejected_tokens_mean": mean([r["rejected_tokens"] for r in rows])}
                   for label, rows in (("held_out", held), ("training_sample", seen), ("first_lines_of_the_training_file", first_batches))}
    print("pairs", scored_sets, flush=True)

    def conversations(path, count):
        ds = SFTDataset(str(path), tok, max_length=conversation_window)
        rows = []
        for index in range(min(count, len(ds))):
            text = post_processing_chat(ds.create_chat_prompt([dict(m) for m in ds.samples[index]["conversations"]]), remove_empty_think=True)
            ids = tok(text).input_ids[:conversation_window]
            ids = ids + [tok.pad_token_id] * (conversation_window - len(ids))
            rows.append((ids, ds.generate_labels(ids)))
        return rows

    talk = conversations(CONVERSATIONS, 32 if quick else 500) if CONVERSATIONS.exists() else []

    def read(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state["model"] if "model" in state else state  # a resume file holds more than the weights
        return {k: v.float() for k, v in state.items()}

    def build(state):
        model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8))
        model.load_state_dict(state)
        return model.eval().to(device)

    own = lambda state: [k for k in state if k != "lm_head.weight"]  # noqa: E731  (the output layer shares the embedding table)

    def tensors(rows):
        x = torch.tensor([r["chosen"][0] for r in rows] + [r["rejected"][0] for r in rows], device=device)
        y = torch.tensor([r["chosen"][1] for r in rows] + [r["rejected"][1] for r in rows], device=device)
        mask = torch.tensor([r["chosen"][2] for r in rows] + [r["rejected"][2] for r in rows], device=device)
        return x, y, mask

    def score(model, rows, chunk=8):
        """For each pair, the summed log-probability of each reply's tokens, in 32 bits."""
        out = {"chosen": [], "rejected": []}
        for i in range(0, len(rows), chunk):
            part = rows[i:i + chunk]
            x, y, mask = tensors(part)
            with torch.no_grad():
                log_probs = F.log_softmax(model(x).logits.float(), -1).gather(2, y.unsqueeze(2)).squeeze(-1)
            sums = (log_probs.double() * mask).sum(1).tolist()
            out["chosen"] += sums[:len(part)]
            out["rejected"] += sums[len(part):]
            del log_probs
        return out

    def preference(now, start, beta=beta0):
        """What the loss sees for each pair: how far the gap between the replies has moved from the reference's gap."""
        chosen = [a - b for a, b in zip(now["chosen"], start["chosen"])]
        rejected = [a - b for a, b in zip(now["rejected"], start["rejected"])]
        logit = [a - b for a, b in zip(chosen, rejected)]
        return {"logit": mean(logit), "logit_standard_error": stderr(logit), "share_of_pairs_with_a_positive_logit": mean([v > 0 for v in logit]),
                "share_of_pairs_with_a_negative_logit": mean([v < 0 for v in logit]),
                "loss": mean([softplus(-beta * v) for v in logit]),
                "chosen_change": mean(chosen), "chosen_change_standard_error": stderr(chosen),
                "rejected_change": mean(rejected), "rejected_change_standard_error": stderr(rejected)}, logit

    def cost(model, reference, rows, chunk=25):
        """On fine-tuning conversations: the model's loss on the labels, and how far its distribution is from the reference's."""
        out = {"loss": [], "reference_loss": [], "distance": [], "agreement": []}
        for i in range(0, len(rows), chunk):
            x = torch.tensor([r[0] for r in rows[i:i + chunk]], device=device)
            y = torch.tensor([r[1] for r in rows[i:i + chunk]], device=device)[:, 1:]
            graded = y != -100
            count = graded.sum(1).clamp_min(1)
            per_row = lambda values: ((values * graded).sum(1) / count).cpu().tolist()  # noqa: E731
            with torch.no_grad():
                s = model(x).logits[:, :-1].float()
                t = reference(x).logits[:, :-1].float()
            ce = lambda logits: F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="none").view(len(x), -1)  # noqa: E731
            out["loss"] += per_row(ce(s))
            out["reference_loss"] += per_row(ce(t))
            out["agreement"] += per_row((s.argmax(-1) == t.argmax(-1)).float())
            log_t, log_s = F.log_softmax(t, -1), F.log_softmax(s, -1)
            out["distance"] += per_row((log_t.exp() * (log_t - log_s)).sum(-1))
            del s, t, log_t, log_s
        return out

    def cost_summary(c):
        change = [a - b for a, b in zip(c["loss"], c["reference_loss"])]
        return {"loss": mean(c["loss"]), "reference_loss": mean(c["reference_loss"]), "loss_change": mean(change), "loss_change_standard_error": stderr(change),
                "distance_from_the_reference": mean(c["distance"]), "distance_from_the_reference_standard_error": stderr(c["distance"]),
                "agreement_with_the_reference": mean(c["agreement"])}

    def replies(model):
        out = []
        for question, _ in QUESTIONS:
            ids = tok(tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)).input_ids
            xq = torch.tensor([ids], device=device)
            with torch.no_grad():
                produced = model.generate(inputs=xq, attention_mask=torch.ones_like(xq), max_new_tokens=NEW_TOKENS, do_sample=False,
                                          eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            new = produced[0, len(ids):].tolist()
            ended = tok.eos_token_id in new
            out.append({"text": tok.decode(new[:new.index(tok.eos_token_id)] if ended else new), "ended": ended})
        return out

    # ---- the reference: the released chat model, before any preference tuning ---------------------
    dense_state = read(DENSE)
    reference = build(dense_state)
    start_held, start_seen = score(reference, held), score(reference, seen)
    writers = [{"name": "the reference", "replies": replies(reference)}]

    # What the reference already prefers. The loss sums log-probabilities over a reply's tokens, so
    # a longer reply starts with a lower sum whatever it says.
    per_token = lambda s, rows, side: [v / max(r[f"{side}_tokens"], 1) for v, r in zip(s[side], rows)]  # noqa: E731
    chosen_per_token, rejected_per_token = per_token(start_held, held, "chosen"), per_token(start_held, held, "rejected")
    decided = [(r, c, j) for r, c, j in zip(held, start_held["chosen"], start_held["rejected"]) if r["chosen_tokens"] != r["rejected_tokens"]]
    median = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    before = {
        "pairs": len(held),
        "chosen_tokens_mean": mean([r["chosen_tokens"] for r in held]), "rejected_tokens_mean": mean([r["rejected_tokens"] for r in held]),
        "chosen_tokens_median": median([r["chosen_tokens"] for r in held]), "rejected_tokens_median": median([r["rejected_tokens"] for r in held]),
        "share_where_the_chosen_reply_is_longer": mean([r["chosen_tokens"] > r["rejected_tokens"] for r in held]),
        "share_with_a_reply_cut_by_the_window": mean([r["chosen_is_cut"] or r["rejected_is_cut"] for r in held]),
        "chosen_sum": mean(start_held["chosen"]), "rejected_sum": mean(start_held["rejected"]),
        "share_where_the_chosen_reply_has_the_higher_sum": mean([c > j for c, j in zip(start_held["chosen"], start_held["rejected"])]),
        "share_where_the_shorter_reply_has_the_higher_sum": mean([(c > j) == (r["chosen_tokens"] < r["rejected_tokens"]) for r, c, j in decided]),
        "chosen_per_token": mean(chosen_per_token), "rejected_per_token": mean(rejected_per_token),
        "share_where_the_chosen_reply_is_higher_per_token": mean([c > j for c, j in zip(chosen_per_token, rejected_per_token)]),
    }
    # What a loss on the raw gap would do: the weight sigma(-beta * gap) it gives each pair, by which reply is longer.
    raw_weight = [(r["chosen_tokens"] > r["rejected_tokens"], 1 / (1 + math.exp(min(beta0 * (c - j), 700)))) for r, c, j in decided]
    longer, shorter = [w for is_longer, w in raw_weight if is_longer], [w for is_longer, w in raw_weight if not is_longer]
    before["weight_a_loss_on_the_raw_gap_would_give"] = {
        "pairs_where_the_chosen_reply_is_longer": len(longer), "pairs_where_it_is_shorter": len(shorter),
        "mean_where_the_chosen_reply_is_longer": mean(longer), "mean_where_it_is_shorter": mean(shorter),
        "share_of_all_weight_on_pairs_with_the_longer_chosen_reply": sum(longer) / (sum(longer) + sum(shorter)),
    }
    print("before", {k: round(v, 4) if isinstance(v, float) else v for k, v in before.items()}, flush=True)

    short = [r for r in held if len(tok(r["question"]).input_ids) < 40 and 8 < r["chosen_tokens"] < 70 and 8 < r["rejected_tokens"] < 70 and r["chosen_text"] != r["rejected_text"]]
    shown = [r for r in short if r["question"].isascii()][:2] + [r for r in short if not r["question"].isascii()][:1]
    index_of = {id(r): i for i, r in enumerate(held)}
    examples = [{"question": r["question"], "chosen": r["chosen_text"], "rejected": r["rejected_text"], "chosen_tokens": r["chosen_tokens"], "rejected_tokens": r["rejected_tokens"],
                 "chosen_sum": start_held["chosen"][index_of[id(r)]], "rejected_sum": start_held["rejected"][index_of[id(r)]]} for r in shown]

    # ---- the loss as the trainer computes it, against the same loss in 32 bits --------------------
    def trainer_loss(policy, rows, autocast=True, beta=beta0):
        x, y, mask = tensors(rows)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=autocast):
            with torch.no_grad():
                ref_logits = reference(x).logits
            ref_log_probs = logits_to_log_probs(ref_logits, y)
            logits = policy(x).logits
            policy_log_probs = logits_to_log_probs(logits, y)
            loss = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=beta)
        return loss, str(logits.dtype).replace("torch.", ""), str(policy_log_probs.dtype).replace("torch.", "")

    def trainer_gaps(policy, rows, autocast=True):
        """The move of the gap, u, for each pair of a batch, summed and subtracted as dpo_loss does it."""
        x, y, mask = tensors(rows)
        with torch.no_grad(), torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=autocast):
            ref = (logits_to_log_probs(reference(x).logits, y) * mask).sum(dim=1)
            now = (logits_to_log_probs(policy(x).logits, y) * mask).sum(dim=1)
        half = len(rows)
        return ((now[:half] - now[half:]) - (ref[:half] - ref[half:])).float().tolist()

    def batches_of_the_trainer_s_size(policy, rows, autocast):
        """The loss of each batch of held-back pairs, as one line of the training log would show it."""
        losses, moves = [], []
        for i in range(0, len(rows) - batch_size + 1, batch_size):
            gaps = trainer_gaps(policy, rows[i:i + batch_size], autocast)
            moves += gaps
            losses.append(mean([softplus(-beta0 * u) for u in gaps]))
        return {"batches": len(losses), "mean": mean(losses), "standard_deviation": deviation(losses), "lowest": min(losses), "highest": max(losses)}, losses, moves

    deviation = lambda v: (sum((a - mean(v)) ** 2 for a in v) / max(len(v) - 1, 1)) ** 0.5  # noqa: E731

    def together(a, b):
        """How two lists of the same things go together: their correlation, and the slope of the first on the second."""
        covariance = sum((x - mean(a)) * (y - mean(b)) for x, y in zip(a, b)) / max(len(a) - 1, 1)
        return {"correlation": covariance / (deviation(a) * deviation(b)), "slope": covariance / deviation(b) ** 2}

    def flat_gradient(model, loss):
        return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, list(model.parameters()), allow_unused=True) if g is not None])

    # The first steps of a default run, made here with the trainer's own step: the same optimizer,
    # rate schedule, clipping and 16-bit forward pass, from the same starting weights. The batches
    # are the training file's first lines in order, not the shuffled batches a real run draws.
    policy = build(dense_state).train()
    names = [n for n, _ in policy.named_parameters()]
    start_weights = [p.detach().clone() for p in policy.parameters()]
    total_weights = sum(p.numel() for p in start_weights)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=rate0)
    watch = held[:batch_size]
    loss16, type_of_scores, type_of_log_probs = trainer_loss(policy, first_batches[:batch_size])
    loss32, _, _ = trainer_loss(policy, first_batches[:batch_size], autocast=False)
    g16, g32 = flat_gradient(policy, loss16), flat_gradient(policy, loss32)
    # Does this card repeat a backward pass? The same gradient once more in this process, from the same
    # weights and the same batch, and the size this script found for it the last time it ran.
    loss16_again = trainer_loss(policy, first_batches[:batch_size])[0]
    g16_again = flat_gradient(policy, loss16_again)
    loss32_again = trainer_loss(policy, first_batches[:batch_size], autocast=False)[0]
    g32_again = flat_gradient(policy, loss32_again)
    # With no padding mask, as here and in the trainer, the model sends attention through PyTorch's
    # fused function. With a mask that holds zeros, as in lesson 12's trainers whenever the prompts
    # of a batch differ in length, it takes the matrix products written out in its own code. The
    # same test once more with the written-out path, to see whether the fused function is the place.
    attentions = [m for m in policy.modules() if hasattr(m, "flash")]
    fused = [m.flash for m in attentions]
    for m in attentions:
        m.flash = False
    g16_written = flat_gradient(policy, trainer_loss(policy, first_batches[:batch_size])[0])
    g16_written_again = flat_gradient(policy, trainer_loss(policy, first_batches[:batch_size])[0])
    for m, was in zip(attentions, fused):
        m.flash = was
    with_attention_written_out = {
        "attention_layers": len(attentions), "layers_that_use_the_fused_function_otherwise": sum(fused),
        "size": g16_written.norm().item(), "share_of_entries_that_differ": (g16_written_again != g16_written).float().mean().item(),
        "length_of_the_difference_over_the_length_of_the_gradient": ((g16_written_again - g16_written).norm() / g16_written.norm()).item(),
        "cosine_with_the_gradient_through_the_fused_function": (torch.dot(g16_written, g16) / (g16_written.norm() * g16.norm())).item(),
    }
    del g16_written, g16_written_again
    last_result = DATA / "dpo_quick.json" if quick else OUT
    the_same_gradient_again = {
        "with_attention_written_out": with_attention_written_out,
        "size": g16_again.norm().item(), "share_of_entries_that_differ": (g16_again != g16).float().mean().item(),
        "length_of_the_difference_over_the_length_of_the_gradient": ((g16_again - g16).norm() / g16.norm()).item(),
        "size_in_the_previous_run_of_this_script": json.loads(last_result.read_text(encoding="utf-8")).get("at_the_start", {}).get("gradient_as_the_trainer_computes_it") if last_result.exists() else None,
        # Two controls: the loss itself, which needs only the forward pass, and the same test with every number in 32 bits.
        "the_loss_is_the_same_both_times": loss16_again.item() == loss16.item(),
        "in_32_bit": {"share_of_entries_that_differ": (g32_again != g32).float().mean().item(),
                      "length_of_the_difference_over_the_length_of_the_gradient": ((g32_again - g32).norm() / g32.norm()).item(),
                      "the_loss_is_the_same_both_times": loss32_again.item() == loss32.item()},
    }
    del g16_again, g32_again
    at_the_start = {
        "the_same_gradient_computed_again": the_same_gradient_again,
        "loss_as_the_trainer_computes_it": loss16.item(), "loss_in_32_bit": loss32.item(), "log_2": math.log(2),
        "type_of_the_scores_in_the_trainer": type_of_scores, "type_of_the_log_probabilities": type_of_log_probs,
        "gradient_as_the_trainer_computes_it": g16.norm().item(), "gradient_in_32_bit": g32.norm().item(),
        "cosine_between_the_two_gradients": (torch.dot(g16, g32) / (g16.norm() * g32.norm())).item(), "clip": clip,
        # Adam's first step moves each weight by the rate against the sign of its gradient, so to
        # first order the loss changes by minus the rate times the sum of the gradient's absolute values.
        "sum_of_absolute_values_of_the_gradient_in_32_bit": g32.abs().sum().item(),
        "first_order_change_of_the_loss_at_the_first_update": -get_lr(1, split["steps"], rate0) * torch.dot(g32, torch.sign(g16)).item(),
    }
    del g16, g32
    print("at the start", at_the_start, flush=True)

    first_steps = []
    for step in range(1, (4 if quick else FIRST_STEPS) + 1):
        rows = first_batches[(step - 1) * batch_size:step * batch_size]
        lr = get_lr(step, split["steps"], rate0)
        for group in optimizer.param_groups:
            group["lr"] = lr
        with torch.no_grad():
            exact, _, _ = trainer_loss(policy, rows, autocast=False)
        seen16, seen32 = trainer_gaps(policy, rows), trainer_gaps(policy, rows, autocast=False)
        loss, _, _ = trainer_loss(policy, rows)
        loss.backward()
        # Adam divides a gradient entry by its own size plus epsilon. An entry under epsilon gets less than half a full step.
        under_epsilon = lambda: sum(int((p.grad.abs() < optimizer.defaults["eps"]).sum()) for p in policy.parameters() if p.grad is not None) / total_weights  # noqa: E731
        under_before = under_epsilon()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), clip)
        under_after = under_epsilon()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            moved = sum(int((p != s).sum()) for p, s in zip(policy.parameters(), start_weights))
            if step == 1:
                at_the_start["share_of_gradient_entries_under_adam_s_epsilon"] = {"before_clipping": under_before, "after_clipping": under_after, "epsilon": optimizer.defaults["eps"]}
                at_the_start["share_of_weights_the_first_update_moves_by_less_than_half_the_rate"] = sum(int(((p - s).abs() < lr / 2).sum()) for p, s in zip(policy.parameters(), start_weights)) / total_weights
            moved16 = sum(int((p.to(torch.bfloat16) != s.to(torch.bfloat16)).sum()) for p, s in zip(policy.parameters(), start_weights))
            watch16, _, _ = trainer_loss(policy, watch)
            watch32, _, _ = trainer_loss(policy, watch, autocast=False)
            again16, _, _ = trainer_loss(policy, rows)
            again32, _, _ = trainer_loss(policy, rows, autocast=False)
        first_steps.append({"step": step, "learning_rate": lr, "loss_the_trainer_would_log": loss.item(), "the_same_loss_in_32_bit": exact.item(),
                            "largest_beta_times_u_as_the_trainer_computes_it": max(abs(beta0 * u) for u in seen16),
                            "largest_beta_times_u_in_32_bit": max(abs(beta0 * u) for u in seen32),
                            "pair_weights_as_the_trainer_computes_them": sorted(1 / (1 + math.exp(min(beta0 * u, 700))) for u in seen16),
                            "share_of_weights_changed_so_far": moved / total_weights, "share_changed_as_the_16_bit_forward_pass_sees_them": moved16 / total_weights,
                            "held_out_batch_as_the_trainer_computes_it": watch16.item(), "held_out_batch_in_32_bit": watch32.item(),
                            "same_batch_after_the_update_as_the_trainer_computes_it": again16.item(), "same_batch_after_the_update_in_32_bit": again32.item()})
        print("first steps", first_steps[-1], flush=True)
    del policy, optimizer, start_weights

    # A pair whose two replies are identical: the gap between them is zero whatever the weights are.
    same = None
    with open(SOURCE, encoding="utf-8") as f:
        for line in f:
            pair = json.loads(line)
            if pair["chosen"][-1]["content"] == pair["rejected"][-1]["content"]:
                same = pair
                break
    identical_pair = None
    if same is not None:
        scratch = DATA / "dpo_identical_pair.jsonl"
        scratch.write_text(json.dumps(same, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        probe = build(dense_state)
        for p in probe.parameters():
            p.requires_grad_(True)
        loss_same, _, _ = trainer_loss(probe, pairs(scratch, 1), autocast=False)
        loss_other, _, _ = trainer_loss(probe, held[:1], autocast=False)
        identical_pair = {"loss": loss_same.item(), "gradient": flat_gradient(probe, loss_same).norm().item(),
                          "gradient_of_another_pair": flat_gradient(probe, loss_other).norm().item()}
        scratch.unlink()
        del probe
        print("identical pair", identical_pair, flush=True)

    # ---- rounding in the stored numbers -----------------------------------------------------------
    # A 32-bit weight w can only change by multiples of its spacing, 2^(exponent - 24) with
    # torch.frexp's exponent. An update smaller than half of that leaves it where it was.
    every = torch.cat([dense_state[k].flatten() for k in own(dense_state)])
    spacing32 = torch.pow(2.0, torch.frexp(every.double())[1].double() - 24)
    spacing16 = torch.pow(2.0, torch.clamp(torch.frexp(every.double())[1].double() - 11, min=-24.0))
    nonzero = every != 0
    # The 16-bit forward pass keeps the upper 16 bits of a 32-bit number and rounds on the lower 16.
    dropped_bits = every.contiguous().view(torch.int32) & 0xFFFF
    summed = lambda rate: sum(get_lr(s, split["steps"], rate) for s in range(1, split["steps"] + 1))  # noqa: E731
    grid = {
        "weights": int(every.numel()), "median_size_of_a_weight": every.abs().median().item(),
        "median_spacing_in_32_bit": spacing32[nonzero].median().item(), "median_spacing_in_16_bit": spacing16[nonzero].median().item(),
        "median_spacing_in_the_16_bit_forward_pass": (spacing32[nonzero] * 2 ** 16).median().item(),
        "default_rate": rate0, "lowest_rate_of_the_schedule": get_lr(split["steps"], split["steps"], rate0),
        "summed_learning_rates_of_the_default_run": summed(rate0),
        "share_a_step_of_the_default_rate_cannot_move": (rate0 < spacing32[nonzero] / 2).double().mean().item(),
        "share_a_step_of_a_tenth_of_it_cannot_move": (rate0 / 10 < spacing32[nonzero] / 2).double().mean().item(),
        "share_a_step_of_a_hundredth_of_it_cannot_move": (rate0 / 100 < spacing32[nonzero] / 2).double().mean().item(),
        "share_the_whole_run_cannot_move_in_the_16_bit_file": (summed(rate0) < spacing16[nonzero] / 2).double().mean().item(),
        "share_exactly_between_two_values_of_the_16_bit_forward_pass": (dropped_bits == 0x8000)[nonzero].double().mean().item(),
        "share_the_16_bit_forward_pass_holds_exactly": (dropped_bits == 0)[nonzero].double().mean().item(),
    }
    del every, spacing32, spacing16, nonzero, dropped_bits
    print("grid", grid, flush=True)

    # ---- the runs ---------------------------------------------------------------------------------
    def snapshots_of(name):
        return sorted((int(p.stem.split("_")[1]), p) for p in (RUNS / name).glob("step_*.pth"))

    missing, runs, finals, saved_finals = [], [], {}, {}
    first, second = "local_dpo_default", "local_dpo_default_again"
    count = sum(dense_state[k].numel() for k in own(dense_state))
    seen_by_the_forward_pass = lambda t: t.to(torch.bfloat16)  # noqa: E731

    def share_that_look_different(a, b):
        """The share of weights whose bfloat16 values differ, which is what the 16-bit forward pass can tell apart."""
        return sum(int((seen_by_the_forward_pass(a[k]) != seen_by_the_forward_pass(b[k])).sum()) for k in own(dense_state)) / count
    for name, factor in LESSON_RUNS:
        folder, resume = RUNS / name, REPO / "checkpoints" / f"{name}_768_resume.pth"
        if not (folder / "train.log").exists() or not snapshots_of(name):
            missing.append(name)
            continue
        text = (folder / "train.log").read_text(encoding="utf-8", errors="replace")
        log = [(int(a), float(b), float(c)) for a, b, c in LOG_LINE.findall(text)]
        info = json.loads((folder / "run.json").read_text(encoding="utf-8")) if (folder / "run.json").exists() else {}
        logged = [r[2] for r in log]
        record = {"name": name, "command": (folder / "command.txt").read_text(encoding="utf-8").strip(), "finished": bool(info),
                  "learning_rate": rate0 * factor, "times_the_default_rate": factor, "summed_learning_rates": summed(rate0 * factor),
                  "log": {"steps": [r[0] for r in log], "loss": logged},
                  "logged_loss": {"lines": len(logged), "mean": mean(logged), "lowest": min(logged), "highest": max(logged),
                                  "standard_deviation": (sum((v - mean(logged)) ** 2 for v in logged) / max(len(logged) - 1, 1)) ** 0.5} if logged else None,
                  "snapshots": []}
        kept = snapshots_of(name)
        for step, path in (kept[-1:] if quick else kept):
            state = read(path)
            model = build(state)
            summary, _ = preference(score(model, held), start_held)
            entry = {"step": step, "held_out_pairs": summary}
            if talk:
                entry["conversations"] = cost_summary(cost(model, reference, talk))
            if (step, path) == kept[-1]:
                record["share_of_stored_values_unchanged"] = sum(int((state[k] == dense_state[k]).sum()) for k in own(dense_state)) / count
                last_saved = state
            record["snapshots"].append(entry)
            print(name, step, {k: round(v, 4) for k, v in summary.items()}, entry.get("conversations", {}).get("loss_change"), flush=True)
            del model, state
        if resume.exists() and record["finished"]:
            # The kept files are rounded to 16 bits. The resume file has the weights as the trainer had them.
            exact = read(resume)
            model = build(exact)
            summary, logit = preference(score(model, held), start_held)
            seen_summary, _ = preference(score(model, seen), start_seen)
            record["from_the_trainer_s_own_weights"] = {"held_out_pairs": summary, "training_pairs": seen_summary}
            if talk:
                record["from_the_trainer_s_own_weights"]["conversations"] = cost_summary(cost(model, reference, talk))
            record["logit_by_held_out_pair"] = [round(v, 4) for v in logit]
            batches16, losses16, moves16 = batches_of_the_trainer_s_size(model, held, True)
            batches32, losses32, moves32 = batches_of_the_trainer_s_size(model, held, False)
            # The same pairs through both forward passes: does the 16-bit one add its own scatter, or show the same moves at another size?
            record["held_out_batches"] = {
                "as_the_trainer_computes_it": batches16, "in_32_bit": batches32,
                "batch_losses_together": together(losses16, losses32),
                "moves_of_the_gap_by_pair": {"pairs": len(moves16), **together(moves16, moves32),
                                             "mean_as_the_trainer_computes_it": mean(moves16), "mean_in_32_bit": mean(moves32),
                                             "standard_deviation_as_the_trainer_computes_it": deviation(moves16), "standard_deviation_in_32_bit": deviation(moves32)}}
            record["mean_move_of_a_weight"] = sum(float((exact[k] - dense_state[k]).abs().sum()) for k in own(dense_state)) / count
            record["share_of_weights_unchanged_in_32_bit"] = sum(int((exact[k] == dense_state[k]).sum()) for k in own(dense_state)) / count
            # A file saved in 16 bits and read by the 16-bit forward pass: how many weights does that pass see changed from the start?
            record["share_the_16_bit_forward_pass_sees_changed"] = {"in_the_trainer_s_own_weights": share_that_look_different(exact, dense_state),
                                                                    "in_the_saved_file": share_that_look_different(last_saved, dense_state)}
            if name in (first, second):
                finals[name], saved_finals[name] = exact, last_saved
            writers.append({"name": name, "replies": replies(model)})
            print(name, "exact", {k: round(v, 4) for k, v in summary.items()}, record["mean_move_of_a_weight"], record["share_of_weights_unchanged_in_32_bit"], flush=True)
            del model
        runs.append(record)

    # The trainer fixes its seed, so a second run repeats the first: the same starting weights and
    # the same order of pairs. It measures what this GPU does not repeat exactly.
    rerun = None
    by_name = {r["name"]: r for r in runs}
    if first in finals and second in finals:
        both = [abs(a - b) for a, b in zip(by_name[first]["log"]["loss"], by_name[second]["log"]["loss"])]
        gap = [a - b for a, b in zip(by_name[first]["logit_by_held_out_pair"], by_name[second]["logit_by_held_out_pair"])]
        rerun = {"logged_lines_compared": len(both), "largest_difference_in_a_logged_loss": max(both), "mean_difference_in_a_logged_loss": mean(both),
                 "share_of_weights_that_differ": sum(int((finals[first][k] != finals[second][k]).sum()) for k in own(dense_state)) / count,
                 "mean_difference_of_a_weight": sum(float((finals[first][k] - finals[second][k]).abs().sum()) for k in own(dense_state)) / count,
                 "mean_move_of_a_weight_in_the_first_run": by_name[first]["mean_move_of_a_weight"],
                 "share_of_saved_values_that_differ": sum(int((saved_finals[first][k] != saved_finals[second][k]).sum()) for k in own(dense_state)) / count,
                 "share_that_look_different_to_the_16_bit_forward_pass": share_that_look_different(finals[first], finals[second]),
                 "held_out_logit_difference": mean(gap), "held_out_logit_difference_standard_error": stderr(gap)}
        print("rerun", rerun, flush=True)

    result = {
        "data": {**split, "window": window, "held_out_pairs_scored": len(held), "training_pairs_scored": len(seen),
                 "held_out_left_out_for_a_question_the_training_file_asks": held_back_and_asked_in_training,
                 "conversations_scored": len(talk), "conversation_window": conversation_window, "scored_sets": scored_sets},
        "defaults": {"beta": beta0, "beta_of_the_function": beta_of_the_function, "learning_rate": rate0, "epochs": trainer_default(trainer, "epochs", int),
                     "batch_size": batch_size, "window": window, "grad_clip": clip,
                     "starts_from": re.search(r"--from_weight', default='(\w+)'", trainer).group(1)},
        "before": before,
        "examples": examples,
        "at_the_start": at_the_start,
        "first_steps": first_steps,
        "identical_pair": identical_pair,
        "grid": grid,
        "runs": runs,
        "rerun": rerun,
        "writers": writers,
        "questions": [{"text": q, "english": e} for q, e in QUESTIONS],
        "new_tokens": NEW_TOKENS,
        "missing_runs": missing,
    }
    target = DATA / "dpo_quick.json" if quick else OUT
    target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", target, "missing", missing)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        measure(quick=sys.argv[1:] == ["quick"])
