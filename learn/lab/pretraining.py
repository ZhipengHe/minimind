"""Lesson 7 experiment: one pretraining run on this machine, read back from its log and its snapshots.

Run from the repository root, after the run named local_pretrain has ended:

    uv run --python .venv python learn/lab/pretraining.py

Needs out/runs/local_pretrain/ and out/runs/local_pretrain_first_steps/ (both written by
learn/lab/run_trainer.py; the second is the same command with --save_interval 32 --log_interval 1,
kept at steps 32, 64, 96, 128, 192, 256 and 384 and stopped by hand), the final weights
out/local_pretrain_768.pth, the full-precision resume file checkpoints/local_pretrain_768_resume.pth,
dataset/pretrain_t2t_mini.jsonl and the released pretrained weights out/pretrain_768.pth and
out/pretrain_zero_768.pth. Writes learn/public/results/pretraining.json.

The trainer shuffles its texts with torch.randperm under a fixed seed, so this script can rebuild
which texts every step used. It first proves that by recomputing one logged loss.
"""
import inspect
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8")

import datasets  # noqa: E402,F401  (imported before torch, as the trainers do on Windows)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from dataset.lm_dataset import PretrainDataset  # noqa: E402
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

RUN = REPO / "out" / "runs" / "local_pretrain"
# The same trainer command run a second time, with a log line per step and a save every 32 steps,
# and stopped shortly after step 512. It shows the part of the run that the first save misses.
FIRST_STEPS_RUN = REPO / "out" / "runs" / "local_pretrain_first_steps"
FIRST_STEPS = [32, 64, 96, 128, 192, 256, 384]
OUT = REPO / "learn" / "public" / "results" / "pretraining.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAINER = (REPO / "trainer" / "train_pretrain.py").read_text(encoding="utf-8")
LOG_LINE = re.compile(r"Epoch:\[\d+/\d+\]\((\d+)/(\d+)\), loss: ([\d.]+), .*?lr: ([\d.]+)")

LATE_FROM = 36000            # texts used after this step: unseen by every snapshot but the last
LATE_BATCHES = 32            # 1,024 texts for the loss of each snapshot
CUTS = [1, 4, 16, 64]        # how many previous tokens a cut context keeps
CUT_TEXTS, CUT_TARGETS = 256, 8
RESAMPLES = 2000             # resamples of the texts behind each interval of the context tables
COUNT_STEPS = 2000           # the texts of the first 2,000 steps supply the unigram and bigram counts
BIGRAM_WEIGHT = 0.95         # bigram estimate mixed with the unigram one, so that no pair has probability zero
MEMORY_SNAPSHOTS = [8000, 16000, 32000]
MEMORY_BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096)]  # steps before the snapshot, [from, to)
MEMORY_TEXTS = 1024
UPDATES_MEASURED = 6
PROMPTS = ["中国的首都是哪里？", "写一首关于春天的诗。", "What is the capital of France?"]
PROMPT_ENGLISH = ["What is the capital of China?", "Write a poem about spring.", None]
NEW_TOKENS = 40


def default(name, kind=float):
    """A default of the trainer's command line, read from its source."""
    return kind(re.search(rf"--{name}\"?'?, (?:type=\w+, )?default=([\w.\-]+)", TRAINER).group(1))


def schedule(step, total, lr):
    """The trainer's learning rate at a step (trainer/trainer_utils.py: get_lr)."""
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / total)))


def main():
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    run = json.loads((RUN / "run.json").read_text(encoding="utf-8"))
    batch_size, accumulation = default("batch_size", int), default("accumulation_steps", int)
    base_lr, clip, max_len = default("learning_rate"), default("grad_clip"), default("max_seq_len", int)
    seed = default("seed", int)
    ds = PretrainDataset(str(REPO / "dataset" / "pretrain_t2t_mini.jsonl"), tok, max_length=max_len)
    torch.manual_seed(seed)  # the trainer calls setup_seed(seed + epoch) right before it shuffles
    order = torch.randperm(len(ds)).tolist()
    steps = math.ceil(len(ds) / batch_size)

    def batch_ids(step):
        return order[(step - 1) * batch_size: step * batch_size]

    def tensors(ids):
        rows = [ds[i] for i in ids]
        return torch.stack([r[0] for r in rows]).to(DEVICE), torch.stack([r[1] for r in rows]).to(DEVICE)

    def load(path):
        model = MiniMindForCausalLM(MiniMindConfig())
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("model", state)  # the resume file wraps the weights
        model.load_state_dict({k: v.float() for k, v in state.items()})
        return model.eval().to(DEVICE)

    def untrained():
        torch.manual_seed(seed)  # the trainer seeds, then builds the model
        return MiniMindForCausalLM(MiniMindConfig()).eval().to(DEVICE)

    def text_losses(model, ids, chunk=64):
        """Mean loss per text, each text weighted equally, over its real (unpadded) tokens."""
        out = []
        for i in range(0, len(ids), chunk):
            x, y = tensors(ids[i:i + chunk])
            with torch.no_grad():
                logits = model(x).logits[:, :-1].float()
            per_token = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1), ignore_index=-100, reduction="none").view(len(x), -1)
            real = (y[:, 1:] != -100).float()
            out += ((per_token * real).sum(1) / real.sum(1)).tolist()
        return out

    mean = lambda v: sum(v) / len(v)  # noqa: E731
    stderr = lambda v: (sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1) / len(v)) ** 0.5  # noqa: E731

    # ---- the log ------------------------------------------------------------------------
    log = [(int(a), float(c), float(d)) for a, b, c, d in LOG_LINE.findall((RUN / "train.log").read_text(encoding="utf-8", errors="replace"))]
    lr_error = max(abs(schedule(s, steps, base_lr) - lr) for s, _, lr in log)
    update_steps = [s for s in range(1, steps + 1) if s % accumulation == 0 or s == steps]
    weight_decay = inspect.signature(torch.optim.AdamW).parameters["weight_decay"].default
    shrink = 1.0
    for s in update_steps:  # AdamW multiplies every weight by (1 - lr * weight_decay) at each update
        shrink *= 1 - schedule(s, steps, base_lr) * weight_decay

    # ---- does the rebuilt order reproduce a logged loss? ---------------------------------
    # Step 500 is the one snapshot that does not fall on an update: 500 is not a multiple of the
    # accumulation, so the weights saved at step 500 are the weights that produced its logged loss.
    logged = dict((s, loss) for s, loss, _ in log)
    at_500 = load(RUN / "step_500.pth")
    recomputed = {}
    for s in (499, 500, 501):
        x, y = tensors(batch_ids(s))
        with torch.no_grad():
            recomputed[s] = at_500(x, labels=y).loss.item()
    order_check = {"step": 500, "logged": logged[500], "recomputed": recomputed[500], "same_weights_on_the_batch_before": recomputed[499], "same_weights_on_the_batch_after": recomputed[501]}
    print("order check", order_check, flush=True)
    del at_500

    # ---- the second run of the first steps ------------------------------------------------
    first_run = json.loads((FIRST_STEPS_RUN / "run.json").read_text(encoding="utf-8"))
    first_log = [(int(a), float(c)) for a, b, c, d in LOG_LINE.findall((FIRST_STEPS_RUN / "train.log").read_text(encoding="utf-8", errors="replace"))]
    first_logged = dict(first_log)
    shared_steps = [s for s in sorted(logged) if s in first_logged]
    # A save at a multiple of the accumulation falls right after an update, so its weights are the
    # ones that produced the logged loss of the next step.
    next_step_errors = []
    for s in FIRST_STEPS:
        model = load(FIRST_STEPS_RUN / f"step_{s}.pth")
        x, y = tensors(batch_ids(s + 1))
        with torch.no_grad():
            next_step_errors.append(abs(model(x, labels=y).loss.item() - first_logged[s + 1]))
        del model
    # The first update happens at the end of step 8, so steps 9 to 16 are logged with the weights
    # it produced. The untrained model on the same eight batches gives the loss before it.
    start = untrained()
    before_the_first_update = []
    with torch.no_grad():
        x, y = tensors(batch_ids(1))
        untrained_on_the_first_batch = start(x, labels=y).loss.item()
        for s in range(accumulation + 1, 2 * accumulation + 1):
            x, y = tensors(batch_ids(s))
            before_the_first_update.append(start(x, labels=y).loss.item())
    del start
    first_steps = {
        "command": first_run["trainer_command"], "exit_code": first_run["exit_code"], "last_logged_step": first_log[-1][0],
        "snapshots": FIRST_STEPS,
        "log": {"steps": [s for s, _ in first_log], "loss": [v for _, v in first_log]},
        "compared_with_the_first_run": {"steps": shared_steps, "first_run": [logged[s] for s in shared_steps], "second_run": [first_logged[s] for s in shared_steps],
                                        "largest_difference": max(abs(logged[s] - first_logged[s]) for s in shared_steps)},
        "step_one": {"logged": first_logged[1], "untrained_model_on_the_first_batch": untrained_on_the_first_batch},
        "snapshot_check_largest_error": max(next_step_errors),
        "first_update": {"steps": list(range(accumulation + 1, 2 * accumulation + 1)), "untrained_weights": mean(before_the_first_update),
                         "logged_after_it": mean([first_logged[s] for s in range(accumulation + 1, 2 * accumulation + 1)])},
    }
    print("first steps", {k: v for k, v in first_steps.items() if k != "log"}, flush=True)

    # ---- texts and targets used for every snapshot ---------------------------------------
    late = [i for s in range(LATE_FROM + 1, LATE_FROM + 1 + LATE_BATCHES) for i in batch_ids(s)]
    g = torch.Generator().manual_seed(0)
    cut_cases = []  # (tokens of the text, index of the target token)
    for i in late:
        ids = [t for t in ds[i][0].tolist() if t != tok.pad_token_id]
        if len(ids) < max(CUTS) + 16:
            continue
        for t in (torch.randperm(len(ids) - max(CUTS) - 1, generator=g)[:CUT_TARGETS] + max(CUTS) + 1).tolist():
            cut_cases.append((ids, t))  # t - 64 >= 1, so a cut context never contains the start marker by itself
        if len(cut_cases) >= CUT_TEXTS * CUT_TARGETS:
            break
    targets = torch.tensor([ids[t] for ids, t in cut_cases])
    # A second way to take context away, which keeps every token at its true position: the tokens
    # before the last k are replaced by the tokens another text has at the same positions.
    donors = sorted({id(ids): ids for ids, _ in cut_cases}.values(), key=len, reverse=True)
    donor_of = []
    for c, (ids, t) in enumerate(cut_cases):
        long_enough = [d for d in donors if d is not ids and len(d) >= t]
        donor_of.append(long_enough[c % len(long_enough)])
    # A third way, which keeps every token of the context and destroys only their order: the tokens
    # between the start marker and the last k are shuffled, once per target and the same way for
    # every snapshot. With k = 0 nothing but the start marker is where it was.
    shuffle_generator = torch.Generator().manual_seed(1)
    shuffle_of = [torch.randperm(t - 1, generator=shuffle_generator).tolist() for _, t in cut_cases]

    def shuffled_context(ids, t, k, order):
        earlier = ids[1:t - k]
        return ids[:1] + [earlier[j] for j in order if j < len(earlier)] + ids[t - k:t]

    def last_scores(model, sequences, chunk=512):
        """The model's scores after the last token of each sequence."""
        out = []
        for i in range(0, len(sequences), chunk):
            part = sequences[i:i + chunk]
            width = max(len(s) for s in part)
            x = torch.tensor([s + [tok.pad_token_id] * (width - len(s)) for s in part], device=DEVICE)  # padding on the right cannot be seen from the left
            with torch.no_grad():
                logits = model(x).logits.float()
            out.append(logits[torch.arange(len(part)), torch.tensor([len(s) - 1 for s in part], device=DEVICE)].cpu())
        return torch.cat(out)

    # The targets come in groups of one text, so the uncertainty of a table entry is found by
    # resampling texts, not targets. Every entry is compared with the whole context on the same
    # targets, and the interval is that of the mean paired difference.
    number_of = {}
    text_of = torch.tensor([number_of.setdefault(id(ids), len(number_of)) for ids, _ in cut_cases])
    assert all(count == CUT_TARGETS for count in torch.bincount(text_of).tolist())
    resampled = torch.randint(len(number_of), (RESAMPLES, len(number_of)), generator=torch.Generator().manual_seed(2))

    def context_losses(model):
        def each(sequences, chunk=512):
            return F.cross_entropy(last_scores(model, sequences, chunk=chunk), targets, reduction="none")

        whole = each([ids[:t] for ids, t in cut_cases], chunk=128)
        tables = {
            "with_start_marker": {k: each([[tok.bos_token_id] + ids[t - k:t] for ids, t in cut_cases]) for k in CUTS},
            "without_start_marker": {k: each([ids[t - k:t] for ids, t in cut_cases]) for k in CUTS},
            "earlier_tokens_from_another_text": {k: each([donor[:t - k] + ids[t - k:t] for (ids, t), donor in zip(cut_cases, donor_of)], chunk=128) for k in CUTS},
            "earlier_tokens_shuffled": {k: each([shuffled_context(ids, t, k, order) for (ids, t), order in zip(cut_cases, shuffle_of)], chunk=128) for k in [0] + CUTS},
        }

        def interval(per_target):
            by_text = torch.zeros(len(number_of)).index_add_(0, text_of, per_target - whole) / CUT_TARGETS
            means = by_text[resampled].mean(dim=1)
            return [means.quantile(0.025).item(), means.quantile(0.975).item()]

        return {"whole": whole.mean().item(), **{name: {k: v.mean().item() for k, v in table.items()} for name, table in tables.items()},
                "interval_of_the_difference_from_the_whole_context": {name: {k: interval(v) for k, v in table.items()} for name, table in tables.items()}}

    # ---- unigram and bigram tables, counted on other texts -------------------------------
    vocab = len(tok)
    counted = [i for s in range(1, COUNT_STEPS + 1) for i in batch_ids(s)]
    unigram, bigram, counted_tokens = torch.zeros(vocab, dtype=torch.long), torch.zeros(vocab * vocab, dtype=torch.long), 0
    for i in range(0, len(counted), 2048):
        texts = [str(ds.samples[j]["text"]) for j in counted[i:i + 2048]]
        sequences = [torch.tensor([tok.bos_token_id] + ids + [tok.eos_token_id]) for ids in tok(texts, add_special_tokens=False, max_length=max_len - 2, truncation=True).input_ids]
        after = torch.cat([seq[1:] for seq in sequences])
        before = torch.cat([seq[:-1] for seq in sequences])  # pairs never cross from one text into the next
        unigram += torch.bincount(after, minlength=vocab)
        bigram += torch.bincount(before * vocab + after, minlength=vocab * vocab)
        counted_tokens += len(after)
    p_unigram = (unigram + 1).double() / (unigram.sum() + vocab)  # add one, so that no token has probability zero
    previous = torch.tensor([ids[t - 1] for ids, t in cut_cases])
    pair = bigram[previous * vocab + targets].double()
    row = bigram.view(vocab, vocab).sum(1)[previous].double().clamp_min(1)
    p_bigram = BIGRAM_WEIGHT * pair / row + (1 - BIGRAM_WEIGHT) * p_unigram[targets]
    baselines = {
        "uniform": math.log(vocab), "unigram": -p_unigram[targets].log().mean().item(), "bigram": -p_bigram.log().mean().item(),
        "counted_texts": len(counted), "counted_tokens": counted_tokens, "bigram_weight": BIGRAM_WEIGHT,
    }
    print("baselines", baselines, flush=True)
    del bigram

    # ---- every snapshot -------------------------------------------------------------------
    def completions(model):
        out = []
        for prompt in PROMPTS:
            ids = [tok.bos_token_id] + tok(prompt, add_special_tokens=False).input_ids
            with torch.no_grad():
                new = model.generate(inputs=torch.tensor([ids], device=DEVICE), max_new_tokens=NEW_TOKENS, do_sample=False, eos_token_id=tok.eos_token_id)[0, len(ids):].tolist()
            ended = tok.eos_token_id in new
            out.append({"text": tok.decode(new[:new.index(tok.eos_token_id)] if ended else new), "ended": ended})
        return out

    def update_sizes(model, step):
        """Gradient sizes of the accumulated updates that followed a snapshot, with the weights held at the snapshot."""
        first = (step // accumulation) * accumulation + 1  # the first batch of the update in progress or next to come
        sizes = []
        for u in range(UPDATES_MEASURED):
            model.zero_grad(set_to_none=True)
            for s in range(first + u * accumulation, first + (u + 1) * accumulation):
                x, y = tensors(batch_ids(s))
                with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                    loss = model(x, labels=y).loss / accumulation
                loss.backward()
            sizes.append(math.sqrt(sum(float(p.grad.float().norm()) ** 2 for p in model.parameters() if p.grad is not None)))
        model.zero_grad(set_to_none=True)
        return sizes

    kept = sorted(run["weights_kept_at_steps"])
    snapshots = []
    for step, source in [(0, None)] + [(s, FIRST_STEPS_RUN) for s in FIRST_STEPS] + [(s, RUN) for s in kept]:
        model = untrained() if step == 0 else load(source / f"step_{step}.pth")
        losses = text_losses(model, late)
        entry = {
            "step": step, "updates_so_far": sum(1 for s in update_steps if s <= step),
            "learning_rate": schedule(step, steps, base_lr),
            "from_the_second_run": source == FIRST_STEPS_RUN,
            "logged_loss": first_logged.get(step) if source == FIRST_STEPS_RUN else logged.get(step),
            "loss_on_late_texts": mean(losses), "loss_on_late_texts_standard_error": stderr(losses),
            "has_seen_the_late_texts": step > LATE_FROM,
            "context": context_losses(model),
            "completions": completions(model),
        }
        if step + accumulation * (UPDATES_MEASURED + 1) <= steps:
            sizes = update_sizes(model, step)
            entry["update_gradient_sizes"] = sizes
            entry["updates_above_the_clip"] = sum(v > clip for v in sizes) / len(sizes)
        snapshots.append(entry)
        print("snapshot", step, round(entry["loss_on_late_texts"], 3), {k: round(v, 3) for k, v in entry["context"]["with_start_marker"].items()},
              {k: round(v, 3) for k, v in entry["context"]["earlier_tokens_from_another_text"].items()},
              {k: round(v, 3) for k, v in entry["context"]["earlier_tokens_shuffled"].items()}, round(entry["context"]["whole"], 3),
              [round(v, 2) for v in entry.get("update_gradient_sizes", [])], [c["text"][:30] for c in entry["completions"]], flush=True)
        del model

    # ---- the very first update: how far does each weight move? -----------------------------
    # Adam's first step divides each gradient by its own absolute value, so the theory says
    # every weight moves by the learning rate. Repeat the trainer's first update and measure it.
    model = untrained().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    before = [p.detach().clone() for p in model.parameters()]
    for s in range(1, accumulation + 1):
        x, y = tensors(batch_ids(s))
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            loss = model(x, labels=y).loss / accumulation
        loss.backward()
    gradient_size = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
    gradients = torch.cat([p.grad.abs().flatten() for p in model.parameters()])
    first_lr = schedule(accumulation, steps, base_lr)
    for group in optimizer.param_groups:
        group["lr"] = first_lr
    optimizer.step()
    moves = torch.cat([(p.detach() - b).abs().flatten() for p, b in zip(model.parameters(), before)]) / first_lr
    first_update = {
        "learning_rate": first_lr, "epsilon": optimizer.defaults["eps"], "weights": moves.numel(),
        "gradient_size_before_the_clip": gradient_size,
        "median_gradient_after_the_clip": gradients.median().item(),
        "median_move_in_learning_rates": moves.median().item(),
        "share_within_5_percent_of_the_learning_rate": ((moves > 0.95) & (moves < 1.05)).float().mean().item(),
        "share_moved_less_than_half": (moves < 0.5).float().mean().item(),
        "share_not_moved": (moves == 0).float().mean().item(),
    }
    print("first update", first_update, flush=True)
    del model, optimizer, before, gradients, moves

    # ---- the released pretrained weights, as labelled rows ---------------------------------
    def labelled_row(model):
        losses = text_losses(model, late)
        return {"loss_on_late_texts": mean(losses), "loss_on_late_texts_standard_error": stderr(losses),
                "context": context_losses(model), "completions": completions(model)}

    # The README's "Zero" route trains on the same small files this run used.
    small_data_model = load(REPO / "out" / "pretrain_zero_768.pth")
    released_small_data = labelled_row(small_data_model)
    del small_data_model
    released_model = load(REPO / "out" / "pretrain_768.pth")
    released = labelled_row(released_model)
    print("released", round(released["loss_on_late_texts"], 3), "released, small data", round(released_small_data["loss_on_late_texts"], 3), flush=True)

    # ---- how much does one exposure leave behind? -----------------------------------------
    # For a snapshot in the middle of the run, compare texts it trained on a known number of steps
    # ago with texts that came later. Texts differ in difficulty, so each text's loss is taken
    # relative to the same text's loss under the released model, whose training had nothing to do
    # with this run's order.
    g = torch.Generator().manual_seed(1)
    memory = []
    for step in MEMORY_SNAPSHOTS:
        model = load(RUN / f"step_{step}.pth")
        groups = [(f"{a} to {b - 1} steps before", a, b, list(range(step - b + 1, step - a + 1))) for a, b in MEMORY_BINS]
        groups.append((f"{MEMORY_BINS[-1][1]} or more steps before", MEMORY_BINS[-1][1], step, list(range(1, step - MEMORY_BINS[-1][1] + 1))))
        groups.append(("not yet used (the next 512 steps)", None, None, list(range(step + 1, step + 513))))
        rows = []
        for label, a, b, used_at in groups:
            ids = [i for s in used_at for i in batch_ids(s)]
            ids = [ids[j] for j in torch.randperm(len(ids), generator=g)[:MEMORY_TEXTS].tolist()]
            mine, reference = text_losses(model, ids), text_losses(released_model, ids)
            relative = [m - r for m, r in zip(mine, reference)]
            rows.append({"texts_used": label, "from_steps_before": a, "to_steps_before": b, "texts": len(ids), "loss": mean(mine), "loss_standard_error": stderr(mine),
                         "loss_relative_to_released": mean(relative), "relative_standard_error": stderr(relative)})
            print("memory", step, label, len(ids), round(mean(mine), 4), round(mean(relative), 4), "+-", round(stderr(relative), 4), flush=True)
        memory.append({"step": step, "rows": rows})
        del model
    del released_model

    # ---- what saving in half precision costs ----------------------------------------------
    full = load(REPO / "checkpoints" / "local_pretrain_768_resume.pth")
    half = load(REPO / "out" / "local_pretrain_768.pth")
    full_losses, half_losses = text_losses(full, late), text_losses(half, late)
    difference = [a - b for a, b in zip(half_losses, full_losses)]
    full_state, half_state = full.state_dict(), half.state_dict()
    half_precision = {
        "texts": len(late), "loss_full_precision": mean(full_losses), "loss_half_precision": mean(half_losses),
        "mean_difference": mean(difference), "difference_standard_error": stderr(difference),
        "largest_weight_difference": max((full_state[k] - half_state[k]).abs().max().item() for k in full_state),
        "largest_weight": max(v.abs().max().item() for v in full_state.values()),
    }
    print("half precision", half_precision, flush=True)

    # ---- how much of a batch is padding ----------------------------------------------------
    lengths = [int((ds[i][1] != -100).sum()) for i in late]
    result = {
        "run": {
            "command": run["trainer_command"], "seconds": run["seconds"], "gpu": run["gpu"], "exit_code": run["exit_code"],
            "texts": len(ds), "steps": steps, "batch_size": batch_size, "accumulation_steps": accumulation, "updates": len(update_steps),
            "learning_rate": base_lr, "gradient_clip": clip, "window": max_len, "seed": seed,
            "default_epochs": default("epochs", int), "default_save_interval": default("save_interval", int),
            "snapshots": kept, "vocabulary": vocab,
        },
        "schedule": {"logged_learning_rate_max_error": lr_error, "weight_decay": weight_decay, "gradient_average_keeps": inspect.signature(torch.optim.AdamW).parameters["betas"].default[0], "weights_shrink_to": shrink,
                     "first_update_learning_rate": schedule(update_steps[0], steps, base_lr), "last_update_learning_rate": schedule(update_steps[-1], steps, base_lr)},
        "log": {"steps": [s for s, _, _ in log], "loss": [v for _, v, _ in log], "learning_rate": [v for _, _, v in log]},
        "order_check": order_check,
        "first_steps": first_steps,
        "tokens": {"texts": len(late), "mean_real_tokens": mean(lengths), "padding_share": 1 - mean(lengths) / max_len, "texts_at_the_window": sum(v == max_len for v in lengths) / len(lengths)},
        "late_texts": {"from_step": LATE_FROM + 1, "to_step": LATE_FROM + LATE_BATCHES, "texts": len(late)},
        "context_test": {"texts": len({id(ids) for ids, _ in cut_cases}), "targets": len(cut_cases), "cuts": CUTS, "shortest_text": max(CUTS) + 16,
                         "resamples_of_the_texts": RESAMPLES, "interval": 0.95},
        "baselines": baselines,
        "snapshots": snapshots,
        "first_update": first_update,
        "released": released,
        "released_small_data": released_small_data,
        "memory": {"texts_per_group": MEMORY_TEXTS, "snapshots": memory},
        "half_precision": half_precision,
        "prompts": [{"text": p, "english": e} for p, e in zip(PROMPTS, PROMPT_ENGLISH)],
        "new_tokens": NEW_TOKENS,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
