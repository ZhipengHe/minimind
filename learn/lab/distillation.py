"""Lesson 10: what a teacher's distribution adds to the labels, measured.

Run from the repository root:

    uv run --python .venv python learn/lab/distillation.py prepare   # split the data, print the runs
    uv run --python .venv python learn/lab/distillation.py           # measure, after the runs

The first command holds a part of the fine-tuning conversations back and writes a training file
for the runs. The second reads whatever runs exist under out/runs/ and writes
learn/public/results/distillation.json.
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

SOURCE = REPO / "dataset" / "sft_t2t_mini.jsonl"
DATA = REPO / "out" / "data"
TRAIN, HELD_OUT, SPLIT = DATA / "distill_train.jsonl", DATA / "distill_heldout.jsonl", DATA / "distill_split.json"
MEDICAL = DATA / "lora_medical_heldout.jsonl"  # written by lesson 9's script
HELD_OUT_SIZE = 1000
STEPS = 3000              # steps in one epoch of the training file, at the trainer's batch size
SMALL = {"hidden": 384, "layers": 4}
SMALL_RATE = "5e-4"       # a student that starts from random weights cannot use the trainer's default rate
LAUNCH = "uv run --python .venv python learn/lab/run_trainer.py"
KEEP = "500,1000,1500,2000,2500,3000"
SMALL_RUNS = [
    # name, alpha (the weight of the labels), temperature (None: the trainer's default)
    ("local_distill_small_labels", 1.0, None),
    ("local_distill_small_mixed", 0.5, None),
    ("local_distill_small_mixed_again", 0.5, None),
    ("local_distill_small_teacher", 0.0, None),
    ("local_distill_small_mixed_t1", 0.5, 1.0),
    ("local_distill_small_mixed_t4", 0.5, 4.0),
]
DEFAULT_RUN = "local_distill_default"

RUNS = REPO / "out" / "runs"
OUT = REPO / "learn" / "public" / "results" / "distillation.json"
DENSE, MOE = REPO / "out" / "full_sft_768.pth", REPO / "out" / "full_sft_768_moe.pth"
TEMPERATURES = [1.0, 1.5, 2.0, 4.0, 8.0]
NEW_TOKENS = 64
QUESTIONS = [("What is the capital of France?", None), ("How do plants make their food?", None), ("中国的首都是哪里？", "What is the capital of China?")]
LOG_LINE = re.compile(r"Epoch:\[\d+/\d+\]\((\d+)/\d+\), loss: ([\d.]+), ce: ([\d.]+), aux_loss: [\d.]+, distill: ([\d.]+), learning_rate: ([\d.]+)")


def prepare():
    """Hold a random part of the conversations back and write one epoch's worth of the rest. Lines are copied unchanged."""
    batch = int(re.search(r'--batch_size", type=int, default=(\d+)', (REPO / "trainer" / "train_distillation.py").read_text(encoding="utf-8")).group(1))
    with open(SOURCE, "rb") as f:
        total = sum(1 for _ in f)
    chosen = random.Random(0).sample(range(total), HELD_OUT_SIZE + STEPS * batch)
    held, train = set(chosen[:HELD_OUT_SIZE]), set(chosen[HELD_OUT_SIZE:])
    DATA.mkdir(parents=True, exist_ok=True)
    with open(SOURCE, "rb") as f, open(HELD_OUT, "wb") as h, open(TRAIN, "wb") as t:
        for index, line in enumerate(f):
            if index in held:
                h.write(line.rstrip(b"\r\n") + b"\n")
            elif index in train:
                t.write(line.rstrip(b"\r\n") + b"\n")
    counts = {"conversations_in_the_file": total, "held_out": len(held), "training": len(train), "batch_size": batch, "steps": len(train) // batch}
    SPLIT.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(counts)
    print("\nRuns for the lesson, from the repository root:\n")
    common = (f"--student_hidden_size {SMALL['hidden']} --student_num_layers {SMALL['layers']} --from_student_weight none --teacher_use_moe 0 "
              f"--learning_rate {SMALL_RATE} --epochs 1 --data_path ../out/data/distill_train.jsonl --save_interval 500")
    for name, alpha, temperature in SMALL_RUNS:
        extra = "" if temperature is None else f" --temperature {temperature}"
        print(f"{LAUNCH} {name} --keep {KEEP} -- train_distillation.py --save_weight {name} --alpha {alpha}{extra} {common}")
    print(f"{LAUNCH} {DEFAULT_RUN} --keep {KEEP} -- train_distillation.py --save_weight {DEFAULT_RUN} --epochs 1 --data_path ../out/data/distill_train.jsonl --save_interval 500")


def measure(quick=False):
    import datasets  # noqa: F401  (imported before torch, as the trainers do on Windows)
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from dataset.lm_dataset import SFTDataset, post_processing_chat
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.train_distillation import distillation_loss

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    trainer = (REPO / "trainer" / "train_distillation.py").read_text(encoding="utf-8")

    def default(name, kind=float):
        return kind(re.search(rf"--{name}['\"], (?:type=\w+, )?default=([\w.\-]+)", trainer).group(1))

    window, alpha0, temperature0 = default("max_seq_len", int), default("alpha"), default("temperature")
    base_rate, clip = default("learning_rate"), default("grad_clip")
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    stderr = lambda v: (sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1) / len(v)) ** 0.5  # noqa: E731
    limit = (lambda rows: rows[:48]) if quick else (lambda rows: rows)

    # ---- texts, rendered the same way for every model ----------------------------------------
    # The trainer adds a system prompt to one conversation in five at random. Here that choice is
    # fixed (none is added), so every model is scored on identical tokens.
    def asked(sample):
        """What a conversation asks before each of its replies: the text up to every assistant turn. Every reply is graded, so each one counts."""
        turns = [(m["role"], m["content"]) for m in sample["conversations"]]
        return [json.dumps(turns[:i], ensure_ascii=False) for i, (role, _) in enumerate(turns) if role == "assistant"]

    without_a_graded_token = {}

    def conversations(path, count=None, leave_out=()):
        ds = SFTDataset(str(path), tok, max_length=window)
        rows = []
        without_a_graded_token[path.stem] = 0
        for index in range(len(ds) if count is None else min(count, len(ds))):
            if leave_out and any(a in leave_out for a in asked(ds.samples[index])):
                continue
            text = post_processing_chat(ds.create_chat_prompt([dict(m) for m in ds.samples[index]["conversations"]]), remove_empty_think=True)
            ids = tok(text).input_ids[:window]
            ids = ids + [tok.pad_token_id] * (window - len(ids))
            labels = ds.generate_labels(ids)
            if all(label == -100 for label in labels[1:]):
                # A long system prompt or first question can push the first reply out of the window. Such a row has nothing to score.
                without_a_graded_token[path.stem] += 1
                continue
            rows.append((ids, labels))
        return rows

    # The file repeats questions, so a held-back row can ask what a training row asks, at its last turn or an earlier one. Those rows are not scored.
    asked_in_training = set()
    with open(TRAIN, encoding="utf-8") as f:
        for line in f:
            asked_in_training.update(asked(json.loads(line)))
    with open(HELD_OUT, encoding="utf-8") as f:
        held_back_and_asked_in_training = sum(any(a in asked_in_training for a in asked(json.loads(line))) for line in f)
    sets = {"held_out_conversations": limit(conversations(HELD_OUT, leave_out=asked_in_training))}
    held_out_without_a_graded_token = without_a_graded_token[HELD_OUT.stem]
    if MEDICAL.exists():
        sets["medical_questions"] = limit(conversations(MEDICAL))
    train_rows = conversations(TRAIN, 32)
    print({name: len(rows) for name, rows in sets.items()}, "left out", held_back_and_asked_in_training, "nothing graded", without_a_graded_token, flush=True)

    def read(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state["model"] if "model" in state else state  # a resume file holds more than the weights
        return {k: v.float() for k, v in state.items()}

    def build(state, hidden=768, layers=8, moe=False):
        model = MiniMindForCausalLM(MiniMindConfig(hidden_size=hidden, num_hidden_layers=layers, use_moe=moe))
        model.load_state_dict(state)
        return model.eval().to(device)

    def weights(state):
        return sum(v.numel() for k, v in state.items() if k != "lm_head.weight")  # the output layer shares the embedding table

    def compare(student, teacher, rows, temperature=None, chunk=50):
        """For each conversation, over its graded tokens: both models' loss on the labels, and how far the student's distribution is from the teacher's, at temperature 1 and at the temperature of the student's training."""
        temperature = temperature0 if temperature is None else temperature
        out = {"student_loss": [], "teacher_loss": [], "agreement": [], "teacher_entropy": [], "teacher_top_is_the_label": [],
               "kl": {t: [] for t in {1.0, temperature}}, "training_temperature": temperature}
        for i in range(0, len(rows), chunk):
            x = torch.tensor([r[0] for r in rows[i:i + chunk]], device=device)
            y = torch.tensor([r[1] for r in rows[i:i + chunk]], device=device)[:, 1:]
            graded = y != -100
            count = graded.sum(1).clamp_min(1)
            per_row = lambda values: ((values * graded).sum(1) / count).cpu().tolist()  # noqa: E731
            with torch.no_grad():
                s = student(x).logits[:, :-1].float()
                t = teacher(x).logits[:, :-1].float()
            ce = lambda logits: F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="none").view(len(x), -1)  # noqa: E731
            out["student_loss"] += per_row(ce(s))
            out["teacher_loss"] += per_row(ce(t))
            out["agreement"] += per_row((s.argmax(-1) == t.argmax(-1)).float())
            out["teacher_top_is_the_label"] += per_row((t.argmax(-1) == y).float())
            log_t = F.log_softmax(t, -1)
            out["teacher_entropy"] += per_row(-(log_t.exp() * log_t).sum(-1))
            for softening in out["kl"]:
                log_t, log_s = F.log_softmax(t / softening, -1), F.log_softmax(s / softening, -1)
                out["kl"][softening] += per_row((log_t.exp() * (log_t - log_s)).sum(-1))
            del s, t, log_t, log_s
        return out

    def summary(c, start=None):
        """Means over conversations with standard errors. With `start`, also the change against it over the same conversations."""
        out = {"student_loss": mean(c["student_loss"]), "student_loss_standard_error": stderr(c["student_loss"]),
               "teacher_loss": mean(c["teacher_loss"]), "agreement_with_the_teacher": mean(c["agreement"]),
               "distance_from_the_teacher": mean(c["kl"][1.0]), "distance_from_the_teacher_standard_error": stderr(c["kl"][1.0]),
               "distance_at_the_training_temperature": mean(c["kl"][c["training_temperature"]]), "training_temperature": c["training_temperature"]}
        if start is not None:
            for key, source in (("student_loss", c["student_loss"]), ("distance_from_the_teacher", c["kl"][1.0])):
                before = start["student_loss"] if key == "student_loss" else start["kl"][1.0]
                change = [a - b for a, b in zip(source, before)]
                out[f"{key}_change"], out[f"{key}_change_standard_error"] = mean(change), stderr(change)
        return out

    # ---- the two released models: does the default teacher know more than the default student? --
    dense_state, moe_state = read(DENSE), read(MOE)
    dense, moe = build(dense_state), build(moe_state, moe=True)
    pair, released = {}, {}
    for name, rows in sets.items():
        c = compare(dense, moe, rows)
        gap = [a - b for a, b in zip(c["teacher_loss"], c["student_loss"])]
        pair[name] = c
        released[name] = {**summary(c), "teacher_minus_student": mean(gap), "teacher_minus_student_standard_error": stderr(gap),
                          "teacher_entropy": mean(c["teacher_entropy"]), "teacher_top_is_the_label": mean(c["teacher_top_is_the_label"]),
                          "conversations": len(rows)}
        print("released pair", name, {k: round(v, 4) for k, v in released[name].items()}, flush=True)

    # ---- the loss as the trainer computes it, against the same loss in full precision --------------
    # The student runs under autocast and its scores leave that block as 16-bit numbers. The
    # teacher runs outside it. Both losses are then computed from those tensors.
    def as_batch(rows):
        tokens = torch.tensor([r[0] for r in rows], device=device)
        labels = torch.tensor([r[1] for r in rows], device=device)
        return tokens, labels, (labels[..., 1:] != -100).float().view(-1)

    first_batch, second_batch = as_batch(train_rows[:16]), as_batch(train_rows[16:32])
    x, y, mask = first_batch

    def trainer_losses(student, teacher, temperature, autocast=True, batch=None):
        x, y, mask = first_batch if batch is None else batch
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=autocast):
            student_logits = student(x).logits[..., :-1, :].contiguous()
        with torch.no_grad():
            teacher_logits = teacher(x).logits[..., :-1, :].contiguous()
        ce = F.cross_entropy(student_logits.view(-1, student_logits.size(-1)), y[..., 1:].contiguous().view(-1), ignore_index=-100, reduction="none")
        ce = torch.sum(ce * mask) / (mask.sum() + 1e-8)
        kd = distillation_loss(student_logits.view(-1, student_logits.size(-1))[mask == 1], teacher_logits.view(-1, teacher_logits.size(-1))[mask == 1], temperature=temperature)
        return ce, kd, student_logits

    with torch.no_grad():
        ce16, kd16, logits16 = trainer_losses(dense, moe, temperature0)
        ce32, kd32, logits32 = trainer_losses(dense, moe, temperature0, autocast=False)
        # The distance to the teacher is the cross-entropy against the teacher's distribution minus the teacher's own entropy.
        t64 = F.log_softmax(moe(x).logits[..., :-1, :].double().view(-1, logits32.size(-1))[mask == 1] / temperature0, -1)
        s64 = F.log_softmax(logits32.double().view(-1, logits32.size(-1))[mask == 1] / temperature0, -1)
        cross, entropy = -(t64.exp() * s64).sum(-1).mean().item(), -(t64.exp() * t64).sum(-1).mean().item()
    precision = {
        "type_of_the_student_scores_in_the_trainer": str(logits16.dtype).replace("torch.", ""),
        "label_loss": {"as_the_trainer_computes_it": ce16.item(), "in_32_bit": ce32.item()},
        "teacher_loss": {"as_the_trainer_computes_it": kd16.item(), "in_32_bit": kd32.item()},
        "largest_rounding_of_a_student_score": (logits16.float() - logits32).abs().max().item(), "largest_student_score": logits32.abs().max().item(),
        "cross_entropy_against_the_teacher": cross, "entropy_of_the_teacher": entropy, "temperature": temperature0,
        "their_difference_times_temperature_squared": (cross - entropy) * temperature0 ** 2, "graded_tokens": int(mask.sum()),
    }
    print("precision", precision, flush=True)
    del logits16, logits32, t64, s64

    # ---- how hard each part of the loss pulls ----------------------------------------------------
    def gradients(student, teacher, batch=None):
        """Lengths of the gradient of the label loss and of the teacher loss, on one batch, for several temperatures.

        The gradient over all the weights is what the optimizer receives. Beside it, the gradient of the
        divergence at the student's scores is given by a closed form, (q - p) / T per graded position,
        whose size is measured two ways without the factor of the temperature squared.
        """
        tokens, _, graded = first_batch if batch is None else batch
        parameters = [p for p in student.parameters()]
        for p in parameters:
            p.requires_grad_(True)

        def gradient(loss):
            flat = torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, parameters, allow_unused=True) if g is not None])
            return flat

        with torch.no_grad():
            student_scores = student(tokens).logits[..., :-1, :].flatten(0, 1)[graded == 1].double()
            teacher_scores = teacher(tokens).logits[..., :-1, :].flatten(0, 1)[graded == 1].double()
        ce, _, _ = trainer_losses(student, teacher, temperature0, autocast=False, batch=batch)
        g_ce = gradient(ce)
        rows = []
        for temperature in TEMPERATURES:
            _, kd, _ = trainer_losses(student, teacher, temperature, autocast=False, batch=batch)
            g_kd = gradient(kd)
            difference = F.softmax(student_scores / temperature, -1) - F.softmax(teacher_scores / temperature, -1)
            at_the_scores = difference / temperature / len(difference)
            row = {"temperature": temperature, "teacher_loss": kd.item(), "gradient_of_the_teacher_loss": g_kd.norm().item(),
                   "the_same_without_the_factor_of_temperature_squared": g_kd.norm().item() / temperature ** 2,
                   "cosine_with_the_gradient_of_the_label_loss": (torch.dot(g_kd, g_ce) / (g_kd.norm() * g_ce.norm())).item(),
                   "at_the_scores_without_the_factor": {"length": at_the_scores.norm().item(), "sum_of_absolute_values": at_the_scores.abs().sum().item()},
                   "total_variation_between_the_softened_distributions": 0.5 * difference.abs().sum(-1).mean().item()}
            if temperature == temperature0:
                row["gradient_of_the_default_mix"] = (alpha0 * g_ce + (1 - alpha0) * g_kd).norm().item()
            rows.append(row)
            del g_kd, difference, at_the_scores
        for p in parameters:
            p.requires_grad_(False)
        return {"label_loss": ce.item(), "gradient_of_the_label_loss": g_ce.norm().item(), "clip": clip, "alpha": alpha0,
                "conversations": len(tokens), "graded_tokens": int(graded.sum()), "by_temperature": rows}

    torch.manual_seed(0)
    fresh_small = MiniMindForCausalLM(MiniMindConfig(hidden_size=SMALL["hidden"], num_hidden_layers=SMALL["layers"])).eval().to(device)
    small_weights = sum(p.numel() for n, p in fresh_small.named_parameters())
    pull = {"the released dense model under the released MoE teacher": gradients(dense, moe),
            "a small student at its random start under the released dense teacher": gradients(fresh_small, dense)}
    # The same table on the next 16 training conversations and on all 32 together, to see how much of it is this batch.
    pull_again = gradients(dense, moe, second_batch)
    pull_together = gradients(dense, moe, as_batch(train_rows[:32]))
    print("gradients", json.dumps(pull)[:900], flush=True)
    del fresh_small

    # ---- how soft this teacher's targets are, over many positions ---------------------------------
    band, shown_tokens, spread = (1.2, 2.5), 8, {"entropy": [], "top": [], "outside": {t: [] for t in (1.0, temperature0, 4.0)}}
    sample = sets["held_out_conversations"][:100]
    for i in range(0, len(sample), 50):
        tokens, labels, graded = as_batch(sample[i:i + 50])
        with torch.no_grad():
            scores = dense(tokens).logits[..., :-1, :].flatten(0, 1)[graded == 1].float()
        log_p = F.log_softmax(scores, -1)
        spread["entropy"] += (-(log_p.exp() * log_p).sum(-1)).tolist()
        spread["top"] += log_p.exp().max(-1).values.tolist()
        for softening in spread["outside"]:
            spread["outside"][softening] += (1 - F.softmax(scores / softening, -1).topk(shown_tokens).values.sum(-1)).tolist()
        del scores, log_p
    soft_targets = {"conversations": len(sample), "graded_positions": len(spread["entropy"]), "mean_entropy": mean(spread["entropy"]),
                    "entropy_band_of_the_example": list(band), "share_of_positions_in_that_band": mean([band[0] < e < band[1] for e in spread["entropy"]]),
                    "share_where_the_top_token_has_over_0_9": mean([p > 0.9 for p in spread["top"]]),
                    "mean_share_outside_the_most_probable": {str(t): mean(v) for t, v in spread["outside"].items()}, "most_probable_tokens_counted": shown_tokens}
    print("soft targets", soft_targets, flush=True)

    # ---- one position, to look at: what the teacher's distribution says beyond the label -----------
    example = None
    held = sets["held_out_conversations"]
    for ids, labels in held:
        text = tok.decode([i for i in ids if i != tok.pad_token_id])
        if not text.isascii():
            continue
        with torch.no_grad():
            t = dense(torch.tensor([ids], device=device)).logits[0, :-1].float()
            s = moe(torch.tensor([ids], device=device)).logits[0, :-1].float()
        log_t = F.log_softmax(t, -1)
        entropy = -(log_t.exp() * log_t).sum(-1)
        for j in range(8, len(ids) - 1):
            label = labels[j + 1]
            if label == -100 or not band[0] < entropy[j].item() < band[1] or label not in t[j].topk(3).indices.tolist():
                continue
            shown = t[j].topk(shown_tokens).indices.tolist()
            example = {"context": tok.decode(ids[max(0, j - 24):j + 1]), "label": tok.decode([label]), "entropy": entropy[j].item(),
                       "tokens": [tok.decode([i]) for i in shown],
                       "is_the_label": [i == label for i in shown],
                       "teacher": {str(temp): F.softmax(t[j] / temp, -1)[shown].tolist() for temp in (1.0, temperature0, 4.0)},
                       "the_other_released_model": F.softmax(s[j], -1)[shown].tolist(),
                       "share_outside_the_shown_tokens": {str(temp): 1 - F.softmax(t[j] / temp, -1)[shown].sum().item() for temp in (1.0, temperature0, 4.0)}}
            break
        if example:
            break
    print("example", example, flush=True)

    # ---- what a set of weights writes -----------------------------------------------------------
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

    writers = [{"name": "the released dense model", "replies": replies(dense)}, {"name": "the released MoE model", "replies": replies(moe)}]

    # ---- the runs --------------------------------------------------------------------------------
    def run_record(name):
        folder = RUNS / name
        text = (folder / "train.log").read_text(encoding="utf-8", errors="replace")
        log = [(int(a), float(b), float(c), float(d), float(e)) for a, b, c, d, e in LOG_LINE.findall(text)]
        info = json.loads((folder / "run.json").read_text(encoding="utf-8")) if (folder / "run.json").exists() else {}
        said = re.search(r"学生模型总参数量：([\d.]+) M", text)
        return {"name": name, "command": (folder / "command.txt").read_text(encoding="utf-8").strip(), "finished": bool(info),
                "student_weights_in_millions_as_logged": float(said.group(1)) if said else None,
                "log": {"steps": [r[0] for r in log], "loss": [r[1] for r in log], "label_loss": [r[2] for r in log],
                        "teacher_loss": [r[3] for r in log], "learning_rate": [r[4] for r in log]}}

    def snapshots_of(name):
        return sorted((int(p.stem.split("_")[1]), p) for p in (RUNS / name).glob("step_*.pth"))

    missing, small_runs, finals = [], [], {}
    for name, alpha, temperature in SMALL_RUNS:
        if not (RUNS / name / "train.log").exists() or not snapshots_of(name):
            missing.append(name)
            continue
        record = {**run_record(name), "alpha": alpha, "temperature": temperature0 if temperature is None else temperature, "snapshots": []}
        kept = snapshots_of(name)
        for step, path in (kept[-1:] if quick else kept):
            student = build(read(path), SMALL["hidden"], SMALL["layers"])
            last = (step, path) == kept[-1]
            entry = {"step": step}
            for set_name, rows in sets.items():
                if set_name != "held_out_conversations" and not last:
                    continue
                c = compare(student, dense, rows, record["temperature"])
                entry[set_name] = summary(c)
                if last and set_name == "held_out_conversations":
                    finals[name] = c
                    record["held_out_loss_by_conversation"] = [round(v, 4) for v in c["student_loss"]]
                    record["held_out_distance_by_conversation"] = [round(v, 4) for v in c["kl"][1.0]]
            if last:
                writers.append({"name": name, "replies": replies(student)})
            # How hard each part of the loss pulls on this student, on the first training batch, at each temperature.
            entry["gradients"] = gradients(student, dense)
            record["snapshots"].append(entry)
            print(name, step, {k: round(v, 4) for k, v in entry["held_out_conversations"].items()}, flush=True)
            del student
        small_runs.append(record)

    # The trainer fixes its seed, so a second run repeats the first: the same starting weights and
    # the same order of conversations. It measures what a GPU does not repeat exactly, and not what
    # another random start would give.
    rerun = None
    first, second = "local_distill_small_mixed", "local_distill_small_mixed_again"
    by_name = {r["name"]: r for r in small_runs}
    if first in finals and second in finals:
        apart = {key: [abs(a - b) for a, b in zip(by_name[first]["log"][key], by_name[second]["log"][key])] for key in ("loss", "label_loss", "teacher_loss")}
        both = apart["loss"]
        pairs = [a - b for a, b in zip(finals[first]["student_loss"], finals[second]["student_loss"])]
        rerun = {"logged_lines_compared": len(both), "largest_difference_in_a_logged_loss": max(both),
                 "largest_difference_in_a_logged_part": max(apart["label_loss"] + apart["teacher_loss"]),
                 "logged_lines_equal_in_every_column": sum(all(apart[key][i] == 0 for key in apart) for i in range(len(both))),
                 "held_out_difference": mean(pairs), "held_out_difference_standard_error": stderr(pairs)}
        kept_for_resuming = [REPO / "checkpoints" / f"{name}_{SMALL['hidden']}_resume.pth" for name in (first, second)]
        if all(p.exists() for p in kept_for_resuming):
            # How far apart the two runs end, in the 32-bit weights each trainer held at its last step.
            a, b = read(kept_for_resuming[0]), read(kept_for_resuming[1])
            total = weights(a)
            rerun["share_of_weights_that_differ"] = sum(int((a[k] != b[k]).sum()) for k in a if k != "lm_head.weight") / total
            rerun["mean_difference_of_a_weight"] = sum(float((a[k] - b[k]).abs().sum()) for k in a if k != "lm_head.weight") / total
            rerun["mean_size_of_a_weight"] = sum(float(a[k].abs().sum()) for k in a if k != "lm_head.weight") / total
            del a, b
        print("rerun", rerun, flush=True)

    # ---- the trainer's default run: the released dense model under the released MoE teacher ------
    default_run = None
    resume = REPO / "checkpoints" / f"{DEFAULT_RUN}_768_resume.pth"
    if (RUNS / DEFAULT_RUN / "train.log").exists() and snapshots_of(DEFAULT_RUN):
        default_run = {**run_record(DEFAULT_RUN), "alpha": alpha0, "temperature": temperature0, "learning_rate": base_rate, "snapshots": []}
        kept = snapshots_of(DEFAULT_RUN)
        for step, path in (kept[-1:] if quick else kept):
            student = build(read(path))
            default_run["snapshots"].append({"step": step, **{name: summary(compare(student, moe, rows), pair[name]) for name, rows in sets.items()}})
            print(DEFAULT_RUN, step, {k: round(v, 4) for k, v in default_run["snapshots"][-1]["held_out_conversations"].items()}, flush=True)
            del student
        stored = read(kept[-1][1])
        default_run["share_of_stored_values_unchanged"] = sum(int((stored[k] == v).sum()) for k, v in dense_state.items() if k != "lm_head.weight") / weights(dense_state)
        if resume.exists() and default_run["finished"]:
            # The kept files are rounded to 16 bits. The resume file has the weights as the trainer had them,
            # so scoring it shows whether that rounding changes the result (the last kept file is scored above).
            exact = read(resume)
            student = build(exact)
            default_run["from_the_trainer_s_own_weights"] = {name: summary(compare(student, moe, rows), pair[name]) for name, rows in sets.items()}
            default_run["mean_move_of_a_weight"] = sum(float((exact[k] - v).abs().sum()) for k, v in dense_state.items() if k != "lm_head.weight") / weights(dense_state)
            default_run["median_size_of_a_weight"] = torch.cat([v.flatten().abs() for k, v in dense_state.items() if k != "lm_head.weight"]).median().item()
            writers.append({"name": DEFAULT_RUN, "replies": replies(student)})
            print("default run, exact", default_run["from_the_trainer_s_own_weights"], default_run["mean_move_of_a_weight"], flush=True)
            del student, exact
    else:
        missing.append(DEFAULT_RUN)

    result = {
        "data": {**json.loads(SPLIT.read_text(encoding="utf-8")), "window": window, **{f"{name}_scored": len(rows) for name, rows in sets.items()},
                 "held_out_left_out_for_a_question_the_training_file_asks": held_back_and_asked_in_training,
                 "held_out_left_out_for_no_graded_token_in_the_window": held_out_without_a_graded_token},
        "defaults": {"alpha": alpha0, "temperature": temperature0, "learning_rate": base_rate, "epochs": default("epochs", int), "batch_size": default("batch_size", int),
                     "window": window, "grad_clip": clip, "student": re.search(r"--from_student_weight', default='(\w+)'", trainer).group(1),
                     "teacher": re.search(r"--from_teacher_weight', default='(\w+)'", trainer).group(1),
                     "teacher_is_moe": default("teacher_use_moe", int) == 1, "student_is_moe": default("student_use_moe", int) == 1},
        "models": {"dense": {"weights": weights(dense_state)}, "moe": {"weights": weights(moe_state)},
                   "small": {"weights": small_weights, "hidden_size": SMALL["hidden"], "layers": SMALL["layers"], "learning_rate": float(SMALL_RATE)}},
        "released_pair": released,
        "precision": precision,
        "gradients": pull,
        "gradients_on_a_second_batch": pull_again,
        "gradients_on_both_batches_together": pull_together,
        "soft_targets_of_the_dense_model": soft_targets,
        "example": example,
        "small_runs": small_runs,
        "rerun": rerun,
        "default_run": default_run,
        "writers": writers,
        "questions": [{"text": q, "english": e} for q, e in QUESTIONS],
        "new_tokens": NEW_TOKENS,
        "missing_runs": missing,
    }
    target = DATA / "distillation_quick.json" if quick else OUT
    target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", target, "missing", missing)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        measure(quick=sys.argv[1:] == ["quick"])
