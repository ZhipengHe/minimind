"""Lesson 9: low-rank adapters, measured against full fine-tuning on the same data.

Step 1, once: split the medical question file into a training part and a part no run sees.

    uv run --python .venv python learn/lab/lora.py prepare

Step 2: the runs, each with the repository's own trainer (commands are printed by step 1).

Step 3: measure them.

    uv run --python .venv python learn/lab/lora.py

The measurements, for the weights every run starts from and for every snapshot the runs kept:

- the loss on the held-out medical conversations, on general conversations and on pretraining text;
- which layers get an adapter, how many weights that is, and what the adapter is at the start;
- whether loading and merging an adapter give the model the trainer was training;
- the shape of what full fine-tuning changed in the same layers, against what an adapter can hold;
- what the models write.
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

SOURCE = REPO / "dataset" / "lora_medical.jsonl"
DATA = REPO / "out" / "data"
TRAIN, HELD_OUT, SPLIT = DATA / "lora_medical_train.jsonl", DATA / "lora_medical_heldout.jsonl", DATA / "lora_medical_split.json"
HELD_OUT_SIZE = 1000
RANKS = [1, 4, 16, 64]
LAUNCH = "uv run --python .venv python learn/lab/run_trainer.py"
MEDICAL = "--data_path ../out/data/lora_medical_train.jsonl --epochs 1 --save_interval 100"
STEPS = "100,200,300,400,500,600,700"

RUNS = REPO / "out" / "runs"
OUT = REPO / "learn" / "public" / "results" / "lora.json"
BASE = REPO / "out" / "full_sft_768.pth"
SECOND_RUN = "local_lora_medical_rank16_again"
FULL_RUN = "local_full_medical"
IDENTITY_FILE = REPO / "dataset" / "lora_identity.jsonl"
IDENTITY_RUNS = [("local_lora_identity_10_epochs", 10), ("local_lora_identity_50_epochs", 50)]
RELEASED = {"medical": REPO / "out" / "lora_medical_768.pth", "identity": REPO / "out" / "lora_identity_768.pth"}
GENERAL = 512          # general conversations, to see what the new skill costs elsewhere
PRETRAIN_TEXTS = 512   # pretraining texts, for the same reason
ENERGY_IN = [1, 4, 16, 64]
NEW_TOKENS = 96
QUESTIONS = ["Who are you?", "你是谁？", "What is your name?", "Who made you?", "What is the capital of France?"]
LOG_LINE = re.compile(r"Epoch:\[\d+/\d+\]\((\d+)/(\d+)\), loss: ([\d.]+), .*?lr: ([\d.]+)")


def prepare():
    """Drop repeated questions, then hold a random part back. Lines are copied unchanged."""
    lines = [line for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen, unique = set(), []
    for line in lines:
        question = json.loads(line)["conversations"][0]["content"].strip()
        if question not in seen:
            seen.add(question)
            unique.append(line)
    random.Random(0).shuffle(unique)
    DATA.mkdir(parents=True, exist_ok=True)
    HELD_OUT.write_text("\n".join(unique[:HELD_OUT_SIZE]) + "\n", encoding="utf-8", newline="\n")
    TRAIN.write_text("\n".join(unique[HELD_OUT_SIZE:]) + "\n", encoding="utf-8", newline="\n")
    counts = {"conversations_in_the_file": len(lines), "dropped_as_repeated_questions": len(lines) - len(unique),
              "training": len(unique) - HELD_OUT_SIZE, "held_out": HELD_OUT_SIZE}
    SPLIT.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(counts)
    print("\nRuns for the lesson, from the repository root:\n")
    for rank in RANKS:
        name = f"local_lora_medical_rank{rank}"
        print(f"{LAUNCH} {name} --keep {STEPS} -- train_lora.py --lora_name {name} --lora_rank {rank} {MEDICAL}")
    print(f"{LAUNCH} {SECOND_RUN} --keep {STEPS} -- train_lora.py --lora_name {SECOND_RUN} --lora_rank 16 {MEDICAL}")
    print(f"{LAUNCH} {FULL_RUN} --keep {STEPS} -- train_full_sft.py --save_weight {FULL_RUN} --from_weight full_sft --batch_size 32 --max_seq_len 340 {MEDICAL}")
    for name, epochs in IDENTITY_RUNS:
        print(f"{LAUNCH} {name} --only_kept_steps -- train_lora.py --lora_name {name} --data_path ../dataset/lora_identity.jsonl --epochs {epochs} --log_interval 1")


def held_out_questions_in_fine_tuning():
    """How many of the held-back medical questions the file of lesson 8 asks too: the model every run starts from was fine-tuned on that file. Needs no GPU."""
    fine_tuning = REPO / "dataset" / "sft_t2t_mini.jsonl"
    if not fine_tuning.exists() or not HELD_OUT.exists():
        return None
    question = lambda line: next(m["content"].strip() for m in json.loads(line)["conversations"] if m["role"] == "user")  # noqa: E731
    held = [question(line) for line in open(HELD_OUT, encoding="utf-8")]
    wanted, there = set(held), set()
    with open(fine_tuning, encoding="utf-8") as f:
        for line in f:
            there.update(m["content"].strip() for m in json.loads(line)["conversations"] if m["role"] == "user" and m["content"].strip() in wanted)
    return {"file": "dataset/sft_t2t_mini.jsonl", "held_out_questions": len(held), "asked_there_too": sum(q in there for q in held)}


def held_out_questions_in_pretraining():
    """How many of the held-back medical questions appear, word for word, somewhere in the pretraining file. Needs no GPU, and takes minutes."""
    import mmap

    pretraining = REPO / "dataset" / "pretrain_t2t_mini.jsonl"
    if not pretraining.exists() or not HELD_OUT.exists():
        return None
    held = [next(m["content"].strip() for m in json.loads(line)["conversations"] if m["role"] == "user") for line in open(HELD_OUT, encoding="utf-8")]
    with open(pretraining, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as text:
        # the file is written without \u escapes, so a question is looked for as it is written inside a JSON string
        found = sum(text.find(json.dumps(q, ensure_ascii=False)[1:-1].encode("utf-8")) >= 0 for q in held)
    return {"file": "dataset/pretrain_t2t_mini.jsonl", "held_out_questions": len(held), "found_in_a_text_there": found}


def held_out_conversations_against_the_window(window):
    """How many held-back conversations have more tokens than the trainer's window, built the way the measurement builds its rows. Needs no GPU."""
    from transformers import AutoTokenizer

    from dataset.lm_dataset import SFTDataset, post_processing_chat

    if not HELD_OUT.exists():
        return None
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    ds = SFTDataset(str(HELD_OUT), tok, max_length=window)
    lengths = [len(tok(post_processing_chat(ds.create_chat_prompt([dict(m) for m in sample["conversations"]]), remove_empty_think=True)).input_ids)
               for sample in ds.samples]
    return {"window": window, "conversations": len(lengths), "longer_than_the_window": sum(n > window for n in lengths),
            "median_tokens": sorted(lengths)[len(lengths) // 2], "share_of_tokens_beyond_the_window": sum(max(0, n - window) for n in lengths) / sum(lengths)}


def _weights(path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state["model"] if "model" in state else state  # a resume file holds more than the weights
    return {k: v.float() for k, v in state.items()}


def _adapter_changes(state):
    """For every adapted layer, the matrix B A times the scale (1 when the file holds none), with A itself."""
    layers = [k[:-len(".lora.A.weight")] for k in state if k.endswith(".lora.A.weight")]
    return {layer: (state[f"{layer}.lora.B.weight"] @ state[f"{layer}.lora.A.weight"] * state.get(f"{layer}.lora.scaling", 1.0), state[f"{layer}.lora.A.weight"])
            for layer in layers}


def adapters_against_full_fine_tuning(fixed=64):
    """Where each adapter's directions lie against the largest directions of what full fine-tuning changed in the same matrices.

    An adapter of rank r has r output directions (the left singular vectors of B A) and r input directions (the right ones).
    For each side: the share of them inside full fine-tuning's top r directions on that side, and inside its top `fixed`.
    Directions chosen at random would share r, or `fixed`, parts in the width of the matrix. Needs no GPU.
    """
    import torch

    full_resume = REPO / "checkpoints" / f"{FULL_RUN}_768_resume.pth"
    last = {rank: sorted((RUNS / f"local_lora_medical_rank{rank}").glob("step_*.pth"), key=lambda p: int(p.stem.split("_")[1])) for rank in RANKS}
    if not full_resume.exists() or not all(last.values()):
        return None
    base, full = _weights(BASE), _weights(full_resume)
    inside = lambda mine, theirs: (mine.T @ theirs).pow(2).sum().item() / mine.shape[1]  # noqa: E731
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    of_full, rows, first_a = {}, [], None
    for rank in RANKS:
        changes = _adapter_changes(_weights(last[rank][-1]))
        if rank == 16:
            first_a = torch.cat([a.flatten() for _, a in changes.values()])
        shares = {"output_side": [], "input_side": [], f"output_side_inside_the_top_{fixed}": [], f"input_side_inside_the_top_{fixed}": []}
        for layer, (delta, _) in changes.items():
            if layer not in of_full:
                u, _, vh = torch.linalg.svd((full[f"{layer}.weight"] - base[f"{layer}.weight"]).double(), full_matrices=False)
                of_full[layer] = (u, vh.T)
            u, _, vh = torch.linalg.svd(delta.double(), full_matrices=False)
            mine = {"output_side": u[:, :rank], "input_side": vh.T[:, :rank]}
            for side, (name, theirs) in zip(("output_side", "input_side"), zip(("output_side", "input_side"), of_full[layer])):
                shares[name].append(inside(mine[side], theirs[:, :rank]))
                shares[f"{name}_inside_the_top_{fixed}"].append(inside(mine[side], theirs[:, :max(rank, fixed)]))
        width = next(iter(changes.values()))[0].shape[1]
        rows.append({"rank": rank, **{k: mean(v) for k, v in shares.items()}, "by_chance": rank / width, f"by_chance_inside_the_top_{fixed}": max(rank, fixed) / width})
    out = {"fixed": fixed, "adapters": rows}
    # Two adapters of the same rank that began from the trainer's fixed seed, trained on different files: how alike their A matrices still are.
    other = REPO / "out" / f"{IDENTITY_RUNS[-1][0]}_768.pth"
    if first_a is not None and other.exists():
        other_a = torch.cat([a.flatten() for _, a in _adapter_changes(_weights(other)).values()])
        if other_a.shape == first_a.shape:
            out["cosine_of_A_between_the_medical_and_the_identity_adapter_of_rank_16"] = torch.nn.functional.cosine_similarity(first_a, other_a, dim=0).item()
    return out


def identity_adapters_compared():
    """The identity adapters trained here against the released one, as weights: the size of the change B A and the direction of it. Needs no GPU."""
    import torch

    released = RELEASED["identity"]
    here = {epochs: REPO / "out" / f"{name}_768.pth" for name, epochs in IDENTITY_RUNS}
    if not released.exists() or not all(p.exists() for p in here.values()):
        return None
    flat = lambda changes, part: torch.cat([pair[part].flatten() for pair in changes.values()])  # noqa: E731
    theirs = _adapter_changes(_weights(released))
    out = {}
    for epochs, path in here.items():
        mine = _adapter_changes(_weights(path))
        out[f"{epochs}_epochs"] = {
            "size_against_the_released_adapter": (flat(mine, 0).norm() / flat(theirs, 0).norm()).item(),
            "cosine_of_the_two_changes": torch.nn.functional.cosine_similarity(flat(mine, 0), flat(theirs, 0), dim=0).item(),
            "cosine_of_the_two_A": torch.nn.functional.cosine_similarity(flat(mine, 1), flat(theirs, 1), dim=0).item(),
        }
    return out


def measured_without_the_card(window):
    """Everything in the result that is read from files alone, as (place in the result, name, value)."""
    return [("data", "met_in_fine_tuning", held_out_questions_in_fine_tuning()), ("data", "met_in_pretraining", held_out_questions_in_pretraining()),
            ("data", "held_out_against_the_window", held_out_conversations_against_the_window(window)),
            (None, "adapters_against_full_fine_tuning", adapters_against_full_fine_tuning()), (None, "identity_adapters_compared", identity_adapters_compared())]


def measure(quick=False):
    import datasets  # noqa: F401  (imported before torch, as the trainers do on Windows)
    import torch
    import torch.nn.functional as F
    from torch import nn, optim
    from transformers import AutoTokenizer

    from dataset.lm_dataset import PretrainDataset, SFTDataset, post_processing_chat
    from model.model_lora import apply_lora, load_lora, merge_lora
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    trainer = (REPO / "trainer" / "train_lora.py").read_text(encoding="utf-8")
    full_trainer = (REPO / "trainer" / "train_full_sft.py").read_text(encoding="utf-8")
    default = lambda source, name, kind=float: kind(re.search(rf"--{name}\"?'?, (?:type=\w+, )?default=([\w.\-]+)", source).group(1))  # noqa: E731
    window = default(trainer, "max_seq_len", int)
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    stderr = lambda v: (sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1) / len(v)) ** 0.5  # noqa: E731
    limit = (lambda rows: rows[:48]) if quick else (lambda rows: rows)

    # ---- the three sets of text every model is scored on -----------------------------------
    # The trainer adds a system prompt to one conversation in five at random, and keeps an empty
    # thinking tag in one conversation in five. Here both choices are fixed (no system prompt, the
    # empty tag always removed), so every set of weights is scored on identical tokens.
    def conversations(path, count=None):
        ds = SFTDataset(str(path), tok, max_length=window)
        rows = []
        for index in range(len(ds) if count is None else min(count, len(ds))):
            text = post_processing_chat(ds.create_chat_prompt([dict(m) for m in ds.samples[index]["conversations"]]), remove_empty_think=True)
            ids = tok(text).input_ids[:window]
            ids = ids + [tok.pad_token_id] * (window - len(ids))
            rows.append((ids, ds.generate_labels(ids)))
        return ds, rows

    held_ds, held_rows = conversations(HELD_OUT)
    _, train_rows = conversations(TRAIN, 8)
    _, general_rows = conversations(DATA / "sft_sample.jsonl", GENERAL)
    identity_ds, identity_rows = conversations(IDENTITY_FILE)
    pre = PretrainDataset(str(REPO / "dataset" / "pretrain_t2t_mini.jsonl"), tok, max_length=window)
    g = torch.Generator().manual_seed(0)
    pretrain_rows = [tuple(t.tolist() for t in pre[i]) for i in torch.randperm(len(pre), generator=g)[:PRETRAIN_TEXTS].tolist()]
    held_rows, general_rows, pretrain_rows = limit(held_rows), limit(general_rows), limit(pretrain_rows)
    sets = {"held_out_medical": held_rows, "general_conversations": general_rows, "pretraining_texts": pretrain_rows}
    print({name: len(rows) for name, rows in sets.items()}, "identity", len(identity_rows), flush=True)

    def losses(model, rows, chunk=64):
        """For each row, the mean loss over its graded tokens. Then the mean over all graded tokens, as a trainer averages a batch."""
        per_row, total, count = [], 0.0, 0
        for i in range(0, len(rows), chunk):
            x = torch.tensor([r[0] for r in rows[i:i + chunk]], device=device)
            y = torch.tensor([r[1] for r in rows[i:i + chunk]], device=device)[:, 1:]
            with torch.no_grad():
                logits = model(x).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="none").view(len(x), -1)
            graded = y != -100
            per_row += (loss.sum(1) / graded.sum(1).clamp_min(1)).cpu().tolist()
            total, count = total + loss.sum().item(), count + int(graded.sum())
        return per_row, total / count

    def logits_of(model, rows):
        with torch.no_grad():
            return model(torch.tensor([r[0] for r in rows], device=device)).logits.float().cpu()

    # ---- building a model from a file -------------------------------------------------------
    def read(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state["model"] if "model" in state else state  # a resume file holds more than the weights
        return {k: v.float() for k, v in state.items()}

    def plain(state):
        model = MiniMindForCausalLM(MiniMindConfig())
        model.load_state_dict(state)
        return model.eval().to(device)

    def rank_of(state):
        return next(v.shape[0] for k, v in state.items() if k.endswith(".lora.A.weight"))

    def with_adapter(state):
        """A model from a file that holds the base weights and the adapter's, as the launcher keeps them."""
        model = MiniMindForCausalLM(MiniMindConfig())
        apply_lora(model, rank=rank_of(state))
        model.load_state_dict(state)  # strict: every weight of the model must be in the file, and nothing else
        return model.eval().to(device)

    def from_adapter_file(path, rank):
        """The repository's own way: the base weights, then apply_lora, then load_lora."""
        model = plain(base_state)
        apply_lora(model, rank=rank)
        load_lora(model, str(path))
        return model.eval()

    def any_model(state):
        return with_adapter(state) if any(".lora." in k for k in state) else plain(state)

    base_state = read(BASE)
    base = plain(base_state)
    base_scores = {name: losses(base, rows) for name, rows in sets.items()}
    print("base", {name: round(pooled, 4) for name, (_, pooled) in base_scores.items()}, flush=True)

    def score(model):
        """Loss on each of the three sets, with the change against the base weights over the same rows."""
        out, per_conversation = {}, None
        for name, rows in sets.items():
            per_row, pooled = losses(model, rows)
            change = [a - b for a, b in zip(per_row, base_scores[name][0])]
            out[name] = {"loss": mean(per_row), "loss_standard_error": stderr(per_row), "loss_per_token": pooled,
                         "change": mean(change), "change_standard_error": stderr(change)}
            if name == "held_out_medical":
                per_conversation = per_row
        return out, per_conversation

    # ---- which layers get an adapter, and what it is at the start -----------------------------
    fresh = plain(base_state)
    linear = [(name, tuple(m.weight.shape)) for name, m in fresh.named_modules() if isinstance(m, nn.Linear)]
    apply_lora(fresh, rank=default(trainer, "lora_rank", int))
    adapted = [name for name, m in fresh.named_modules() if hasattr(m, "lora")]
    kinds = {}
    for name, shape in linear:
        kind = name.split(".")[-1]
        kinds.setdefault(kind, {"layer": kind, "shape": list(shape), "count": 0, "gets_an_adapter": name in adapted})["count"] += 1
    model_weights = sum(v.numel() for k, v in base_state.items() if k != "lm_head.weight")  # the output layer shares the embedding table
    start_difference = (logits_of(fresh, train_rows) - logits_of(base, train_rows)).abs().max().item()

    def adapter_gradients(model):
        """Length of the gradient on all A matrices and on all B matrices, for one batch of training conversations."""
        model.zero_grad(set_to_none=True)
        x = torch.tensor([r[0] for r in train_rows], device=device)
        y = torch.tensor([r[1] for r in train_rows], device=device)
        model(x, labels=y).loss.backward()
        size = lambda part: math.sqrt(sum(p.grad.float().pow(2).sum().item() for n, p in model.named_parameters() if f".lora.{part}." in n))  # noqa: E731
        out = {"A": size("A"), "B": size("B")}
        model.zero_grad(set_to_none=True)
        return out

    adapter_weights = sum(p.numel() for n, p in fresh.named_parameters() if ".lora." in n)
    a_size = math.sqrt(sum(p.float().pow(2).sum().item() for n, p in fresh.named_parameters() if ".lora.A." in n))
    start = {
        "largest_change_to_any_score": start_difference,
        "gradient": adapter_gradients(fresh),
        "size_of_A": a_size, "size_of_B": math.sqrt(sum(p.float().pow(2).sum().item() for n, p in fresh.named_parameters() if ".lora.B." in n)),
        "weight_decay_of_the_optimizer": optim.AdamW([nn.Parameter(torch.zeros(1))], lr=default(trainer, "learning_rate")).defaults["weight_decay"],
    }
    print("adapted", len(adapted), kinds, "start", start, flush=True)
    del fresh

    # ---- the runs ---------------------------------------------------------------------------
    def run_record(name, kind):
        folder = RUNS / name
        text = (folder / "train.log").read_text(encoding="utf-8", errors="replace")
        log = [(int(a), float(c), float(d)) for a, b, c, d in LOG_LINE.findall(text)]
        info = json.loads((folder / "run.json").read_text(encoding="utf-8")) if (folder / "run.json").exists() else {}
        said = re.search(r"LoRA 参数量: ([\d.]+) M", text)
        return {"name": name, "kind": kind, "command": (folder / "command.txt").read_text(encoding="utf-8").strip(),
                "finished": bool(info), "seconds": info.get("seconds"),
                "adapter_weights_in_millions_as_logged": float(said.group(1)) if said else None,
                "log": {"steps": [s for s, _, _ in log], "loss": [v for _, v, _ in log], "learning_rate": [v for _, _, v in log]}}

    def snapshots_of(name):
        return sorted((int(p.stem.split("_")[1]), p) for p in (RUNS / name).glob("step_*.pth"))

    first_name = f"local_lora_medical_rank{default(trainer, 'lora_rank', int)}"
    names = [(f"local_lora_medical_rank{rank}", "adapter") for rank in RANKS] + [(SECOND_RUN, "adapter"), (FULL_RUN, "every weight")]
    runs, final_models, missing = [], {}, []
    for name, kind in names:
        if not (RUNS / name / "train.log").exists() or not snapshots_of(name):
            missing.append(name)
            continue
        record = run_record(name, kind)
        record["snapshots"] = []
        kept = snapshots_of(name)
        for step, path in (kept[-1:] if quick else kept):
            state = read(path)
            model = any_model(state)
            results, per_conversation = score(model)
            record["snapshots"].append({"step": step, **results})
            if (step, path) == kept[-1]:
                record["held_out_loss_by_conversation"] = [round(v, 4) for v in per_conversation]
                if kind == "adapter":
                    record["rank"] = rank_of(state)
                    record["scaling"] = next(v.item() for k, v in state.items() if k.endswith(".lora.scaling"))
                    record["trained_weights"] = sum(v.numel() for k, v in state.items() if ".lora.A." in k or ".lora.B." in k)
                    adapter_file = REPO / "out" / f"{name}_768.pth"
                    record["adapter_file_bytes"] = adapter_file.stat().st_size if adapter_file.exists() else None
                else:
                    record["trained_weights"] = model_weights
                final_models[name] = state
            print(name, step, {k: (round(v["loss"], 4), round(v["change"], 4)) for k, v in results.items()}, flush=True)
            del model
        record["learning_rate"] = default(trainer if kind == "adapter" else full_trainer, "learning_rate")
        runs.append(record)

    # The trainer fixes its seed, so the second run of the default rank repeats the first: the same
    # starting adapter and the same order of conversations. What differs is only what a GPU does not
    # repeat exactly. It measures that, and not what another random start would give.
    rerun = None
    by_name = {r["name"]: r for r in runs}
    if first_name in by_name and SECOND_RUN in by_name:
        a, b = by_name[first_name], by_name[SECOND_RUN]
        both = [abs(x - y) for x, y in zip(a["log"]["loss"], b["log"]["loss"])]
        pairs = [x - y for x, y in zip(a["held_out_loss_by_conversation"], b["held_out_loss_by_conversation"])]
        rerun = {"logged_lines_compared": len(both), "largest_difference_in_a_logged_loss": max(both),
                 "held_out_difference": mean(pairs), "held_out_difference_standard_error": stderr(pairs),
                 "largest_held_out_difference_for_one_conversation": max(abs(v) for v in pairs)}
        print("rerun", rerun, flush=True)

    # ---- loading and merging, checked against the model the trainer had -----------------------
    checks = {}
    first = first_name
    adapter_path = REPO / "out" / f"{first}_768.pth"
    if first in final_models and adapter_path.exists() and (RUNS / first / "run.json").exists():
        rank = rank_of(final_models[first])
        trained = with_adapter(final_models[first])
        reference = logits_of(trained, train_rows)
        loaded = from_adapter_file(adapter_path, rank)
        # load_lora on a model that never had apply_lora: no layer has an adapter to fill.
        forgotten = plain(base_state)
        load_lora(forgotten, str(adapter_path))
        # The files above hold weights rounded to 16 bits. The resume file holds them as the trainer had them.
        resume_path = REPO / "checkpoints" / f"{first}_768_resume.pth"
        in_memory = with_adapter(read(resume_path)) if resume_path.exists() else None
        merged_path = DATA / "lora_merged_check.pth"
        merge_lora(from_adapter_file(adapter_path, rank), str(adapter_path), str(merged_path))
        merged = plain(read(merged_path))
        checks = {
            "run": first,
            "adapter_file_keys": len(torch.load(adapter_path, map_location="cpu", weights_only=True)),
            "adapter_file_bytes": adapter_path.stat().st_size, "whole_model_file_bytes": BASE.stat().st_size, "merged_file_bytes": merged_path.stat().st_size,
            "loaded_adapter_against_the_kept_snapshot": (logits_of(loaded, train_rows) - reference).abs().max().item(),
            "loaded_adapter_against_the_trainer_s_own_weights": (logits_of(loaded, train_rows) - logits_of(in_memory, train_rows)).abs().max().item() if in_memory else None,
            "largest_score": reference.abs().max().item(),
            "loaded_adapter_against_the_base": (logits_of(loaded, train_rows) - logits_of(base, train_rows)).abs().max().item(),
            "load_without_apply_against_the_base": (logits_of(forgotten, train_rows) - logits_of(base, train_rows)).abs().max().item(),
            "merged_against_the_loaded_adapter": (logits_of(merged, train_rows) - logits_of(loaded, train_rows)).abs().max().item(),
            "held_out_loss": {"base": base_scores["held_out_medical"][1], "base_with_adapter": losses(loaded, held_rows)[1], "merged": losses(merged, held_rows)[1]},
            "gradient_after_training": adapter_gradients(trained),
        }
        merged_path.unlink()
        print("checks", checks, flush=True)
        del trained, loaded, forgotten, merged, in_memory

    # ---- what full fine-tuning changed, against what an adapter can hold ------------------------
    spectrum = None
    full_resume = REPO / "checkpoints" / f"{FULL_RUN}_768_resume.pth"
    if FULL_RUN in final_models and full_resume.exists() and (RUNS / FULL_RUN / "run.json").exists():
        full_state = read(full_resume)  # full precision: the kept snapshots are rounded to 16 bits
        g = torch.Generator().manual_seed(0)
        noise = {}  # for each shape, the same shares for a matrix of independent random numbers

        def energy(delta):
            values = torch.linalg.svdvals(delta.double()).pow(2)
            return [(values[:k].sum() / values.sum()).item() for k in ENERGY_IN]

        def left_directions(delta, k):
            return torch.linalg.svd(delta.double(), full_matrices=False)[0][:, :k]

        by_kind, parts = {}, {}
        for key, value in base_state.items():
            if value.dim() == 2 and key != "lm_head.weight":
                kind = key.split(".")[-2]
                entry = by_kind.setdefault(kind, {"layer": kind, "shape": list(value.shape), "matrices": 0, "moved_squared": 0.0, "size_squared": 0.0, "energy": []})
                delta = full_state[key] - value
                entry["matrices"] += 1
                entry["moved_squared"] += delta.pow(2).sum().item()
                entry["size_squared"] += value.pow(2).sum().item()
                entry["energy"].append(energy(delta))
                parts[key] = torch.linalg.svd(delta.double(), full_matrices=False)
                if tuple(value.shape) not in noise:
                    noise[tuple(value.shape)] = energy(torch.randn(*value.shape, generator=g, dtype=torch.float64))
        everything = sum(e["moved_squared"] for e in by_kind.values())
        layers = [{"layer": e["layer"], "shape": e["shape"], "matrices": e["matrices"], "gets_an_adapter": kinds.get(e["layer"], {}).get("gets_an_adapter", False),
                   "relative_change": math.sqrt(e["moved_squared"] / e["size_squared"]), "share_of_all_change": e["moved_squared"] / everything,
                   "energy_in_top_directions": [mean([row[j] for row in e["energy"]]) for j in range(len(ENERGY_IN))],
                   "random_matrix_of_the_same_shape": noise[tuple(e["shape"])]} for e in by_kind.values()]

        # The shares above describe the update. Whether the small directions matter is a different
        # question: Adam gives every weight a step of about the same size whatever its gradient, so
        # an update can be spread over many directions without the task needing them. The test is to
        # keep only the largest directions of every matrix's update and score the result.
        def partly_tuned(keep, only_adapted=False):
            """The base weights plus the top `keep` directions of what full fine-tuning changed (None: all of it)."""
            state = dict(base_state)
            for key, (u, s, vh) in parts.items():
                if only_adapted and key[:-len(".weight")] not in adapted:
                    continue
                k = len(s) if keep is None else keep
                state[key] = base_state[key] + ((u[:, :k] * s[:k]) @ vh[:k]).float()
            if not only_adapted:
                for key, value in full_state.items():
                    if value.dim() != 2:
                        state[key] = value  # the normalisation gains have no directions to cut
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
            return plain(state)

        def held_out(model):
            per_row, pooled = losses(model, held_rows)
            change = [a - b for a, b in zip(per_row, base_scores["held_out_medical"][0])]
            return {"loss": mean(per_row), "loss_per_token": pooled, "change": mean(change), "change_standard_error": stderr(change),
                    "held_out_loss_by_conversation": [round(v, 4) for v in per_row]}

        kept_directions = [{"directions_kept": keep, **held_out(partly_tuned(keep))} for keep in ENERGY_IN + [256, None]]
        adapted_only = held_out(partly_tuned(None, only_adapted=True))
        print("kept directions", [(row["directions_kept"], round(row["change"], 4)) for row in kept_directions], "adapted layers only", round(adapted_only["change"], 4), flush=True)
        adapters = []
        for record in runs:
            if record["kind"] != "adapter":
                continue
            state, rank = final_models[record["name"]], record["rank"]
            shares, sizes, against_full, overlaps = [], [], [], []
            for name in adapted:
                delta = state[f"{name}.lora.B.weight"] @ state[f"{name}.lora.A.weight"] * record["scaling"]
                full_delta = full_state[f"{name}.weight"] - base_state[f"{name}.weight"]
                values = torch.linalg.svdvals(delta.double()).pow(2)
                shares.append((values[0] / values.sum()).item())
                sizes.append(delta.norm().item() / base_state[f"{name}.weight"].norm().item())
                against_full.append(delta.norm().item() / full_delta.norm().item())
                both = left_directions(delta, rank).T @ left_directions(full_delta, rank)
                overlaps.append(both.pow(2).sum().item() / rank)
            adapters.append({"name": record["name"], "rank": rank, "energy_in_the_top_direction": mean(shares), "relative_change": mean(sizes),
                             "size_against_the_full_run": mean(against_full), "overlap_with_the_full_run": mean(overlaps), "overlap_by_chance": rank / 768})
        spectrum = {"directions": ENERGY_IN, "layers": layers, "adapters": adapters,
                    "share_of_all_change_in_adapted_layers": sum(row["share_of_all_change"] for row in layers if row["gets_an_adapter"]),
                    "full_update_cut_to_its_top_directions": kept_directions,
                    "full_update_in_the_adapted_layers_only": adapted_only}
        print("spectrum", json.dumps(spectrum)[:900], flush=True)
        del full_state, parts

    # ---- the small identity file, and the adapters the repository ships ------------------------
    def replies(model):
        out = []
        for question in QUESTIONS + [held_ds.samples[0]["conversations"][0]["content"]]:
            ids = tok(tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)).input_ids
            x = torch.tensor([ids], device=device)
            with torch.no_grad():
                produced = model.generate(inputs=x, attention_mask=torch.ones_like(x), max_new_tokens=NEW_TOKENS, do_sample=False,
                                          eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            new = produced[0, len(ids):].tolist()
            ended = tok.eos_token_id in new
            out.append({"question": question, "text": tok.decode(new[:new.index(tok.eos_token_id)] if ended else new), "ended": ended})
        return out

    identity_questions = {json.loads(line)["conversations"][0]["content"].strip() for line in IDENTITY_FILE.read_text(encoding="utf-8").splitlines() if line.strip()}
    base_identity = losses(base, identity_rows)[0]
    writers = [{"name": "the weights every run starts from", "replies": replies(base), "identity_file_loss": mean(base_identity)}]

    def describe(label, model, extra=None):
        results, _ = score(model)
        on_identity = losses(model, identity_rows)[0]
        entry = {"name": label, **(extra or {}), "replies": replies(model), "identity_file_loss": mean(on_identity),
                 "identity_file_change": mean([a - b for a, b in zip(on_identity, base_identity)]), **results}
        writers.append(entry)
        print(label, {k: round(v["change"], 4) for k, v in results.items()}, "identity", round(entry["identity_file_loss"], 4), flush=True)

    for name, epochs in IDENTITY_RUNS:
        path = REPO / "out" / f"{name}_768.pth"
        if path.exists() and (RUNS / name / "run.json").exists():
            describe(name, from_adapter_file(path, default(trainer, "lora_rank", int)), {"epochs": epochs, **{k: v for k, v in run_record(name, "adapter").items() if k in ("command", "seconds", "log")}})
        else:
            missing.append(name)
    for what, path in RELEASED.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        rank = next(v.shape[0] for k, v in saved.items() if k.endswith(".lora.A.weight"))
        describe(f"released {what} adapter", from_adapter_file(path, rank), {"rank": rank, "keys_in_the_file": len(saved), "file_bytes": path.stat().st_size})
    # Not every number above is a loss on new text. The released medical adapter was presumably
    # trained on the whole medical file, which contains this lesson's held-out part, and the loss on
    # the identity file is a training loss for every adapter trained on that file.
    for name in (first, FULL_RUN):
        if name in final_models:
            describe(name, any_model(final_models[name]))

    result = {
        "data": {**json.loads(SPLIT.read_text(encoding="utf-8")), "window": window, "held_out_scored": len(held_rows),
                 "general_conversations": len(general_rows), "pretraining_texts": len(pretrain_rows), "identity_conversations": len(identity_rows),
                 "questions_in_the_identity_file": sorted(q for q in QUESTIONS if q in identity_questions)},
        "defaults": {"rank": default(trainer, "lora_rank", int), "epochs": default(trainer, "epochs", int), "batch_size": default(trainer, "batch_size", int),
                     "learning_rate": default(trainer, "learning_rate"), "window": window, "base": re.search(r"--from_weight', default='(\w+)'", trainer).group(1),
                     "full_fine_tuning_learning_rate": default(full_trainer, "learning_rate"),
                     "full_fine_tuning_epochs": default(full_trainer, "epochs", int), "full_fine_tuning_window": default(full_trainer, "max_seq_len", int),
                     "full_fine_tuning_batch_size": default(full_trainer, "batch_size", int)},
        "adapted": {"layers": adapted, "kinds_of_linear_layer": list(kinds.values()), "model_weights": model_weights,
                    "adapter_weights_at_the_default_rank": adapter_weights, "start": start},
        "base": {name: {"loss": mean(per_row), "loss_standard_error": stderr(per_row), "loss_per_token": pooled} for name, (per_row, pooled) in base_scores.items()},
        "base_held_out_loss_by_conversation": [round(v, 4) for v in base_scores["held_out_medical"][0]],
        "runs": runs,
        "checks": checks,
        "rerun_of_the_default_rank": rerun,
        "spectrum": spectrum,
        "writers": writers,
        "missing_runs": missing,
    }
    if not quick:  # the search of the pretraining file alone takes about twenty minutes
        for place, name, value in measured_without_the_card(window):
            (result[place] if place else result)[name] = value
    target = DATA / "lora_quick.json" if quick else OUT
    target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", target, "missing", missing)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["files"]:  # measures again what is read from files alone, and puts it into the stored result
        result = json.loads(OUT.read_text(encoding="utf-8"))
        for place, name, value in measured_without_the_card(result["data"]["window"]):
            (result[place] if place else result)[name] = value
            print(name, json.dumps(value), flush=True)
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    else:
        measure(quick=sys.argv[1:] == ["quick"])
