"""Lesson 14: what a benchmark number is made of, and what the server sends.

Run from the repository root. Every part runs on the CPU.

    uv run --python .venv python learn/lab/serving.py convert   # the transformers layout, and the merged adapter
    uv run --python .venv python learn/lab/serving.py history   # when the README's rows and the published weights changed; fetches the first weight file
    uv run --python .venv python learn/lab/serving.py harness   # print the benchmark commands to run
    uv run --python .venv python learn/lab/serving.py score     # score ARC-Easy with this file's own scorer
    uv run --python .venv python learn/lab/serving.py letters   # score the harness's C-Eval prompts again in 32-bit
    uv run --python .venv python learn/lab/serving.py sample    # the eight prompts of eval_llm.py, four seeds each
    uv run --python .venv python learn/lab/serving.py serve     # start the server on this machine only and call it
    uv run --python .venv python learn/lab/serving.py           # put the parts together

The parts are kept under out/data/serving_parts/ and the last command writes
learn/public/results/serving.json from whichever parts exist.
"""
import os

# The graphics card is busy with training runs. A value of -1 hides it; an empty value does not on Windows.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import ast
import importlib
import json
import math
import re
import socket
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8")

THREADS = 6
DENSE = REPO / "out" / "full_sft_768.pth"
PRETRAINED = REPO / "out" / "pretrain_768.pth"
EXAM_ADAPTER = REPO / "out" / "downloads" / "minimind-3-pytorch" / "lora_exam_768.pth"
MERGED = REPO / "out" / "local_merge_exam_768.pth"
HUB = REPO / "out" / "downloads" / "minimind-3-hub"
HUB_NAME = "jingyaogong/minimind-3"
# The same folder as it was first published, fetched by the history step.
HUB_FIRST = REPO / "out" / "downloads" / "minimind-3-hub-first"
BASE_DIR = REPO / "out" / "hf" / "minimind-3"
EXAM_DIR = REPO / "out" / "hf" / "minimind-3-exam"
EVAL = REPO / "out" / "eval"
PARTS = REPO / "out" / "data" / "serving_parts"
RESULT = REPO / "learn" / "public" / "results" / "serving.json"

# name of the harness run, model folder, task, whether the chat template is applied
HARNESS_RUNS = [
    ("lm_eval_arc", BASE_DIR, "arc_easy", True),
    ("lm_eval_arc_plain", BASE_DIR, "arc_easy", False),
    ("lm_eval_arc_exam", EXAM_DIR, "arc_easy", True),
    ("lm_eval_arc_exam_plain", EXAM_DIR, "arc_easy", False),
    ("lm_eval_ceval", BASE_DIR, "ceval-valid", True),
    ("lm_eval_ceval_plain", BASE_DIR, "ceval-valid", False),
    ("lm_eval_ceval_exam", EXAM_DIR, "ceval-valid", True),
    ("lm_eval_ceval_exam_plain", EXAM_DIR, "ceval-valid", False),
    ("lm_eval_arc_first_weights", HUB_FIRST, "arc_easy", True),
    ("lm_eval_arc_first_weights_plain", HUB_FIRST, "arc_easy", False),
    ("lm_eval_ceval_first_weights", HUB_FIRST, "ceval-valid", True),
    ("lm_eval_ceval_first_weights_plain", HUB_FIRST, "ceval-valid", False),
]
HARNESS = {run[0]: run for run in HARNESS_RUNS}
# name, weights, how the question is wrapped
VARIANTS = [
    ("chat_template", DENSE, "chat"),
    ("assistant_header_only", DENSE, "chat_without_the_empty_thinking_block"),
    ("plain", DENSE, "plain"),
    ("exam_adapter", MERGED, "chat"),
    ("pretrained_plain", PRETRAINED, "plain"),
    ("plain_after_the_start_token", DENSE, "plain_after_the_start_token"),
    ("pretrained_plain_after_the_start_token", PRETRAINED, "plain_after_the_start_token"),
]
# C-Eval through the harness: name on the page, run with the README's command, weights
LETTER_RUNS = [
    ("released", "lm_eval_ceval", DENSE),
    ("with_the_exam_adapter", "lm_eval_ceval_exam", MERGED),
]
EMPTY_THINKING = "<think>\n\n</think>\n\n"
SEEDS = [0, 1, 2, 3]
SAMPLE_TOKENS = 64
ANSWER_TOKENS = 96
DISCONNECT_CAP = 300
THINKING_CAPS = [192, 1024]
FORWARD_ITEMS = 100
QUESTION = "为什么天空是蓝色的"
LONG_QUESTION = "请写一篇关于春天的长文章"
TOOL_QUESTION = "北京今天天气怎么样？"
CHECK_TEXTS = [
    [{"role": "user", "content": "Why is the sky blue?"}],
    [{"role": "user", "content": "推荐一些中国的美食"}],
    [{"role": "user", "content": "请用Python写一个计算斐波那契数列的函数"}],
]


def write_part(name, value):
    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {(PARTS / name).relative_to(REPO)}.json")


def read_part(name):
    path = PARTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load(torch, path):
    """The repository's own model class in 32-bit, from a file that stores 16-bit values."""
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.float().eval()


def tokenizer_of_the_repository():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(REPO / "model"))


def same_text(a, b):
    return a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n")


# ---------------------------------------------------------------------------------------------
# The transformers layout
# ---------------------------------------------------------------------------------------------

def convert():
    """Run the repository's converter, then check what it wrote against the model it came from."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
    from model.model_lora import apply_lora, load_lora
    from model.model_minimind import MiniMindConfig

    torch.set_num_threads(THREADS)
    # The converter reads the tokenizer from '../model/', so it has to run from scripts/.
    os.chdir(REPO / "scripts")
    converter = importlib.import_module("scripts.convert_model")
    converter.lm_config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=8192, use_moe=False)
    converter.convert_torch2transformers(str(DENSE), str(BASE_DIR))
    converter.convert_merge_base_lora(str(DENSE), str(EXAM_ADAPTER), str(MERGED))
    converter.convert_torch2transformers(str(MERGED), str(EXAM_DIR))
    os.chdir(REPO)

    tokenizer = tokenizer_of_the_repository()
    state = torch.load(DENSE, map_location="cpu", weights_only=True)
    config = json.loads((BASE_DIR / "config.json").read_text(encoding="utf-8"))
    expected = Qwen3ForCausalLM(Qwen3Config(**{k: v for k, v in config.items() if k not in ("architectures", "dtype", "model_type", "transformers_version")})).state_dict()
    out = {
        "tensors_in_the_weight_file": len(state),
        "tensors_the_library_s_class_expects": len(expected),
        "same_names_and_shapes": {k: tuple(v.shape) for k, v in state.items()} == {k: tuple(v.shape) for k, v in expected.items()},
        "class_written_in_the_config": config["architectures"][0],
        "files": {p.name: p.stat().st_size for p in sorted(BASE_DIR.iterdir()) if p.is_file()},
        "weight_file_megabytes": DENSE.stat().st_size / 1e6,
    }

    def logits_of(model, messages):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, return_tensors="pt").input_ids
        with torch.no_grad():
            return model(input_ids=ids).logits[0]

    own, library = load(torch, DENSE), AutoModelForCausalLM.from_pretrained(str(BASE_DIR), torch_dtype=torch.float32).eval()
    gaps, largest, same_top, positions = [], 0.0, 0, 0
    for messages in CHECK_TEXTS:
        a, b = logits_of(own, messages), logits_of(library, messages)
        gaps.append((a - b).abs().max().item())
        largest = max(largest, a.abs().max().item())
        same_top += (a.argmax(-1) == b.argmax(-1)).sum().item()
        positions += a.shape[0]
    out["against_the_repository_s_class"] = {
        "texts": len(CHECK_TEXTS), "positions": positions, "largest_logit_difference": max(gaps),
        "largest_logit": largest, "positions_with_the_same_top_token": same_top,
    }

    if (HUB / "model.safetensors").exists():
        mine, theirs = load_file(str(BASE_DIR / "model.safetensors")), load_file(str(HUB / "model.safetensors"))
        names = ["chat_template.jinja", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"]
        out["against_the_published_folder"] = {
            "tensors": len(theirs),
            "tensors_equal_bit_for_bit": sum(k in mine and torch.equal(mine[k], theirs[k]) for k in theirs),
            "other_files": len(names),
            "other_files_with_the_same_text": sum(same_text(BASE_DIR / n, HUB / n) for n in names),
        }

    # The adapter kept beside the weights, against the adapter merged into them and rounded to 16 bits.
    beside = load(torch, DENSE)
    apply_lora(beside, rank=16)
    load_lora(beside, str(EXAM_ADAPTER))
    merged_state = torch.load(MERGED, map_location="cpu", weights_only=True)
    merged = load(torch, MERGED)
    adapted = [k for k in state if not torch.equal(state[k], merged_state[k])]
    values = sum(state[k].numel() for k in adapted)
    changed = sum((state[k] != merged_state[k]).sum().item() for k in adapted)
    gaps = [(logits_of(beside, m) - logits_of(merged, m)).abs().max().item() for m in CHECK_TEXTS]
    moved = [(logits_of(own, m) - logits_of(merged, m)).abs().max().item() for m in CHECK_TEXTS]
    out["merged_adapter"] = {
        "matrices_changed": len(adapted), "matrices": sum(v.dim() == 2 for v in state.values()),
        "values_in_those_matrices": values, "values_changed_in_the_16_bit_file": changed,
        "adapter_megabytes": EXAM_ADAPTER.stat().st_size / 1e6,
        "largest_logit_difference_between_merged_and_kept_beside": max(gaps),
        "largest_logit_difference_the_adapter_makes": max(moved),
    }
    write_part("convert", out)
    print(json.dumps(out, indent=1))


def harness_command(run, folder, task, template):
    return (
        "uv run --python .venv --no-project --with lm-eval lm_eval --model hf "
        f"--model_args pretrained={folder.relative_to(REPO).as_posix()},dtype=auto --tasks {task} --batch_size 16 "
        f"--device cpu --trust_remote_code {'--apply_chat_template ' if template else ''}--log_samples --output_path out/eval/{run}"
    )


def harness():
    print("Set CUDA_VISIBLE_DEVICES=-1 and PYTHONUTF8=1 first; the second one keeps the final table from failing on Windows.")
    print("The four runs on the first weight file need the folder that the history step fetches.\n")
    for run in HARNESS_RUNS:
        print(harness_command(*run), "\n")


def history():
    """When each README row entered the repository, and when the published weight file changed."""
    import subprocess
    from huggingface_hub import HfApi, snapshot_download
    figures = readme_figures()["rows"]
    rows = {}
    for model, row in figures.items():
        # The oldest commit whose change adds or removes the row's ARC figure is the one that added it.
        log = subprocess.run(
            ["git", "log", "--reverse", "--format=%h %ad", "--date=short", f"-S{row['arc']:.2f}", "--", "README_en.md"],
            cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\n")
        commit, date = log[0].split()
        rows[model] = {"figure_searched_for": row["arc"], "commit": commit, "date": date, "commits_that_touch_the_figure": len([x for x in log if x])}
    api, revisions, last = HfApi(), [], None
    for c in reversed(api.list_repo_commits(HUB_NAME)):
        files = {f.path: f for f in api.list_repo_tree(HUB_NAME, revision=c.commit_id) if getattr(f, "lfs", None)}
        weights = files["model.safetensors"].lfs.sha256 if "model.safetensors" in files else None
        revisions.append({"revision": c.commit_id, "date": c.created_at.date().isoformat(), "weight_file_sha256": weights, "weight_file_changed": weights != last})
        last = weights
    first = next(r for r in revisions if r["weight_file_sha256"])
    snapshot_download(HUB_NAME, revision=first["revision"], local_dir=str(HUB_FIRST), allow_patterns=["*.json", "*.jinja", "model.safetensors"])
    from safetensors.torch import load_file
    then, now = load_file(str(HUB_FIRST / "model.safetensors")), load_file(str(HUB / "model.safetensors"))
    names = [n for n in ("config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json") if (HUB / n).exists()]
    write_part("history", {
        "readme_rows": rows, "published_folder": HUB_NAME, "revisions": revisions,
        "a_folder_is_published_under_the_adapter_row_s_name": any(m.id == HUB_NAME + "-exam" for m in api.list_models(author=HUB_NAME.split("/")[0])),
        "first_weights_against_today_s": {
            "tensors": len(now), "same_names_and_shapes": {k: tuple(v.shape) for k, v in then.items()} == {k: tuple(v.shape) for k, v in now.items()},
            "tensors_equal_bit_for_bit": sum(bool((then[k] == now[k]).all()) for k in now if k in then),
            "other_files": len(names), "other_files_with_the_same_text": sum(same_text(HUB_FIRST / n, HUB / n) for n in names),
        },
    })


# ---------------------------------------------------------------------------------------------
# Scoring a multiple-choice test
# ---------------------------------------------------------------------------------------------

def arc_items():
    from datasets import load_dataset
    rows = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    return [
        {"id": r["id"], "question": r["question"], "choices": r["choices"]["text"], "labels": r["choices"]["label"],
         "answer": r["choices"]["label"].index(r["answerKey"])}
        for r in rows
    ]


def wrap(tokenizer, item, wrapper):
    """The text the model reads, and the text whose probability is scored, for each choice."""
    question = f"Question: {item['question']}\nAnswer:"
    if wrapper == "plain":
        return question, [" " + c for c in item["choices"]]
    if wrapper == "plain_after_the_start_token":
        # Every pretraining sequence begins with this token, and eval_llm.py puts it in front of a pretrained model's prompt.
        return tokenizer.bos_token + question, [" " + c for c in item["choices"]]
    context = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    if wrapper == "chat_without_the_empty_thinking_block":
        assert context.endswith(EMPTY_THINKING)
        context = context[: -len(EMPTY_THINKING)]
    return context, list(item["choices"])


def log_likelihoods(torch, model, tokenizer, context, continuations):
    """The summed log-probability of each continuation after the context, in 32-bit."""
    head = tokenizer(context, add_special_tokens=False).input_ids
    tails = [tokenizer(c, add_special_tokens=False).input_ids for c in continuations]
    width = len(head) + max(len(t) for t in tails)
    ids = torch.zeros(len(tails), width, dtype=torch.long)
    for row, tail in enumerate(tails):
        ids[row, : len(head) + len(tail)] = torch.tensor(head + tail)
    with torch.no_grad():
        # Each position sees only what is to its left, so the padding on the right changes nothing.
        logp = torch.log_softmax(model(input_ids=ids).logits.float(), dim=-1)  # a 16-bit model is scored as it is; only the sum is 32-bit
    sums = []
    for row, tail in enumerate(tails):
        at = torch.arange(len(head) - 1, len(head) + len(tail) - 1)
        sums.append(logp[row, at, torch.tensor(tail)].sum().item())
    return sums, [len(t) for t in tails]


def score(only=None):
    import torch
    torch.set_num_threads(THREADS)
    tokenizer = tokenizer_of_the_repository()
    items = read_part("arc_easy_items")
    if items is None:
        items = arc_items()
        write_part("arc_easy_items", items)
    for name, weights, wrapper in VARIANTS:
        if only and name != only or (PARTS / f"score_{name}.json").exists():
            continue
        model, start, sums, tokens = load(torch, weights), time.time(), [], []
        for n, item in enumerate(items):
            context, continuations = wrap(tokenizer, item, wrapper)
            s, t = log_likelihoods(torch, model, tokenizer, context, continuations)
            sums.append(s)
            tokens.append(t)
            if n % 400 == 0:
                print(f"{name}: {n} of {len(items)} items, {time.time() - start:.0f} s", flush=True)
        write_part(f"score_{name}", {
            "name": name, "weights": weights.name, "wrapper": wrapper, "seconds": time.time() - start,
            "example_of_the_text_read": wrap(tokenizer, items[0], wrapper)[0], "example_of_the_text_scored": wrap(tokenizer, items[0], wrapper)[1][0],
            "log_likelihoods": sums, "tokens": tokens,
        })


def score_letters():
    """The harness's own C-Eval prompts, scored again in 32-bit: the harness's 16-bit scores tie exactly on some questions."""
    import torch
    torch.set_num_threads(THREADS)
    tokenizer = tokenizer_of_the_repository()
    for label, run, weights in LETTER_RUNS:
        harness = read_harness(run)
        if harness is None or (PARTS / f"score_ceval_{label}.json").exists():
            continue
        rows = [r for task in sorted(harness[1]) for r in harness[1][task]]
        model, start, sums = load(torch, weights), time.time(), []
        for n, row in enumerate(rows):
            arguments = [row["arguments"][f"gen_args_{k}"] for k in range(len(row["filtered_resps"]))]
            assert all(a["arg_0"] == arguments[0]["arg_0"] for a in arguments)
            sums.append(log_likelihoods(torch, model, tokenizer, arguments[0]["arg_0"], [a["arg_1"] for a in arguments])[0])
            if n % 200 == 0:
                print(f"{label}: {n} of {len(rows)} questions, {time.time() - start:.0f} s", flush=True)
        write_part(f"score_ceval_{label}", {"run": run, "weights": weights.name, "seconds": time.time() - start, "log_likelihoods": sums})


# ---------------------------------------------------------------------------------------------
# Reading answers by eye
# ---------------------------------------------------------------------------------------------

def prompts_of_the_script():
    tree = ast.parse((REPO / "eval_llm.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "prompts":
            return ast.literal_eval(node.value)


def sample():
    """The eight prompts of eval_llm.py with its sampling settings, four fixed seeds each, and once without sampling."""
    import torch
    from trainer.trainer_utils import setup_seed
    torch.set_num_threads(THREADS)
    source = (REPO / "eval_llm.py").read_text(encoding="utf-8")
    temperature = float(re.search(r"--temperature', default=([\d.]+)", source).group(1))
    top_p = float(re.search(r"--top_p', default=([\d.]+)", source).group(1))
    tokenizer, model = tokenizer_of_the_repository(), load(torch, DENSE)
    rows = []
    for prompt in prompts_of_the_script():
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, open_thinking=False)
        inputs = tokenizer(text, return_tensors="pt", truncation=True)
        width = inputs.input_ids.shape[1]

        def run(**options):
            out = model.generate(inputs=inputs.input_ids, attention_mask=inputs.attention_mask, max_new_tokens=SAMPLE_TOKENS,
                                 pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, repetition_penalty=1, **options)
            return out[0][width:].tolist()

        drawn = []
        for seed in SEEDS:
            setup_seed(seed)
            drawn.append(run(do_sample=True, top_p=top_p, temperature=temperature))
        shared = []
        for a in range(len(drawn)):
            for b in range(a + 1, len(drawn)):
                same = 0
                while same < min(len(drawn[a]), len(drawn[b])) and drawn[a][same] == drawn[b][same]:
                    same += 1
                shared.append(same)
        rows.append({
            "prompt": prompt,
            "sampled": [tokenizer.decode(d, skip_special_tokens=True) for d in drawn],
            "without_sampling": tokenizer.decode(run(do_sample=False), skip_special_tokens=True),
            "different_answers": len({tuple(d) for d in drawn}),
            "tokens_shared_at_the_start": {"mean": sum(shared) / len(shared), "largest": max(shared)},
        })
        print(prompt, rows[-1]["different_answers"], rows[-1]["tokens_shared_at_the_start"], flush=True)
    write_part("sample", {
        "temperature": temperature, "top_p": top_p, "seeds": SEEDS, "longest_answer_in_tokens": SAMPLE_TOKENS,
        "longest_answer_in_the_script": int(re.search(r"--max_new_tokens', default=(\d+)", source).group(1)), "prompts": rows,
    })


# ---------------------------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------------------------

def tools_of_the_repository():
    tree = ast.parse((REPO / "scripts" / "eval_toolcall.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "TOOLS":
            return {t["function"]["name"]: t for t in ast.literal_eval(node.value)}


def serve():
    """Start the repository's server on 127.0.0.1 only, and record what it sends back."""
    import httpx
    import psutil
    import torch
    import uvicorn
    from openai import OpenAI

    torch.set_num_threads(THREADS)
    # The script builds its weight path as '../out/...', so it has to run from scripts/.
    os.chdir(REPO / "scripts")
    module = importlib.import_module("scripts.serve_openai_api")
    source = (REPO / "scripts" / "serve_openai_api.py").read_text(encoding="utf-8")
    module.device = "cpu"
    module.model, module.tokenizer = module.init_model(argparse.Namespace(
        load_from="../model", save_dir="out", weight="full_sft", lora_weight="None", lora_rank=16, hidden_size=768,
        num_hidden_layers=8, max_seq_len=8192, use_moe=0, inference_rope_scaling=False, device="cpu"))
    os.chdir(REPO)

    # Record every call the server makes to the model: when it started, when it returned, how many tokens it made.
    calls, original = [], module.model.generate

    def recorded(*positional, **options):
        entry = {"started": time.perf_counter(), "prompt_tokens": positional[0].shape[1]}
        calls.append(entry)
        produced = original(*positional, **options)
        entry["ended"], entry["new_tokens"] = time.perf_counter(), produced.shape[1] - positional[0].shape[1]
        return produced

    module.model.generate = recorded

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(module.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    base = f"http://127.0.0.1:{port}"
    url = base + "/v1/chat/completions"
    host, written_port = re.search(r'uvicorn\.run\(app, host="([\d.]+)", port=(\d+)\)', source).groups()
    out = {
        "address_in_the_script": {"host": host, "port": int(written_port)},
        "address_used_here": "127.0.0.1",
        "values_stored_as": str(next(module.model.parameters()).dtype).replace("torch.", ""),
        "threads": THREADS,
        "processor_in_use_before_the_timings_percent": psutil.cpu_percent(interval=2),
    }

    def body(question=QUESTION, **changes):
        return {"model": "minimind", "messages": [{"role": "user", "content": question}], "temperature": 0, "max_tokens": ANSWER_TOKENS, **changes}

    def finished(index):
        while "ended" not in calls[index]:
            time.sleep(0.02)
        return calls[index]

    def rate(call):
        return call["new_tokens"] / (call["ended"] - call["started"])

    def stream(request, stop_after_first=False):
        """Read the raw lines of a streamed reply, with the time each event arrived."""
        index, start, lines, events, arrivals = len(calls), time.perf_counter(), [], [], []
        with httpx.stream("POST", url, json=request, timeout=None) as response:
            status, kind = response.status_code, response.headers.get("content-type")
            for line in response.iter_lines():
                lines.append(line)
                if line.startswith("data: "):
                    arrivals.append(time.perf_counter() - start)
                    try:
                        events.append(json.loads(line[6:]))
                    except json.JSONDecodeError:
                        events.append(line[6:])
                    if stop_after_first:
                        break
        left = time.perf_counter()
        return {"index": index, "start": start, "left": left, "status": status, "kind": kind, "lines": lines, "events": events, "arrivals": arrivals}

    def joined(events, field):
        return "".join(e["choices"][0]["delta"].get(field) or "" for e in events if isinstance(e, dict) and "choices" in e)

    # 1. One reply in one piece.
    start = time.perf_counter()
    reply = httpx.post(url, json=body(stream=False), timeout=None)
    whole = reply.json()
    call = finished(len(calls) - 1)
    out["in_one_piece"] = {
        "status": reply.status_code, "keys": list(whole), "keys_of_the_message": list(whole["choices"][0]["message"]),
        "finish_reason": whole["choices"][0]["finish_reason"], "content": whole["choices"][0]["message"]["content"],
        "seconds": time.perf_counter() - start, "new_tokens": call["new_tokens"], "prompt_tokens": call["prompt_tokens"],
        "tokens_a_second": rate(call), "question": QUESTION, "token_cap": ANSWER_TOKENS, "has_a_usage_count": "usage" in whole,
    }

    # 2. The same reply as a stream.
    got = stream(body(stream=True))
    call = finished(got["index"])
    text = joined(got["events"], "content")
    out["as_a_stream"] = {
        "status": got["status"], "content_type": got["kind"], "events": len(got["events"]),
        "first_lines": got["lines"][:6], "last_lines": [line for line in got["lines"] if line][-2:],
        "keys_of_an_event": sorted({k for e in got["events"] if isinstance(e, dict) for k in e}),
        "ends_with_a_done_line": any(line.strip() == "data: [DONE]" for line in got["lines"]),
        "seconds_to_the_first_event": got["arrivals"][0], "seconds": got["arrivals"][-1],
        "new_tokens": call["new_tokens"], "tokens_a_second": rate(call),
        "same_text_as_in_one_piece": text.strip() == out["in_one_piece"]["content"].strip(),
        "characters": len(text),
    }

    # 3. The defaults a request gets when it leaves a field out, read from the request class.
    fields = module.ChatRequest.model_fields
    out["defaults"] = {name: fields[name].default for name in ("temperature", "top_p", "max_tokens", "stream")}
    out["positions_the_model_was_built_for"] = module.model.config.max_position_embeddings

    # 4. Thinking switched on, once with a cap the thought does not fit in and once with room to finish.
    out["thinking"] = []
    for cap in THINKING_CAPS:
        got = stream(body(stream=True, open_thinking=True, max_tokens=cap))
        call = finished(got["index"])
        reasoning, content = joined(got["events"], "reasoning_content"), joined(got["events"], "content")
        whole = httpx.post(url, json=body(stream=False, open_thinking=True, max_tokens=cap), timeout=None).json()
        finished(len(calls) - 1)
        message = whole["choices"][0]["message"]
        out["thinking"].append({
            "token_cap": cap, "new_tokens": call["new_tokens"],
            "as_a_stream": {"reasoning_characters": len(reasoning), "content_characters": len(content), "reasoning": reasoning, "content": content},
            "in_one_piece": {"keys_of_the_message": list(message), "reasoning_characters": len(message.get("reasoning_content") or ""),
                             "content_characters": len(message["content"]), "content": message["content"]},
        })

    # 5. A tool offered.
    tools = [tools_of_the_repository()["get_current_weather"]]
    got = stream(body(TOOL_QUESTION, stream=True, tools=tools))
    finished(got["index"])
    whole = httpx.post(url, json=body(TOOL_QUESTION, stream=False, tools=tools), timeout=None).json()
    finished(len(calls) - 1)
    out["tool"] = {
        "question": TOOL_QUESTION, "tool": tools[0]["function"]["name"],
        "stream": {
            "events_with_a_tool_call": [e for e in got["events"] if isinstance(e, dict) and "tool_calls" in e.get("choices", [{}])[0].get("delta", {})],
            "content": joined(got["events"], "content"),
            "finish_reason": got["events"][-1]["choices"][0].get("finish_reason"),
        },
        "in_one_piece": {"message": whole["choices"][0]["message"], "finish_reason": whole["choices"][0]["finish_reason"]},
    }

    # 6. The client library most programs use, pointed at this server.
    client = OpenAI(base_url=base + "/v1", api_key="not-needed")
    library = {}
    try:
        answer = client.chat.completions.create(model="minimind", messages=body()["messages"], temperature=0, max_tokens=ANSWER_TOKENS, stream=False)
        library["in_one_piece"] = {"worked": True, "same_text": answer.choices[0].message.content.strip() == out["in_one_piece"]["content"].strip()}
    except Exception as error:  # the outcome, whatever it is, is the measurement
        library["in_one_piece"] = {"worked": False, "error": f"{type(error).__name__}: {error}"[:300]}
    try:
        chunks = list(client.chat.completions.create(model="minimind", messages=body()["messages"], temperature=0, max_tokens=ANSWER_TOKENS, stream=True))
        text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        library["as_a_stream"] = {"worked": True, "chunks": len(chunks), "same_text": text.strip() == out["in_one_piece"]["content"].strip(),
                                  "a_chunk_has_an_id": chunks[0].id is not None}
    except Exception as error:
        library["as_a_stream"] = {"worked": False, "error": f"{type(error).__name__}: {error}"[:300]}
    try:
        listed = client.models.list()
        library["listing_models"] = {"worked": True, "models": [m.id for m in listed.data]}
    except Exception as error:
        library["listing_models"] = {"worked": False, "error": f"{type(error).__name__}: {error}"[:300]}
    out["client_library"] = library

    # 7. Requests the server should refuse.
    def status(request, **options):
        response = httpx.post(url, json=request, timeout=None, **options)
        return {"status": response.status_code, "body": response.text[:300]}

    def bare(messages, **changes):
        return {"model": "minimind", "messages": messages, "temperature": 0, "max_tokens": 12, **changes}

    out["refusals"] = {
        "no_model_field": status({k: v for k, v in body(stream=False, max_tokens=8).items() if k != "model"}),
        "negative_temperature": status(body(stream=False, temperature=-1, max_tokens=8)),
        "no_messages_in_one_piece": status(bare([], stream=False)),
        "no_messages_as_a_stream": status(bare([], stream=True)),
        "a_message_without_content": status(bare([{"role": "user"}], stream=False)),
        "a_role_the_template_does_not_know": status(bare([{"role": "nobody", "content": "x"}], stream=False)),
        "any_model_name": httpx.post(url, json=body(stream=False, model="some-other-model", max_tokens=8), timeout=None).json().get("model"),
    }
    while any("ended" not in call for call in calls):
        time.sleep(0.05)

    # 8. A client that leaves after the first event.
    got = stream(body(LONG_QUESTION, stream=True, max_tokens=DISCONNECT_CAP), stop_after_first=True)
    call = finished(got["index"])
    out["client_leaves"] = {
        "question": LONG_QUESTION, "token_cap": DISCONNECT_CAP, "events_read": len(got["events"]),
        "seconds_until_the_client_left": got["left"] - got["start"],
        "seconds_the_model_kept_running_after": call["ended"] - got["left"],
        "new_tokens": call["new_tokens"], "default_token_cap": out["defaults"]["max_tokens"],
    }

    # 9. Several clients at once. The server has one model and no queue of its own.
    def together(count):
        first = len(calls)
        threads = [threading.Thread(target=lambda: httpx.post(url, json=body(LONG_QUESTION, stream=False, max_tokens=ANSWER_TOKENS), timeout=None)) for _ in range(count)]
        start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        seconds = time.perf_counter() - start
        made = [finished(i) for i in range(first, first + count)]
        return {"clients": count, "seconds": seconds, "new_tokens": sum(c["new_tokens"] for c in made),
                "tokens_a_second_each": sum(rate(c) for c in made) / count, "tokens_a_second_in_total": sum(c["new_tokens"] for c in made) / seconds}

    out["clients_at_once"] = [together(count) for count in (1, 2, 4)]
    server.should_exit = True

    # 10. The same generation outside the server, with 16-bit and with 32-bit values. On a processor the
    # scripts keep 32 bits; 16 bits there is what the benchmark harness computes with when its command says dtype=auto.
    tokenizer = module.tokenizer
    text = tokenizer.apply_chat_template(body(LONG_QUESTION)["messages"], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    by_number_type = {"16_bit": load(torch, DENSE).half(), "32_bit": load(torch, DENSE)}
    speeds = {}
    for label, model in by_number_type.items():
        best = 0.0
        for _ in range(2):
            start = time.perf_counter()
            produced = model.generate(inputs.input_ids, attention_mask=inputs.attention_mask, max_new_tokens=ANSWER_TOKENS, do_sample=False, eos_token_id=tokenizer.eos_token_id)
            best = max(best, (produced.shape[1] - inputs.input_ids.shape[1]) / (time.perf_counter() - start))
        speeds[label] = best
    out["tokens_a_second_on_this_processor"] = speeds

    # 11. Whole sequences at once, as a benchmark reads them: the first questions of ARC-Easy, every choice in one batch.
    items = (read_part("arc_easy_items") or [])[:FORWARD_ITEMS]
    if items:
        passes = {}
        for label, model in by_number_type.items():
            start = time.perf_counter()
            for item in items:
                log_likelihoods(torch, model, tokenizer, *wrap(tokenizer, item, "chat"))
            passes[label] = (time.perf_counter() - start) / len(items)
        out["seconds_to_score_a_question"] = {"questions": len(items), **passes}
    out["processor_in_use_after_the_timings_percent"] = psutil.cpu_percent(interval=2)
    write_part("serve", out)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])


# ---------------------------------------------------------------------------------------------
# Putting the parts together
# ---------------------------------------------------------------------------------------------

def picks(sums, lengths=None):
    if lengths is None:
        return [max(range(len(s)), key=lambda i: s[i]) for s in sums]
    return [max(range(len(s)), key=lambda i: s[i] / lengths[n][i]) for n, s in enumerate(sums)]


def accuracy(right):
    p = sum(right) / len(right)
    return {"share": p, "standard_error": math.sqrt(p * (1 - p) / (len(right) - 1)), "questions": len(right), "right": sum(right)}


def paired(first, second):
    """Two sets of answers to the same questions: how many questions only one of them got right."""
    n = len(first)
    only_first = sum(a and not b for a, b in zip(first, second))
    only_second = sum(b and not a for a, b in zip(first, second))
    disagree, low = only_first + only_second, min(only_first, only_second)
    # The exact sign test on the questions where they disagree (McNemar's test).
    tail = sum(math.comb(disagree, k) for k in range(low + 1)) / 2 ** disagree if disagree else 1.0
    a, b = sum(first) / n, sum(second) / n
    return {
        "questions": n, "both_right": sum(a_ and b_ for a_, b_ in zip(first, second)), "only_the_first_right": only_first,
        "only_the_second_right": only_second, "neither_right": sum(not a_ and not b_ for a_, b_ in zip(first, second)),
        "difference": b - a,
        "standard_error_as_a_pair": math.sqrt(disagree - (only_second - only_first) ** 2 / n) / n,
        "standard_error_as_two_separate_tests": math.sqrt(a * (1 - a) / n + b * (1 - b) / n),
        "chance_of_a_split_this_uneven": min(1.0, 2 * tail),
    }


def key_of(record):
    target = str(record["target"])
    return int(target) if target.isdigit() else "ABCD".index(target)


def tied_at_the_top(scores):
    """The candidates that share the best score. The harness takes the first of them."""
    return [k for k, s in enumerate(scores) if s == max(scores)]


def ties_of(records):
    """How many questions have an exact tie at the top, and the right answers counted if every tie went against or to the key."""
    tops = [(tied_at_the_top([float(x[0]) for x in r["filtered_resps"]]), key_of(r)) for r in records]
    return {
        "questions_where_the_top_two_scores_are_equal": sum(len(t) > 1 for t, _ in tops),
        "right_if_every_tie_went_against_the_key": sum(t == [a] for t, a in tops),
        "right_if_every_tie_went_to_the_key": sum(a in t for t, a in tops),
    }


def read_harness(run):
    """The result file and the per-question records of one run of the benchmark harness."""
    folders = sorted((EVAL / run).glob("*/results_*.json"))
    if not folders:
        return None
    results = json.loads(folders[-1].read_text(encoding="utf-8"))
    stamp = folders[-1].stem.replace("results_", "")
    records = {}
    for path in sorted(folders[-1].parent.glob(f"samples_*_{stamp}.jsonl")):
        task = path.name[len("samples_"): -len(f"_{stamp}.jsonl")]
        with open(path, encoding="utf-8") as f:
            records[task] = sorted((json.loads(line) for line in f), key=lambda r: r["doc_id"])
    return results, records


def readme_figures():
    text = (REPO / "README_en.md").read_text(encoding="utf-8")
    names = ["ceval", "cmmlu", "arc", "piqa", "obqa", "hellaswag", "siqa"]
    rows = {}
    for model in ("minimind-3", "minimind-3-exam"):
        found = re.search(rf"\| {re.escape(model)} \| current \| 64M \| ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+) \|", text)
        rows[model] = dict(zip(names, map(float, found.groups())))
    order = re.search(r"> \| dataset \| (.+?) \|\n", text).group(1).split(" | ")
    errors = re.search(r"> \| ± stderr \| (.+?) \|\n", text).group(1).replace("*", "").split(" | ")
    gain = float(re.search(r"improves by about ([\d.]+) percentage points on average", text).group(1))
    return {"rows": rows, "standard_errors": dict(zip(order, map(float, errors))), "average_gain_claimed_for_the_adapter": gain}


def measure():
    out = {"readme": readme_figures(), "missing": []}
    items = read_part("arc_easy_items")
    scored = {name: read_part(f"score_{name}") for name, _, _ in VARIANTS}
    out["missing"] += [f"score_{name}" for name, part in scored.items() if part is None]

    if items:
        answers = [i["answer"] for i in items]
        sizes = [len(i["choices"]) for i in items]
        characters = [[len(c) for c in i["choices"]] for i in items]
        # Several candidates of a question can share the smallest length; each of them counts as a shortest one.
        longest = [max(range(len(c)), key=lambda k: c[k]) for c in characters]
        shortest = [min(range(len(c)), key=lambda k: c[k]) for c in characters]
        is_shortest = [[length == min(c) for length in c] for c in characters]
        is_longest = [[length == max(c) for length in c] for c in characters]
        out["arc_easy"] = {
            "questions": len(items),
            "questions_by_number_of_choices": {str(k): sizes.count(k) for k in sorted(set(sizes))},
            "share_right_by_guessing": sum(1 / s for s in sizes) / len(sizes),
            "share_right_by_always_taking_the_longest_choice": sum(a == b for a, b in zip(longest, answers)) / len(items),
            "share_right_by_always_taking_the_shortest_choice": sum(a == b for a, b in zip(shortest, answers)) / len(items),
            "share_of_answers_by_position": [sum(a == k for a in answers) / len(items) for k in range(4)],
            "share_of_questions_where_the_position_holds_a_shortest_choice": [sum(len(s) > k and s[k] for s in is_shortest) / len(items) for k in range(4)],
            "share_of_questions_with_more_than_one_shortest_choice": sum(sum(s) > 1 for s in is_shortest) / len(items),
            "share_a_blind_pick_is_a_shortest_choice": sum(sum(s) / len(s) for s in is_shortest) / len(items),
            "share_a_blind_pick_is_a_longest_choice": sum(sum(s) / len(s) for s in is_longest) / len(items),
            "mean_characters_of_a_choice": sum(map(sum, characters)) / sum(sizes),
            "variants": {},
        }
        right = {}
        for name, part in scored.items():
            if part is None:
                continue
            chosen = picks(part["log_likelihoods"])
            by_length = picks(part["log_likelihoods"], characters)
            right[name] = [c == a for c, a in zip(chosen, answers)]
            out["arc_easy"]["variants"][name] = {
                "weights": part["weights"], "wrapper": part["wrapper"], "seconds": part["seconds"],
                "text_read": part["example_of_the_text_read"], "text_scored": part["example_of_the_text_scored"],
                "accuracy": accuracy(right[name]),
                "accuracy_per_character": accuracy([c == a for c, a in zip(by_length, answers)]),
                "share_of_picks_by_position": [sum(c == k for c in chosen) / len(items) for k in range(4)],
                "share_of_picks_that_are_a_shortest_choice": sum(s[c] for c, s in zip(chosen, is_shortest)) / len(items),
                "share_of_picks_that_are_a_longest_choice": sum(s[c] for c, s in zip(chosen, is_longest)) / len(items),
                "share_of_picks_per_character_that_are_a_shortest_choice": sum(s[c] for c, s in zip(by_length, is_shortest)) / len(items),
                "share_of_picks_per_character_that_are_a_longest_choice": sum(s[c] for c, s in zip(by_length, is_longest)) / len(items),
            }
        out["arc_easy"]["share_of_answers_that_are_a_shortest_choice"] = sum(s[a] for a, s in zip(answers, is_shortest)) / len(items)
        out["arc_easy"]["share_of_answers_that_are_a_longest_choice"] = sum(s[a] for a, s in zip(answers, is_longest)) / len(items)
        pairs = [("chat_template", "exam_adapter"), ("chat_template", "plain"), ("chat_template", "assistant_header_only"), ("pretrained_plain", "plain"),
                 ("plain", "plain_after_the_start_token"), ("pretrained_plain", "pretrained_plain_after_the_start_token"),
                 ("pretrained_plain_after_the_start_token", "plain_after_the_start_token"), ("chat_template", "plain_after_the_start_token")]
        out["arc_easy"]["pairs"] = [{"first": a, "second": b, **paired(right[a], right[b])} for a, b in pairs if a in right and b in right]

        # Examples for the page: the first questions, with each choice's score under the harness's wrapper.
        if scored["chat_template"]:
            part = scored["chat_template"]
            out["arc_easy"]["examples"] = [
                {**items[n], "log_likelihoods": part["log_likelihoods"][n], "tokens": part["tokens"][n]} for n in range(12)
            ]
            # Where a candidate's cost sits: its sum, and its sum per token, by how many tokens it has.
            candidates = [(t, s) for sums, tokens in zip(part["log_likelihoods"], part["tokens"]) for s, t in zip(sums, tokens)]
            out["arc_easy"]["scores_by_tokens_in_the_candidate"] = []
            for low, high in ((1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, None)):
                group = [(t, s) for t, s in candidates if t >= low and (high is None or t <= high)]
                out["arc_easy"]["scores_by_tokens_in_the_candidate"].append({
                    "from": low, "to": high, "candidates": len(group),
                    "mean_sum": sum(s for _, s in group) / len(group), "mean_per_token": sum(s / t for t, s in group) / len(group),
                })

    # The harness on the same test: its own figures, and this file's scorer checked against it question by question.
    for key, run, wrapper, variant in (
        ("harness_arc_easy", HARNESS["lm_eval_arc"], "chat", "chat_template"),
        ("harness_arc_easy_without_the_template", HARNESS["lm_eval_arc_plain"], "plain", "plain"),
        ("harness_arc_easy_with_the_exam_adapter", HARNESS["lm_eval_arc_exam"], "chat", "exam_adapter"),
    ):
        harness = read_harness(run[0])
        if not (harness and items and scored[variant]):
            out["missing"].append(run[0])
            continue
        results, records = harness
        rows, part = records["arc_easy"], scored[variant]
        tokenizer = tokenizer_of_the_repository()
        same_strings = gaps = ties = 0
        differing, worst = [], 0.0
        for n, row in enumerate(rows):
            context, continuations = wrap(tokenizer, items[n], wrapper)
            theirs = [float(r[0]) for r in row["filtered_resps"]]
            arguments = [row["arguments"][f"gen_args_{k}"] for k in range(len(theirs))]
            same_strings += all(a["arg_0"] == context and a["arg_1"] == c for a, c in zip(arguments, continuations))
            mine = part["log_likelihoods"][n]
            worst = max(worst, max(abs(a - b) for a, b in zip(mine, theirs)))
            gaps += sum(abs(a - b) for a, b in zip(mine, theirs)) / len(theirs)
            top = sorted(theirs, reverse=True)
            ties += top[0] == top[1]
            if picks([mine])[0] != picks([theirs])[0]:
                differing.append({"harness_right": picks([theirs])[0] == items[n]["answer"], "scorer_right": picks([mine])[0] == items[n]["answer"],
                                  "gap_between_the_top_two_in_32_bit": sorted(mine, reverse=True)[0] - sorted(mine, reverse=True)[1]})
        out[key] = {
            "version": results.get("lm_eval_version"), "command": harness_command(*run),
            "accuracy": results["results"]["arc_easy"]["acc,none"], "standard_error": results["results"]["arc_easy"]["acc_stderr,none"],
            "accuracy_per_character": results["results"]["arc_easy"]["acc_norm,none"],
            "right": round(results["results"]["arc_easy"]["acc,none"] * len(rows)),
            "questions": len(rows), "questions_with_the_same_strings_as_this_scorer": same_strings,
            "largest_difference_in_a_score": worst, "mean_difference_in_a_score": gaps / len(rows),
            "questions_where_the_top_two_scores_are_equal": ties,
            "questions_where_the_pick_differs": len(differing),
            "of_those_the_harness_right": sum(d["harness_right"] for d in differing),
            "of_those_the_scorer_right": sum(d["scorer_right"] for d in differing),
            "largest_gap_between_the_top_two_where_the_pick_differs": max((d["gap_between_the_top_two_in_32_bit"] for d in differing), default=0.0),
        }

    # C-Eval through the harness, for the released weights with and without the released exam adapter.
    ceval, right_in_32_bit = {}, {}
    for label, run, _ in LETTER_RUNS:
        harness = read_harness(run)
        if not harness:
            out["missing"].append(run)
            continue
        results, records = harness
        rows = [(task, r) for task in sorted(records) for r in records[task]]
        chosen = [picks([[float(x[0]) for x in r["filtered_resps"]]])[0] for _, r in rows]
        answers = [key_of(r) for _, r in rows]
        group = results["results"].get("ceval-valid", {})
        ceval[label] = {
            "subjects": len(records), "questions": len(rows),
            "accuracy_reported": group.get("acc,none"), "standard_error_reported": group.get("acc_stderr,none"),
            "accuracy": accuracy([c == a for c, a in zip(chosen, answers)]),
            "share_of_picks_by_letter": [sum(c == k for c in chosen) / len(rows) for k in range(4)],
            "share_of_answers_by_letter": [sum(a == k for a in answers) / len(rows) for k in range(4)],
            "right": [c == a for c, a in zip(chosen, answers)],
            "example": {"text_read": rows[0][1]["arguments"]["gen_args_0"]["arg_0"], "text_scored": [rows[0][1]["arguments"][f"gen_args_{k}"]["arg_1"] for k in range(4)]},
            **ties_of([r for _, r in rows]),
        }
        again = read_part(f"score_ceval_{label}")
        if again is None:
            out["missing"].append(f"score_ceval_{label}")
            continue
        mine = picks(again["log_likelihoods"])
        right_in_32_bit[label] = [c == a for c, a in zip(mine, answers)]
        ceval[label]["scored_again_in_32_bit"] = {
            "accuracy": accuracy(right_in_32_bit[label]),
            "questions_where_the_pick_differs_from_the_harness": sum(a != b for a, b in zip(mine, chosen)),
            "questions_where_the_top_two_scores_are_equal": sum(len(tied_at_the_top(s)) > 1 for s in again["log_likelihoods"]),
        }
    if len(ceval) == 2:
        ceval["pair"] = paired(ceval["released"]["right"], ceval["with_the_exam_adapter"]["right"])
    if len(right_in_32_bit) == 2:
        ceval["pair_scored_again_in_32_bit"] = paired(right_in_32_bit["released"], right_in_32_bit["with_the_exam_adapter"])
    for label in ("released", "with_the_exam_adapter"):
        ceval.get(label, {}).pop("right", None)
    if ceval:
        out["ceval"] = ceval

    # The README's figures as counts of questions, beside every run of the harness made here.
    # Nothing is sampled, so the same setup gives the same count; a different count means a different setup.
    cells = []
    for test, task, name in (("arc", "arc_easy", "lm_eval_arc"), ("ceval", "ceval-valid", "lm_eval_ceval")):
        for model, suffix in (("minimind-3", ""), ("minimind-3-exam", "_exam")):
            cell = {"test": test, "model": model, "readme_percent": out["readme"]["rows"][model][test]}
            runs = [("with_the_template", name + suffix), ("without_the_template", name + suffix + "_plain")]
            if model == "minimind-3":
                runs += [("first_weights_with_the_template", name + "_first_weights"), ("first_weights_without_the_template", name + "_first_weights_plain")]
            for label, run in runs:
                harness = read_harness(run)
                if harness is None:
                    out["missing"].append(run)
                    continue
                records = [r for rows in harness[1].values() for r in rows]
                cell["questions"] = len(records)
                cell[label] = round(sum(r["acc"] for r in records))
                # the harness's second metric: each candidate's sum divided by its length in characters
                cell[label + "_per_character"] = round(sum(r["acc_norm"] for r in records))
                cell[label + "_ties"] = ties_of(records)
            if "questions" in cell:
                cell["readme_right"] = round(cell["readme_percent"] / 100 * cell["questions"])
                cell["readme_percent_from_that_count"] = 100 * cell["readme_right"] / cell["questions"]
            cells.append(cell)
    out["readme_cells"] = cells
    out["missing"] = sorted(set(out["missing"]))

    for name in ("convert", "sample", "serve", "history"):
        part = read_part(name)
        if part is None:
            out["missing"].append(name)
        else:
            out[name] = part
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {RESULT.relative_to(REPO)}; missing parts: {out['missing'] or 'none'}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "measure"
    if mode == "score":
        score(sys.argv[2] if len(sys.argv) > 2 else None)
    elif mode == "letters":
        score_letters()
    elif mode == "history":
        history()
    else:
        {"convert": convert, "harness": harness, "sample": sample, "serve": serve, "measure": measure}[mode]()
