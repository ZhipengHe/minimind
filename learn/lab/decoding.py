"""Lesson 6 experiment: from a distribution to a token. Temperature, top-k, top-p, the repetition penalty.

Run from the repository root:

    uv run --python .venv python learn/lab/decoding.py

Needs the released chat weights out/full_sft_768.pth and out/data/sft_sample.jsonl (written by
learn/lab/data.py). Writes learn/public/results/decoding.json. A number after the script name
limits the run to that many prompts, for a quick check.

Every reply is produced by the repository's own generate(). The script's copy of its candidate
filter is used only to describe distributions, and is first checked against what generate()
actually samples from.
"""
import inspect
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

OUT = REPO / "learn" / "public" / "results" / "decoding.json"
SFT_SAMPLE = REPO / "out" / "data" / "sft_sample.jsonl"
PROMPTS = int(sys.argv[1]) if len(sys.argv) > 1 else 32
SAMPLES = 4            # replies drawn per prompt when the setting is random
MAX_NEW = 128          # cap on the length of a reply
WINDOW = 128           # replies are compared over their first 128 tokens, so every long reply is cut alike
SHORT = (8, 48)        # reference reply lengths of the prompts used to study stopping
PROMPT_LIMIT = 120     # prompt plus reply stays far inside the fine-tuning window of 768
DISPLAY_PROMPTS = ["Why is the sky blue?", "Give me three tips for staying healthy."]
DISPLAY_NEW = 60
PENALTIES = [1.1, 1.2, 1.5]
SEQUENCE = 4           # length of the token sequences counted as repeats
TAIL_K = 200           # "the far tail" is everything beyond the 200 most probable tokens
FILTER_CHECK_STEPS = 32
FORCE_AT, FORCE_NEXT, FORCE_DRAWS = 32, 32, 4   # one forced token at position 32 of a reference reply, then 32 more tokens
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def repository_defaults():
    """The sampling defaults of the repository's callers of generate(), read from their source files.

    The first three are the ones this lesson runs. The other three are listed on the page and not run.
    """
    sig = inspect.signature(MiniMindForCausalLM.generate).parameters
    own = {k: sig[k].default for k in ("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens")}
    chat = (REPO / "eval_llm.py").read_text(encoding="utf-8")
    server = (REPO / "scripts" / "serve_openai_api.py").read_text(encoding="utf-8")
    tools = (REPO / "scripts" / "eval_toolcall.py").read_text(encoding="utf-8")
    rollout = (REPO / "trainer" / "rollout_engine.py").read_text(encoding="utf-8")
    web = (REPO / "scripts" / "web_demo.py").read_text(encoding="utf-8")
    find = lambda pattern, text: float(re.search(pattern, text).group(1))  # noqa: E731
    others = [
        {"where": "scripts/eval_toolcall.py", "temperature": find(r"--temperature', default=([\d.]+)", tools), "top_k": own["top_k"], "top_p": find(r"--top_p', default=([\d.]+)", tools)},
        {"where": "trainer/rollout_engine.py", "temperature": find(r"temperature: float = ([\d.]+)\) -> RolloutResult", rollout), "top_k": own["top_k"], "top_p": own["top_p"]},
        # The web page's temperature is a slider; this is the value it opens at.
        {"where": "scripts/web_demo.py", "temperature": find(r"slider\(get_text\('temperature'\), [\d.]+, [\d.]+, ([\d.]+)", web), "top_k": own["top_k"], "top_p": find(r'"top_p": ([\d.]+)', web)},
    ]
    return own, others, [
        {"where": "model.generate()", "temperature": own["temperature"], "top_k": own["top_k"], "top_p": own["top_p"]},
        {"where": "eval_llm.py", "temperature": find(r"--temperature', default=([\d.]+)", chat), "top_k": own["top_k"], "top_p": find(r"--top_p', default=([\d.]+)", chat)},
        {"where": "scripts/serve_openai_api.py", "temperature": find(r"temperature: float = Field\(default=([\d.]+)", server), "top_k": own["top_k"], "top_p": find(r"top_p: float = ([\d.]+)", server)},
    ]


def filtered(logits, temperature, top_k, top_p):
    """generate()'s candidate filter on a (rows, vocabulary) tensor, in the same order and form."""
    logits = logits / temperature
    if top_k > 0:
        logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float("inf")
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
        logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float("inf")
    return logits


def penalised(logits, seen, penalty):
    """generate()'s repetition penalty for one row."""
    logits = logits.clone()
    score = logits[seen]
    logits[seen] = torch.where(score > 0, score / penalty, score * penalty)
    return logits


def repeated_share(tokens, n=SEQUENCE):
    """Share of the n-token sequences in a reply that already occurred earlier in the same reply."""
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else None


def overlap(a, b, n=SEQUENCE):
    """Of the distinct n-token sequences that occur in either reply, the share that occurs in both."""
    ga, gb = ({tuple(t[i:i + n]) for i in range(len(t) - n + 1)} for t in (a, b))
    return len(ga & gb) / len(ga | gb) if ga | gb else None


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def quantile(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    model = MiniMindForCausalLM(MiniMindConfig())
    model.load_state_dict({k: v.float() for k, v in torch.load(REPO / "out" / "full_sft_768.pth", map_location="cpu", weights_only=True).items()})
    model = model.eval().to(DEVICE)
    eos = tok.eos_token_id
    own, other_callers, default_sets = repository_defaults()
    first = default_sets[0]

    def chat_prompt(question):
        return tok(tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)).input_ids

    # ---- prompts with a reference reply to compare against ------------------------------
    # The reference is the reply stored in the fine-tuning file. The repository describes much of
    # that file as written by other models, and this model was fine-tuned on it.
    cases, short_cases = [], []
    with open(SFT_SAMPLE, encoding="utf-8") as f:
        for line in f:
            turns = json.loads(line)["conversations"]
            if len(turns) != 2 or turns[0]["role"] != "user" or turns[1].get("reasoning_content"):
                continue
            prompt = chat_prompt(turns[0]["content"])
            whole = tok(tok.apply_chat_template(turns[:1] + [{"role": "assistant", "content": turns[1]["content"]}], tokenize=False)).input_ids
            reply = whole[len(prompt):]
            if whole[:len(prompt)] != prompt or len(prompt) > PROMPT_LIMIT or eos not in reply:
                continue
            case = {"prompt": prompt, "reference": reply[:reply.index(eos)]}
            if len(case["reference"]) >= WINDOW and len(cases) < PROMPTS:
                cases.append(case)  # a long reference reply: every generated reply can be compared over the same window
            elif SHORT[0] <= len(case["reference"]) <= SHORT[1] and len(short_cases) < PROMPTS:
                short_cases.append(case)  # a short reference reply: a prompt on which a reply should stop well before the cap
            if len(cases) == PROMPTS and len(short_cases) == PROMPTS:
                break

    def logits_for(prompt, reply):
        """Raw next-token scores at every position of a reply, read in one pass."""
        ids = torch.tensor([prompt + reply], device=DEVICE)
        with torch.no_grad():
            return model(ids).logits[0, len(prompt) - 1:len(prompt) - 1 + len(reply)].float().cpu()

    def measures(prompt, reply):
        """Three averages over the positions of a reply, in nats per token.

        loss: what the reply's own tokens cost under the model.
        entropy: what a token drawn from the model's whole distribution would cost on average.
        from_the_top: what a token drawn from the TAIL_K most probable would cost on average, still
        scored by the whole distribution. The last two are properties of the contexts alone, so
        their difference is the arithmetic of cutting the tail, with the text held fixed.
        """
        window = reply[:WINDOW]
        if not window:
            return None
        raw = logits_for(prompt, window)
        log_p = raw.log_softmax(-1)
        top = raw.topk(TAIL_K, dim=-1)
        return {"loss": F.cross_entropy(raw, torch.tensor(window)).item(),
                "entropy": -(log_p.exp() * log_p).sum(-1).mean().item(),
                "from_the_top": -(top.values.softmax(-1) * log_p.gather(-1, top.indices)).sum(-1).mean().item()}

    def loss_of(prompt, reply):
        scored = measures(prompt, reply)
        return scored["loss"] if scored else None

    def generate(prompt, seed, rows, **settings):
        torch.manual_seed(seed)
        out = model.generate(inputs=torch.tensor([prompt], device=DEVICE), max_new_tokens=settings.pop("max_new_tokens", MAX_NEW),
                             num_return_sequences=rows, eos_token_id=eos, **settings)
        replies = []
        for row in out[:, len(prompt):].tolist():
            ended = eos in row
            replies.append({"tokens": row[:row.index(eos)] if ended else row, "ended": ended})
        return replies

    # ---- the script's filter against what generate() really samples from ---------------
    seen_by_sampler = {}
    real_multinomial = torch.multinomial

    def spy(probabilities, num_samples, **kw):
        seen_by_sampler["p"] = probabilities.detach().float().cpu()
        seen_by_sampler.setdefault("steps", []).append(seen_by_sampler["p"])
        return real_multinomial(probabilities, num_samples, **kw)
    # Every step of a short reply, not only the first: generate() works with the cache, and the
    # script recomputes each step's scores from one pass over the finished reply without it.
    filter_error, filter_steps = 0.0, 0
    for case in cases[:4]:
        for s in default_sets:
            for penalty in (1.0, 1.2):
                seen_by_sampler["steps"] = []
                torch.multinomial = spy
                try:
                    reply = generate(case["prompt"], 0, 1, max_new_tokens=FILTER_CHECK_STEPS, do_sample=True, temperature=s["temperature"], top_k=s["top_k"], top_p=s["top_p"], repetition_penalty=penalty)[0]
                finally:
                    torch.multinomial = real_multinomial
                written = reply["tokens"] + ([eos] if reply["ended"] else [])
                raw = logits_for(case["prompt"], written)
                for j, sampled_from in enumerate(seen_by_sampler["steps"]):
                    mine = raw[j] / s["temperature"]
                    if penalty != 1.0:
                        mine = penalised(mine, torch.unique(torch.tensor(case["prompt"] + written[:j])), penalty)
                    mine = filtered(mine[None] * s["temperature"], s["temperature"], s["top_k"], s["top_p"]).softmax(-1)
                    filter_error = max(filter_error, (mine - sampled_from).abs().max().item())
                    filter_steps += 1
    print("filter check", filter_steps, "steps, largest difference", filter_error, flush=True)

    # ---- replies under each way of choosing ---------------------------------------------
    plain = {"top_k": 0, "top_p": 1.0}
    settings = [{"name": "Greedy: always the most probable token", "group": "main", "do_sample": False}]
    settings += [{"name": f"Defaults of {s['where']}", "group": "main", "do_sample": True, "temperature": s["temperature"], "top_k": s["top_k"], "top_p": s["top_p"]} for s in default_sets]
    settings += [{"name": "Plain sampling: temperature 1, nothing cut", "group": "main", "do_sample": True, "temperature": 1.0, **plain}]
    settings += [{"name": f"Temperature {t}", "group": "temperature", "value": t, "do_sample": True, "temperature": t, **plain} for t in (0.5, 0.7, 1.0, 1.2, 1.5)]
    settings += [{"name": f"Top-p {p}", "group": "top_p", "value": p, "do_sample": True, "temperature": 1.0, "top_k": 0, "top_p": p} for p in (0.5, 0.7, 0.85, 0.95, 1.0)]
    settings += [{"name": f"Top-k {k}", "group": "top_k", "value": k, "do_sample": True, "temperature": 1.0, "top_k": k, "top_p": 1.0} for k in (5, 20, 50, 200, 0)]

    done = {}

    def run(setting, group=None, hook=None):
        """All prompts of a group under one setting; returns the summary row and the replies."""
        group = cases if group is None else group
        args = {k: v for k, v in setting.items() if k not in ("name", "group", "value")}
        key = (id(group), hook is not None, tuple(sorted(args.items())))
        rows = SAMPLES if args["do_sample"] else 1
        if key not in done:  # settings that come to the same thing under two names run once
            handle = model.lm_head.register_forward_hook(hook) if hook else None
            try:
                done[key] = [generate(case["prompt"], 1000 + i, rows, **args) for i, case in enumerate(group)]
            finally:
                if handle:
                    handle.remove()
        produced = done[key]
        flat = [(case, r) for case, replies in zip(group, produced) for r in replies]
        scored = [[measures(case["prompt"], r["tokens"]) for r in replies] for case, replies in zip(group, produced)]
        per_prompt = lambda key: [mean(m[key] for m in row if m) for row in scored]  # noqa: E731
        loss_by_prompt = per_prompt("loss")
        repeated_by_prompt = [mean(repeated_share(r["tokens"][:WINDOW]) for r in replies) for replies in produced]
        summary = {
            **{k: setting[k] for k in ("name", "group", "value") if k in setting},
            "replies": len(flat),
            "loss": mean(loss_by_prompt),
            "repeated_share": mean(repeated_by_prompt),
            "loss_by_prompt": loss_by_prompt,
            "repeated_share_by_prompt": repeated_by_prompt,
            "entropy_by_prompt": per_prompt("entropy"),
            "expected_loss_from_the_top_by_prompt": per_prompt("from_the_top"),
            "ended": mean(float(r["ended"]) for _, r in flat),
            "ended_by_prompt": [mean(float(r["ended"]) for r in replies) for replies in produced],
            "shorter_than_window": mean(float(len(r["tokens"]) < WINDOW) for _, r in flat),
            "median_length": sorted(len(r["tokens"]) for _, r in flat)[len(flat) // 2],
            "overlap_between_samples": mean(overlap(a["tokens"][:WINDOW], b["tokens"][:WINDOW]) for replies in produced for a, b in combinations(replies, 2)) if rows > 1 else None,
        }
        return summary, produced

    strategies, default_replies = [], None
    for setting in settings:
        summary, produced = run(setting)
        strategies.append(summary)
        if setting["name"] == f"Defaults of {first['where']}":
            default_replies = produced
        print("setting", summary["name"], *(round(summary[k], 3) if isinstance(summary[k], float) else summary[k]
                                          for k in ("loss", "repeated_share", "ended", "median_length", "shorter_than_window", "overlap_between_samples")), flush=True)
    reference = {
        "replies": len(cases),
        "loss_by_prompt": [loss_of(c["prompt"], c["reference"]) for c in cases],
        "repeated_share_by_prompt": [repeated_share(c["reference"][:WINDOW]) for c in cases],
        "entropy_by_prompt": [measures(c["prompt"], c["reference"])["entropy"] for c in cases],
    }
    reference["loss"], reference["repeated_share"] = mean(reference["loss_by_prompt"]), mean(reference["repeated_share_by_prompt"])

    # ---- the shape of the distribution, on reference replies and on the model's own -----
    def describe(source):
        """source: (prompt, reply) pairs. Statistics over the first WINDOW positions of each reply."""
        raw = torch.cat([logits_for(p, r[:WINDOW]) for p, r in source])
        target = torch.tensor([t for _, r in source for t in r[:WINDOW]])
        p = raw.softmax(-1)
        ordered = p.sort(-1, descending=True).values
        result = {
            "positions": len(raw),
            "entropy_bits": (-(p.clamp_min(1e-12).log2() * p).sum(-1)).mean().item(),
            "top_probability": ordered[:, 0].mean().item(),
            "top_probability_above_0_9": (ordered[:, 0] > 0.9).float().mean().item(),
            "mass_outside_top_50": (1 - ordered[:, :50].sum(-1)).mean().item(),
            "sets": [],
        }
        for s in default_sets:
            t, k, top_p = s["temperature"], s["top_k"], s["top_p"]
            both = torch.isfinite(filtered(raw.clone(), t, k, top_p))
            only_k = torch.isfinite(filtered(raw.clone(), t, k, 1.0))
            only_p = torch.isfinite(filtered(raw.clone(), t, 0, top_p))
            as_k, as_p = (both == only_k).all(-1), (both == only_p).all(-1)
            size = sorted(both.sum(-1).tolist())
            result["sets"].append({
                **s,
                "median_size": quantile(size, 0.5), "size_at_90_percent": quantile(size, 0.9), "largest_size": size[-1],
                "one_candidate": sum(v == 1 for v in size) / len(size),
                "same_as_top_p_alone_only": (as_p & ~as_k).float().mean().item(),
                "same_as_top_k_alone_only": (as_k & ~as_p).float().mean().item(),
                "same_as_either": (as_k & as_p).float().mean().item(),
                "same_as_neither": (~as_k & ~as_p).float().mean().item(),
                "token_outside_candidates": (~both[torch.arange(len(target)), target]).float().mean().item(),
            })
        return result
    distribution = {
        "window": WINDOW,
        "reference_replies": describe([(c["prompt"], c["reference"]) for c in cases]),
        "own_replies": describe([(c["prompt"], replies[0]["tokens"]) for c, replies in zip(cases, default_replies) if replies[0]["tokens"]]),
    }

    # ---- the repetition penalty, and what it does to the end marker ---------------------
    # Every chat prompt already contains the end marker, after the user's turn, so the penalty
    # lowers its score from the first step. To see how much of the penalty's effect on length
    # comes from that, a second run scales the end marker's score the other way before the
    # penalty is applied, which leaves it exactly where it was.
    def exempting(penalty):
        def hook(mod, args, out):
            out = out.clone()
            out[..., eos] = torch.where(out[..., eos] > 0, out[..., eos] * penalty, out[..., eos] / penalty)
            return out
        return hook
    modes = [("Greedy", {"do_sample": False}),
             (f"Defaults of {first['where']}", {"do_sample": True, "temperature": first["temperature"], "top_k": first["top_k"], "top_p": first["top_p"]})]
    penalty_rows = []
    for mode, args in modes:
        for penalty in [1.0] + PENALTIES:
            setting = {"name": mode, "group": "penalty", **args, "repetition_penalty": penalty}
            on_long, _ = run(setting)                 # long replies: what the penalty does to the text
            on_short, _ = run(setting, short_cases)   # short replies: what it does to stopping
            row = {"mode": mode, "penalty": penalty, "loss": on_long["loss"], "repeated_share": on_long["repeated_share"],
                   "loss_by_prompt": on_long["loss_by_prompt"], "repeated_share_by_prompt": on_long["repeated_share_by_prompt"],
                   "ended": on_short["ended"], "ended_by_prompt": on_short["ended_by_prompt"], "median_length": on_short["median_length"]}
            if penalty != 1.0:
                spared, _ = run(setting, short_cases, hook=exempting(penalty))
                row.update({"ended_with_end_marker_spared": spared["ended"], "ended_with_end_marker_spared_by_prompt": spared["ended_by_prompt"],
                            "median_length_with_end_marker_spared": spared["median_length"]})
            penalty_rows.append(row)
            print("penalty", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not k.endswith("by_prompt")}, flush=True)
    # The sparing hook is checked the same way as the filter: what generate() samples from with the
    # hook in place must equal the script's arithmetic with the end marker left out of the penalty.
    spared_error = 0.0
    for case in cases[:4]:
        raw = logits_for(case["prompt"], case["reference"][:1])
        handle = model.lm_head.register_forward_hook(exempting(1.2))
        torch.multinomial = spy
        try:
            generate(case["prompt"], 0, 1, max_new_tokens=1, do_sample=True, temperature=first["temperature"], top_k=first["top_k"], top_p=first["top_p"], repetition_penalty=1.2)
        finally:
            torch.multinomial = real_multinomial
            handle.remove()
        seen = torch.unique(torch.tensor(case["prompt"]))
        mine = penalised(raw[0] / first["temperature"], seen[seen != eos], 1.2)[None]
        mine = filtered(mine * first["temperature"], first["temperature"], first["top_k"], first["top_p"]).softmax(-1)
        spared_error = max(spared_error, (mine - seen_by_sampler["p"]).abs().max().item())
    print("sparing hook error", spared_error, flush=True)
    # Stopping without any penalty, on the prompts whose reference reply is short. These prompts were
    # picked for a short reference, so the lengths say whether a reply ends, not whether it is too long.
    stopping = {
        "prompts": len(short_cases), "cap": MAX_NEW,
        "reference_median_length": sorted(len(c["reference"]) for c in short_cases)[len(short_cases) // 2],
        "rows": [],
    }
    for setting in settings:
        if setting["group"] == "main":
            summary, _ = run(setting, short_cases)
            stopping["rows"].append({k: summary[k] for k in ("name", "replies", "ended", "ended_by_prompt", "median_length")})
            print("stopping", {k: v for k, v in stopping["rows"][-1].items() if k != "ended_by_prompt"}, flush=True)
    # How many of the scores the penalty touches are positive? The rule treats the two signs differently.
    positive, touched, end_positive, steps = 0, 0, 0, 0
    for c in cases:
        raw = logits_for(c["prompt"], c["reference"][:WINDOW])
        for j in range(len(raw)):
            seen = torch.unique(torch.tensor(c["prompt"] + c["reference"][:j]))
            positive += int((raw[j, seen] > 0).sum()); touched += len(seen)
            end_positive += int(raw[j, eos] > 0); steps += 1
    # The end marker's score at the place where it is the right token: after the whole of a short
    # reference reply. This is the score a penalty has to leave high enough for the reply to end.
    end_score, end_probability, end_is_top, end_kept = [], [], [], [0] * len(default_sets)
    for c in short_cases:
        raw = logits_for(c["prompt"], c["reference"] + [eos])[-1:]
        end_score.append(raw[0, eos].item())
        end_probability.append(raw.softmax(-1)[0, eos].item())
        end_is_top.append(float(raw.argmax(-1).item() == eos))
        for k, s in enumerate(default_sets):
            end_kept[k] += int(torch.isfinite(filtered(raw.clone(), s["temperature"], s["top_k"], s["top_p"]))[0, eos])
    penalty = {
        "end_marker_in_every_prompt": all(eos in c["prompt"] for c in cases + short_cases),
        "tokens_of_one_prompt": [tok.decode([i]) for i in sorted(set(chat_prompt(DISPLAY_PROMPTS[0])))],
        "end_marker_at_the_end_of_a_reply": {
            "replies": len(short_cases), "mean_score": mean(end_score), "mean_probability": mean(end_probability), "is_the_top_token": mean(end_is_top),
            "score_is_positive": mean(float(v > 0) for v in end_score),
            "among_the_candidates": [{"where": s["where"], "share": end_kept[k] / len(short_cases)} for k, s in enumerate(default_sets)],
        },
        "sparing_check_max_error": spared_error,
        "share_of_penalised_scores_that_are_positive": positive / touched,
        "share_of_steps_with_a_positive_end_marker_score": end_positive / steps,
        "rows": penalty_rows,
    }

    # ---- one unlikely token, and what follows it ----------------------------------------
    # The claim about the tail is about consequences: an unlikely token makes the text that follows
    # harder for the model. Here that is tested directly. After the first FORCE_AT tokens of a
    # reference reply one token is forced, drawn from a chosen part of the model's distribution, and
    # the reply is continued the same way in every case. The measure is the model's uncertainty over
    # the tokens that follow.
    bands = [("one of the 50 most probable", 0, 50), (f"ranked 51 to {TAIL_K}", 50, TAIL_K), (f"beyond the {TAIL_K} most probable", TAIL_K, None)]
    forced = {name: [] for name, _, _ in bands}
    g = torch.Generator().manual_seed(0)
    for i, c in enumerate(cases):
        prefix = c["prompt"] + c["reference"][:FORCE_AT]
        p = logits_for(c["prompt"], c["reference"][:FORCE_AT + 1])[FORCE_AT].softmax(-1)
        p[eos] = 0  # a forced end marker would leave nothing to continue
        ranked = p.argsort(descending=True)
        for name, a, b in bands:
            ids, values = ranked[a:b], []
            for draw in range(FORCE_DRAWS):
                token = ids[torch.multinomial(p[ids], 1, generator=g)].item()
                reply = generate(prefix + [token], 5000 + 10 * i + draw, 1, max_new_tokens=FORCE_NEXT, do_sample=True, temperature=1.0, top_k=TAIL_K, top_p=1.0)[0]["tokens"]
                if reply:
                    values.append(measures(prefix + [token], reply)["entropy"])
            forced[name].append(mean(values) if values else None)
    forced_token = {"after_tokens": FORCE_AT, "tokens_continued": FORCE_NEXT, "draws_per_prompt": FORCE_DRAWS, "continued_with_top_k": TAIL_K,
                    "bands": [{"forced_token": name, "entropy": mean(x for x in v if x is not None), "entropy_by_prompt": v} for name, v in forced.items()]}
    print("forced token", {b["forced_token"]: round(b["entropy"], 3) for b in forced_token["bands"]}, flush=True)

    # ---- one prompt in full, for the sampler bench and the sample replies ---------------
    display = []
    for question in DISPLAY_PROMPTS:
        prompt = chat_prompt(question)
        show = lambda r: {"text": tok.decode(r["tokens"]), "ended": r["ended"]}  # noqa: E731
        samples = [{"setting": "Greedy", "replies": [show(r) for r in generate(prompt, 7, 1, max_new_tokens=DISPLAY_NEW, do_sample=False)]}]
        samples.append({"setting": f"Defaults of {first['where']}", "replies": [show(r) for r in generate(prompt, 7, 3, max_new_tokens=DISPLAY_NEW, do_sample=True, temperature=first["temperature"], top_k=first["top_k"], top_p=first["top_p"])]})
        samples.append({"setting": "Temperature 1, nothing cut", "replies": [show(r) for r in generate(prompt, 7, 2, max_new_tokens=DISPLAY_NEW, do_sample=True, temperature=1.0, **plain)]})
        samples.append({"setting": "Temperature 1.5, nothing cut", "replies": [show(r) for r in generate(prompt, 7, 2, max_new_tokens=DISPLAY_NEW, do_sample=True, temperature=1.5, **plain)]})
        display.append({"question": question, "samples": samples})

    candidates = []
    for question in DISPLAY_PROMPTS:
        prompt = chat_prompt(question)
        greedy = generate(prompt, 7, 1, max_new_tokens=40, do_sample=False)[0]["tokens"]
        raw_all = logits_for(prompt, greedy)
        p = raw_all.softmax(-1)
        for j, e in enumerate((-(p.clamp_min(1e-12).log2() * p).sum(-1)).tolist()):
            candidates.append((e, question, prompt, greedy, raw_all, j))
    # three places in a greedy reply: the most open one, a moderately open one, a nearly settled one
    picks = [max(candidates, key=lambda c: c[0])] + [min(candidates, key=lambda c, goal=goal: abs(c[0] - goal)) for goal in (2.5, 0.3)]
    positions = []
    for e, question, prompt, greedy, raw, j in picks:
        entropy = {j: torch.tensor(e)}
        seen = torch.unique(torch.tensor(prompt + greedy[:j]))
        kept = filtered(raw[j:j + 1].clone(), first["temperature"], first["top_k"], first["top_p"])
        with_penalty = filtered(penalised(raw[j], seen, 1.2)[None], first["temperature"], first["top_k"], first["top_p"]).softmax(-1)[0]
        positions.append({
            "question": question, "reply_so_far": tok.decode(greedy[:j]), "greedy_next": tok.decode(greedy[j:j + 1]),
            "entropy_bits": entropy[j].item(),
            "logits": [round(float(v), 3) for v in raw[j]],
            "seen": seen.tolist(),
            "check": {  # what the script's filter gives, for comparing the page's arithmetic with it
                **{k: first[k] for k in ("temperature", "top_k", "top_p")},
                "candidates": int(torch.isfinite(kept).sum()), "top_probability": kept.softmax(-1).max().item(),
                "with_penalty_1_2_top_token": int(with_penalty.argmax()), "with_penalty_1_2_top_probability": with_penalty.max().item(),
            },
        })
    in_chinese = lambda case: any("\u4e00" <= ch <= "\u9fff" for ch in tok.decode(case["prompt"]))  # noqa: E731
    bench = {"vocabulary": [tok.decode([i]) for i in range(len(tok))], "end_marker": eos, "positions": positions}

    result = {
        "defaults": {"generate": own, "sets": default_sets, "other_callers": other_callers},
        "sizes": {"prompts": len(cases), "short_prompts": len(short_cases), "samples_per_prompt": SAMPLES, "longest_reply": MAX_NEW, "window": WINDOW, "prompt_limit": PROMPT_LIMIT,
                  "sequence": SEQUENCE, "tail": TAIL_K, "display_tokens": DISPLAY_NEW,
                  "prompts_in_chinese": sum(in_chinese(c) for c in cases), "short_prompts_in_chinese": sum(in_chinese(c) for c in short_cases)},
        "filter_check_max_error": filter_error, "filter_check_steps": filter_steps,
        "forced_token": forced_token,
        "reference": reference, "strategies": strategies, "distribution": distribution, "penalty": penalty, "stopping": stopping,
        "display": display, "bench": bench,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print("defaults", own, default_sets)
    print("cases", len(cases), len(short_cases), "filter error", filter_error, "reference", reference["loss"], reference["repeated_share"])
    for name in ("reference_replies", "own_replies"):
        d = distribution[name]
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k != "sets"})
        for s in d["sets"]:
            print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    print("penalty", {k: v for k, v in penalty.items() if k != "rows"})
    for d in display:
        for s in d["samples"]:
            for r in s["replies"]:
                print(d["question"], "|", s["setting"], "|", repr(r["text"][:160]))
    for pos in positions:
        print("bench", repr(pos["reply_so_far"][-40:]), "->", repr(pos["greedy_next"]), round(pos["entropy_bits"], 2), pos["check"])


if __name__ == "__main__":
    main()
