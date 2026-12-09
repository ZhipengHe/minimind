"""Lesson 3 experiment: the embedding table, the norms and the residual stream.

Run from the repository root:

    uv run --python .venv python learn/lab/residual.py

Needs the released weights out/pretrain_768.pth and dataset/pretrain_t2t_mini.jsonl.
Writes learn/public/results/residual.json.

Everything here probes the released pretrained model with hooks; no weight is changed.
"""
import json
import math
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, RMSNorm  # noqa: E402

OUT = REPO / "learn" / "public" / "results" / "residual.json"
DATA = REPO / "dataset" / "pretrain_t2t_mini.jsonl"

# Prompts for the layer-by-layer view. Each is plain text, as in pretraining.
LENS_PROMPTS = [
    {"label": "France", "text": "The capital of France is", "gloss": None},
    {"label": "Sunset", "text": "太阳从东方升起，从西方", "gloss": "The sun rises in the east and, in the west, it"},
    {"label": "Beijing", "text": "中国的首都是", "gloss": "The capital of China is"},
    {"label": "1 + 1", "text": "1 + 1 =", "gloss": None},
]
NEIGHBOUR_TOKENS = [" cat", "猫", " China", "北京", " two", "3", " good", "苹果"]


def rms(x):
    return x.float().pow(2).mean().sqrt().item()


def group_of(name):
    if "embed_tokens" in name or "lm_head" in name:
        return "Token embedding (shared with the output layer)"
    if any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj")):
        return "Attention projections (q, k, v, o)"
    if "q_norm" in name or "k_norm" in name:
        return "Attention query and key norms"
    if "mlp" in name:
        return "Feed-forward layers"
    return "Block and final norms"


def main():
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    model = MiniMindForCausalLM(MiniMindConfig())
    state = torch.load(REPO / "out" / "pretrain_768.pth", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.eval()
    layers = model.model.layers

    # ---- where the parameters are -----------------------------------------------------
    budget = Counter()
    for name, p in model.named_parameters():  # tied weights are listed once
        budget[group_of(name)] += p.numel()
    total = sum(budget.values())
    parameters = {
        "total": total,
        "groups": [{"name": k, "count": v, "share": v / total} for k, v in budget.most_common()],
        "tied": model.model.embed_tokens.weight is model.lm_head.weight,
        "hidden_size": model.config.hidden_size,
        "layers": len(layers),
    }

    # ---- the residual stream on real text -----------------------------------------------
    with open(DATA, encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in islice(f, 5000)]
    stream, attn_upd, mlp_upd, mean_share = [[] for _ in layers], [[] for _ in layers], [[] for _ in layers], [[] for _ in layers]
    final_in = []
    captured = {}

    def before(i):
        def hook(mod, args):
            captured[("in", i)] = args[0].detach().clone()
        return hook

    hooks = []
    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_pre_hook(before(i)))
        hooks.append(layer.self_attn.register_forward_hook(lambda m, a, out, i=i: captured.__setitem__(("attn", i), out[0].detach().clone())))
        hooks.append(layer.mlp.register_forward_hook(lambda m, a, out, i=i: captured.__setitem__(("mlp", i), out.detach().clone())))
    hooks.append(model.model.norm.register_forward_pre_hook(lambda m, a: captured.__setitem__("final", a[0].detach().clone())))
    for text in texts[:32]:
        ids = torch.tensor([[tok.bos_token_id] + tok(text, add_special_tokens=False).input_ids[:127]])
        with torch.no_grad():
            model(ids)
        for i in range(len(layers)):
            h = captured[("in", i)]
            stream[i].append(rms(h))
            attn_upd[i].append(rms(captured[("attn", i)]))
            mlp_upd[i].append(rms(captured[("mlp", i)]))
            # how much of a hidden vector's size is its mean over the 768 dimensions
            mean_share[i].append((h.mean(-1).pow(2).mean() / h.pow(2).mean()).item())
        final_in.append(rms(captured["final"]))
    for h in hooks:
        h.remove()
    avg = lambda xs: sum(xs) / len(xs)
    residual = {
        "texts": 32,
        "tokens_each": 128,
        "layers": [{"layer": i + 1, "stream_rms": avg(stream[i]), "attention_update_rms": avg(attn_upd[i]),
                    "feed_forward_update_rms": avg(mlp_upd[i]), "mean_share": avg(mean_share[i])} for i in range(len(layers))],
        "final_stream_rms": avg(final_in),
    }

    # ---- reading the stream early: the output layer applied after every block -----------
    lens = []
    for prompt in LENS_PROMPTS:
        ids = torch.tensor([[tok.bos_token_id] + tok(prompt["text"], add_special_tokens=False).input_ids])
        states = []
        first = layers[0].register_forward_pre_hook(lambda m, a: states.append(a[0][:, -1].detach().clone()))
        rest = [layer.register_forward_hook(lambda m, a, out: states.append(out[0][:, -1].detach().clone())) for layer in layers]
        with torch.no_grad():
            model(ids)
        first.remove()
        for h in rest:
            h.remove()
        probs = [torch.softmax(model.lm_head(model.model.norm(s)), -1)[0] for s in states]
        answer = int(probs[-1].argmax())
        rows = []
        for depth, p in enumerate(probs):
            top = torch.topk(p, 5)
            rows.append({
                "after_block": depth,
                "top": [{"piece": tok.decode([int(i)]), "p": round(float(v), 4)} for v, i in zip(top.values, top.indices)],
                "answer_p": round(float(p[answer]), 4),
                "answer_rank": int((p > p[answer]).sum()) + 1,
                "entropy_bits": round(float(-(p * torch.log2(p.clamp_min(1e-12))).sum()), 3),
            })
        lens.append({"label": prompt["label"], "text": prompt["text"], "gloss": prompt["gloss"], "last_token": tok.decode([int(ids[0, -1])]),
                     "answer": tok.decode([answer]), "rows": rows})

    # ---- what the norm does -------------------------------------------------------------
    norm = layers[0].input_layernorm
    x = torch.randn(4, 768)
    with torch.no_grad():
        y = norm(x)
        scale_change = max((norm(a * x) - y).abs().max().item() for a in (0.1, 10.0))
        # a vector so small that the epsilon inside the square root is no longer negligible
        tiny_scale_change = (norm(1e-3 * x) - y).abs().max().item()
        shift_change = (norm(x + 3.0) - y).abs().max().item()
        layer_norm = F.layer_norm(x, (768,))
        layer_norm_shift = (F.layer_norm(x + 3.0, (768,)) - layer_norm).abs().max().item()
        out_rms = rms(RMSNorm(768)(x))
    gains = []
    for name, module in model.named_modules():
        if isinstance(module, RMSNorm) and "q_norm" not in name and "k_norm" not in name:
            w = module.weight.detach()
            gains.append({"name": name.replace("model.", ""), "mean": w.mean().item(), "min": w.min().item(), "max": w.max().item()})
    norms = {
        "scale_change": scale_change,
        "tiny_scale_change": tiny_scale_change,
        "shift_change": shift_change,
        "layer_norm_shift_change": layer_norm_shift,
        "unit_gain_output_rms": out_rms,
        "eps": model.config.rms_norm_eps,
        "gains": gains,
    }

    # ---- the embedding table ------------------------------------------------------------
    emb = model.model.embed_tokens.weight.detach()
    unit = F.normalize(emb, dim=-1)
    neighbours = []
    for word in NEIGHBOUR_TOKENS:
        ids = tok(word, add_special_tokens=False).input_ids
        if len(ids) != 1:
            continue
        sims = unit @ unit[ids[0]]
        top = torch.topk(sims, 7)
        neighbours.append({"token": word, "id": ids[0],
                           "nearest": [{"piece": tok.decode([int(i)]), "cosine": round(float(v), 3)}
                                       for v, i in zip(top.values[1:], top.indices[1:])]})
    counts = Counter()
    for text in texts:
        counts.update(tok(text, add_special_tokens=False).input_ids)
    row_norm = emb.norm(dim=-1)
    order = sorted(range(emb.size(0)), key=lambda i: -counts[i])
    bands = []
    for a, b in ((0, 64), (64, 640), (640, 3200), (3200, 5760), (5760, 6400)):
        ids = order[a:b]
        bands.append({"ranks": [a + 1, b], "tokens": len(ids), "mean_norm": row_norm[ids].mean().item(),
                      "occurrences_min": min(counts[i] for i in ids), "occurrences_max": max(counts[i] for i in ids)})
    seen = [i for i in range(emb.size(0)) if counts[i] > 0]
    logf = torch.tensor([math.log(counts[i]) for i in seen])
    n = row_norm[seen]
    rank = lambda t: t.argsort().argsort().float()
    spearman = torch.corrcoef(torch.stack([rank(logf), rank(n)]))[0, 1].item()
    embedding = {
        "rows": emb.size(0), "width": emb.size(1), "lines_counted": len(texts), "tokens_counted": sum(counts.values()),
        "never_seen": emb.size(0) - len(seen), "mean_norm": row_norm.mean().item(),
        "norm_frequency_spearman": spearman, "bands": bands, "neighbours": neighbours,
    }

    result = {"parameters": parameters, "residual": residual, "lens": lens, "norms": norms, "embedding": embedding}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    for g in parameters["groups"]:
        print(f"{g['name']:<48} {g['count'] / 1e6:6.2f}M  {g['share']:.1%}")
    for row in residual["layers"]:
        print(f"block {row['layer']}: stream {row['stream_rms']:.2f}, attention writes {row['attention_update_rms']:.2f}, "
              f"feed-forward writes {row['feed_forward_update_rms']:.2f}, mean share {row['mean_share']:.4f}")
    for item in lens:
        print(f"{item['text']!r} -> {item['answer']!r}: " + " ".join(f"{r['answer_p']:.2f}" for r in item["rows"]))
    print(f"norm: scaling changes the output by {scale_change:.1e}, shifting by {shift_change:.2f}")
    print(f"embedding norm against frequency: Spearman {spearman:.2f}")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
