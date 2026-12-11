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
sys.stdout.reconfigure(encoding="utf-8")  # the summary prints Chinese text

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
    {"label": "Seasons", "text": "一年有四个季节：春、夏、秋、", "gloss": "A year has four seasons: spring, summer, autumn,"},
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
        "intermediate_size": model.config.intermediate_size,
        "attention_heads": model.config.num_attention_heads,
        "key_value_heads": model.config.num_key_value_heads,
    }

    # What the weights looked like before training: a fresh model built the same way.
    torch.manual_seed(0)
    fresh = MiniMindForCausalLM(MiniMindConfig())
    fresh_emb = fresh.model.embed_tokens.weight.detach()
    initial = {"entry_std": fresh_emb.std().item(), "mean_row_norm": fresh_emb.norm(dim=-1).mean().item()}
    del fresh

    # ---- the residual stream on real text -----------------------------------------------
    with open(DATA, encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in islice(f, 5000)]
    # Position 0 always holds the start marker and behaves unlike every other position (its
    # stream grows several times larger), so it is measured apart from the rest.
    keys = ("stream", "stream_after_attention", "attention", "feed_forward", "mean_share", "attention_cosine",
            "feed_forward_cosine", "start_marker_stream")
    sums = [{k: 0.0 for k in keys} for _ in layers]
    final_sq, final_start, positions, n_texts = 0.0, 0.0, 0, 32
    lens_agree = [0] * (len(layers) + 1)
    lens_logp = [0.0] * (len(layers) + 1)
    # The averages hide single positions: count where the final choice loses probability at a block.
    lens_falls = [0] * (len(layers) + 1)
    lens_never_falls = 0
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
    for text in texts[:n_texts]:
        ids = torch.tensor([[tok.bos_token_id] + tok(text, add_special_tokens=False).input_ids[:127]])
        with torch.no_grad():
            final_logits = model(ids).logits[0, 1:]
        n = ids.size(1) - 1
        positions += n
        for i in range(len(layers)):
            h, attn, mlp = captured[("in", i)][0], captured[("attn", i)][0], captured[("mlp", i)][0]
            rest, a_rest, m_rest = h[1:], attn[1:], mlp[1:]
            sums[i]["stream"] += rest.pow(2).sum().item()
            # the stream the feed-forward layer reads: after attention has written to it
            sums[i]["stream_after_attention"] += (rest + a_rest).pow(2).sum().item()
            sums[i]["attention"] += a_rest.pow(2).sum().item()
            sums[i]["feed_forward"] += m_rest.pow(2).sum().item()
            # how much of a hidden vector's squared size is its mean over the 768 dimensions
            sums[i]["mean_share"] += (rest.mean(-1).pow(2) / rest.pow(2).mean(-1)).sum().item()
            # the direction of each update against the stream it is added to
            sums[i]["attention_cosine"] += F.cosine_similarity(a_rest, rest, dim=-1).sum().item()
            sums[i]["feed_forward_cosine"] += F.cosine_similarity(m_rest, rest + a_rest, dim=-1).sum().item()
            sums[i]["start_marker_stream"] += rms(h[:1])
        final = captured["final"][0]
        final_sq += final[1:].pow(2).sum().item()
        final_start += rms(final[:1])
        # The output layer applied to the stream after every block, at every position.
        final_top = final_logits.argmax(-1)
        states = [captured[("in", i)][0][1:] for i in range(len(layers))] + [final[1:]]
        earlier, never_fell = None, torch.ones(n, dtype=torch.bool)
        for depth, state in enumerate(states):
            with torch.no_grad():
                log_p = F.log_softmax(model.lm_head(model.model.norm(state)), -1)
            lens_agree[depth] += int((log_p.argmax(-1) == final_top).sum())
            of_final = log_p.gather(1, final_top[:, None])[:, 0]
            lens_logp[depth] += of_final.sum().item()
            if earlier is not None:
                lens_falls[depth] += int((of_final < earlier).sum())
                never_fell &= of_final >= earlier
            earlier = of_final
        lens_never_falls += int(never_fell.sum())
    for h in hooks:
        h.remove()
    width = model.config.hidden_size
    residual = {
        "texts": n_texts,
        "positions": positions,
        "layers": [{
            "layer": i + 1,
            "stream_rms": math.sqrt(sums[i]["stream"] / (positions * width)),
            "stream_after_attention_rms": math.sqrt(sums[i]["stream_after_attention"] / (positions * width)),
            "attention_update_rms": math.sqrt(sums[i]["attention"] / (positions * width)),
            "feed_forward_update_rms": math.sqrt(sums[i]["feed_forward"] / (positions * width)),
            "mean_share": sums[i]["mean_share"] / positions,
            "attention_cosine": sums[i]["attention_cosine"] / positions,
            "feed_forward_cosine": sums[i]["feed_forward_cosine"] / positions,
            "start_marker_stream_rms": sums[i]["start_marker_stream"] / n_texts,
        } for i in range(len(layers))],
        "final_stream_rms": math.sqrt(final_sq / (positions * width)),
        "final_start_marker_stream_rms": final_start / n_texts,
    }
    lens_all = {
        "positions": positions,
        "by_depth": [{"after_block": d, "agrees_with_final": lens_agree[d] / positions,
                      "mean_log_prob_of_final": lens_logp[d] / positions,
                      # Share of positions where this block lowered the log-probability of the final choice.
                      "share_of_positions_where_final_fell": lens_falls[d] / positions if d else None}
                     for d in range(len(layers) + 1)],
        "share_of_positions_where_final_never_fell": lens_never_falls / positions,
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
                "top": [{"id": int(i), "piece": tok.decode([int(i)]), "p": round(float(v), 4)} for v, i in zip(top.values, top.indices)],
                "answer_p": round(float(p[answer]), 4),
                "answer_rank": int((p > p[answer]).sum()) + 1,
                "entropy_bits": round(float(-(p * torch.log2(p.clamp_min(1e-12))).sum()), 3),
            })
        last_id = int(ids[0, -1])
        with torch.no_grad():
            zero_logits = model.lm_head(model.model.norm(states[0]))[0]
        lens.append({"label": prompt["label"], "text": prompt["text"], "gloss": prompt["gloss"], "last_token": tok.decode([last_id]),
                     "last_token_row_norm": model.model.embed_tokens.weight[last_id].norm().item(),
                     "depth_zero_own_logit": zero_logits[last_id].item(),
                     "depth_zero_runner_up_logit": torch.topk(zero_logits, 2).values[1].item(),
                     "answer": tok.decode([answer]), "answer_id": answer, "rows": rows})

    # ---- what the norm does -------------------------------------------------------------
    norm = layers[0].input_layernorm
    x = torch.randn(4, 768)
    with torch.no_grad():
        y = norm(x)
        scale_up_change = (norm(10.0 * x) - y).abs().max().item()
        scale_down_change = (norm(0.1 * x) - y).abs().max().item()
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
        "scale_up_change": scale_up_change,
        "scale_down_change": scale_down_change,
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
    unseen = [i for i in range(emb.size(0)) if counts[i] == 0]

    def spearman_over(ids):
        """Rank correlation between how often a token occurs and the length of its row."""
        def rank(values):  # average ranks for ties
            order_ = sorted(range(len(values)), key=values.__getitem__)
            ranks, k = [0.0] * len(values), 0
            while k < len(order_):
                j = k
                while j + 1 < len(order_) and values[order_[j + 1]] == values[order_[k]]:
                    j += 1
                for m in range(k, j + 1):
                    ranks[order_[m]] = (k + j) / 2
                k = j + 1
            return torch.tensor(ranks)
        return torch.corrcoef(torch.stack([rank([counts[i] for i in ids]), rank(row_norm[ids].tolist())]))[0, 1].item()

    spearman = spearman_over(seen)
    # Rows whose token cannot occur at all: the 13 byte values that valid UTF-8 never contains
    # (0xC0, 0xC1 and 0xF5 to 0xFF). Most tokens absent from a sample of text are only rare.
    impossible = [tok.convert_tokens_to_ids(chr(b)) for b in (0xC0, 0xC1, *range(0xF5, 0x100))]
    assert len(set(impossible)) == 13 and tok.unk_token_id not in impossible and not any(counts[i] for i in impossible)
    # At depth zero the output layer is applied to an embedding row. Does every token come back?
    with torch.no_grad():
        zero = F.log_softmax(model.lm_head(model.model.norm(emb)), -1)
    self_p = zero.diagonal().exp()
    embedding = {
        "rows": emb.size(0), "width": emb.size(1), "lines_counted": len(texts), "tokens_counted": sum(counts.values()),
        "never_seen": len(unseen), "mean_norm": row_norm.mean().item(),
        "norm_frequency_spearman": spearman, "norm_frequency_spearman_all_tokens": spearman_over(list(range(emb.size(0)))),
        "shortest_row_norm": row_norm.min().item(), "never_seen_mean_norm": row_norm[unseen].mean().item(),
        "bytes_no_valid_text_contains": {"tokens": len(impossible), "mean_norm": row_norm[impossible].mean().item(),
                                         "shortest": row_norm[impossible].min().item(), "longest": row_norm[impossible].max().item()},
        "most_frequent": [{"piece": tok.decode([i]), "occurrences": counts[i], "row_norm": row_norm[i].item()} for i in order[:5]],
        "depth_zero": {"tokens_returning_themselves": int((zero.argmax(-1) == torch.arange(emb.size(0))).sum()),
                       "lowest_self_probability": self_p.min().item()},
        "bands": bands, "neighbours": neighbours,
    }

    result = {"parameters": parameters, "initial": initial, "residual": residual, "lens": lens, "lens_all_positions": lens_all,
              "norms": norms, "embedding": embedding}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    for g in parameters["groups"]:
        print(f"{g['name']:<48} {g['count'] / 1e6:6.2f}M  {g['share']:.1%}")
    for row in residual["layers"]:
        print(f"block {row['layer']}: stream {row['stream_rms']:.2f}, attention writes {row['attention_update_rms']:.2f}, "
              f"feed-forward writes {row['feed_forward_update_rms']:.2f}, mean share {row['mean_share']:.4f}")
    for item in lens:
        print(f"{item['text']!r} -> {item['answer']!r}: " + " ".join(f"{r['answer_p']:.2f}" for r in item["rows"]))
        print("   top after each block: " + " | ".join(r["top"][0]["piece"] for r in item["rows"]))
    for row in residual["layers"]:
        print(f"block {row['layer']}: cosines {row['attention_cosine']:+.2f} {row['feed_forward_cosine']:+.2f}, "
              f"start marker stream {row['start_marker_stream_rms']:.2f}")
    print("lens over all positions:", [(round(d["agrees_with_final"], 2), round(d["mean_log_prob_of_final"], 1)) for d in lens_all["by_depth"]])
    print("falls:", [d["share_of_positions_where_final_fell"] for d in lens_all["by_depth"]], lens_all["share_of_positions_where_final_never_fell"])
    print("stream after attention:", [round(r["stream_after_attention_rms"], 4) for r in residual["layers"]], embedding["bytes_no_valid_text_contains"])
    print("initial:", initial, "| shortest row", embedding["shortest_row_norm"], "| never seen", embedding["never_seen_mean_norm"])
    print("most frequent:", embedding["most_frequent"])
    print("depth zero:", embedding["depth_zero"], "| spearman all", embedding["norm_frequency_spearman_all_tokens"])
    print(f"norm: scaling changes the output by {scale_up_change:.1e} (x10) and {scale_down_change:.1e} (x0.1), shifting by {shift_change:.2f}")
    print(f"embedding norm against frequency: Spearman {spearman:.2f}")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
