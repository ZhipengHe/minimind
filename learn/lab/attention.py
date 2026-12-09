"""Lesson 4 experiment: attention, rotary positions, shared key and value heads, the cache.

Run from the repository root:

    uv run --python .venv python learn/lab/attention.py

Needs the released weights out/pretrain_768.pth and dataset/pretrain_t2t_mini.jsonl.
Writes learn/public/results/attention.json.

Everything here probes the released pretrained model; no weight is changed. Attention weights
are recomputed from each attention module's own input with the module's own layers, because the
model's fast path does not return them. The script checks that this recomputation reproduces
the module's output before using it.
"""
import json
import math
import sys
from collections import Counter
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8")  # the summary prints Chinese text

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from model.model_minimind import (  # noqa: E402
    MiniMindConfig, MiniMindForCausalLM, apply_rotary_pos_emb, precompute_freqs_cis, repeat_kv,
)

OUT = REPO / "learn" / "public" / "results" / "attention.json"
DATA = REPO / "dataset" / "pretrain_t2t_mini.jsonl"
PRETRAINING_WINDOW = 340  # default --max_seq_len of trainer/train_pretrain.py
FINE_TUNING_WINDOW = 768  # default --max_seq_len of trainer/train_full_sft.py
TEXTS, TOKENS = 32, 128   # the sample of real text: 32 texts, start marker plus 127 tokens
LONG_TEXTS, LONG_TOKENS = 16, 600  # texts that run well past the pretraining window
LOCAL_RUN = REPO / "out" / "runs" / "local_pretrain" / "run.json"  # written when this machine's run has ended

MAP_PROMPTS = [
    {"label": "English", "text": "The cat sat on the mat. The dog sat on the", "gloss": None, "without_context": "The dog sat on the"},
    {"label": "Chinese", "text": "太阳从东方升起，从西方落下。月亮绕着地球转。",
     "gloss": "The sun rises in the east and sets in the west. The moon goes around the Earth."},
]
CACHE_PROMPT = "The capital of France is"


def load(tok_dir, weights, **config):
    model = MiniMindForCausalLM(MiniMindConfig(**config))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.eval()


def scores_and_weights(attn, x, position_embeddings):
    """The attention module's forward pass up to the softmax, written out so the weights can be read."""
    b, t, _ = x.shape
    q = attn.q_norm(attn.q_proj(x).view(b, t, attn.n_local_heads, attn.head_dim))
    k = attn.k_norm(attn.k_proj(x).view(b, t, attn.n_local_kv_heads, attn.head_dim))
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    q, k = q.transpose(1, 2), repeat_kv(k, attn.n_rep).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(attn.head_dim)
    future = torch.full((t, t), float("-inf")).triu(1)
    return scores, (scores + future).softmax(-1)


def rotate(vec, cos, sin, position):
    """One vector of one head, rotated to a position with the repository's function."""
    v = vec.view(1, 1, 1, -1)
    return apply_rotary_pos_emb(v, v, cos[position:position + 1], sin[position:position + 1])[0].view(-1)


def rotate_exact(vec, frequencies, position):
    """The same rotation with the angle worked out in 64 bits before it is rounded to 32."""
    angles = (position * frequencies.double())[None]
    cos, sin = torch.cat([angles.cos(), angles.cos()], -1).float(), torch.cat([angles.sin(), angles.sin()], -1).float()
    v = vec.view(1, 1, 1, -1)
    return apply_rotary_pos_emb(v, v, cos, sin)[0].view(-1)


def rotation_table(frequencies, positions, offset=0):
    """A table of cosines and sines built the way the repository builds its own, from any speeds."""
    angles = torch.outer(torch.arange(offset, offset + positions), frequencies.float()).float()
    return torch.cat([angles.cos(), angles.cos()], -1), torch.cat([angles.sin(), angles.sin()], -1)


@contextmanager
def rotating_with(model, cos, sin):
    """Run the model with another rotation table, then put its own back."""
    own = model.model.freqs_cos, model.model.freqs_sin
    model.model.freqs_cos, model.model.freqs_sin = cos, sin
    try:
        yield
    finally:
        model.model.freqs_cos, model.model.freqs_sin = own


def pair_frequencies(cos, sin):
    half = cos.shape[1] // 2
    return torch.atan2(sin[1, :half].double(), cos[1, :half].double())


def loss_per_position(model, ids):
    with torch.no_grad():
        logits = model(ids).logits
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="none").view(ids.size(0), -1)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    weights = REPO / "out" / "pretrain_768.pth"
    model = load(tok, weights)
    cfg = model.config
    layers = model.model.layers
    heads, kv_heads, head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    piece = lambda i: tok.decode([i])  # noqa: E731

    # ---- shapes and the cost of sharing key and value heads ----------------------------
    a0 = layers[0].self_attn
    projections = {name: list(getattr(a0, name).weight.shape) for name in ("q_proj", "k_proj", "v_proj", "o_proj")}
    per_block = sum(r * c for r, c in projections.values())
    shapes = {
        "hidden_size": cfg.hidden_size, "layers": len(layers), "heads": heads, "key_value_heads": kv_heads,
        "head_dim": head_dim, "queries_per_key_head": a0.n_rep, "projections": projections,
        "parameters_per_block": per_block,
        "parameters_per_block_unshared": 4 * cfg.hidden_size * heads * head_dim,
        "cache_numbers_per_token": len(layers) * 2 * kv_heads * head_dim,
        "cache_numbers_per_token_unshared": len(layers) * 2 * heads * head_dim,
    }

    # ---- rotary positions: frequencies and the two properties the lesson relies on ------
    cos, sin = model.model.freqs_cos, model.model.freqs_sin
    freq = pair_frequencies(cos, sin)
    half = head_dim // 2
    formula = cfg.rope_theta ** (-torch.arange(half).double() * 2 / head_dim)
    wavelength = 2 * math.pi / freq
    g = torch.Generator().manual_seed(0)
    norm_change, near, far, near_exact, far_exact = 0.0, 0.0, 0.0, 0.0, 0.0
    for _ in range(500):
        q, k = torch.randn(head_dim, generator=g), torch.randn(head_dim, generator=g)
        m, n = (int(v) for v in torch.randint(0, 500, (2,), generator=g))
        s = int(torch.randint(1, 1500, (1,), generator=g))
        base = rotate(q, cos, sin, m) @ rotate(k, cos, sin, n) / math.sqrt(head_dim)
        norm_change = max(norm_change, abs(rotate(q, cos, sin, m).norm().item() - q.norm().item()))
        near = max(near, abs((rotate(q, cos, sin, m + s) @ rotate(k, cos, sin, n + s) / math.sqrt(head_dim) - base).item()))
        far = max(far, abs((rotate(q, cos, sin, m + 30000) @ rotate(k, cos, sin, n + 30000) / math.sqrt(head_dim) - base).item()))
        exact = lambda vec, pos: rotate_exact(vec, formula, pos)  # noqa: E731
        base_exact = exact(q, m) @ exact(k, n) / math.sqrt(head_dim)
        near_exact = max(near_exact, abs((exact(q, m + s) @ exact(k, n + s) / math.sqrt(head_dim) - base_exact).item()))
        far_exact = max(far_exact, abs((exact(q, m + 30000) @ exact(k, n + 30000) / math.sqrt(head_dim) - base_exact).item()))
    rope = {
        "base": cfg.rope_theta, "pairs": half, "table_positions": cos.shape[0],
        "frequency": [float(f) for f in freq], "wavelength": [float(w) for w in wavelength],
        "formula_max_relative_error": float(((freq - formula).abs() / formula).max()),
        "pretraining_window": PRETRAINING_WINDOW, "fine_tuning_window": FINE_TUNING_WINDOW,
        "pairs_turning_fully_in_pretraining_window": int((wavelength <= PRETRAINING_WINDOW).sum()),
        "pairs_turning_fully_in_fine_tuning_window": int((wavelength <= FINE_TUNING_WINDOW).sum()),
        "pairs_turning_fully_in_table": int((wavelength <= cos.shape[0]).sum()),
        "checks": {"trials": 500, "length_change": norm_change, "score_change_shift_up_to_1500": near, "score_change_shift_30000": far,
                   "max_shift_small": 1500, "shift_large": 30000,
                   "score_change_shift_up_to_1500_exact_angles": near_exact, "score_change_shift_30000_exact_angles": far_exact},
    }

    # ---- real text ---------------------------------------------------------------------
    batch, long_texts, read, longer_than_window, end_marker_at = [], [], 0, 0, Counter()
    with open(DATA, encoding="utf-8") as f:
        for line in islice(f, 5000):
            ids = tok(json.loads(line)["text"], add_special_tokens=False).input_ids
            read += 1
            longer_than_window += len(ids) > PRETRAINING_WINDOW - 2  # two places go to the markers
            end_marker_at[min(len(ids), PRETRAINING_WINDOW - 2) + 1] += 1  # its index in the training row
            if len(ids) >= TOKENS - 1 and len(batch) < TEXTS:
                batch.append([tok.bos_token_id] + ids[:TOKENS - 1])
            if len(ids) >= LONG_TOKENS - 1 and len(long_texts) < LONG_TEXTS:
                long_texts.append([tok.bos_token_id] + ids[:LONG_TOKENS - 1])
    ids = torch.tensor(batch)
    captured = {}
    hooks = []
    for i, layer in enumerate(layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(lambda m, a, i=i: captured.__setitem__(("in", i), (a[0].detach(), a[1]))))
        # The block later adds the stream to the attention output in place, so the output is copied.
        hooks.append(layer.self_attn.register_forward_hook(lambda m, a, out, i=i: captured.__setitem__(("out", i), out[0].detach().clone())))
    base_loss = loss_per_position(model, ids).mean().item()
    for h in hooks:
        h.remove()

    t = ids.size(1)
    rows = torch.arange(1, t)  # query positions after the start marker
    eye, prev = torch.arange(t), torch.arange(1, t)
    distance = (torch.arange(t)[:, None] - torch.arange(t)[None, :]).clamp(min=0).float()
    uniform = torch.tril(torch.ones(t, t)) / torch.arange(1, t + 1)[:, None].float()

    def describe(w):  # w: (texts, t, t) for one head; rows are queries
        w = w.double()
        ent = -(w.clamp_min(1e-12).log2() * w).sum(-1)
        return {
            "to_start_marker": w[:, rows, 0].mean().item(),
            "to_itself": w[:, eye, eye][:, 1:].mean().item(),
            "to_previous_token": w[:, prev, prev - 1][:, 1:].mean().item(),
            "mean_distance": (w * distance)[:, rows].sum(-1).mean().item(),
            "entropy_bits": ent[:, rows].mean().item(),
        }

    head_rows, qk_layers, recompute_error, weights_by_layer, values_by_layer = [], [], 0.0, [], []
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        x, pos = captured[("in", i)]
        with torch.no_grad():
            scores, w = scores_and_weights(attn, x, pos)
            v = repeat_kv(attn.v_proj(x).view(x.size(0), t, attn.n_local_kv_heads, head_dim), attn.n_rep).transpose(1, 2)
            out = attn.o_proj((w @ v).transpose(1, 2).reshape(x.size(0), t, -1))
            raw_q = attn.q_proj(x).view(x.size(0), t, heads, head_dim)
            raw_k = attn.k_proj(x).view(x.size(0), t, kv_heads, head_dim)
            unit_q, unit_k = apply_rotary_pos_emb(attn.q_norm.norm(raw_q.float()), attn.k_norm.norm(raw_k.float()), *pos)
            unit = (unit_q.transpose(1, 2) @ repeat_kv(unit_k, attn.n_rep).transpose(1, 2).transpose(-2, -1)) / math.sqrt(head_dim)
        recompute_error = max(recompute_error, (out - captured[("out", i)]).abs().max().item())
        weights_by_layer.append(w)
        values_by_layer.append(v)
        seen = torch.tril(torch.ones(t, t, dtype=torch.bool))
        valid = scores[:, :, seen]
        qk_layers.append({
            "layer": i + 1,
            "query_gain_mean": attn.q_norm.weight.abs().mean().item(), "key_gain_mean": attn.k_norm.weight.abs().mean().item(),
            "query_gain_max": attn.q_norm.weight.abs().max().item(), "key_gain_max": attn.k_norm.weight.abs().max().item(),
            "score_std": valid.std().item(), "score_max": valid.max().item(), "score_min": valid.min().item(),
            "score_std_with_unit_gains": unit[:, :, seen].std().item(), "score_max_with_unit_gains": unit[:, :, seen].max().item(),
            "raw_query_rms": raw_q.pow(2).mean().sqrt().item(), "raw_key_rms": raw_k.pow(2).mean().sqrt().item(),
            "largest_weight_mean": w[:, :, rows].max(-1).values.mean().item(),
        })
        for h in range(heads):
            # What the head writes, split into the part read from the start marker and the rest.
            through = attn.o_proj.weight[:, h * head_dim:(h + 1) * head_dim].T
            with torch.no_grad():
                written = (w[:, h] @ v[:, h]) @ through
                from_start = (w[:, h, :, :1] * v[:, h, :1]) @ through
                value_length = (v[:, h] @ through).norm(dim=-1)
            head_rows.append({
                "layer": i + 1, "head": h + 1, **describe(w[:, h]),
                "start_value_length": value_length[:, 0].mean().item(), "other_value_length": value_length[:, 1:].mean().item(),
                "start_part_share_of_output": (from_start[:, 1:].pow(2).sum() / written[:, 1:].pow(2).sum()).item(),
            })

    # Removing one head at a time, four ways. Each rewrites the head's slice of the vector that goes
    # into the output projection: to zero, to its average over the texts at each position, to itself
    # without the part read from the start marker, and to that part alone.
    for row in head_rows:
        i, h = row["layer"] - 1, row["head"] - 1
        mixed = weights_by_layer[i][:, h] @ values_by_layer[i][:, h]
        from_start = weights_by_layer[i][:, h, :, :1] * values_by_layer[i][:, h, :1]
        replacements = {
            "loss_increase_when_removed": torch.zeros_like(mixed),
            "loss_increase_when_averaged": mixed.mean(0, keepdim=True).expand_as(mixed),
            "loss_increase_without_start_part": mixed - from_start,
            "loss_increase_without_text_part": from_start,
        }
        for name, replacement in replacements.items():
            def rewrite(mod, args, h=h, replacement=replacement):
                x = args[0].clone()
                x[..., h * head_dim:(h + 1) * head_dim] = replacement
                return (x,)
            hook = layers[i].self_attn.o_proj.register_forward_pre_hook(rewrite)
            row[name] = loss_per_position(model, ids).mean().item() - base_loss
            hook.remove()

    # Do two query heads that read the same keys and values attend alike?
    # Compared on rows after the start marker, with the start-marker column left out.
    def alike(wa, wb):
        return F.cosine_similarity(wa[:, 1:, 1:].double(), wb[:, 1:, 1:].double(), dim=-1).mean().item()
    sharing, apart = [], []
    for w in weights_by_layer:
        for a in range(heads):
            for b in range(a + 1, heads):
                (sharing if a // a0.n_rep == b // a0.n_rep else apart).append(alike(w[:, a], w[:, b]))

    patterns = {
        "texts": TEXTS, "tokens_each": TOKENS, "loss": base_loss,
        "recomputation_max_error": recompute_error,
        "uniform": describe(uniform[None].expand(1, t, t)),
        "heads": head_rows,
        "same_keys": {"pairs": len(sharing), "mean_similarity": sum(sharing) / len(sharing)},
        "different_keys": {"pairs": len(apart), "mean_similarity": sum(apart) / len(apart)},
    }

    # ---- what the query and key norms do before any training ---------------------------
    torch.manual_seed(0)
    fresh = MiniMindForCausalLM(MiniMindConfig()).eval()
    fa = fresh.model.layers[0].self_attn
    with torch.no_grad():
        fx = fresh.model.layers[0].input_layernorm(fresh.model.embed_tokens(ids))
        fpos = (fresh.model.freqs_cos[:t], fresh.model.freqs_sin[:t])
        with_norm, _ = scores_and_weights(fa, fx, fpos)
        q = fa.q_proj(fx).view(ids.size(0), t, heads, head_dim)
        k = fa.k_proj(fx).view(ids.size(0), t, kv_heads, head_dim)
        q, k = apply_rotary_pos_emb(q, k, *fpos)
        without = (q.transpose(1, 2) @ repeat_kv(k, fa.n_rep).transpose(1, 2).transpose(-2, -1)) / math.sqrt(head_dim)
    seen = torch.tril(torch.ones(t, t, dtype=torch.bool))
    qk_norm = {
        "bound_with_unit_gains": math.sqrt(head_dim),
        "untrained": {"weight_std": fa.q_proj.weight.std().item(), "score_std_with_norms": with_norm[:, :, seen].std().item(), "score_std_without_norms": without[:, :, seen].std().item()},
        "layers": qk_layers,
    }
    del fresh

    # ---- attention maps for the explorer ----------------------------------------------
    maps = []
    for p in MAP_PROMPTS:
        pid = torch.tensor([[tok.bos_token_id] + tok(p["text"], add_special_tokens=False).input_ids])
        hooks = [layer.self_attn.register_forward_pre_hook(lambda m, a, i=i: captured.__setitem__(("in", i), (a[0].detach(), a[1])))
                 for i, layer in enumerate(layers)]
        with torch.no_grad():
            top = model(pid).logits[0, -1].softmax(-1).topk(1)
        for h in hooks:
            h.remove()
        without = None
        if p.get("without_context"):  # the same continuation with the earlier sentence taken away
            short = torch.tensor([[tok.bos_token_id] + tok(p["without_context"], add_special_tokens=False).input_ids])
            with torch.no_grad():
                short_p = model(short).logits[0, -1].softmax(-1)
            without = {"text": p["without_context"], "p_of_same_token": float(short_p[top.indices[0]]),
                       "top_piece": piece(int(short_p.argmax())), "top_p": float(short_p.max())}
        grid = []
        for i, layer in enumerate(layers):
            with torch.no_grad():
                _, w = scores_and_weights(layer.self_attn, *captured[("in", i)])
            grid.append([[[round(float(v), 3) for v in w[0, h, r, :r + 1]] for r in range(pid.size(1))] for h in range(heads)])
        maps.append({
            "label": p["label"], "text": p["text"], "gloss": p["gloss"],
            "tokens": ["start marker"] + [piece(i) for i in pid[0, 1:].tolist()],
            "next": {"piece": piece(int(top.indices[0])), "p": float(top.values[0])},
            "without_context": without,
            "weights": grid,  # [layer][head][query position][key position up to the query]
        })

    # ---- the cache: same numbers, far less work -----------------------------------------
    prompt = torch.tensor([[tok.bos_token_id] + tok(CACHE_PROMPT, add_special_tokens=False).input_ids])
    new_tokens, full, cached, past, diff = 24, prompt.clone(), prompt.clone(), None, 0.0
    with torch.no_grad():
        for _ in range(new_tokens):
            plain = model(full).logits[0, -1]
            out = model(cached[:, past[0][0].shape[1]:] if past else cached, past_key_values=past, use_cache=True)
            past = out.past_key_values
            diff = max(diff, (plain - out.logits[0, -1]).abs().max().item())
            full = torch.cat([full, plain.argmax().view(1, 1)], 1)
            cached = torch.cat([cached, out.logits[0, -1].argmax().view(1, 1)], 1)
    cache = {
        "prompt": CACHE_PROMPT, "prompt_tokens": prompt.size(1), "new_tokens": new_tokens,
        "same_tokens": bool((full == cached).all()), "max_logit_difference": diff,
        "text": tok.decode(full[0, 1:].tolist()),
        "pieces": ["start marker"] + [piece(i) for i in full[0, 1:].tolist()],
        "cached_key_shape": list(past[0][0].shape), "cached_tensors": 2 * len(past),
        "cached_numbers": sum(k.numel() + v.numel() for k, v in past),
    }

    # ---- YaRN: stretching the slow rotations at inference ------------------------------
    scaled_cfg = MiniMindConfig(inference_rope_scaling=True)
    s_cos, s_sin = precompute_freqs_cis(dim=head_dim, end=scaled_cfg.max_position_embeddings,
                                        rope_base=scaled_cfg.rope_theta, rope_scaling=scaled_cfg.rope_scaling)
    ratio = pair_frequencies(s_cos, s_sin) / freq
    factor = scaled_cfg.rope_scaling["factor"]
    stretched = load(tok, weights, inference_rope_scaling=True)
    short_off = loss_per_position(model, ids).mean().item()
    short_on = loss_per_position(stretched, ids).mean().item()
    # One passage repeated many times: the text is identical in every copy, so a change in loss
    # from copy to copy is an effect of position and of what is in the context, not of content.
    passage_tokens, copies, passages = 100, 20, 32
    bucket = 20
    per_copy = {"off": torch.zeros(copies), "on": torch.zeros(copies)}
    per_bucket = {"off": torch.zeros(copies * passage_tokens // bucket), "on": torch.zeros(copies * passage_tokens // bucket)}
    for row in batch[:passages]:
        rep = torch.tensor([[tok.bos_token_id] + row[1:passage_tokens + 1] * copies])
        for name, m in (("off", model), ("on", stretched)):
            losses = loss_per_position(m, rep)[0]
            per_copy[name] += losses.view(copies, passage_tokens).mean(-1) / passages
            per_bucket[name] += losses.view(-1, bucket).mean(-1) / passages
    base_freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, head_dim, 2)[:half].float() / head_dim))
    own_cos, own_sin = rotation_table(base_freqs, cos.shape[0])
    assert torch.allclose(own_cos, cos) and torch.allclose(own_sin, sin)
    turns_in_window = wavelength <= PRETRAINING_WINDOW
    untouched, fully = ratio > 1 - 1e-6, ratio < 1 / factor + 1e-6
    ramp_pairs = ~untouched & ~fully
    one = torch.ones(half, dtype=torch.float64)
    long_ids = torch.tensor(long_texts)
    in_window = long_ids[:, :PRETRAINING_WINDOW - 1]  # every position here was trained on

    def end_marker_curve(m):
        with torch.no_grad():
            return m(long_ids).logits.softmax(-1)[:, :, tok.eos_token_id].mean(0)

    def first_above_half(p):
        above = (p > 0.5).nonzero().flatten()
        return int(above[0]) if len(above) else None

    def copies_loss(m):
        total = torch.zeros(copies)
        for row in batch[:passages]:
            rep_ids = torch.tensor([[tok.bos_token_id] + row[1:passage_tokens + 1] * copies])
            total += loss_per_position(m, rep_ids)[0].view(copies, passage_tokens).mean(-1) / passages
        return [float(v) for v in total]

    # Changing the speed of some pairs and leaving the rest: which pairs does the model rely on,
    # and which carry the cue for the end of the training window?
    slower, moved = 0.95, 1000
    variants = [
        ("as_trained", "As trained", one, 0, False),
        ("slow_pairs_still", f"The {int(fully.sum())} slowest pairs not rotated at all", torch.where(fully, 0.0, 1.0).double(), 0, True),
        ("pairs_without_full_turn_still", f"The {int((~turns_in_window).sum())} pairs that never complete a turn in the window not rotated", torch.where(turns_in_window, 1.0, 0.0).double(), 0, False),
        ("fast_pairs_still", f"The {int(turns_in_window.sum())} fastest pairs not rotated", torch.where(turns_in_window, 0.0, 1.0).double(), 0, False),
        ("all_slowed_5_percent", f"Every pair slowed by {1 - slower:.0%}", one * slower, 0, False),
        ("fastest_slowed_5_percent", f"Only the {int(untouched.sum())} fastest pairs slowed by {1 - slower:.0%}", torch.where(untouched, slower, 1.0).double(), 0, False),
        ("table_shifted", f"The whole table moved on by {moved:,} positions", one, moved, False),
        ("stretch_ramp_only", f"Only the {int(ramp_pairs.sum())} partly slowed pairs of the stretch", torch.where(ramp_pairs, ratio, one), 0, True),
        ("stretch_full_only", f"Only the {int(fully.sum())} fully slowed pairs of the stretch", torch.where(fully, ratio, one), 0, True),
        ("stretch", "The stretch as the flag applies it", ratio, 0, True),
    ]
    pair_tests = []
    for key, name, speed, offset, with_copies in variants:
        with rotating_with(model, *rotation_table(base_freqs.double() * speed, cos.shape[0], offset)):
            curve = end_marker_curve(model)
            pair_tests.append({
                "key": key,
                "change": name,
                "loss_inside_window": loss_per_position(model, in_window).mean().item(),
                "ordinary_text_loss": loss_per_position(model, ids).mean().item(),
                "end_marker_first_position_above_half": first_above_half(curve),
                "end_marker_highest_probability": float(curve[200:].max()),
                "loss_per_copy": copies_loss(model) if with_copies else None,
            })
    assert abs(pair_tests[-1]["ordinary_text_loss"] - short_on) < 1e-3  # the hand-built stretch is the flag's
    yarn = {
        "pair_tests": pair_tests,
        "pair_test_settings": {"speed_when_slowed": slower, "table_moved_by": moved},
        "settings": scaled_cfg.rope_scaling,
        "frequency_ratio": [float(r) for r in ratio],
        "pairs_unchanged": int((ratio > 1 - 1e-6).sum()),
        "pairs_fully_stretched": int((ratio < 1 / factor + 1e-6).sum()),
        "ordinary_text": {"texts": TEXTS, "tokens_each": TOKENS, "loss_off": short_off, "loss_on": short_on},
        "repeated_passage": {
            "passages": passages, "passage_tokens": passage_tokens, "copies": copies,
            "loss_off": [float(v) for v in per_copy["off"]], "loss_on": [float(v) for v in per_copy["on"]],
            "bucket_tokens": bucket,
            "bucket_loss_off": [float(v) for v in per_bucket["off"]], "bucket_loss_on": [float(v) for v in per_bucket["on"]],
        },
    }

    # ---- does the model know where its training texts were cut? ------------------------
    # A text longer than the training window is cut and given an end marker in the last place,
    # so in training the end marker follows one particular position far more often than any other.
    def end_marker_by_position(m, weights_name, scaling):
        p = end_marker_curve(m)
        peak = int(p.argmax())
        return {
            "weights": weights_name, "rope_scaling": scaling,
            "first_position_above_half": first_above_half(p), "positions_above_half": [int(i) for i in (p > 0.5).nonzero().flatten()],
            "peak_input_position": peak, "peak_probability": float(p[peak]),
            "mean_probability_elsewhere": float((p.sum() - p[peak]) / (len(p) - 1)),
            "curve_from": 300, "curve": [round(float(v), 4) for v in p[300:400]],
        }
    edge_models = [end_marker_by_position(model, "released", False), end_marker_by_position(stretched, "released", True)]
    if LOCAL_RUN.exists():
        local = load(tok, REPO / "out" / "local_pretrain_768.pth")
        edge_models.append(end_marker_by_position(local, "this machine's run", False))
    window_edge = {
        "texts": len(long_texts), "tokens_each": LONG_TOKENS, "default_window": PRETRAINING_WINDOW,
        "texts_read": read, "share_longer_than_default_window": longer_than_window / read,
        "share_with_end_marker_in_last_place": end_marker_at[PRETRAINING_WINDOW - 1] / read,
        "largest_share_with_end_marker_elsewhere": max(c for i, c in end_marker_at.items() if i != PRETRAINING_WINDOW - 1) / read,
        "models": edge_models,
    }

    result = {"window_edge": window_edge, "shapes": shapes, "rope": rope, "qk_norm": qk_norm, "patterns": patterns, "maps": maps, "cache": cache, "yarn": yarn}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    print("shapes", shapes)
    print("rope full turns in 340 / 768 / table:", rope["pairs_turning_fully_in_pretraining_window"],
          rope["pairs_turning_fully_in_fine_tuning_window"], rope["pairs_turning_fully_in_table"], rope["checks"],
          "formula error", rope["formula_max_relative_error"])
    print("qk", qk_norm["untrained"], [(l["layer"], round(l["query_gain_mean"], 2), round(l["key_gain_mean"], 2), round(l["score_std"], 2),
                                     round(l["score_max"], 1), round(l["score_min"], 1), round(l["largest_weight_mean"], 2)) for l in qk_layers])
    print("loss", base_loss, "recompute error", recompute_error, "uniform", patterns["uniform"])
    for r in head_rows:
        print(r["layer"], r["head"], *(round(r[k], 3) for k in ("to_start_marker", "to_itself", "to_previous_token", "mean_distance", "entropy_bits", "loss_increase_when_removed")))
    print("same keys", patterns["same_keys"], "different", patterns["different_keys"])
    for m in maps:
        print(m["label"], len(m["tokens"]), m["tokens"], m["next"])
    print("cache", {k: v for k, v in cache.items()})
    print("yarn unchanged / fully stretched", yarn["pairs_unchanged"], yarn["pairs_fully_stretched"], [round(r, 3) for r in yarn["frequency_ratio"]])
    print("ordinary", yarn["ordinary_text"])
    print("off", [round(v, 2) for v in yarn["repeated_passage"]["loss_off"]])
    print("on ", [round(v, 2) for v in yarn["repeated_passage"]["loss_on"]])
    for p in pair_tests:
        print("pairs", p["change"], round(p["loss_inside_window"], 3), round(p["ordinary_text_loss"], 3), p["end_marker_first_position_above_half"],
              round(p["end_marker_highest_probability"], 2), [round(v, 2) for v in p["loss_per_copy"]] if p["loss_per_copy"] else "")
    print("maps control", [m["without_context"] for m in maps])
    print("exact angles", rope["checks"])
    print("unit gains", [(l["layer"], round(l["score_std_with_unit_gains"], 2), round(l["score_max_with_unit_gains"], 1)) for l in qk_layers])
    for r in sorted(head_rows, key=lambda r: -r["to_start_marker"])[:6]:
        print("sink", r["layer"], r["head"], *(round(r[k], 3) for k in ("to_start_marker", "start_value_length", "other_value_length", "start_part_share_of_output",
              "loss_increase_when_removed", "loss_increase_when_averaged", "loss_increase_without_start_part", "loss_increase_without_text_part")))
    print("end marker place", window_edge["share_with_end_marker_in_last_place"], window_edge["largest_share_with_end_marker_elsewhere"],
          [(m["weights"], m["first_position_above_half"], m["positions_above_half"][:8]) for m in edge_models])
    print("edge", window_edge["share_longer_than_default_window"], [(m["weights"], m["rope_scaling"], m["peak_input_position"], round(m["peak_probability"], 3), round(m["mean_probability_elsewhere"], 4)) for m in edge_models])
    print("off by 20", [round(v, 2) for v in yarn["repeated_passage"]["bucket_loss_off"][:40]])
    print("on by 20 ", [round(v, 2) for v in yarn["repeated_passage"]["bucket_loss_on"][:40]])


if __name__ == "__main__":
    main()
