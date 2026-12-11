"""Lesson 5 experiment: the gated feed-forward layer and the mixture of experts.

Run from the repository root:

    uv run --python .venv python learn/lab/feedforward.py

Needs the released weights out/pretrain_768.pth, out/full_sft_768.pth and out/full_sft_768_moe.pth,
dataset/pretrain_t2t_mini.jsonl, and out/data/sft_sample.jsonl (written by learn/lab/data.py).
Writes learn/public/results/feedforward.json.

Everything here probes released models with hooks; no weight is changed. Where routing is
overridden, a hook replaces the router's scores and the repository's own code does the rest.
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8")  # the summary prints Chinese text

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from dataset.lm_dataset import SFTDataset  # noqa: E402
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

OUT = REPO / "learn" / "public" / "results" / "feedforward.json"
PRETRAIN_DATA = REPO / "dataset" / "pretrain_t2t_mini.jsonl"
SFT_SAMPLE = REPO / "out" / "data" / "sft_sample.jsonl"
TEXTS, TOKENS = 256, 128        # pretraining texts for the dense model
CHATS, CHAT_TOKENS = 32, 256    # fine-tuning conversations for the two chat models
TOP_POSITIONS = 5               # strongest activations kept per unit
SAME_TOKEN_MINIMUM = 5          # a token id enters the same-token routing test if it occurs this often
# Tokens whose expert is followed from the first block to the last, in three groups.
TRACKED = {
    "punctuation": ["，", "。", "\n", "、"],
    "common function words": ["的", "是", "和"],
    "pieces of the role names": ["ass", "ist", "ant", "us", "er"],
}
PADDED_CHATS, PADDED_TOKENS = 8, 768  # a few conversations padded to the fine-tuning window, as the trainer feeds them
GRADIENT_CHATS, GRADIENT_TOKENS = 4, 128
PROMOTED = 10                   # tokens a unit's output direction raises most
ROUTE_EXAMPLE = {
    "conversation": [
        {"role": "user", "content": "请用一句话介绍一下北京。"},
        {"role": "assistant", "content": "北京是中国的首都，也是一座有着三千多年历史的文化名城。"},
    ],
    "gloss": "User: Introduce Beijing in one sentence. Assistant: Beijing is the capital of China, and a famous cultural city with more than three thousand years of history.",
}


def load(weights, **config):
    model = MiniMindForCausalLM(MiniMindConfig(**config))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.eval()


def count(module):
    return sum(p.numel() for p in module.parameters())


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    piece = lambda i: tok.decode([i])  # noqa: E731

    # =================================================================== the dense layer
    dense = load(REPO / "out" / "pretrain_768.pth")
    cfg = dense.config
    layers = dense.model.layers
    d, width = cfg.hidden_size, cfg.intermediate_size
    mlp0 = layers[0].mlp
    shape = {
        "hidden_size": d, "intermediate_size": width, "activation": cfg.hidden_act,
        "width_rule_value": math.ceil(d * math.pi / 64) * 64,
        "has_bias": any(m.bias is not None for m in (mlp0.gate_proj, mlp0.up_proj, mlp0.down_proj)),
        "parameters": count(mlp0),
        "classic_width": 4 * d, "classic_parameters": 2 * d * 4 * d,
        "matched_width": 8 * d // 3, "matched_parameters": 3 * d * (8 * d // 3),
        "model_parameters": count(dense), "layers": len(layers),
    }

    batch = []
    with open(PRETRAIN_DATA, encoding="utf-8") as f:
        for line in islice(f, 20000):
            ids = tok(json.loads(line)["text"], add_special_tokens=False).input_ids
            if len(ids) >= TOKENS - 1:
                batch.append([tok.bos_token_id] + ids[:TOKENS - 1])
            if len(batch) == TEXTS:
                break
    ids = torch.tensor(batch)
    keep = slice(1, TOKENS - 1)  # positions with a real token before and after them
    next_token = ids[:, 2:TOKENS].reshape(-1)  # the token that follows each kept position
    per_text = TOKENS - 2

    captured = {}
    hooks = []
    for i, layer in enumerate(layers):
        hooks.append(layer.mlp.gate_proj.register_forward_hook(lambda m, a, out, i=i: captured.__setitem__(("gate", i), out.detach())))
        hooks.append(layer.mlp.up_proj.register_forward_hook(lambda m, a, out, i=i: captured.__setitem__(("up", i), out.detach())))
        hooks.append(layer.mlp.register_forward_hook(lambda m, a, out, i=i: captured.__setitem__(("out", i), out.detach().clone())))

    n_layers = len(layers)
    stats = [defaultdict(float) for _ in layers]
    moments = [{k: torch.zeros(width, dtype=torch.float64) for k in ("g", "u", "gg", "uu", "gu")} for _ in layers]
    best_value = [torch.full((width, TOP_POSITIONS), -float("inf")) for _ in layers]
    best_where = [torch.zeros((width, TOP_POSITIONS), dtype=torch.long) for _ in layers]
    # the same record by size alone, whatever the sign, with the sign kept beside it
    large_value = [torch.full((width, TOP_POSITIONS), -float("inf")) for _ in layers]
    large_where = [torch.zeros((width, TOP_POSITIONS), dtype=torch.long) for _ in layers]
    large_sign = [torch.zeros((width, TOP_POSITIONS)) for _ in layers]
    unit_energy = [{k: torch.zeros(width, dtype=torch.float64) for k in ("positive", "negative")} for _ in layers]
    recompute_error, seen = 0.0, 0
    for start in range(0, TEXTS, 32):
        chunk = ids[start:start + 32]
        with torch.no_grad():
            dense(chunk)
        for i, layer in enumerate(layers):
            g, u = captured[("gate", i)], captured[("up", i)]
            act = F.silu(g)
            h = act * u
            with torch.no_grad():
                recompute_error = max(recompute_error, (layer.mlp.down_proj(h) - captured[("out", i)]).abs().max().item())
            g, u, act, h = (t[:, keep].reshape(-1, width) for t in (g, u, act, h))
            s = stats[i]
            s["gate_below_zero"] += (g < 0).float().mean().item() * len(g)
            s["gate_activation_mean"] += act.mean().item() * len(g)
            energy = h.pow(2)
            top = energy.topk(width // 10, dim=-1).values.sum(-1) / energy.sum(-1)
            s["top_tenth_share"] += top.sum().item()
            s["hidden_rms_sq"] += energy.mean().item() * len(g)
            s["negative_share"] += ((energy * (h < 0)).sum(-1) / energy.sum(-1)).sum().item()
            s["second_reading_below_zero"] += (u < 0).float().mean().item() * len(g)
            s["energy_at_positive_first_reading"] += ((energy * (g > 0)).sum(-1) / energy.sum(-1)).sum().item()
            unit_energy[i]["positive"] += (energy * (h > 0)).double().sum(0)
            unit_energy[i]["negative"] += (energy * (h < 0)).double().sum(0)
            m = moments[i]
            g64, u64 = g.double(), u.double()
            m["g"] += g64.sum(0); m["u"] += u64.sum(0); m["gg"] += g64.pow(2).sum(0); m["uu"] += u64.pow(2).sum(0); m["gu"] += (g64 * u64).sum(0)
            # running record of each unit's strongest activations
            values, where = h.topk(TOP_POSITIONS, dim=0)  # (TOP, width)
            merged_v = torch.cat([best_value[i], values.T], dim=1)
            merged_w = torch.cat([best_where[i], where.T + seen], dim=1)
            order = merged_v.topk(TOP_POSITIONS, dim=1).indices
            best_value[i], best_where[i] = merged_v.gather(1, order), merged_w.gather(1, order)
            sizes_here, where = h.abs().topk(TOP_POSITIONS, dim=0)
            merged_v = torch.cat([large_value[i], sizes_here.T], dim=1)
            merged_w = torch.cat([large_where[i], where.T + seen], dim=1)
            merged_s = torch.cat([large_sign[i], h.gather(0, where).sign().T], dim=1)
            order = merged_v.topk(TOP_POSITIONS, dim=1).indices
            large_value[i], large_where[i], large_sign[i] = merged_v.gather(1, order), merged_w.gather(1, order), merged_s.gather(1, order)
        seen += chunk.size(0) * per_text
    for h in hooks:
        h.remove()

    gate_layers = []
    for i in range(n_layers):
        m, s = moments[i], stats[i]
        cov = m["gu"] / seen - (m["g"] / seen) * (m["u"] / seen)
        corr = cov / ((m["gg"] / seen - (m["g"] / seen) ** 2).sqrt() * (m["uu"] / seen - (m["u"] / seen) ** 2).sqrt())
        gate_layers.append({
            "layer": i + 1,
            "gate_below_zero": s["gate_below_zero"] / seen,
            "gate_activation_mean": s["gate_activation_mean"] / seen,
            "negative_share": s["negative_share"] / seen,
            "second_reading_below_zero": s["second_reading_below_zero"] / seen,
            "energy_at_positive_first_reading": s["energy_at_positive_first_reading"] / seen,
            # for each unit, the share of its squared activation on whichever sign it uses less
            "median_share_on_a_unit_s_weaker_sign": (torch.minimum(unit_energy[i]["positive"], unit_energy[i]["negative"])
                                                     / (unit_energy[i]["positive"] + unit_energy[i]["negative"])).median().item(),
            "top_tenth_share": s["top_tenth_share"] / seen,
            "hidden_rms": math.sqrt(s["hidden_rms_sq"] / seen),
            "gate_up_correlation": corr.abs().mean().item(),
        })

    # What each unit writes, read through the output layer: its column of the last matrix,
    # scaled by the final norm's gains, scored against every token.
    g_rand = torch.Generator().manual_seed(0)
    g_either = torch.Generator().manual_seed(1)  # a second stream, so that the draws below stay as they were
    memory_layers, promoted_by_layer = [], []
    for i, layer in enumerate(layers):
        with torch.no_grad():
            direct = dense.lm_head(dense.model.norm.weight * layer.mlp.down_proj.weight.T)  # (width, vocab)
        promoted = direct.topk(PROMOTED, dim=-1)
        promoted_by_layer.append(promoted)
        follows = next_token[best_where[i]]  # (width, TOP): what actually came next at the unit's strongest positions

        def agreement(ids_promoted):
            first = (follows == ids_promoted[:, :1]).float().mean().item()
            anywhere = (follows[:, :, None] == ids_promoted[:, None, :]).any(-1).float().mean().item()
            return first, anywhere
        real = agreement(promoted.indices)
        shuffled = [agreement(promoted.indices[torch.randperm(width, generator=g_rand)]) for _ in range(10)]
        # The same test on each unit's largest activations of either sign. A negative activation
        # pushes the unit's direction backwards, so there the tokens it raises are the ones its
        # direction lowers most.
        lowered = (-direct).topk(PROMOTED, dim=-1).indices
        follows_large = next_token[large_where[i]]
        negative = large_sign[i] < 0  # (width, TOP)

        def agreement_either(raised_ids, lowered_ids):
            sets = torch.where(negative[:, :, None], lowered_ids[:, None, :], raised_ids[:, None, :])  # (width, TOP, PROMOTED)
            first = (follows_large == sets[:, :, 0]).float().mean().item()
            anywhere = (follows_large[:, :, None] == sets).any(-1).float().mean().item()
            return first, anywhere
        real_either = agreement_either(promoted.indices, lowered)
        # The same count apart for the kept activations of each sign.
        own_sets = torch.where(negative[:, :, None], lowered[:, None, :], promoted.indices[:, None, :])
        hit_first, hit_any = follows_large == own_sets[:, :, 0], (follows_large[:, :, None] == own_sets).any(-1)
        by_sign = {name: {"kept_activations": int(mask.sum()), "next_is_top_promoted": hit_first[mask].float().mean().item(), "next_in_promoted": hit_any[mask].float().mean().item()}
                   for name, mask in (("positive", ~negative), ("negative", negative))}
        shuffled_either = []
        for _ in range(10):
            order = torch.randperm(width, generator=g_either)
            shuffled_either.append(agreement_either(promoted.indices[order], lowered[order]))
        memory_layers.append({
            "layer": i + 1,
            "next_is_top_promoted": real[0], "next_in_promoted": real[1],
            "shuffled_next_is_top_promoted": sum(s[0] for s in shuffled) / len(shuffled),
            "shuffled_next_in_promoted": sum(s[1] for s in shuffled) / len(shuffled),
            "either_sign_next_is_top_promoted": real_either[0], "either_sign_next_in_promoted": real_either[1],
            "either_sign_shuffled_next_is_top_promoted": sum(s[0] for s in shuffled_either) / len(shuffled_either),
            "either_sign_shuffled_next_in_promoted": sum(s[1] for s in shuffled_either) / len(shuffled_either),
            "largest_activations_that_are_negative": negative.float().mean().item(),
            "either_sign_by_sign": by_sign,
        })

    # A few units of the last block for the explorer: the eight that fit the picture best among
    # those whose tokens can be displayed, and four drawn at random for comparison. Many of the
    # best-fitting units deal in pieces of multi-byte characters, which have no printable form.
    last = n_layers - 1
    follows = next_token[best_where[last]]
    hits = (follows[:, :, None] == promoted_by_layer[last].indices[:, None, :]).any(-1).sum(-1)
    ranking = sorted(range(width), key=lambda u: (-int(hits[u]), -best_value[last][u].mean().item()))
    whole = lambda t: "�" not in piece(int(t))  # noqa: E731

    def displayable(u):
        return all(whole(t) for t in promoted_by_layer[last].indices[u][:5]) and all(whole(t) for t in follows[u])
    best_50 = ranking[:50]
    byte_units = sum(not whole(promoted_by_layer[last].indices[u][0]) for u in best_50)
    flat_tokens = ids[:, keep].reshape(-1)
    # of those, the units that also fire on a partial character at most of their strongest positions
    byte_units_firing_on_bytes = sum(
        not whole(promoted_by_layer[last].indices[u][0]) and sum(not whole(t) for t in flat_tokens[best_where[last][u]]) * 2 > TOP_POSITIONS
        for u in best_50)
    fits = [u for u in ranking if displayable(u)][:8]
    chosen = [(u, "fits best") for u in fits]
    pool = [u for u in torch.randperm(width, generator=g_rand).tolist() if u not in fits and displayable(u)]
    chosen += [(u, "drawn at random") for u in pool[:4]]
    flat = ids[:, keep].reshape(-1)

    def context(where):
        text, pos = divmod(int(where), per_text)
        pos += 1  # back to a position in the full row
        before = ids[text, max(1, pos - 9):pos].tolist()
        return {"before": [piece(t) for t in before], "at": piece(int(ids[text, pos])), "next": piece(int(ids[text, pos + 1]))}
    units = []
    for u, why in chosen:
        units.append({
            "unit": u + 1, "chosen": why, "hits": int(hits[u]),
            "promotes": [{"piece": piece(int(t)), "score": float(s)} for t, s in zip(promoted_by_layer[last].indices[u], promoted_by_layer[last].values[u])],
            "strongest": [{"activation": float(v), **context(w)} for v, w in zip(best_value[last][u], best_where[last][u])],
        })
    assert flat.numel() == seen

    dense_result = {
        "texts": TEXTS, "tokens_each": TOKENS, "positions": seen, "recomputation_max_error": recompute_error,
        "gate": gate_layers,
        "memory": {"strongest_positions_per_unit": TOP_POSITIONS, "promoted_tokens_per_unit": PROMOTED, "shuffles": 10, "layers": memory_layers},
        "units": {"layer": n_layers, "best_considered": len(best_50), "best_promoting_a_partial_character": byte_units,
                  "best_promoting_and_firing_on_a_partial_character": byte_units_firing_on_bytes, "list": units},
    }
    del dense

    # =================================================================== mixture of experts
    random.seed(0)  # SFTDataset adds a system prompt and drops empty think blocks at random
    sft = SFTDataset(str(SFT_SAMPLE), tok, max_length=CHAT_TOKENS)
    pairs = [sft[i] for i in range(CHATS)]
    chat_ids, chat_labels = torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])
    real = chat_ids != tok.pad_token_id

    def graded_loss(model):
        with torch.no_grad():
            return model(chat_ids, labels=chat_labels).loss.item()

    def loss_per_conversation(model):
        with torch.no_grad():
            logits = model(chat_ids).logits[:, :-1]
        targets = chat_labels[:, 1:]
        each = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="none").view(targets.shape)
        graded = targets != -100
        return (each * graded).sum(-1) / graded.sum(-1)

    plain = load(REPO / "out" / "full_sft_768.pth")
    plain_loss, plain_parameters = graded_loss(plain), count(plain)
    plain_each = loss_per_conversation(plain)
    del plain

    moe = load(REPO / "out" / "full_sft_768_moe.pth", use_moe=True)
    mcfg = moe.config
    experts = mcfg.num_experts
    mlayers = moe.model.layers
    sizes = {
        "experts": experts, "experts_per_token": mcfg.num_experts_per_tok, "expert_width": mcfg.moe_intermediate_size,
        "balance_coefficient": mcfg.router_aux_loss_coef,
        "parameters": count(moe), "dense_parameters": plain_parameters,
        "feed_forward_parameters_per_block": count(mlayers[0].mlp), "router_parameters_per_block": count(mlayers[0].mlp.gate),
        "one_expert_parameters": count(mlayers[0].mlp.experts[0]),
    }

    routed = {}
    hooks = []
    for i, layer in enumerate(mlayers):
        hooks.append(layer.mlp.register_forward_hook(lambda m, a, out, i=i: routed.__setitem__(i, (a[0].detach(), out.detach()))))
    base_loss = graded_loss(moe)
    for h in hooks:
        h.remove()
    gap = loss_per_conversation(moe) - plain_each  # negative where the mixture does better
    gap = gap[~gap.isnan()]  # a conversation cut before its first reply has nothing graded
    paired = {
        "conversations": len(gap),
        "mean_difference": gap.mean().item(), "standard_error": (gap.std() / math.sqrt(len(gap))).item(),
        "conversations_where_mixture_is_lower": int((gap < 0).sum()),
    }

    route_layers, choice_by_layer, unweighted_error = [], [], 0.0
    token_ids = chat_ids[real]
    for i, layer in enumerate(mlayers):
        x, out = routed[i]
        with torch.no_grad():
            p = F.softmax(layer.mlp.gate(x), dim=-1)  # (chats, tokens, experts)
            choice = p.argmax(-1)
            # with one expert per token the code gives it weight 1: the output is that expert's, unscaled
            alone = torch.zeros_like(out)
            for e, expert in enumerate(layer.mlp.experts):
                sel = choice == e
                if sel.any():
                    alone[sel] = expert(x[sel])
        unweighted_error = max(unweighted_error, (alone - out).abs().max().item())
        choice_by_layer.append(choice)
        pr, ch = p[real], choice[real]
        load_share = F.one_hot(ch, experts).float().mean(0)
        mean_p = pr.mean(0)
        entropy = -(pr.clamp_min(1e-12).log2() * pr).sum(-1).mean().item()
        # How far does the token alone decide the expert? For every token id seen at least five
        # times, count the occurrences that go to that id's most common expert.
        by_token = defaultdict(Counter)
        for t, e in zip(token_ids.tolist(), ch.tolist()):
            by_token[t][e] += 1
        frequent = [c for c in by_token.values() if sum(c.values()) >= SAME_TOKEN_MINIMUM]
        coverage = {"minimum_occurrences": SAME_TOKEN_MINIMUM, "tokens": len(frequent), "distinct_tokens": len(by_token),
                    "share_of_positions": sum(sum(c.values()) for c in frequent) / len(ch), "shuffles": 20}
        with_majority = sum(max(c.values()) for c in frequent) / sum(sum(c.values()) for c in frequent)
        pooled = Counter()
        for c in frequent:
            pooled.update(c)
        shuffled_majority = []
        for _ in range(20):
            mixed = ch[torch.randperm(len(ch), generator=g_rand)].tolist()
            by_mixed = defaultdict(Counter)
            for t, e in zip(token_ids.tolist(), mixed):
                by_mixed[t][e] += 1
            kept = [c for c in by_mixed.values() if sum(c.values()) >= SAME_TOKEN_MINIMUM]
            shuffled_majority.append(sum(max(c.values()) for c in kept) / sum(sum(c.values()) for c in kept))
        favourites = []
        for e in range(experts):
            taken = Counter(t for t, c in zip(token_ids.tolist(), ch.tolist()) if c == e)
            favourites.append([{"piece": piece(t), "times": k, "share_of_that_token": k / sum(by_token[t].values())} for t, k in taken.most_common(8)])
        id_of = {piece(t): t for t in by_token}
        tracked = []
        for group, pieces in TRACKED.items():
            for text in pieces:
                if text in id_of:
                    expert_now, times = by_token[id_of[text]].most_common(1)[0]
                    tracked.append({"group": group, "piece": text, "expert": expert_now + 1, "share": times / sum(by_token[id_of[text]].values())})
        route_layers.append({
            "layer": i + 1, "most_routed_tokens": favourites, "tracked_tokens": tracked,
            "load": [float(v) for v in load_share], "mean_probability": [float(v) for v in mean_p],
            "top_probability_mean": pr.max(-1).values.mean().item(), "entropy_bits": entropy,
            "balance_term": float((load_share * mean_p).sum() * experts),
            "same_token_same_expert": with_majority,
            "same_token_same_expert_if_shuffled": sum(shuffled_majority) / len(shuffled_majority),
            "largest_load_among_those_tokens": max(pooled.values()) / sum(pooled.values()),
        })

    # Overriding the router: a hook on its linear layer rewrites the scores it hands on.
    def override(kind, only=None):
        g = torch.Generator().manual_seed(0)

        def second(mod, args, out):
            return out.masked_fill(F.one_hot(out.argmax(-1), experts).bool(), float("-inf"))

        def ranked(rank):
            """Every token to the expert the router rates in this place, counted from 0 for its own choice."""
            return lambda mod, args, out: F.one_hot(out.argsort(-1, descending=True)[..., rank], experts).float() * 50.0

        def another(mod, args, out):
            """Every token to one of the experts the router did not choose, each as likely as the others."""
            rank = torch.randint(1, experts, out.shape[:-1], generator=g)
            return F.one_hot(out.argsort(-1, descending=True).gather(-1, rank[..., None]).squeeze(-1), experts).float() * 50.0

        hook_fn = {"second": second, "third": ranked(2), "last": ranked(experts - 1), "another": another}[kind]
        hs = [layer.mlp.gate.register_forward_hook(hook_fn) for i, layer in enumerate(mlayers) if only is None or i == only]
        if kind == "another":  # the code calls the router twice per pass; both calls must agree
            cache = {}

            def consistent(mod, args, out):
                key = (id(mod), out.shape)
                if key not in cache:
                    cache[key] = hook_fn(mod, args, out)
                return cache[key]
            for h in hs:
                h.remove()
            hs = [layer.mlp.gate.register_forward_hook(consistent) for i, layer in enumerate(mlayers) if only is None or i == only]
        loss = graded_loss(moe)
        for h in hs:
            h.remove()
        return loss
    # Two controls for those: the layer's output removed, and replaced by its average over the sample.
    def without_layer(kind, only=None):
        def rewrite(i):
            average = routed[i][1][real].mean(0)
            return lambda mod, args, out: torch.zeros_like(out) if kind == "zero" else average.expand_as(out).clone()
        hs = [layer.mlp.register_forward_hook(rewrite(i)) for i, layer in enumerate(mlayers) if only is None or i == only]
        loss = graded_loss(moe)
        for h in hs:
            h.remove()
        return loss
    graded_targets = chat_labels[:, 1:][chat_labels[:, 1:] != -100]
    frequency = torch.bincount(graded_targets, minlength=mcfg.vocab_size).double() / len(graded_targets)
    overrides = {
        "as_routed": base_loss,
        "second_choice_everywhere": override("second"),
        "third_choice_everywhere": override("third"),
        "last_choice_everywhere": override("last"),
        "another_expert_everywhere": override("another"),
        "second_choice_in_one_block": [override("second", only=i) for i in range(len(mlayers))],
        # The second choice is the expert the router itself rates next best. Three other wrong experts for comparison.
        "third_choice_in_one_block": [override("third", only=i) for i in range(len(mlayers))],
        "last_choice_in_one_block": [override("last", only=i) for i in range(len(mlayers))],
        "another_expert_in_one_block": [override("another", only=i) for i in range(len(mlayers))],
        "output_removed_everywhere": without_layer("zero"),
        "output_averaged_everywhere": without_layer("average"),
        "output_removed_in_one_block": [without_layer("zero", only=i) for i in range(len(mlayers))],
        "output_averaged_in_one_block": [without_layer("average", only=i) for i in range(len(mlayers))],
        # what a guesser scores that ignores the context and knows how often each graded token occurs in this sample
        "loss_from_token_frequencies_alone": float(-(frequency[frequency > 0] * frequency[frequency > 0].log()).sum()),
        "loss_of_a_uniform_guess": math.log(mcfg.vocab_size),
    }

    # The balance loss counts every position, padding included. The conversations above are all cut
    # before they end, so they hold no padding; here a few are padded to the fine-tuning window.
    random.seed(0)
    padded_set = SFTDataset(str(SFT_SAMPLE), tok, max_length=PADDED_TOKENS)
    padded_ids = torch.stack([padded_set[i][0] for i in range(PADDED_CHATS)])
    is_real = padded_ids != tok.pad_token_id
    hooks = [layer.mlp.register_forward_hook(lambda m, a, out, i=i: routed.__setitem__(i, (a[0].detach(), None))) for i, layer in enumerate(mlayers)]
    with torch.no_grad():
        moe(padded_ids)
    for h in hooks:
        h.remove()
    padded_layers = []
    for i, layer in enumerate(mlayers):
        with torch.no_grad():
            p = F.softmax(layer.mlp.gate(routed[i][0]), dim=-1)
        shares = lambda mask: F.one_hot(p[mask].argmax(-1), experts).float().mean(0)  # noqa: E731
        term = lambda mask: float((shares(mask) * p[mask].mean(0)).sum() * experts)  # noqa: E731
        everything = torch.ones_like(is_real)
        padded_layers.append({
            "layer": i + 1,
            "load_real_tokens": [float(v) for v in shares(is_real)], "load_padding": [float(v) for v in shares(~is_real)],
            "load_all_positions": [float(v) for v in shares(everything)],
            "balance_term_real_tokens": term(is_real), "balance_term_all_positions": term(everything),
        })
    padding = {"conversations": PADDED_CHATS, "tokens_each": PADDED_TOKENS, "padding_share": float((~is_real).float().mean()), "layers": padded_layers}

    # Training mode on a few conversations: the balance loss, and the gradient that reaches a router.
    moe.train()
    small_ids, small_labels = chat_ids[:GRADIENT_CHATS, :GRADIENT_TOKENS], chat_labels[:GRADIENT_CHATS, :GRADIENT_TOKENS]
    out = moe(small_ids, labels=small_labels)
    router = mlayers[0].mlp.gate.weight
    from_task = torch.autograd.grad(out.loss, router, retain_graph=True)[0].norm().item()
    from_balance = torch.autograd.grad(out.aux_loss, router)[0].norm().item()
    training = {
        "conversations": GRADIENT_CHATS, "tokens_each": GRADIENT_TOKENS,
        "balance_loss": out.aux_loss.item(), "task_loss": out.loss.item(),
        "balance_loss_if_even": len(mlayers) * mcfg.router_aux_loss_coef,
        "balance_loss_if_one_expert": len(mlayers) * mcfg.router_aux_loss_coef * experts,
        "router_gradient_from_task_loss": from_task, "router_gradient_from_balance_loss": from_balance,
    }
    # One batch says little about many steps. The same two gradients for every batch of this size in the
    # sample: how their sizes compare from batch to batch, whether each keeps its direction, and how the
    # two compare once they are averaged over the batches.
    task_gradients, balance_gradients = [], []
    for start in range(0, CHATS - GRADIENT_CHATS + 1, GRADIENT_CHATS):
        out = moe(chat_ids[start:start + GRADIENT_CHATS, :GRADIENT_TOKENS], labels=chat_labels[start:start + GRADIENT_CHATS, :GRADIENT_TOKENS])
        task_gradients.append(torch.autograd.grad(out.loss, router, retain_graph=True)[0].flatten())
        balance_gradients.append(torch.autograd.grad(out.aux_loss, router)[0].flatten())

    def between_batches(gradients):
        cosines = [F.cosine_similarity(a, b, dim=0).item() for i, a in enumerate(gradients) for b in gradients[i + 1:]]
        return {"mean": sum(cosines) / len(cosines), "lowest": min(cosines), "highest": max(cosines)}
    ratios = [(a.norm() / b.norm()).item() for a, b in zip(task_gradients, balance_gradients)]
    training["over_batches"] = {
        "batches": len(ratios), "ratio_lowest": min(ratios), "ratio_highest": max(ratios),
        "ratio_of_the_averaged_gradients": (torch.stack(task_gradients).mean(0).norm() / torch.stack(balance_gradients).mean(0).norm()).item(),
        "cosine_between_batches_task": between_batches(task_gradients), "cosine_between_batches_balance": between_batches(balance_gradients),
    }
    moe.eval()

    # One short conversation, token by token, for the routing figure.
    text = tok.apply_chat_template(ROUTE_EXAMPLE["conversation"], tokenize=False, add_generation_prompt=False)
    ex = torch.tensor([tok(text).input_ids])
    hooks = [layer.mlp.register_forward_hook(lambda m, a, out, i=i: routed.__setitem__(i, (a[0].detach(), out.detach()))) for i, layer in enumerate(mlayers)]
    with torch.no_grad():
        moe(ex)
    for h in hooks:
        h.remove()
    example_routes = []
    for i, layer in enumerate(mlayers):
        with torch.no_grad():
            p = F.softmax(layer.mlp.gate(routed[i][0]), dim=-1)[0]
        example_routes.append({"expert": p.argmax(-1).tolist(), "probability": [round(float(v), 3) for v in p.max(-1).values]})
    example = {"gloss": ROUTE_EXAMPLE["gloss"], "tokens": [piece(t) for t in ex[0].tolist()], "blocks": example_routes}

    moe_result = {
        "conversations": CHATS, "tokens_each": CHAT_TOKENS, "real_tokens": int(real.sum()), "graded_tokens": int((chat_labels[:, 1:] != -100).sum()),
        "sizes": sizes, "dense_loss": plain_loss, "loss": base_loss, "paired": paired, "unweighted_output_max_error": unweighted_error,
        "routing": route_layers, "same_token_test": coverage, "overrides": overrides, "padding": padding, "training": training, "example": example,
    }

    result = {"shape": shape, "dense": dense_result, "moe": moe_result}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    print("shape", shape)
    print("recompute error", recompute_error, "positions", seen)
    for g in gate_layers:
        print("gate", g["layer"], *(round(g[k], 3) for k in ("gate_below_zero", "gate_activation_mean", "negative_share", "second_reading_below_zero",
              "energy_at_positive_first_reading", "median_share_on_a_unit_s_weaker_sign", "top_tenth_share", "hidden_rms", "gate_up_correlation")))
    for m in memory_layers:
        print("memory", m["layer"], *(round(m[k], 4) for k in ("next_is_top_promoted", "next_in_promoted", "shuffled_next_is_top_promoted", "shuffled_next_in_promoted",
              "either_sign_next_is_top_promoted", "either_sign_next_in_promoted", "either_sign_shuffled_next_is_top_promoted", "either_sign_shuffled_next_in_promoted",
              "largest_activations_that_are_negative")))
    print("byte units", byte_units, byte_units_firing_on_bytes)
    for u in units:
        print("unit", u["unit"], u["chosen"], u["hits"], "promotes", [p["piece"] for p in u["promotes"]][:6])
        for s in u["strongest"][:3]:
            print("     ", round(s["activation"], 2), "".join(s["before"])[-24:], "|", s["at"], "->", s["next"])
    print("sizes", sizes)
    print("paired", paired)
    print("loss dense", plain_loss, "moe", base_loss, "unweighted error", unweighted_error, "graded tokens", moe_result["graded_tokens"])
    for r in route_layers:
        print("route", r["layer"], [round(v, 2) for v in r["load"]], round(r["top_probability_mean"], 2), round(r["entropy_bits"], 2),
              round(r["balance_term"], 3), round(r["same_token_same_expert"], 3), round(r["same_token_same_expert_if_shuffled"], 3), round(r["largest_load_among_those_tokens"], 3))
    for r in (route_layers[0], route_layers[-1]):
        for e, fav in enumerate(r["most_routed_tokens"]):
            print("  block", r["layer"], "expert", e + 1, [(f["piece"], f["times"], round(f["share_of_that_token"], 2)) for f in fav])
    print("overrides", {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in overrides.items()})
    print("same-token test", coverage)
    print("padding", padding["padding_share"])
    for r in padded_layers:
        print("  padded", r["layer"], *([round(v, 2) for v in r[k]] for k in ("load_real_tokens", "load_padding", "load_all_positions")),
              round(r["balance_term_real_tokens"], 3), round(r["balance_term_all_positions"], 3))
    for r in (route_layers[0], route_layers[-1]):
        print("  tracked", r["layer"], [(t["piece"], t["expert"], round(t["share"], 2)) for t in r["tracked_tokens"]])
    print("training", training)
    print("example", example["tokens"], [b["expert"] for b in example["blocks"]][:2])


if __name__ == "__main__":
    main()
