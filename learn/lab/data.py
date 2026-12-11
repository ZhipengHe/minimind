"""Lesson 2 experiment: what one training example is, and which positions carry loss.

Run from the repository root:

    uv run --python .venv python learn/lab/data.py

Needs dataset/pretrain_t2t_mini.jsonl, dataset/sft_t2t_mini.jsonl and the released
pretrain weights in out/pretrain_768.pth. Writes learn/public/results/data.json.

The examples are built by the repository's own PretrainDataset and SFTDataset, with the
maximum lengths the trainers use by default (340 for pretraining, 768 for fine-tuning).
"""
import json
import math
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from dataset.lm_dataset import PretrainDataset, SFTDataset, post_processing_chat, pre_processing_chat  # noqa: E402
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

OUT = REPO / "learn" / "public" / "results" / "data.json"
SCRATCH = REPO / "out" / "data"
SAMPLE = 4000
PRETRAIN_LEN = 340
SFT_LEN = 768
SEED = 0


def reservoir(path, k, seed):
    """A uniform random sample of k lines from a file too large to hold in memory."""
    rng = random.Random(seed)
    kept, total = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            total += 1
            if len(kept) < k:
                kept.append(line)
            else:
                j = rng.randrange(total)
                if j < k:
                    kept[j] = line
    return kept, total


def histogram(values, width, top):
    """Bin k holds lengths from k * width + 1 to (k + 1) * width, so a maximum length
    on a bin edge separates exactly the examples it keeps whole from those it cuts."""
    bins = [0] * (top // width + 1)
    for v in values:
        bins[min((v - 1) // width, len(bins) - 1)] += 1
    return {"width": width, "top": top, "counts": bins}


def percentile(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def pieces(tok, ids):
    return [tok.decode([i]) for i in ids]


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    pad = tok.pad_token_id

    # ---- pretraining data -------------------------------------------------------------
    lines, pretrain_total = reservoir(REPO / "dataset" / "pretrain_t2t_mini.jsonl", SAMPLE, SEED)
    pre_path = SCRATCH / "pretrain_sample.jsonl"
    pre_path.write_text("".join(lines), encoding="utf-8")
    texts = [json.loads(line)["text"] for line in lines]
    raw_len = [len(tok(t, add_special_tokens=False).input_ids) + 2 for t in texts]  # + BOS and EOS
    pre = PretrainDataset(str(pre_path), tok, max_length=PRETRAIN_LEN)
    pad_share = []
    for i in range(len(pre)):
        ids, labels = pre[i]
        pad_share.append((ids == pad).float().mean().item())
        assert ((labels == -100) == (ids == pad)).all()  # in pretraining, only padding is ignored
    pretrain = {
        "file_lines": pretrain_total,
        "sample": len(texts),
        "max_length": PRETRAIN_LEN,
        "length_median": percentile(raw_len, 0.5),
        "length_p90": percentile(raw_len, 0.9),
        "length_max": max(raw_len),
        "truncated_share": sum(n > PRETRAIN_LEN for n in raw_len) / len(raw_len),
        # Tokens beyond the maximum length are never seen by the model at all.
        "tokens_lost_share": sum(max(0, n - PRETRAIN_LEN) for n in raw_len) / sum(raw_len),
        "padding_share": sum(pad_share) / len(pad_share),
        "histogram": histogram(raw_len, 20, 800),
    }

    # One short example, exactly as the trainer receives it.
    short = min(range(len(texts)), key=lambda i: abs(raw_len[i] - 28))
    ids, labels = pre[short]
    keep = raw_len[short] + 4  # the real tokens and the first few padding positions
    pretrain["example"] = {
        "text": texts[short],
        "length": raw_len[short],
        # Counts over the whole example; only its start is stored below.
        "graded_positions": int((labels[1:] != -100).sum()),
        "padding_positions": int((labels[1:] == -100).sum()),
        "tokens": [{"id": int(i), "piece": tok.decode([int(i)]), "label": int(l)}
                   for i, l in zip(ids[:keep], labels[:keep])],
    }

    # ---- fine-tuning data -------------------------------------------------------------
    lines, sft_total = reservoir(REPO / "dataset" / "sft_t2t_mini.jsonl", SAMPLE, SEED)
    sft_path = SCRATCH / "sft_sample.jsonl"
    sft_path.write_text("".join(lines), encoding="utf-8")
    convs = [json.loads(line)["conversations"] for line in lines]
    random.seed(SEED)  # SFTDataset adds a system prompt and drops empty think blocks at random
    sft = SFTDataset(str(sft_path), tok, max_length=SFT_LEN)
    real, supervised, truncated, raw_sft, unedited_len = [], [], 0, [], []
    for i in range(len(sft)):
        unedited_len.append(len(tok(sft.create_chat_prompt(convs[i])).input_ids))
        # The same four steps as SFTDataset.__getitem__, kept apart so that the length
        # before truncation can be recorded.
        prompt = post_processing_chat(sft.create_chat_prompt(pre_processing_chat(sft.samples[i]["conversations"])))
        full_ids = tok(prompt).input_ids
        raw_sft.append(len(full_ids))
        truncated += len(full_ids) > SFT_LEN
        kept = full_ids[:SFT_LEN]
        labels = sft.generate_labels(kept + [pad] * (SFT_LEN - len(kept)))
        real.append(len(kept))
        supervised.append(sum(l != -100 for l in labels))
    fine_tuning = {
        "file_lines": sft_total,
        "sample": len(convs),
        "max_length": SFT_LEN,
        "length_median": percentile(raw_sft, 0.5),
        "length_p90": percentile(raw_sft, 0.9),
        "truncated_share": truncated / len(convs),
        "padding_share": 1 - sum(real) / (len(real) * SFT_LEN),
        "supervised_share_of_positions": sum(supervised) / (len(supervised) * SFT_LEN),
        "supervised_share_of_real_tokens": sum(supervised) / sum(real),
        "with_tools_share": sum(any(m.get("tools") for m in c) for c in convs) / len(convs),
        "with_reasoning_share": sum(any(m.get("reasoning_content") for m in c) for c in convs) / len(convs),
        "multi_turn_share": sum(sum(m["role"] == "assistant" for m in c) > 1 for c in convs) / len(convs),
        "histogram": histogram(raw_sft, 32, 1600),
    }

    # One short conversation with its labels, for the page's mask view: the shortest one
    # with two assistant turns and no tool or reasoning fields.
    def is_plain(c):
        return (sum(m["role"] == "assistant" for m in c) == 2
                and not any(m.get("tools") or m.get("reasoning_content") or m.get("tool_calls") for m in c))
    plain = [i for i, c in enumerate(convs) if is_plain(c)]
    pick = min(plain, key=lambda i: unedited_len[i])
    random.seed(SEED + 1)
    ids, labels = sft[pick]
    n = int((ids != pad).sum()) + 3
    fine_tuning["example"] = {
        "conversation": convs[pick],
        "tokens": [{"id": int(i), "piece": tok.decode([int(i)]), "label": int(l)}
                   for i, l in zip(ids[:n], labels[:n])],
    }

    # ---- the shift, checked on the released pretrained model -----------------------------
    model = MiniMindForCausalLM(MiniMindConfig())
    state = torch.load(REPO / "out" / "pretrain_768.pth", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
    model.eval()
    batch = [pre[i] for i in range(16)]
    ids = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    with torch.no_grad():
        out = model(ids, labels=labels)
        logits = out.logits
    v = logits.size(-1)
    by_hand = F.cross_entropy(logits[:, :-1].reshape(-1, v), labels[:, 1:].reshape(-1), ignore_index=-100)
    no_shift = F.cross_entropy(logits.reshape(-1, v), labels.reshape(-1), ignore_index=-100)
    with_padding = F.cross_entropy(logits[:, :-1].reshape(-1, v), ids[:, 1:].reshape(-1))
    targets = labels[:, 1:]
    real = targets != -100
    counted = int(real.sum())
    per_position = F.cross_entropy(logits[:, :-1].reshape(-1, v), targets.reshape(-1), ignore_index=-100,
                                   reduction="none").view_as(targets)
    total_nats = per_position.sum().item()

    # A wrong target chosen with no reference to the text: a uniformly random token.
    random_targets = torch.randint(0, v, targets.shape, generator=torch.Generator().manual_seed(SEED))
    random_target = F.cross_entropy(logits[:, :-1][real], random_targets[real])
    # How concentrated the model's predictions are, as the entropy of each one.
    log_p = F.log_softmax(logits[:, :-1][real], dim=-1)
    entropy = -(log_p.exp() * log_p).sum(-1).mean()
    # The padding targets on their own: what the model says when asked to predict padding.
    padding_only = F.cross_entropy(logits[:, :-1][~real], ids[:, 1:][~real])

    # The bytes of the text the model was actually graded on. A ByteLevel token is spelled
    # with one character per byte, so its length is its byte count; markers have no bytes.
    n_bytes = 0
    for row in ids:
        text_ids = [int(i) for i in row if int(i) not in (pad, tok.bos_token_id, tok.eos_token_id)]
        n_bytes += sum(len(t) for t in tok.convert_ids_to_tokens(text_ids))

    # The end marker is appended whether or not the text was cut. Compare what it costs.
    cut = torch.tensor([raw_len[i] > PRETRAIN_LEN for i in range(16)])
    is_end = targets == tok.eos_token_id
    end_loss = lambda rows: per_position[rows][is_end[rows]].mean().item()  # noqa: E731

    # What training on that label teaches. On the cut rows among the first 400 sampled lines, the
    # cost at the last place of the window of the end marker (the label) and of the token the text
    # really continues with: for the released weights and, when the pretraining run of lesson 7 has
    # been made on this machine with this dataset code, for the weights it produced.
    cut_rows = [i for i in range(400) if raw_len[i] > PRETRAIN_LEN]
    cut_ids = torch.stack([pre[i][0] for i in cut_rows])
    continues_with = torch.tensor([tok(texts[i], add_special_tokens=False).input_ids[PRETRAIN_LEN - 2] for i in cut_rows])
    assert (cut_ids[:, -1] == tok.eos_token_id).all()

    def at_the_limit(weights):
        if not weights.exists():
            return None
        net = MiniMindForCausalLM(MiniMindConfig())
        net.load_state_dict({k: v.float() for k, v in torch.load(weights, map_location="cpu", weights_only=True).items()}, strict=False)
        net.eval()
        with torch.no_grad():
            last = torch.cat([net(rows).logits[:, -2] for rows in cut_ids.split(16)])
        end = F.cross_entropy(last, cut_ids[:, -1], reduction="none")
        true = F.cross_entropy(last, continues_with, reduction="none")
        return {"end_marker_loss": round(end.mean().item(), 2), "next_token_of_the_text_loss": round(true.mean().item(), 2),
                "rows_where_the_end_marker_is_the_top_prediction": int((last.argmax(-1) == tok.eos_token_id).sum())}

    label_after_a_cut = {
        "lines": 400,
        "rows_cut": len(cut_rows),
        "released_weights": at_the_limit(REPO / "out" / "pretrain_768.pth"),
        "weights_pretrained_on_this_machine": at_the_limit(REPO / "out" / "local_pretrain_768.pth"),
    }

    shift = {
        "label_after_a_cut": label_after_a_cut,
        "examples": 16,
        "examples_truncated": int(cut.sum()),
        "model_loss": round(out.loss.item(), 4),
        "by_hand_loss": round(by_hand.item(), 4),
        "no_shift_loss": round(no_shift.item(), 4),
        "random_target_loss": round(random_target.item(), 4),
        "padding_counted_loss": round(with_padding.item(), 4),
        "padding_only_loss": round(padding_only.item(), 4),
        "per_example_mean_loss": round((per_position.sum(1) / real.sum(1)).mean().item(), 4),
        "prediction_entropy": round(entropy.item(), 4),
        "end_marker_loss": {"after_a_cut": round(end_loss(cut), 2), "at_a_real_ending": round(end_loss(~cut), 2)},
        "positions_total": int(targets.numel()),
        "positions_counted": counted,
        "perplexity": round(math.exp(out.loss.item()), 2),
        "text_bytes": n_bytes,
        "bits_per_byte": round(total_nats / (n_bytes * math.log(2)), 3),
        "uniform_loss": round(math.log(v), 4),
    }

    result = {"pretraining": pretrain, "fine_tuning": fine_tuning, "shift": shift}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"pretraining: median {pretrain['length_median']} tokens, {pretrain['truncated_share']:.1%} truncated at "
          f"{PRETRAIN_LEN}, {pretrain['padding_share']:.1%} of positions are padding")
    print(f"fine-tuning: median {fine_tuning['length_median']} tokens, {fine_tuning['truncated_share']:.1%} truncated at "
          f"{SFT_LEN}, {fine_tuning['padding_share']:.1%} padding, "
          f"{fine_tuning['supervised_share_of_real_tokens']:.1%} of real tokens carry loss")
    print(f"loss on 16 examples: model {shift['model_loss']}, by hand {shift['by_hand_loss']}, "
          f"without the shift {shift['no_shift_loss']}, counting padding {shift['padding_counted_loss']}")
    print({k: v for k, v in shift.items()})
    print(label_after_a_cut)
    print(f"pretraining tokens lost to truncation: {pretrain['tokens_lost_share']:.1%}")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
