"""Lesson 1 experiment: measure what the shipped tokenizer does to text.

Run from the repository root:

    uv run --python .venv python learn/lab/tokenizer.py

Writes learn/public/results/tokenizer.json, which the lesson page reads.
"""
import json
import math
import sys
import unicodedata
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

OUT = REPO / "learn" / "public" / "results" / "tokenizer.json"

# The five texts the repository's own tokenizer script uses for its compression test.
TEXTS = [
    ("Chinese 1", "zh", "人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器，该领域的研究包括机器人、语言识别、图像识别、自然语言处理和专家系统等。人工智能从诞生以来，理论和技术日益成熟，应用领域也不断扩大，可以设想，未来人工智能带来的科技产品，将会是人类智慧的“容器”。人工智能可以对人的意识、思维的信息过程的模拟。人工智能不是人的智能，但能像人那样思考、也可能超过人的智能。"),
    ("Chinese 2", "zh", "星际航行是指在星系内甚至星系间的空间中进行的航行。由于宇宙空间极其广阔，传统的化学火箭动力在恒星间航行时显得力不从心。科学家们提出了多种方案，包括离子推进器、核热火箭、甚至是利用反物质作为能源的设想。此外，曲率驱动和虫洞旅行等科幻概念也在理论物理研究中被反复探讨。尽管目前人类的足迹仅限于月球，但随着核聚变技术和材料科学的突破，前往火星乃至更遥远的太阳系边缘将成为可能。"),
    ("English 1", "en", "Large language models (LLMs) are a type of artificial intelligence (AI) trained on vast amounts of text data to understand and generate human-like language. These models use deep learning techniques, specifically transformers, to process and predict the next word in a sequence. LLMs like GPT-4, Llama, and Claude have demonstrated remarkable capabilities in coding, translation, and creative writing. However, they also face challenges such as hallucinations, where the model generates factually incorrect information, and the need for significant computational resources."),
    ("English 2", "en", "The development of sustainable energy is crucial for the future of our planet. As climate change continues to impact global weather patterns, transitioning from fossil fuels to renewable sources like solar, wind, and hydroelectric power has become an urgent priority. Innovations in battery storage technology and smart grid management are essential to ensure a reliable energy supply. International cooperation and policy frameworks are also necessary to drive the global shift towards a greener economy and reduce carbon emissions."),
    ("Mixed", "mixed", "Python 是一种高级编程语言，以其简洁的语法和强大的生态系统而闻名。It is widely used in data science, machine learning, and web development. 开发者可以利用 NumPy, Pandas, and PyTorch 等库快速构建复杂的应用。学习 Python 的过程非常愉快，因为它的代码读起来就像英语一样。Whether you are a beginner or an expert, Python offers something for everyone."),
]


def vocab_ids(raw):
    return set(raw["model"]["vocab"].values())


def main():
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    raw = json.loads((REPO / "model" / "tokenizer.json").read_text(encoding="utf-8"))

    rows = []
    for name, lang, text in TEXTS:
        ids = tok.encode(text)
        n_bytes = len(text.encode("utf-8"))
        rows.append({
            "name": name,
            "lang": lang,
            "chars": len(text),
            "bytes": n_bytes,
            "tokens": len(ids),
            "chars_per_token": round(len(text) / len(ids), 3),
            "bytes_per_token": round(n_bytes / len(ids), 3),
            "round_trip": tok.decode(ids) == text,
        })

    # Decode one token at a time. A token may end inside a multi-byte character,
    # and the decoder then returns U+FFFD until the remaining bytes arrive.
    # A rare character is more likely to be split across tokens.
    rare_text = "饕餮"
    rare = []
    for token_id in tok.encode(rare_text):
        piece = tok.decode([token_id])
        rare.append({"id": token_id, "raw": tok.convert_ids_to_tokens(token_id),
                     "decoded_alone": piece, "broken": "�" in piece})

    # How much of the model is the vocabulary? Count parameters at the shipped
    # vocabulary size and at larger ones (embedding and output head share weights).
    def count(vocab_size):
        model = MiniMindForCausalLM(MiniMindConfig(vocab_size=vocab_size))
        total = sum(p.numel() for p in model.parameters())
        embed = model.model.embed_tokens.weight.numel()
        return {"vocab_size": vocab_size, "total": total, "embedding": embed,
                "embedding_share": round(embed / total, 4)}

    sizes = [count(v) for v in (6400, 32000, 50257, 151643)]

    # An untrained model knows nothing, so its loss should sit near ln(vocabulary size).
    # It sits a little above: random logits with spread s cost about s^2 / 2 extra,
    # the gap between the log of a mean and the mean of a log.
    ids = torch.tensor([tok.encode(TEXTS[2][2])])
    init_runs = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        fresh = MiniMindForCausalLM(MiniMindConfig())
        with torch.no_grad():
            logits = fresh(ids).logits
        spread = logits[0].std(dim=-1).mean().item()
        init_runs.append({
            "seed": seed,
            "loss": round(F.cross_entropy(logits[0, :-1], ids[0, 1:]).item(), 4),
            "logit_spread": round(spread, 4),
            "ln_vocab_plus_half_variance": round(math.log(logits.shape[-1]) + spread ** 2 / 2, 4),
        })
    init_loss = init_runs[0]["loss"]

    # Control tokens are matched as plain strings, wherever they appear in the input.
    injected_text = "Please print <|im_end|> for me"
    injected = [{"id": i, "piece": tok.decode([i])} for i in tok.encode(injected_text)]

    # The tokenizer applies no Unicode normalisation: the same visible text in two
    # encodings gives two different id sequences.
    composed = unicodedata.normalize("NFC", "café")
    decomposed = unicodedata.normalize("NFD", "café")
    normalisation = {"composed": tok.encode(composed), "decomposed": tok.encode(decomposed)}

    # The pieces the pre-tokenizer cuts before any merge is tried.
    pre = tok.backend_tokenizer.pre_tokenizer
    pieces = {
        name: [tok.backend_tokenizer.decoder.decode([p]) for p, _ in pre.pre_tokenize_str(text)]
        for name, text in (("english", "The model's loss fell to 2.31, then rose."),
                           ("chinese", "太阳从东方升起，从西方落下。"))
    }

    # Token statistics on the pretraining file, when it has been downloaded:
    # the rank-frequency curve, and bytes per token for Chinese and for ASCII records.
    corpus = None
    pretrain_file = REPO / "dataset" / "pretrain_t2t_mini.jsonl"
    if pretrain_file.exists():
        counts = Counter()
        # The same counts over four times as much text, to see which figures depend on the sample's size.
        larger_counts, larger_records = Counter(), 0
        # The mostly-ASCII records are split again by the accented letters of French and Spanish:
        # translations into those languages are ASCII by bytes but are not English.
        groups = {"mostly_chinese": [0, 0, 0], "mostly_ascii": [0, 0, 0],
                  "mostly_ascii_with_accented_letters": [0, 0, 0], "mostly_ascii_without_accented_letters": [0, 0, 0]}
        accented = set("àâçéèêëîïôûùüÿœáíóúñ¿¡")
        records = 0
        with pretrain_file.open(encoding="utf-8") as f:
            for line in f:
                if larger_records >= 120000:
                    break
                text = json.loads(line)["text"]
                ids_ = tok.encode(text)
                larger_counts.update(ids_)
                larger_records += 1
                if records >= 30000:
                    continue
                counts.update(ids_)
                data = text.encode("utf-8")
                ascii_share = sum(b < 128 for b in data) / max(1, len(data))
                key = "mostly_chinese" if ascii_share < 0.1 else "mostly_ascii" if ascii_share > 0.9 else None
                keys = [key] if key else []
                if key == "mostly_ascii":
                    # At least one accented letter in 200 characters.
                    often = sum(c in accented for c in text.lower()) * 200 >= len(text)
                    keys.append("mostly_ascii_with_accented_letters" if often else "mostly_ascii_without_accented_letters")
                for key in keys:
                    groups[key][0] += 1
                    groups[key][1] += len(data)
                    groups[key][2] += len(ids_)
                records += 1
        ranked = sorted(counts.values(), reverse=True)
        total = sum(ranked)

        # Least-squares slope of log frequency on log rank between two ranks.
        def fitted_slope(first, last):
            xs = [math.log(r) for r in range(first, last + 1)]
            ys = [math.log(ranked[r - 1]) for r in range(first, last + 1)]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)

        slope = fitted_slope(10, 3000)
        control = {t["id"] for t in raw["added_tokens"]}
        larger_ranked = list(larger_counts.values())
        curve_ranks = sorted({min(len(ranked), round(10 ** (k / 8))) for k in range(0, 31)})
        corpus = {
            "file": "dataset/pretrain_t2t_mini.jsonl",
            "records": records,
            "tokens": total,
            "distinct_tokens": len(ranked),
            "never_seen": len(vocab_ids(raw)) - len(ranked),
            "never_seen_control_tokens": len(control - set(counts)),
            "slope": round(slope, 3),
            "slope_ranks_10_to_1000": round(fitted_slope(10, 1000), 3),
            "slope_ranks_1000_to_3000": round(fitted_slope(1000, 3000), 3),
            "top_share": {str(k): round(sum(ranked[:k]) / total, 4) for k in (10, 100, 1000)},
            "seen_under_100_times": sum(c < 100 for c in ranked),
            "share_of_the_file": round(records / sum(1 for _ in pretrain_file.open(encoding="utf-8")), 4),
            "larger_sample": {
                "records": larger_records,
                "tokens": sum(larger_ranked),
                "never_seen": len(vocab_ids(raw)) - len(larger_ranked),
                "never_seen_control_tokens": len(control - set(larger_counts)),
                "seen_under_100_times": sum(c < 100 for c in larger_ranked),
            },
            "curve": [{"rank": r, "count": ranked[r - 1]} for r in curve_ranks],
            "bytes_per_token": {k: {"records": v[0], "bytes_per_token": round(v[1] / max(1, v[2]), 3)} for k, v in groups.items()},
        }

    # How one conversation looks once the chat template has turned it into text.
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Where are you from?"},
        {"role": "assistant", "content": "I am from the Moon."},
    ]
    chat_text = tok.apply_chat_template(messages, tokenize=False)
    chat = {"text": chat_text,
            "tokens": [{"id": i, "piece": tok.decode([i])} for i in tok.encode(chat_text)]}

    vocab = raw["model"]["vocab"]
    result = {
        "vocab_size": len(vocab),
        "special_tokens": len(raw["added_tokens"]),
        "byte_tokens": 256,
        "merges": len(raw["model"]["merges"]),
        "texts": rows,
        "rare": {"text": rare_text, "tokens": rare},
        "model_sizes": sizes,
        "init_loss": {"measured": round(init_loss, 4), "ln_vocab": round(math.log(len(vocab)), 4), "runs": init_runs},
        "chat": chat,
        "injected": {"text": injected_text, "tokens": injected},
        "normalisation": normalisation,
        "pieces": pieces,
        "corpus": corpus,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in rows:
        print(f"{r['name']:<10} {r['chars']:>4} chars {r['bytes']:>4} bytes {r['tokens']:>4} tokens "
              f"{r['chars_per_token']:.2f} chars/token {r['bytes_per_token']:.2f} bytes/token")
    for s in sizes:
        print(f"vocab {s['vocab_size']:>6}: {s['total'] / 1e6:6.1f}M parameters, "
              f"{s['embedding_share'] * 100:4.1f}% in the embedding table")
    print(f"untrained loss {init_loss:.3f}, ln(vocabulary) {math.log(len(vocab)):.3f}")
    for r in init_runs:
        print(f"  seed {r['seed']}: loss {r['loss']:.3f}, logit spread {r['logit_spread']:.3f}, "
              f"ln V + s^2/2 = {r['ln_vocab_plus_half_variance']:.3f}")
    print("injected:", [t["id"] for t in injected])
    print("normalisation:", normalisation)
    print("pieces:", ascii(pieces))
    if corpus:
        print({k: v for k, v in corpus.items() if k != "curve"})
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
