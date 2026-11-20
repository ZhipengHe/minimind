"""Lesson 1 experiment: measure what the shipped tokenizer does to text.

Run from the repository root:

    uv run --python .venv python learn/lab/tokenizer.py

Writes learn/public/results/tokenizer.json, which the lesson page reads.
"""
import json
import math
import sys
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
    stream_text = "你好，世界"
    stream = []
    for token_id in tok.encode(stream_text):
        piece = tok.decode([token_id])
        stream.append({"id": token_id, "raw": tok.convert_ids_to_tokens(token_id),
                       "decoded_alone": piece, "broken": "�" in piece})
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
    torch.manual_seed(0)
    fresh = MiniMindForCausalLM(MiniMindConfig())
    ids = torch.tensor([tok.encode(TEXTS[2][2])])
    with torch.no_grad():
        logits = fresh(ids).logits
    init_loss = F.cross_entropy(logits[0, :-1], ids[0, 1:]).item()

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
        "stream": {"text": stream_text, "tokens": stream},
        "rare": {"text": rare_text, "tokens": rare},
        "model_sizes": sizes,
        "init_loss": {"measured": round(init_loss, 4), "ln_vocab": round(math.log(len(vocab)), 4)},
        "chat": chat,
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
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
