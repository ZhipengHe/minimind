"""Lesson 8: what fine-tuning on conversations changes in a pretrained model.

Reads the fine-tuning run made on this machine with the repository's own trainer (started from
this machine's pretraining run) and measures, for the weights it began from and for every
snapshot it saved:

- the loss on conversations the run had not reached yet, split by the kind of token graded;
- the loss on text that fine-tuning never grades (the user's turns) and on pretraining text;
- what the model writes when asked a question, with and without the chat template;
- how far the weights have moved, against the most the learning rates allow.

Run from the repository root, after (or during) the fine-tuning run:

    uv run --python .venv python learn/lab/run_trainer.py local_sft --keep 500,1000,2000,4000,8000,16000,32000 -- train_full_sft.py --epochs 1 --save_weight local_sft --from_weight local_pretrain --save_interval 500
    uv run --python .venv python learn/lab/fine_tuning.py
"""
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8")

import datasets  # noqa: E402,F401  (imported before torch, as the trainers do on Windows)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from dataset.lm_dataset import PretrainDataset, SFTDataset, post_processing_chat  # noqa: E402
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

RUN = REPO / "out" / "runs" / "local_sft"
OUT = REPO / "learn" / "public" / "results" / "fine_tuning.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAINER = (REPO / "trainer" / "train_full_sft.py").read_text(encoding="utf-8")
PRETRAINER = (REPO / "trainer" / "train_pretrain.py").read_text(encoding="utf-8")
DATASET = (REPO / "dataset" / "lm_dataset.py").read_text(encoding="utf-8")
LOG_LINE = re.compile(r"Epoch:\[\d+/\d+\]\((\d+)/(\d+)\), loss: ([\d.]+), .*?lr: ([\d.]+)")

LATE_FROM = 50000           # conversations used after this step: unseen by every snapshot up to it
LATE_BATCHES = 64           # 1,024 conversations
PRETRAIN_TEXTS = 512        # pretraining texts, to see whether fine-tuning costs anything there
OVERLAP_SAMPLE = 200        # conversations whose question is searched for in the pretraining file
OVERLAP_CONTROL = 100       # pieces of the pretraining file itself, which the same search must find
OVERLAP_CHARACTERS = 60
ORDER_CHECK_LINES = 20      # lines of the trainer's log that one snapshot is compared with
EMPTY_THINK = "<think>\n\n</think>\n\n"
QUESTIONS = [
    ("中国的首都是哪里？", "What is the capital of China?"),
    ("写一首关于春天的诗。", "Write a poem about spring."),
    ("What is the capital of France?", None),
    ("How do plants make their food?", None),
]
NEW_TOKENS = 64


def default(source, name, kind=float):
    """A default of a trainer's command line, read from its source."""
    return kind(re.search(rf"--{name}\"?'?, (?:type=\w+, )?default=([\w.\-]+)", source).group(1))


def schedule(step, total, lr):
    """The trainers' learning rate at a step (trainer/trainer_utils.py: get_lr)."""
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / total)))


def main(quick=False):
    """With quick, a small part of everything is measured and written beside the data, to test the script."""
    global LATE_BATCHES, PRETRAIN_TEXTS, OUT
    if quick:
        LATE_BATCHES, PRETRAIN_TEXTS, OUT = 2, 32, REPO / "out" / "data" / "fine_tuning_quick.json"
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    batch_size, accumulation = default(TRAINER, "batch_size", int), default(TRAINER, "accumulation_steps", int)
    base_lr, max_len, seed = default(TRAINER, "learning_rate"), default(TRAINER, "max_seq_len", int), default(TRAINER, "seed", int)
    ds = SFTDataset(str(REPO / "dataset" / "sft_t2t_mini.jsonl"), tok, max_length=max_len)
    torch.manual_seed(seed)  # the trainer calls setup_seed(seed + epoch) right before it shuffles
    order = torch.randperm(len(ds)).tolist()
    steps = math.ceil(len(ds) / batch_size)
    command = (RUN / "command.txt").read_text(encoding="utf-8").strip()
    start_name = re.search(r"--from_weight (\S+)", command).group(1)
    record = json.loads((RUN / "run.json").read_text(encoding="utf-8")) if (RUN / "run.json").exists() else {}
    finished = record.get("exit_code") == 0
    kept = sorted(int(p.stem.split("_")[1]) for p in RUN.glob("step_*.pth"))  # read from disk: the run may still be going
    if quick:
        kept = [kept[0], kept[-1]]
    # Pretraining cut every text to its window and closed it with an end marker, so a long text has
    # its end marker at the window's last index, and no pretraining token ever stood past that index.
    # Fine-tuning reads a longer window. Losses are therefore also given apart for positions before
    # that index, which pretraining covered with ordinary text, and from it on.
    pre_window = default(PRETRAINER, "max_seq_len", int)
    edge = pre_window - 1
    # A run that was stopped and continued from a save logs the steps between the save and the stop
    # twice. The later line is the pass that the final weights come from, so it is the one kept.
    by_step, logged_twice = {}, []
    for a, b, c, d in LOG_LINE.findall((RUN / "train.log").read_text(encoding="utf-8", errors="replace")):
        if int(a) in by_step:
            logged_twice.append({"step": int(a), "loss_before_the_stop": by_step[int(a)][1], "loss_after_the_restart": float(c)})
        by_step[int(a)] = (int(a), float(c), float(d))
    log = [by_step[s] for s in sorted(by_step)]

    def batch_ids(step):
        return order[(step - 1) * batch_size: step * batch_size]

    def load(path):
        model = MiniMindForCausalLM(MiniMindConfig())
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in state.items()})
        return model.eval().to(DEVICE)

    mean = lambda v: sum(v) / len(v)  # noqa: E731
    stderr = lambda v: (sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1) / len(v)) ** 0.5  # noqa: E731

    # ---- conversations, rendered the same way for every snapshot ---------------------------
    # The trainer adds a system prompt to one conversation in five and removes an empty thinking
    # block from four in five, at random. Here both choices are fixed, so that every set of
    # weights is scored on identical tokens: no system prompt is added, and the empty thinking
    # block is removed unless a measurement asks for it.
    def render(index, remove_empty_think=True):
        conversation = [dict(m) for m in ds.samples[index]["conversations"]]
        text = post_processing_chat(ds.create_chat_prompt(conversation), remove_empty_think=remove_empty_think)
        ids = tok(text).input_ids[:max_len]
        ids = ids + [tok.pad_token_id] * (max_len - len(ids))
        return ids, ds.generate_labels(ids)

    END, NEWLINE = tok.eos_token_id, ds.eos_id[1]
    OPEN_THINK, CLOSE_THINK = tok("<think></think>", add_special_tokens=False).input_ids
    THINK = {OPEN_THINK, CLOSE_THINK}
    TOOL = set(tok("<tool_call></tool_call>", add_special_tokens=False).input_ids)
    BLANK = {i for i in range(len(tok)) if tok.decode([i]).strip() == ""}  # tokens that are only spaces or line breaks
    START = tok.bos_token_id
    KINDS = ["reply text", "written reasoning", "end marker", "line break after the end marker", "thinking tags", "tool call tags",
             "not graded: text of the other turns", "not graded: turn markers and role names"]
    GRADED = range(6)

    def kinds_of(ids, labels):
        """For each position, which kind of token it holds (index into KINDS), or -1 for padding and the first token."""
        out = [-1] * len(ids)
        in_header = True  # a conversation opens with a start marker, and its role name follows
        after_think_tag = inside_think = False
        for j in range(1, len(ids)):
            if ids[j] == tok.pad_token_id:
                continue
            if ids[j] in THINK:
                inside_think = ids[j] == OPEN_THINK
            # The line breaks that the template puts after a thinking tag belong to the tag: an empty
            # thinking block is then counted as thinking tags only, and the reply text is the same
            # tokens whether the block is kept or removed.
            blank_after_tag = after_think_tag and ids[j] in BLANK
            after_think_tag = ids[j] in THINK or blank_after_tag
            if labels[j] == -100:
                # Never graded: the start marker and role name of every turn (the assistant's too),
                # the end marker and line break of the other turns, and those turns' text.
                if ids[j] == START:
                    in_header = True
                marker = in_header or ids[j] == END or (ids[j] == NEWLINE and ids[j - 1] == END)
                if in_header and ids[j] == NEWLINE:
                    in_header = False
                out[j] = 7 if marker else 6
            elif ids[j] == END:
                out[j] = 2
            elif ids[j] == NEWLINE and ids[j - 1] == END:
                out[j] = 3
            elif ids[j] in THINK or blank_after_tag:
                out[j] = 4
            elif ids[j] in TOOL:
                out[j] = 5
            else:
                out[j] = 1 if inside_think else 0
        return out

    def token_losses(model, rows, chunk=32):
        """Loss of every position (predicting it from what comes before), one list per row."""
        out = []
        for i in range(0, len(rows), chunk):
            x = torch.tensor([r[0] for r in rows[i:i + chunk]], device=DEVICE)
            with torch.no_grad():
                logits = model(x).logits[:, :-1].float()
            per_token = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(len(x), -1)
            out += [[0.0] + row for row in per_token.cpu().tolist()]
        return out

    def by_kind(losses, kinds):
        """Mean loss per kind over all tokens of that kind, and the graded loss averaged two ways.

        Everything is also given for the positions before the edge of the pretraining window and
        for the positions from it on (side 0 and side 1 below).
        """
        sums, counts, per_conversation, reply = [0.0] * len(KINDS), [0] * len(KINDS), [], []
        side_sums, side_counts = [[0.0] * len(KINDS) for _ in range(2)], [[0] * len(KINDS) for _ in range(2)]
        inside = []  # per conversation, the graded loss before the edge (None where nothing is graded there)
        for row, kind in zip(losses, kinds):
            graded = [v for v, k in zip(row, kind) if k in GRADED]
            if graded:
                per_conversation.append(mean(graded))
                early = [v for v, k in zip(row[:edge], kind[:edge]) if k in GRADED]
                inside.append(mean(early) if early else None)
            text = [v for v, k in zip(row, kind) if k == 0]
            reply.append(mean(text) if text else None)
            for j, (v, k) in enumerate(zip(row, kind)):
                if k >= 0:
                    sums[k] += v
                    counts[k] += 1
                    side_sums[j >= edge][k] += v
                    side_counts[j >= edge][k] += 1
        named = lambda values: {name: values[k] for k, name in enumerate(KINDS)}  # noqa: E731
        sides = [{"loss": named([s / c if c else None for s, c in zip(side_sums[side], side_counts[side])]), "count": named(side_counts[side]),
                  "per_token": sum(side_sums[side][k] for k in GRADED) / max(sum(side_counts[side][k] for k in GRADED), 1)} for side in range(2)]
        return {"loss": named([sums[k] / counts[k] if counts[k] else None for k in range(len(KINDS))]),
                "count": named(counts),
                "per_conversation": per_conversation,                      # one number per conversation, then averaged
                "per_token": sum(sums[k] for k in GRADED) / sum(counts[k] for k in GRADED),  # as the trainer averages a batch
                "reply_per_conversation": reply,
                "before_the_edge": sides[0], "from_the_edge_on": sides[1], "per_conversation_before_the_edge": inside}

    TOOL_RESPONSE = tok("<tool_response>", add_special_tokens=False).input_ids[0]
    PARTS = ["what the user asked", "tool declarations in a system turn", "tool results", "opening thinking tag", "closing thinking tag", "line breaks after a thinking tag"]

    def parts_of(ids, kinds):
        """A finer split of two kinds: whose text an ungraded turn holds, and which token of a thinking tag a position is."""
        out, role, tool_result = [None] * len(ids), "", False
        for j in range(len(ids)):  # from the first position: the first turn's start marker stands there
            if ids[j] == START:
                # The role name runs from the start marker to the line break. A tool's result is written as a user turn that opens with a tag.
                end = next((e for e in range(j + 1, min(j + 8, len(ids))) if ids[e] == NEWLINE), j + 1)
                role = tok.decode(ids[j + 1:end]).strip()
                tool_result = end + 1 < len(ids) and ids[end + 1] == TOOL_RESPONSE
            if kinds[j] == 6:
                out[j] = 2 if tool_result else 1 if role == "system" else 0
            elif kinds[j] == 4:
                out[j] = 3 if ids[j] == OPEN_THINK else 4 if ids[j] == CLOSE_THINK else 5
        return out

    def by_part(losses, parts):
        sums, counts = [0.0] * len(PARTS), [0] * len(PARTS)
        for row, part in zip(losses, parts):
            for v, p in zip(row, part):
                if p is not None:
                    sums[p] += v
                    counts[p] += 1
        return {"loss": {name: (sums[p] / counts[p] if counts[p] else None) for p, name in enumerate(PARTS)},
                "count": {name: counts[p] for p, name in enumerate(PARTS)}}

    AROUND_THE_EDGE = range(edge - 4, edge + 7)

    def reply_text_by_position(losses, kinds):
        """The loss of reply text at each position around the edge of the pretraining window."""
        out = []
        for j in AROUND_THE_EDGE:
            here = [row[j] for row, kind in zip(losses, kinds) if kind[j] == 0]
            out.append({"position": j, "loss": mean(here) if here else None, "tokens": len(here)})
        return out

    late = [i for s in range(LATE_FROM + 1, LATE_FROM + 1 + LATE_BATCHES) for i in batch_ids(s)]
    late_rows = [render(i) for i in late]
    late_kinds = [kinds_of(*row) for row in late_rows]
    late_parts = [parts_of(row[0], kind) for row, kind in zip(late_rows, late_kinds)]
    counted = by_kind([[0.0] * max_len for _ in late_rows], late_kinds)
    kinds_count = counted["count"]
    lengths = [sum(i != tok.pad_token_id for i in row[0]) for row in late_rows]
    position = {"edge": edge, "pretraining_window": pre_window,
                "share_of_conversations_longer_than_the_pretraining_window": mean([n > pre_window for n in lengths]),
                "graded_tokens_before_the_edge": sum(counted["before_the_edge"]["count"][KINDS[k]] for k in GRADED),
                "graded_tokens_from_the_edge_on": sum(counted["from_the_edge_on"]["count"][KINDS[k]] for k in GRADED),
                "tokens_by_kind_before_the_edge": counted["before_the_edge"]["count"], "tokens_by_kind_from_the_edge_on": counted["from_the_edge_on"]["count"],
                "tokens_by_part": by_part([[0.0] * max_len for _ in late_rows], late_parts)["count"]}
    print("position", {k: v for k, v in position.items() if not isinstance(v, dict)}, position["tokens_by_part"], flush=True)
    with_empty_think = [i for i in late if EMPTY_THINK in ds.create_chat_prompt([dict(m) for m in ds.samples[i]["conversations"]])]
    kept_rows = [render(i, remove_empty_think=False) for i in with_empty_think]
    kept_kinds = [kinds_of(*row) for row in kept_rows]
    removed_rows = [render(i) for i in with_empty_think]
    removed_kinds = [kinds_of(*row) for row in removed_rows]
    # A conversation cut at the window loses the end of its reply, and loses more of it when the block is kept.
    # The two forms hold the same reply tokens only where neither is cut.
    whole_in_both = [a[0][-1] == tok.pad_token_id and b[0][-1] == tok.pad_token_id for a, b in zip(kept_rows, removed_rows)]
    print("late conversations", len(late), "with an empty thinking block", len(with_empty_think), "of which whole in both forms", sum(whole_in_both), flush=True)
    kept_rows, kept_kinds, removed_rows, removed_kinds = (
        [v for v, whole in zip(rows, whole_in_both) if whole] for rows in (kept_rows, kept_kinds, removed_rows, removed_kinds))

    # ---- the same reply, read after the question in two forms --------------------------------
    # A pretraining text is questions and answers written one after the other with nothing
    # between them. So a conversation of one question and one answer can also be given to a model
    # the way pretraining gave it such pairs: the question, then the answer. The reply is the same
    # tokens in both forms, which lets the two be compared reply by reply.
    plain_rows, template_rows, reply_places = [], [], []
    for i, row, kind in zip(late, late_rows, late_kinds):
        conversation = ds.samples[i]["conversations"]
        simple = ([m["role"] for m in conversation] == ["user", "assistant"]
                  and not any(m.get("reasoning_content") or m.get("tools") or m.get("tool_calls") for m in conversation))
        places = [j for j, k in enumerate(kind) if k == 0]
        if not simple or not places or row[0][-1] != tok.pad_token_id:  # a conversation cut at the window has lost the end of its reply
            continue
        question = tok(conversation[0]["content"], add_special_tokens=False).input_ids
        reply = [row[0][j] for j in places]
        plain = [tok.bos_token_id] + question + reply
        if len(plain) > max_len:
            continue
        plain_rows.append((plain + [tok.pad_token_id] * (max_len - len(plain)), None))
        template_rows.append(row)
        # The template opens the assistant's turn with a start marker of its own: the last one before the reply.
        marker = max(j for j in range(places[0]) if row[0][j] == START)
        reply_places.append((places, list(range(1 + len(question), len(plain))), marker))
    print("conversations of one question and one answer", len(plain_rows), flush=True)

    ENOUGH = 20  # reply tokens a conversation must have on one side of the edge to be counted there
    FEW = 10  # reply tokens a conversation must have in one stretch of the reply to be counted there
    DEPTHS = [(1, 20), (21, 50), (51, 100), (101, 200), (201, None)]  # a token's rank in its reply
    SECOND_MEETING = "at_the_costly_distance_from_the_reply_s_start_marker"

    def reply_in_two_forms(model):
        """The same reply tokens in both forms, also apart by where a token stands.

        The template form puts a reply token later than the plain form does, by the tokens of its
        markers, so the places at which the starting model expects a text to end fall on different
        reply tokens in the two forms. The template form also holds a second start marker, the one
        that opens the assistant's turn, and the costly places may be counted from it as well.
        Four cases are kept apart: a token before the edge in both forms, a token at or between
        the costly places counted from the start of the text, a token at the same distances from
        the start marker of the assistant's turn, and every other token past the costly places.
        """
        def zone_of(p, marker):
            if max(p) < edge:
                return "before_the_edge"
            if min(p) < past_the_costly_places:
                return "around_the_costly_places"
            return SECOND_MEETING if p[0] - marker in costly else "past_the_costly_places"

        columns = ("before_the_edge", "past_the_costly_places")
        sides = {"all": ([], []), **{side: ([], []) for side in columns}}
        shares = {zone: [] for zone in ("before_the_edge", "around_the_costly_places", SECOND_MEETING, "past_the_costly_places")}
        in_both = ([], [])  # the two columns again, on the conversations that are counted in both
        depth = {(span, side): [] for span in DEPTHS for side in ("either_side",) + columns}
        near = {d: ([], []) for d in range(min(costly) - 4, max(costly) + 5)} if costly else {}
        with_a_second_meeting = 0
        for (in_template, in_plain, marker), a, b in zip(reply_places, token_losses(model, template_rows), token_losses(model, plain_rows)):
            pairs = list(zip(in_template, in_plain))
            zones = [zone_of(p, marker) for p in pairs]
            chosen = {"all": pairs, **{zone: [p for p, z in zip(pairs, zones) if z == zone] for zone in shares}}
            with_a_second_meeting += bool(chosen[SECOND_MEETING])
            for side, (through, as_text) in sides.items():
                if side == "all" or len(chosen[side]) >= ENOUGH:
                    through.append(mean([a[j] for j, _ in chosen[side]]))
                    as_text.append(mean([b[j] for _, j in chosen[side]]))
            if all(len(chosen[side]) >= ENOUGH for side in columns):
                for values, side in zip(in_both, columns):
                    values.append(mean([a[j] - b[k] for j, k in chosen[side]]))
            # What the tokens of each case add to this conversation's difference: the four sum to it.
            for zone in shares:
                shares[zone].append(sum(a[j] - b[k] for j, k in chosen[zone]) / len(pairs))
            # The same difference by how far into its reply a token stands, with the costly places left out.
            for lo, hi in DEPTHS:
                here = [(a[j] - b[k], z) for rank, ((j, k), z) in enumerate(zip(pairs, zones), 1) if rank >= lo and (hi is None or rank <= hi) and z in columns]
                for side in ("either_side",) + columns:
                    gaps = [gap for gap, z in here if side in ("either_side", z)]
                    if len(gaps) >= FEW:
                        depth[((lo, hi), side)].append(mean(gaps))
            # Around the costly distances from the assistant's start marker, the loss of each form on the same reply tokens.
            for (j, k), z in zip(pairs, zones):
                if z in (SECOND_MEETING, "past_the_costly_places") and j - marker in near:
                    near[j - marker][0].append(a[j])
                    near[j - marker][1].append(b[k])

        def summary(through, as_text):
            gap = [a - b for a, b in zip(through, as_text)]
            return {"through_the_template": mean(through), "after_the_question_as_plain_text": mean(as_text),
                    "difference_per_conversation": mean(gap), "difference_standard_error": stderr(gap), "conversations": len(gap)}

        def cell(values):
            return {"difference_per_conversation": mean(values), "difference_standard_error": stderr(values), "conversations": len(values)} if len(values) > 1 else None

        return {**summary(*sides["all"]), "before_the_edge": summary(*sides["before_the_edge"]), "past_the_costly_places": summary(*sides["past_the_costly_places"]),
                "on_the_conversations_counted_on_both_sides": {side: cell(values) for side, values in zip(columns, in_both)},
                "parts_of_the_difference": {zone: {"mean": mean(values), "standard_error": stderr(values)} for zone, values in shares.items()},
                "conversations_with_a_token_at_the_costly_distance_from_the_reply_s_start_marker": with_a_second_meeting,
                "by_depth_into_the_reply": [{"from": lo, "to": hi, **{side: cell(depth[((lo, hi), side)]) for side in ("either_side",) + columns}} for lo, hi in DEPTHS],
                "by_distance_from_the_reply_s_start_marker": [
                    {"distance": d, "through_the_template": mean(x), "after_the_question_as_plain_text": mean(y), "tokens": len(x)} for d, (x, y) in near.items() if x],
                "share_of_reply_tokens_from_the_edge_on_as_plain_text": mean([mean([j >= edge for j in in_plain]) for _, in_plain, _ in reply_places])}

    # ---- pretraining texts, in the order of this machine's pretraining run -----------------
    pre = PretrainDataset(str(REPO / "dataset" / "pretrain_t2t_mini.jsonl"), tok, max_length=default(PRETRAINER, "max_seq_len", int))
    torch.manual_seed(default(PRETRAINER, "seed", int))
    pre_order = torch.randperm(len(pre)).tolist()
    # Every pretraining text was used once. The weights fine-tuning starts from may still carry a
    # trace of the texts they saw last, which would fade whatever came next. So the texts scored
    # here come from the middle of the epoch, and the last ones are scored beside them.
    middle = len(pre_order) // 2
    pre_groups = {"middle": pre_order[middle:middle + PRETRAIN_TEXTS], "recent": pre_order[-PRETRAIN_TEXTS:]}
    pre_rows = {}
    for group, indices in pre_groups.items():
        pre_rows[group] = []
        for i in indices:
            x, y = pre[i]
            pre_rows[group].append((x.tolist(), y.tolist()))

    def pretraining_loss(model, group):
        """Per text: its loss, its loss with the closing end marker left out, and the loss of that end marker where the text was cut at the window."""
        out, without_end, end_of_cut = [], [], []
        for row, losses in zip(pre_rows[group], token_losses(model, pre_rows[group])):
            real = [v for v, label in zip(losses[1:], row[1][1:]) if label != -100]
            out.append(mean(real))
            without_end.append(mean(real[:-1]))
            if row[0][-1] != tok.pad_token_id:  # the text fills the window: its end marker stands at the edge
                end_of_cut.append(real[-1])
        return out, without_end, end_of_cut

    # ---- is a held-back conversation really new? --------------------------------------------
    # The pretraining file is plain text built from questions and answers. Search it for the
    # opening question of a sample of the held-back conversations.
    # A search that finds nothing proves little by itself, so the same search is also given pieces cut
    # from the pretraining file, which it must find.
    def as_in_the_file(text):
        return json.dumps(text, ensure_ascii=False)[1:-1].encode("utf-8")  # the file stores each text as a JSON string

    g = torch.Generator().manual_seed(0)
    sample = [late[j] for j in torch.randperm(len(late), generator=g)[:OVERLAP_SAMPLE].tolist()]
    questions, answers, question_lengths = [], [], []
    for i in sample:
        user = next((m["content"] for m in ds.samples[i]["conversations"] if m["role"] == "user"), "")
        reply = next((m["content"] for m in ds.samples[i]["conversations"] if m["role"] == "assistant"), "")
        if len(user) >= 12:
            questions.append(as_in_the_file(user[:OVERLAP_CHARACTERS]))
            answers.append(as_in_the_file(reply[:30]))
            question_lengths.append(len(user))
    controls = []
    for i in torch.randperm(len(pre), generator=g)[:OVERLAP_CONTROL].tolist():
        text = str(pre.samples[i]["text"])
        start = max(0, len(text) // 2 - OVERLAP_CHARACTERS // 2)
        controls.append(as_in_the_file(text[start:start + OVERLAP_CHARACTERS]))
    whole_file = (REPO / "dataset" / "pretrain_t2t_mini.jsonl").read_bytes()
    # A question found in the file says little if it is a stock instruction. So for each one found:
    # is it short, and does the pretraining text go on with the answer the conversation gives?
    SHORT, NEARBY = 25, 400
    found_at = [whole_file.find(q) for q in questions]

    def followed_by_its_answer(question, answer, at):
        """Does any of the first few thousand places where the question stands go on with the conversation's answer?"""
        for _ in range(5000):
            if at < 0:
                return False
            if whole_file.find(answer, at, at + len(question) + NEARBY) >= 0:
                return True
            at = whole_file.find(question, at + 1)
        return False

    with_the_answer = sum(at >= 0 and len(a) > 8 and followed_by_its_answer(q, a, at) for at, q, a in zip(found_at, questions, answers))
    overlap = {
        "conversations_searched": len(questions), "characters_compared": OVERLAP_CHARACTERS,
        "question_found_in_the_pretraining_file": sum(at >= 0 for at in found_at),
        "found_questions_under_this_many_characters": SHORT,
        "found_questions_that_are_that_short": sum(at >= 0 and n < SHORT for at, n in zip(found_at, question_lengths)),
        "found_questions_followed_by_the_same_answer": with_the_answer,
        "control_pieces_of_the_pretraining_file": len(controls),
        "control_pieces_found": sum(whole_file.find(c) >= 0 for c in controls),
    }
    del whole_file
    print("overlap", overlap, flush=True)

    # ---- what each set of weights writes ----------------------------------------------------
    def replies(model):
        out = []
        for question, _ in QUESTIONS:
            row = {}
            for form in ("chat template", "question alone"):
                if form == "chat template":
                    prompt = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
                    ids = tok(prompt).input_ids
                else:
                    ids = [tok.bos_token_id] + tok(question, add_special_tokens=False).input_ids  # as a pretraining text begins
                x = torch.tensor([ids], device=DEVICE)
                with torch.no_grad():
                    produced = model.generate(inputs=x, attention_mask=torch.ones_like(x), max_new_tokens=NEW_TOKENS, do_sample=False,
                                              eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
                new = produced[0, len(ids):].tolist()
                ended = tok.eos_token_id in new
                row[form] = {"text": tok.decode(new[:new.index(tok.eos_token_id)] if ended else new), "ended": ended,
                             "tokens": len(new[:new.index(tok.eos_token_id)]) if ended else len(new)}
            out.append(row)
        return out

    # ---- how far the weights have moved -----------------------------------------------------
    start_path = REPO / "out" / f"{start_name}_768.pth"
    start_state = {k: v.float() for k, v in torch.load(start_path, map_location="cpu", weights_only=True).items()}

    def group_of(name):
        if "embed_tokens" in name:
            return "token embeddings (shared with the output layer)"
        if "norm" in name:
            return "normalisation gains"
        layer = int(re.search(r"layers\.(\d+)\.", name).group(1)) + 1
        return f"block {layer}, " + ("attention" if "self_attn" in name else "feed-forward")

    def movement(state):
        groups, total_abs, total_n, unchanged = {}, 0.0, 0, 0
        for name, before in start_state.items():
            if name.startswith("lm_head"):  # the same matrix as the token embeddings, stored a second time
                continue
            after = state[name].float()
            delta = after - before
            g = groups.setdefault(group_of(name), [0.0, 0.0, 0.0, 0.0, 0])
            g[0] += float(delta.pow(2).sum())
            g[1] += float(before.pow(2).sum())
            g[2] += float(delta.abs().sum())
            g[3] += float(before.abs().sum())
            g[4] += delta.numel()
            total_abs += float(delta.abs().sum())
            total_n += delta.numel()
            unchanged += int((delta == 0).sum())
        return {"relative_change": {k: math.sqrt(g[0] / g[1]) for k, g in groups.items()},
                "mean_move_by_group": {k: g[2] / g[4] for k, g in groups.items()}, "mean_size_by_group": {k: g[3] / g[4] for k, g in groups.items()},
                "mean_move_per_weight": total_abs / total_n, "share_of_stored_values_unchanged": unchanged / total_n}

    def flat(state):
        """All the weights as one vector, the output layer left out because it is the embedding table."""
        return torch.cat([state[name].float().flatten() for name in start_state if not name.startswith("lm_head")])

    # The saved files hold 16-bit floats. Within each power of two their neighbouring values are a
    # fixed distance apart, and a weight that training moved by less than half that distance is
    # written back as the value it started from.
    exponents = torch.cat([torch.frexp(v.flatten())[1] for k, v in start_state.items() if not k.startswith("lm_head")])
    nonzero = torch.cat([v.flatten() != 0 for k, v in start_state.items() if not k.startswith("lm_head")])
    spacing = torch.pow(2.0, (exponents[nonzero] - 11).clamp(min=-24).float())  # frexp's exponent is one above the power of two
    sizes = torch.cat([v.flatten().abs() for k, v in start_state.items() if not k.startswith("lm_head")])
    sixteen_bit = {"median_spacing": float(spacing.median()), "median_size_of_a_weight": float(sizes.median()),
                   "share_where_one_learning_rate_is_under_half_the_spacing": float((spacing / 2 > base_lr).float().mean())}
    del exponents, nonzero, spacing, sizes
    print("16-bit spacing", sixteen_bit, flush=True)

    update_steps = [s for s in range(1, steps + 1) if s % accumulation == 0 or s == steps]
    # Adam moves a weight by at most about the learning rate per update, so the sum of the learning
    # rates over a run is a ceiling on how far any one weight can travel in it.
    pre_steps = math.ceil(len(pre) / default(PRETRAINER, "batch_size", int))
    pre_accumulation, pre_lr = default(PRETRAINER, "accumulation_steps", int), default(PRETRAINER, "learning_rate")
    pre_updates = [s for s in range(1, pre_steps + 1) if s % pre_accumulation == 0 or s == pre_steps]
    budget = {
        "pretraining": {"steps": pre_steps, "updates": len(pre_updates), "sum_of_learning_rates": sum(schedule(s, pre_steps, pre_lr) for s in pre_updates)},
        "fine_tuning": {"steps": steps, "updates": len(update_steps), "sum_of_learning_rates": sum(schedule(s, steps, base_lr) for s in update_steps)},
    }

    def order_check(model, step, after=None):
        """Do the rebuilt batches follow the trainer's log?

        The weights of a logged step were not saved, and the rendering here is fixed where the
        trainer's has random choices, so no logged loss is recomputed exactly. But if the rebuilt
        order is right, one snapshot's loss on the batches of later logged steps rises and falls
        with the log, and its loss on the batches one step later does not. The steps compared
        follow the snapshot, or follow `after` when that is given.
        """
        after = step if after is None else after
        logged = [(s, v) for s, v, _ in log if after < s <= after + 100 * ORDER_CHECK_LINES]
        if len(logged) < ORDER_CHECK_LINES:
            return None

        def on_batches(shift):
            out = []
            for s, _ in logged:
                rows = [render(i) for i in batch_ids(s + shift)]
                out.append(by_kind(token_losses(model, rows), [kinds_of(*row) for row in rows])["per_token"])
            return out

        def correlation(a, b):
            ma, mb = mean(a), mean(b)
            return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))

        values = [v for _, v in logged]
        return {"snapshot": step, "logged_steps": len(logged), "from_step": logged[0][0], "to_step": logged[-1][0],
                "correlation_with_the_log": correlation(values, on_batches(0)),
                "correlation_one_batch_later": correlation(values, on_batches(1))}

    checked = [] if quick else [s for s in kept if s + 100 * ORDER_CHECK_LINES <= log[-1][0]]
    restarts = [r["continued_from_the_save_at_step"] for r in record.get("interruptions", [])]
    snapshots, at_the_start, order_checked, order_checked_late, previous, previous_inside, previous_change = [], {}, None, None, None, None, None
    start_vector = flat(start_state)
    previous_vector, previous_stretch = start_vector, None
    for step in [0] + kept:
        path = start_path if step == 0 else RUN / f"step_{step}.pth"
        model = load(path)
        late_losses = token_losses(model, late_rows)
        by_position = reply_text_by_position(late_losses, late_kinds)
        if step == 0:
            # Where the starting model expects a text to end: the places at which reply text costs it more than an even guess over the vocabulary.
            costly = [p["position"] for p in by_position if p["loss"] is not None and p["loss"] > math.log(len(tok))]
            past_the_costly_places = max(costly) + 1 if costly else edge
            position["costly_places"] = costly
        scored = by_kind(late_losses, late_kinds)
        per_conversation, inside = scored["per_conversation"], scored["per_conversation_before_the_edge"]
        step_change = [a - b for a, b in zip(per_conversation, previous)] if previous else None  # the same conversations: paired
        inside_change = [a - b for a, b in zip(inside, previous_inside) if a is not None and b is not None] if previous_inside else None
        # Two successive changes on the same conversations can be compared more closely than their two errors suggest.
        change_of_the_change = [a - b for a, b in zip(step_change, previous_change)] if step_change and previous_change else None
        previous, previous_inside, previous_change = per_conversation, inside, step_change
        inside_now = [v for v in inside if v is not None]
        pre_all = {group: pretraining_loss(model, group) for group in pre_groups}
        pre_losses = {group: pre_all[group][0] for group in pre_groups}
        if step == 0:
            at_the_start, at_the_start_without_end = pre_losses, pre_all["middle"][1]
        change = {group: [a - b for a, b in zip(pre_losses[group], at_the_start[group])] for group in pre_groups}  # the same texts: paired
        change_without_end = [a - b for a, b in zip(pre_all["middle"][1], at_the_start_without_end)]
        kept_reply = by_kind(token_losses(model, kept_rows), kept_kinds)
        removed_reply = by_kind(token_losses(model, removed_rows), removed_kinds)
        gap = [a - b for a, b in zip(kept_reply["reply_per_conversation"], removed_reply["reply_per_conversation"]) if a is not None and b is not None]
        if checked and step == checked[-1]:
            order_checked = order_check(model, step)
            print("order check", order_checked, flush=True)
            # The held-back conversations come after both restarts of the run, so the order is tested there as well.
            order_checked_late = order_check(model, step, after=max([LATE_FROM] + restarts))
            print("order check after the restarts", order_checked_late, flush=True)
        entry = {
            "graded_loss_before_the_edge": mean(inside_now), "graded_loss_before_the_edge_standard_error": stderr(inside_now),
            "graded_change_before_the_edge_from_the_snapshot_before": mean(inside_change) if inside_change else None,
            "graded_change_before_the_edge_standard_error": stderr(inside_change) if inside_change else None,
            "graded_change_minus_the_change_before": mean(change_of_the_change) if change_of_the_change else None,
            "graded_change_minus_the_change_before_standard_error": stderr(change_of_the_change) if change_of_the_change else None,
            "graded_loss_per_token_before_the_edge": scored["before_the_edge"]["per_token"],
            "graded_loss_per_token_from_the_edge_on": scored["from_the_edge_on"]["per_token"],
            "loss_by_kind_before_the_edge": scored["before_the_edge"]["loss"], "loss_by_kind_from_the_edge_on": scored["from_the_edge_on"]["loss"],
            "loss_by_part": by_part(late_losses, late_parts)["loss"],
            "reply_text_by_position": by_position,
            "pretraining_text_change_without_end_markers": mean(change_without_end),
            "pretraining_text_change_without_end_markers_standard_error": stderr(change_without_end),
            "end_marker_of_cut_pretraining_texts": {"texts": len(pre_all["middle"][2]), "loss": mean(pre_all["middle"][2]) if pre_all["middle"][2] else None},
            "step": step, "learning_rate": schedule(step, steps, base_lr),
            "has_seen_the_late_conversations": step > LATE_FROM,
            "graded_loss": mean(per_conversation), "graded_loss_standard_error": stderr(per_conversation),
            "graded_loss_per_token": scored["per_token"],
            "graded_change_from_the_snapshot_before": mean(step_change) if step_change else None,
            "graded_change_standard_error": stderr(step_change) if step_change else None,
            "reply_in_two_forms": reply_in_two_forms(model),
            "loss_by_kind": scored["loss"],
            "pretraining_text_loss": mean(pre_losses["middle"]), "pretraining_text_loss_standard_error": stderr(pre_losses["middle"]),
            "pretraining_text_change": mean(change["middle"]), "pretraining_text_change_standard_error": stderr(change["middle"]),
            "recent_pretraining_text_loss": mean(pre_losses["recent"]),
            "recent_pretraining_text_change": mean(change["recent"]), "recent_pretraining_text_change_standard_error": stderr(change["recent"]),
            "empty_thinking_block": {
                "kept": kept_reply["loss"]["reply text"], "removed": removed_reply["loss"]["reply text"],
                "difference_per_conversation": mean(gap), "difference_standard_error": stderr(gap), "conversations": len(gap),
                "conversations_with_the_block": len(with_empty_think),
            },
            "replies": replies(model),
            "sum_of_learning_rates": sum(schedule(s, steps, base_lr) for s in update_steps if s <= step),
        }
        if step:
            state = torch.load(path, map_location="cpu", weights_only=True)
            entry["movement"] = movement(state)
            # The move between two kept files, as a vector over all weights. If updates were unrelated,
            # one stretch would be unrelated to the next: a cosine near 0.
            vector = flat(state)
            stretch = (vector - previous_vector).double()
            entry["movement"]["length_of_this_stretch"] = float(stretch.norm())
            entry["movement"]["length_of_the_whole_move"] = float((vector - start_vector).double().norm())
            entry["movement"]["cosine_with_the_stretch_before"] = (
                float(torch.dot(stretch, previous_stretch) / (stretch.norm() * previous_stretch.norm())) if previous_stretch is not None else None)
            previous_vector, previous_stretch = vector, stretch
            del state
        snapshots.append(entry)
        print("snapshot", step, round(entry["graded_loss"], 3), round(entry["graded_loss_per_token"], 3),
              {k: (round(v, 3) if v is not None else None) for k, v in scored["loss"].items()},
              "pretraining text", round(entry["pretraining_text_loss"], 3), round(entry["recent_pretraining_text_loss"], 3), entry["empty_thinking_block"],
              "paired change", entry["graded_change_from_the_snapshot_before"], entry["graded_change_standard_error"], entry["reply_in_two_forms"],
              entry.get("movement", {}).get("mean_move_per_weight"), [r["chat template"]["text"][:40] for r in entry["replies"]], flush=True)
        del model

    released_model = load(REPO / "out" / "full_sft_768.pth")
    scored = by_kind(token_losses(released_model, late_rows), late_kinds)
    released = {"graded_loss": mean(scored["per_conversation"]), "graded_loss_standard_error": stderr(scored["per_conversation"]),
                "loss_by_kind": scored["loss"], "pretraining_text_loss": mean(pretraining_loss(released_model, "middle")[0]),
                "reply_in_two_forms": reply_in_two_forms(released_model),
                "replies": replies(released_model)}
    del released_model

    # ---- what the data looks like ------------------------------------------------------------
    g = torch.Generator().manual_seed(1)
    looked = torch.randperm(len(ds), generator=g)[:200 if quick else 4000].tolist()
    shape = {"conversations": len(looked), "empty_thinking_block": 0, "written_reasoning": 0, "system_turn": 0, "tools": 0, "more_than_one_exchange": 0,
             "mean_tokens": 0, "cut_at_the_window": 0, "written_reasoning_in_some_turn": 0, "a_second_question_from_the_user": 0,
             "one_question_answered_through_a_tool_call": 0, "longer_than_the_pretraining_window": 0}
    for i in looked:
        conversation = ds.samples[i]["conversations"]
        text = ds.create_chat_prompt([dict(m) for m in conversation])
        length = len(tok(post_processing_chat(text, remove_empty_think=True)).input_ids)
        shape["mean_tokens"] += length
        shape["cut_at_the_window"] += length > max_len
        shape["empty_thinking_block"] += EMPTY_THINK in text
        shape["written_reasoning"] += "<think>" in text and EMPTY_THINK not in text
        shape["system_turn"] += conversation[0]["role"] == "system"
        shape["tools"] += any(m.get("tools") for m in conversation)
        shape["more_than_one_exchange"] += len(conversation) > 3
        # "written_reasoning" above counts a conversation only when no turn has an empty block, so it is the complement of the row before it.
        shape["written_reasoning_in_some_turn"] += "<think>" in text.replace(EMPTY_THINK, "")
        asked = sum(m["role"] == "user" for m in conversation)
        shape["a_second_question_from_the_user"] += asked > 1
        shape["one_question_answered_through_a_tool_call"] += asked == 1 and len(conversation) > 3
        shape["longer_than_the_pretraining_window"] += length > pre_window
    for key in list(shape)[1:]:
        shape[key] /= len(looked)

    result = {
        "run": {
            "command": command, "finished": finished, "last_logged_step": log[-1][0], "conversations": len(ds), "steps": steps,
            "batch_size": batch_size, "accumulation_steps": accumulation, "learning_rate": base_lr, "window": max_len, "seed": seed,
            "vocabulary": len(tok), "starts_from": start_name, "snapshots": kept,
            "interruptions": record.get("interruptions", []), "logged_twice": logged_twice,
            "pretraining": {"learning_rate": default(PRETRAINER, "learning_rate"), "batch_size": default(PRETRAINER, "batch_size", int),
                            "accumulation_steps": default(PRETRAINER, "accumulation_steps", int), "window": default(PRETRAINER, "max_seq_len", int)},
        },
        "log": {"steps": [s for s, _, _ in log], "loss": [v for _, v, _ in log]},
        "late_conversations": {"from_step": LATE_FROM + 1, "to_step": LATE_FROM + LATE_BATCHES, "conversations": len(late),
                               "with_an_empty_thinking_block": len(with_empty_think), "tokens_by_kind": kinds_count},
        "pretraining_texts": {"texts_per_group": PRETRAIN_TEXTS, "middle_used_at_step": middle // default(PRETRAINER, "batch_size", int) + 1,
                              "steps_of_pretraining": pre_steps},
        "order_check": order_checked,
        "order_check_after_the_restarts": order_checked_late,
        "position": position,
        "kinds": KINDS,
        "parts": PARTS,
        "overlap": overlap,
        "budget": budget,
        "sixteen_bit": sixteen_bit,
        "data_shape": shape,
        "system_prompt_share": float(re.search(r"add_system_ratio=([\d.]+)", DATASET).group(1)),
        "empty_think_kept_share": float(re.search(r"empty_think_ratio=([\d.]+)", DATASET).group(1)),
        "snapshots": snapshots,
        "released": released,
        "questions": [{"text": q, "english": e} for q, e in QUESTIONS],
        "new_tokens": NEW_TOKENS,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main(quick=sys.argv[1:] == ["quick"])
