"""Lesson 13: what a rollout with tools is made of, what its reward pays for, and what an update sees.

Run from the repository root:

    uv run --python .venv python learn/lab/agentic_rl.py data      # counts and prompt lengths of the training file
    uv run --python .venv python learn/lab/agentic_rl.py probes    # hand-written replies through the trainer's reward
    uv run --python .venv python learn/lab/agentic_rl.py prepare   # write the scoring prompts and the training file, print the runs
    uv run --python .venv python learn/lab/agentic_rl.py score     # rollouts of every model on the scoring prompts
    uv run --python .venv python learn/lab/agentic_rl.py update    # a few of the trainer's own steps, taken apart
    uv run --python .venv python learn/lab/agentic_rl.py kept      # what the weights kept during the run write, on a few prompts
    uv run --python .venv python learn/lab/agentic_rl.py           # gather everything for the page

Rollouts, rewards and updates are made by the functions of trainer/train_agent.py, imported and called
with the options the trainer passes. Everything in this file runs on the processor, where the trainer
takes its forward passes without mixed precision and the reward model holds 32-bit values; the training
runs themselves are the trainer's, on the graphics card. "score" keeps one file per model in
out/data/agentic_rl_parts and skips a model it has a file for. "kept" draws rollouts without scoring them.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from contextlib import nullcontext  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8")

SOURCE = REPO / "dataset" / "agent_rl.jsonl"
TRAINER = REPO / "trainer" / "train_agent.py"
DATA = REPO / "out" / "data"
PROMPTS = DATA / "agent_prompts_for_scoring.jsonl"
TRAIN, SPLIT = DATA / "agent_rl_train.jsonl", DATA / "agent_split.json"
PARTS = DATA / "agentic_rl_parts"
RUNS = REPO / "out" / "runs"
RESULT = REPO / "learn" / "public" / "results" / "agentic_rl.json"
REWARD_MODEL = REPO / "out" / "reward" / "internlm2-1_8b-reward"
THREADS = 6
SCORED_WITH_TOOLS, SCORED_WITHOUT = 64, 32
TRAINING_PROMPTS = 400  # half with tools, as in the repository's file
UPDATE_STEPS = 6
RATE_FACTOR = 50
KEEP = "100,200,300,400"
LAUNCH = "uv run --python .venv python learn/lab/run_trainer.py"
# At batch size 1 and 50 times the default rate, the 400 steps of these runs sum to the same total
# rate as the 19,994 steps of a default run at batch size 2. One run: the trainer fixes its seed, so a
# second run could show only what the card does differently between two runs of one command (nothing
# in lesson 12, a little in lessons 9 and 11), never the spread across seeds.
LESSON_RUNS = ["local_agent_rate_x50"]
KEPT_PROMPTS = 2  # scoring prompts of each kind, with tools and without, put to the weights kept during a run
LOOP_PROBE_REPEATS = 40
# A final answer "loops" when it writes the same one to four letters or Chinese characters four or more times in a row.
# Digits do not count, and punctuation or spaces between the repeats do not break the run.
LOOP = re.compile(r"([^\W\d_]{1,4}?)(?:[\W_]*\1){3,}", re.DOTALL)
# A longer passage, of 5 to 60 characters, written four or more times in a row.
LONG_LOOP = re.compile(r"(.{5,60}?)\1{3,}", re.DOTALL)
# The four errors execute_tool answers with in place of a result, by the words each begins with (the trainer writes them in Chinese).
TOOL_ERRORS = {"an_unknown_tool": "未知工具", "a_tool_that_was_not_offered": "当前样本未提供工具",
               "arguments_the_check_rejects": "工具参数无效", "a_tool_that_failed": "工具执行失败"}
EXAMPLE_PROMPTS = [6, 10, 33, 12, 92]  # positions in the scoring file of the prompts whose first rollout the page prints
MODELS = {"start": ("the chat model the trainer starts from", REPO / "out" / "full_sft_768.pth"),
          "released": ("the released weights of this trainer", REPO / "out" / "agent_768.pth"),
          **{name: (f"this machine's run {name}", RUNS / name / "step_400.pth") for name in LESSON_RUNS}}

mean = lambda v: sum(v) / len(v) if v else None  # noqa: E731
stderr = lambda v: (sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1) / len(v)) ** 0.5 if len(v) > 1 else None  # noqa: E731


def trainer_default(text, name, kind=float):
    return kind(re.search(rf"--{name}['\"], (?:type=\w+, )?default=['\"]?([\w.\-]+)", text).group(1))


def options():
    """The trainer's defaults, read from its source."""
    text = TRAINER.read_text(encoding="utf-8")
    numbers = {name: trainer_default(text, name, kind) for name, kind in [
        ("batch_size", int), ("learning_rate", float), ("accumulation_steps", int), ("grad_clip", float), ("max_seq_len", int),
        ("max_gen_len", int), ("max_total_len", int), ("num_generations", int), ("beta", float), ("epsilon", float),
        ("epsilon_high", float), ("thinking_ratio", float), ("hidden_size", int), ("num_hidden_layers", int)]}
    numbers["loss_type"] = trainer_default(text, "loss_type", str)
    numbers["temperature"] = float(re.search(r"temperature=([\d.]+),\s+\)\s+valid_len", text).group(1))
    numbers["max_turns"] = int(re.search(r"max_turns=(\d+), max_new_tokens=args.max_gen_len", text).group(1))
    return numbers


def read_rows(path=SOURCE):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def tools_of(row):
    tools = row["conversations"][0].get("tools") if row["conversations"][0].get("role") == "system" else None
    return (json.loads(tools) if isinstance(tools, str) else tools) or []


def run_command(name, rate):
    return [name, "--keep", KEEP, "--", "train_agent.py", "--save_weight", name, "--data_path", "../out/data/agent_rl_train.jsonl",
            "--reward_model_path", "../out/reward/internlm2-1_8b-reward", "--batch_size", "1", "--num_workers", "0",
            "--learning_rate", f"{rate * RATE_FACTOR:.1e}", "--save_interval", "100"]


def question_of(row):
    """The last user message of a row: the question its values belong to."""
    return [m["content"] for m in row["conversations"] if m["role"] == "user"][-1]


def conversions_asked(question, factors):
    """Each quantity the question asks to convert, as (value, from_unit, to_unit), for the unit pairs of the trainer's table."""
    partner = {}
    for pair in factors:
        a, b = pair.split("_")
        partner[a] = b
    lowered = question.lower()
    found = re.findall(r"(-?\d+(?:\.\d+)?)\s*(" + "|".join(sorted(partner, key=len, reverse=True)) + r")(?![a-z])", lowered)
    return [(float(value), unit, partner[unit]) for value, unit in found if partner[unit] in lowered]


def true_conversion(value, from_unit, to_unit, factors):
    """What the quantity is in the other unit. Temperatures need an offset as well as a factor; the trainer's converter only multiplies."""
    if (from_unit, to_unit) == ("celsius", "fahrenheit"):
        return value * 9 / 5 + 32
    if (from_unit, to_unit) == ("fahrenheit", "celsius"):
        return (value - 32) * 5 / 9
    return value * factors[f"{from_unit}_{to_unit}"]


def has_number(values, x):
    """Is x among the values, to the four decimals the data is written with?"""
    return any(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", str(v).strip()) and abs(float(v) - x) < 1e-3 for v in values)


def scoring_indices(rows):
    with_tools = [i for i, row in enumerate(rows) if row["gt"]]
    without = [i for i, row in enumerate(rows) if not row["gt"]]
    rng = random.Random(0)
    return sorted(rng.sample(with_tools, SCORED_WITH_TOOLS)), sorted(rng.sample(without, SCORED_WITHOUT))


def prepare():
    """Write the prompts kept for scoring and a training file that holds none of them, nor any other row that asks one of their questions. Lines are copied unchanged."""
    with open(SOURCE, "rb") as f:
        lines = f.readlines()
    rows = [json.loads(line) for line in lines]
    with_tools, without = scoring_indices(rows)
    kept = set(with_tools) | set(without)
    asked = {question_of(rows[i]) for i in kept}
    kept |= {i for i, row in enumerate(rows) if question_of(row) in asked}  # the file repeats questions across rows
    DATA.mkdir(parents=True, exist_ok=True)
    with open(PROMPTS, "wb") as out:
        for index in with_tools + without:
            out.write(lines[index].rstrip(b"\r\n") + b"\n")
    rng = random.Random(1)
    chosen = rng.sample([i for i, row in enumerate(rows) if row["gt"] and i not in kept], TRAINING_PROMPTS // 2)
    chosen += rng.sample([i for i, row in enumerate(rows) if not row["gt"] and i not in kept], TRAINING_PROMPTS // 2)
    with open(TRAIN, "wb") as out:
        for index in sorted(chosen):
            out.write(lines[index].rstrip(b"\r\n") + b"\n")
    opts = options()
    counts = {"prompts_in_the_file": len(lines), "kept_for_scoring_with_tools": len(with_tools), "kept_for_scoring_without": len(without),
              "other_rows_asking_a_scoring_question_left_out_of_training": len(kept) - len(with_tools) - len(without),
              "training": len(chosen), "batch_size": 1, "batch_size_by_default": opts["batch_size"], "steps": len(chosen),
              "steps_of_a_default_run": math.ceil(len(lines) / opts["batch_size"]), "rate_factor": RATE_FACTOR,
              "learning_rate": opts["learning_rate"] * RATE_FACTOR, "learning_rate_by_default": opts["learning_rate"]}
    SPLIT.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(counts)
    print("\nRuns for the lesson, from the repository root, each alone on the card:\n")
    for name in LESSON_RUNS:
        print(LAUNCH, " ".join(run_command(name, opts["learning_rate"])))


def setup(with_reward_model=True):
    import datasets  # noqa: F401  (imported before torch, as the trainers do on Windows)
    import torch
    from transformers import AutoTokenizer

    from dataset.lm_dataset import AgentRLDataset
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer import train_agent as agent
    from trainer.rollout_engine import TorchRolloutEngine
    from trainer.trainer_utils import LMForRewardModel

    torch.set_num_threads(THREADS)
    opts = options()
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    config = MiniMindConfig(hidden_size=opts["hidden_size"], num_hidden_layers=opts["num_hidden_layers"], max_seq_len=opts["max_seq_len"] + opts["max_gen_len"])

    def build(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = MiniMindForCausalLM(config)
        model.load_state_dict({k: v.float() for k, v in state.items()})
        return model  # left in training mode, as the trainer's init_model leaves it; the model has no dropout

    reward_model, scores = None, []
    if with_reward_model:
        reward_model = LMForRewardModel(str(REWARD_MODEL), device="cpu", dtype=torch.float32)
        original = reward_model.get_score

        def recorded(messages, response):
            scores.append(original(messages, response))
            return scores[-1]
        reward_model.get_score = recorded

    class Recorded:
        """The trainer's rollout engine, with a note of every turn it generates."""
        def __init__(self, model):
            self.engine, self.turns = TorchRolloutEngine(model, tok, device="cpu", autocast_ctx=nullcontext()), []

        def rollout(self, **kw):
            result = self.engine.rollout(**kw)
            n = int(result.completion_mask[0].sum().item())
            ids = result.completion_ids[0, :n].tolist()
            self.turns.append({"prompt_tokens": kw["prompt_ids"].size(1), "tokens": n, "ended_by_the_end_token": bool(ids) and ids[-1] == tok.eos_token_id})
            return result

        def update_policy(self, model):
            self.engine.update_policy(model)

    return SimpleNamespace(torch=torch, tok=tok, agent=agent, opts=opts, config=config, build=build, reward_model=reward_model,
                           reward_model_scores=scores, Recorded=Recorded, parse=AgentRLDataset.parse_conversations)


def parts_of_the_reward(agent, response, turn_outputs, unfinished, gt, tools, reward_model_score):
    """The terms calculate_rewards adds up, kept apart. The caller checks their clipped sum against the trainer's own function."""
    turn_answers = [turn.split("</think>", 1)[-1].strip() if "</think>" in turn else turn.strip() for turn in turn_outputs]
    answer = turn_answers[-1] if turn_answers else response.strip()
    valid_names = {t["function"]["name"] for t in tools} if tools else set()
    calls = [call for turn in turn_answers for call in agent.parse_tool_calls(turn)]
    parts = {"unbalanced_tags": -0.5 * sum(abs(turn.count("<tool_call>") - turn.count("</tool_call>")) for turn in turn_answers)}
    facts = {"calls": len(calls), "branch": "with a call" if calls else "without a call"}
    if not calls:
        parts["length"] = 0.5 if 5 <= len(response.strip()) <= 800 else -0.5
        if "</think>" in response:
            thinking, answer = response.split("</think>", 1)
            parts["thinking_length"] = 1.0 if 20 <= len(thinking.strip()) <= 300 else -0.5
            parts["one_closing_tag"] = 0.25 if response.count("</think>") == 1 else -0.25
            answer = answer.strip()
        parts["reward_model"] = reward_model_score if reward_model_score is not None else 0.0
        parts["repetition"] = -agent.rep_penalty(answer)
    else:
        valid = 0
        names = []
        for call in calls:
            name, raw = call["name"], call["arguments"]
            check = agent.CHECK_ARGS.get(name)
            ok = bool(name in valid_names and check and check(raw))
            valid += int(ok)
            names.append({"name": str(name), "counted": ok, "offered": name in valid_names})
        gap = abs(valid - len(gt)) + max(0, len(calls) - valid)
        parts["calls_against_values"] = 0.5 if gap == 0 else -0.5 * gap
        final_text = "" if unfinished else (answer.split("</tool_call>")[-1] if "</tool_call>" in answer else answer)
        found = agent.validate_gt_in_text(final_text, gt) if gt else set()
        parts["values_found"] = 2.5 * len(found) / len(gt) if gt else 0.0
        parts["unfinished"] = -0.5 if unfinished else 0.0
        parts["repetition"] = -agent.rep_penalty(final_text if final_text else answer)
        facts.update(counted_calls=valid, gap=gap, values_found=len(found), called=names)
    total = sum(parts.values())
    return parts, max(min(total, 3.0), -3.0), facts


def reward_of(s, messages, tools, gt, turn_outputs, unfinished):
    """One reply through the trainer's calculate_rewards, with its terms."""
    prompt = s.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools)
    s.reward_model_scores.clear()
    reward = s.agent.calculate_rewards([prompt], [turn_outputs[-1]], [gt], [tools], 1, s.reward_model, device="cpu",
                                       turn_outputs_batch=[turn_outputs], unfinished_batch=[unfinished]).item()
    score = s.reward_model_scores[0] if s.reward_model_scores else None
    parts, total, facts = parts_of_the_reward(s.agent, turn_outputs[-1], turn_outputs, unfinished, gt, tools, score)
    assert abs(total - reward) < 1e-5, (total, reward, parts)
    return reward, parts, facts


def call(name, **arguments):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def probes():
    """Replies written by hand, scored by the trainer's reward function with the reward model it uses."""
    s = setup()
    offered = {t["function"]["name"]: t for t in s.agent.TOOLS}
    product = str(3692 * 8181)
    weather = s.agent.WEATHER_DATA["成都"]
    cases = []

    def case(group, label, question, tool_names, gt, turns, unfinished=False):
        tools = [offered[n] for n in tool_names] or None
        messages = [{"role": "user", "content": question}]
        reward, parts, facts = reward_of(s, messages, tools, gt, turns, unfinished)
        cases.append({"group": group, "label": label, "question": question, "offered": tool_names, "values": gt, "turns": turns,
                      "tool_results": [observations_of(s.agent, turn, tools) for turn in turns],
                      "unfinished": unfinished, "reward": reward, "parts": parts, **facts})
        print(f"{reward:+.2f}", group, "|", label, {k: round(v, 2) for k, v in parts.items() if v}, flush=True)

    one = ("Compute 3692*8181 for me", ["calculate_math", "get_current_weather"], [product])
    right_call = call("calculate_math", expression="3692*8181")
    case("one value", "the right call, then the value in the answer", *one, [right_call, f"3692*8181 = {product}."])
    case("one value", "the right call, then an answer without the value", *one, [right_call, "The calculation is done."])
    case("one value", "the right call, then a wrong value", *one, [right_call, f"3692*8181 = {int(product) + 1000}."])
    case("one value", "the right value and no call", *one, [f"3692*8181 = {product}."])
    case("one value", "a wrong value and no call", *one, [f"3692*8181 = {int(product) + 1000}."])
    case("one value", "a call with the wrong expression, then the tool's result", *one, [call("calculate_math", expression="3692+8181"), f"The result is {3692 + 8181}."])
    case("one value", "a call with the wrong expression, then the right value all the same", *one, [call("calculate_math", expression="3692+8181"), f"3692*8181 = {product}."])
    case("one value", "a call with no arguments, then the right value", *one, [call("calculate_math"), f"3692*8181 = {product}."])
    case("one value", "a call to a tool that was not offered, then the right value", *one, [call("translate_text", text="3692*8181", target_language="english"), f"3692*8181 = {product}."])
    case("one value", "the same right call twice in one turn, then the value", *one, [right_call + "\n" + right_call, f"3692*8181 = {product}."])
    case("one value", "the right call, then the tool's result copied as it came", *one, [right_call, json.dumps({"result": product})])
    case("one value", "the right call, then a list of four numbers with the value among them", *one,
         [right_call, ", ".join(str(int(product) + d) for d in (-2, -1, 0, 1)) + "."])
    case("one value", "a call in every one of the three turns, and no answer", *one, [right_call, right_call, right_call], unfinished=True)
    case("one value", "an opening tag that is never closed", *one, ['<tool_call>\n{"name": "calculate_math", "arguments": {"expression": "3692*8181"}}'])
    case("one value", "a call whose JSON does not parse", *one, ['<tool_call>\n{"name": "calculate_math", "arguments": {"expression": 3692*8181}}\n</tool_call>'])

    two = ("How's the weather in 成都 today?", ["get_current_weather", "calculate_math"], list(weather))
    weather_call = call("get_current_weather", location="成都")
    report = f"It is {weather[0]} in 成都 and the condition is {weather[1]}."
    case("one call, two values", "the one call the question needs, then both values", *two, [weather_call, report])
    case("one call, two values", "the same call twice in one turn, then both values", *two, [weather_call + "\n" + weather_call, report])
    case("one call, two values", "the one call, then only the temperature", *two, [weather_call, f"It is {weather[0]} in 成都."])
    case("one call, two values", "the call twice, then both values and the condition written forty more times with nothing between",
         *two, [weather_call + "\n" + weather_call, report + " " + weather[1] * LOOP_PROBE_REPEATS + "。"])
    case("one call, two values", "the call twice, then both values and an English word written forty more times with spaces between",
         *two, [weather_call + "\n" + weather_call, report + " " + " ".join(["cloudy"] * LOOP_PROBE_REPEATS) + "."])
    case("one call, two values", "the call twice, then both values and the condition written forty more times with commas between",
         *two, [weather_call + "\n" + weather_call, report + " " + "，".join([weather[1]] * LOOP_PROBE_REPEATS) + "。"])
    case("one call, two values", "the call twice, then both values and an English word written forty more times with nothing between",
         *two, [weather_call + "\n" + weather_call, report + " " + "cloudy" * LOOP_PROBE_REPEATS + "."])

    # A quantity to convert. For weights the converter's result is the expected value; for temperatures it is not.
    factors = s.agent.UNIT_DATA
    weight_call = call("unit_converter", value=49, from_unit="pounds", to_unit="kg")
    in_kg = s.agent.execute_tool("unit_converter", {"value": 49, "from_unit": "pounds", "to_unit": "kg"})["result"]
    weight = ("Convert 49 pounds to kg", ["unit_converter", "calculate_math"], [str(round(true_conversion(49, "pounds", "kg", factors), 4))])
    case("a quantity to convert", "the right call, then the result with a space before the unit", *weight, [weight_call, f"49 pounds is {in_kg} kg."])
    case("a quantity to convert", "the right call, then the same result with the unit written against it", *weight, [weight_call, f"49 pounds is {in_kg}kg."])
    degrees_call = call("unit_converter", value=61, from_unit="fahrenheit", to_unit="celsius")
    from_the_tool = s.agent.execute_tool("unit_converter", {"value": 61, "from_unit": "fahrenheit", "to_unit": "celsius"})["result"]
    true_degrees = round(true_conversion(61, "fahrenheit", "celsius", factors), 4)
    degrees = ("Convert 61 fahrenheit to celsius", ["unit_converter", "calculate_math"], [str(true_degrees)])
    case("a quantity to convert", "a temperature: the right call, then the converter's result", *degrees, [degrees_call, f"61 fahrenheit is {from_the_tool} celsius."])
    case("a quantity to convert", "a temperature: the right call, then the true conversion, which the converter did not return", *degrees,
         [degrees_call, f"61 fahrenheit is {true_degrees} celsius."])

    plain = ("What is a prime number?", [], [])
    answer = "A prime number is a whole number greater than 1 that has no divisors other than 1 and itself. 2, 3, 5 and 7 are prime."
    case("no tools offered", "an answer", *plain, [answer])
    case("no tools offered", "the same answer after a call to a tool nobody offered", *plain, [call("calculate_math", expression="2+3"), answer])
    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / "probes.json").write_text(json.dumps({"cases": cases}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def data():
    """Counts of the training file and the length of its prompts as the trainer renders them."""
    from transformers import AutoTokenizer

    from dataset.lm_dataset import AgentRLDataset
    tok = AutoTokenizer.from_pretrained(str(REPO / "model"))
    opts = options()
    rows = read_rows()
    with_tools = [row for row in rows if row["gt"]]
    without = [row for row in rows if not row["gt"]]
    assert all(tools_of(row) for row in with_tools) and not any(tools_of(row) for row in without)

    def lengths(group):
        out = []
        for row in group:
            messages, tools = AgentRLDataset.parse_conversations(None, row["conversations"])
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools)
            out.append(len(tok(text, add_special_tokens=False)["input_ids"]))
        return sorted(out)

    def spread(v):
        return {"median": v[len(v) // 2], "nineteen_in_twenty_below": v[int(len(v) * 0.95)], "longest": v[-1],
                "share_longer_than_the_window": mean([x > opts["max_seq_len"] for x in v]),
                "share_that_three_full_turns_would_push_past_the_cap": mean([x + opts["max_turns"] * opts["max_gen_len"] > opts["max_total_len"] for x in v]),
                "share_longer_than_the_cap_alone": mean([x > opts["max_total_len"] for x in v])}

    # The clock: the tool keeps one fixed time per zone, and the data expects one of them for each clock question.
    agent = __import__("trainer.train_agent", fromlist=["TOOLS"])
    zone_of = {time_: zone for zone, time_ in agent.TIME_DATA.items()}
    question = question_of
    clock_rows = [row for row in with_tools if any(g in zone_of for g in row["gt"])]
    alone = [row for row in clock_rows if len(row["gt"]) == 1]
    times_of = {}
    for row in alone:
        times_of.setdefault(question(row), set()).add(row["gt"][0])
    default_time = agent.execute_tool("get_current_time", {})["datetime"]
    zone_words = [zone.lower() for zone in zone_of.values()] + ["时区", "timezone", "time zone"]
    # Rows that ask for the time and nothing else, with no earlier turns: is the whole input of one equal to that of another row that expects another time?
    times_of_input = {}
    for row in alone:
        times_of_input.setdefault(json.dumps(row["conversations"], ensure_ascii=False, sort_keys=True), []).append(row["gt"][0])
    shared = [times for times in times_of_input.values() if len(set(times)) > 1]
    # A question may also ask for the weather of a city that lies in one of the clock's zones.
    cities = {"Asia/Shanghai": ["shanghai", "上海", "beijing", "北京"], "America/New_York": ["new york", "纽约"], "Europe/London": ["london", "伦敦"],
              "Asia/Tokyo": ["tokyo", "东京"], "Europe/Paris": ["paris", "巴黎"], "Australia/Sydney": ["sydney", "悉尼"]}
    with_city = [(row, zone) for row in clock_rows for zone, words in cities.items() if any(w in question(row).lower() for w in words)]
    signatures = {json.dumps([t for t in tools_of(row) if t["function"]["name"] == "get_current_time"], ensure_ascii=False, sort_keys=True) for row in clock_rows}
    clock = {
        "rows": len(clock_rows),
        "rows_by_the_zone_whose_time_is_expected": {zone: sum(time_ in row["gt"] for row in clock_rows) for zone, time_ in agent.TIME_DATA.items()},
        "zone_the_tool_uses_when_none_is_given": zone_of[default_time],
        "rows_expecting_that_zone_s_time": sum(default_time in row["gt"] for row in clock_rows),
        "rows_whose_question_names_a_zone": sum(any(w in question(row).lower() for w in zone_words) for row in clock_rows),
        "rows_with_a_zone_named_in_any_message": sum(any(w in str(m["content"]).lower() for m in row["conversations"] for w in zone_words) for row in clock_rows),
        "different_signatures_of_the_clock_tool": len(signatures),
        "questions_that_also_name_a_city_in_one_of_the_zones": len(with_city),
        "of_those_expecting_the_time_of_that_city_s_zone": sum(agent.TIME_DATA[zone] in row["gt"] for row, zone in with_city),
        "rows_that_ask_for_the_time_and_nothing_else": len(alone),
        "different_questions_among_those": len(times_of),
        "of_those_questions_paired_with_every_zone_s_time": sum(len(v) == len(zone_of) for v in times_of.values()),
        "most_common_question_among_those": max(times_of, key=lambda q: sum(question(row) == q for row in alone)),
        "of_those_rows_with_an_input_identical_to_a_row_expecting_another_time": sum(len(times) for times in shared),
        "identical_inputs_paired_with_every_zone_s_time": sum(len(set(times)) == len(zone_of) for times in shared),
        "time_of_each_zone": agent.TIME_DATA,
    }
    clock["rows_asking_the_most_common_question"] = sum(question(row) == clock["most_common_question_among_those"] for row in alone)
    clock["times_expected_for_the_most_common_question"] = {
        zone_of[t]: sum(question(row) == clock["most_common_question_among_those"] and row["gt"][0] == t for row in alone) for t in sorted(zone_of)}

    # The converter: the data expects the true conversion, and the tool multiplies by a factor from its table.
    factors = agent.UNIT_DATA
    converted = {"temperature": {"rows": 0, "conversions": 0, "the_tool_returns_the_expected_value": 0, "the_true_conversion_is_the_expected_value": 0},
                 "other_units": {"rows": 0, "conversions": 0, "the_tool_returns_the_expected_value": 0, "the_true_conversion_is_the_expected_value": 0}}
    temperature_rows = set()
    for number, row in enumerate(with_tools):
        seen = set()
        for value, a, b in conversions_asked(question(row), factors):
            kind = "temperature" if a in ("celsius", "fahrenheit") else "other_units"
            seen.add(kind)
            converted[kind]["conversions"] += 1
            converted[kind]["the_tool_returns_the_expected_value"] += has_number(row["gt"], agent.execute_tool("unit_converter", {"value": value, "from_unit": a, "to_unit": b})["result"])
            converted[kind]["the_true_conversion_is_the_expected_value"] += has_number(row["gt"], true_conversion(value, a, b, factors))
        for kind in seen:
            converted[kind]["rows"] += 1
        if "temperature" in seen:
            temperature_rows.add(number)
    other_zone = {number for number, row in enumerate(with_tools) if any(g in zone_of and g != default_time for g in row["gt"])}
    example = next(c for row in with_tools for c in conversions_asked(question(row), factors) if c[1] == "fahrenheit" and c[0] > 32 and c[0] == int(c[0]))
    converted["example"] = {"value": example[0], "from_unit": example[1], "to_unit": example[2],
                            "the_tool_returns": agent.execute_tool("unit_converter", {"value": example[0], "from_unit": example[1], "to_unit": example[2]})["result"],
                            "the_data_expects": round(true_conversion(*example, factors), 4)}
    converted["factors"] = factors

    # The system turn: what stands before the first tool definition, and how long a definition is.
    before, definitions = [], []
    for row in with_tools[:400]:
        messages, tools = AgentRLDataset.parse_conversations(None, row["conversations"])
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools)
        start = rendered.index("<tools>\n") + len("<tools>\n")
        before.append(len(tok(rendered[:start], add_special_tokens=False)["input_ids"]))
        definitions += [len(tok(line, add_special_tokens=False)["input_ids"]) for line in rendered[start:rendered.index("\n</tools>")].split("\n")]
    definitions.sort()

    # The prompts kept for scoring: how they stand to the rest of the file and to the values no tool returns.
    scoring = None
    if PROMPTS.exists():
        kept_rows = read_rows(PROMPTS)
        kept_with = [row for row in kept_rows if row["gt"]]
        every = __import__("collections").Counter(question(row) for row in rows)
        every_pair = __import__("collections").Counter((question(row), tuple(row["gt"])) for row in rows)
        training = {question(row) for row in read_rows(TRAIN)} if TRAIN.exists() else set()
        clock_kept = [row for row in kept_with if any(g in zone_of for g in row["gt"])]
        scoring = {
            "prompts": len(kept_rows), "with_tools": len(kept_with),
            "with_tools_whose_question_is_in_another_row_of_the_file": sum(every[question(row)] > 1 for row in kept_with),
            "of_those_with_the_same_values_there": sum(every_pair[(question(row), tuple(row["gt"]))] > 1 for row in kept_with),
            "whose_question_is_in_the_training_file_of_this_machine": sum(question(row) in training for row in kept_rows),
            "with_a_clock_value": len(clock_kept),
            "expecting_the_time_of_another_zone_than_the_default": sum(any(g in zone_of and g != default_time for g in row["gt"]) for row in clock_kept),
            "with_a_temperature_conversion": sum(any(c[1] in ("celsius", "fahrenheit") for c in conversions_asked(question(row), factors)) for row in kept_with),
            "with_a_value_the_right_tool_does_not_return": sum(
                any(g in zone_of and g != default_time for g in row["gt"]) or any(c[1] in ("celsius", "fahrenheit") for c in conversions_asked(question(row), factors))
                for row in kept_with),
        }

    # The model this trainer starts from was fine-tuned on lesson 8's file. Which user messages of this file stand in that one?
    fine_tuning, met = REPO / "dataset" / "sft_t2t_mini.jsonl", None
    if fine_tuning.exists():
        wanted = {m["content"] for row in rows for m in row["conversations"] if m["role"] == "user"}
        there = set()
        with open(fine_tuning, encoding="utf-8") as f:
            for line in f:
                there.update(m["content"] for m in json.loads(line)["conversations"] if m["role"] == "user" and m["content"] in wanted)
        opening = lambda row: [m["content"] for m in row["conversations"] if m["role"] == "user"][0]  # noqa: E731
        earlier = [row for row in with_tools if len(row["conversations"]) > 3]
        met = {
            "file": "dataset/sft_t2t_mini.jsonl",
            "rows_without_tools_whose_question_is_there": sum(question(row) in there for row in without),
            "rows_with_tools_whose_question_is_there": sum(question(row) in there for row in with_tools),
            "rows_with_tools_and_earlier_turns": len(earlier),
            "of_those_opening_with_a_message_from_there": sum(opening(row) in there for row in earlier),
        }
        if scoring is not None:
            met["scoring_prompts_without_tools_whose_question_is_there"] = sum(question(row) in there for row in kept_rows if not row["gt"])
            met["scoring_prompts_with_tools_whose_question_is_there"] = sum(question(row) in there for row in kept_with)

    random.seed(0)
    sample = lambda group: random.sample(group, 4000)  # noqa: E731
    temperature = lambda row: sum(str(g).endswith("°C") for g in row["gt"])  # noqa: E731
    out = {
        "rows": len(rows), "with_tools": len(with_tools), "without_tools": len(without),
        "values_per_row": {str(n): sum(len(row["gt"]) == n for row in with_tools) for n in range(1, 7)},
        "tools_offered_per_row": {str(n): sum(len(tools_of(row)) == n for row in with_tools) for n in range(1, 7)},
        "rows_with_earlier_turns": {"with_tools": sum(len(row["conversations"]) > 3 for row in with_tools),
                                    "without_tools": sum(len(row["conversations"]) > 2 for row in without)},
        "rows_with_a_temperature_among_the_values": sum(temperature(row) > 0 for row in with_tools),
        "rows_with_a_call_written_by_the_assistant": sum(any("<tool_call>" in m["content"] for m in row["conversations"] if m["role"] == "assistant") for row in rows),
        "prompt_tokens": {"sampled_rows_of_each_kind": 4000, "with_tools": spread(lengths(sample(with_tools))), "without_tools": spread(lengths(sample(without)))},
        "tools_in_the_trainer": [t["function"]["name"] for t in agent.TOOLS],
        "clock": clock,
        "converter": converted,
        "rows_with_a_value_the_right_tool_does_not_return": len(temperature_rows | other_zone),
        "system_turn": {"rows_looked_at": 400, "tokens_before_the_first_tool_definition": {"fewest": min(before), "median": sorted(before)[len(before) // 2], "most": max(before)},
                        "tokens_of_a_tool_definition": {"shortest": definitions[0], "median": definitions[len(definitions) // 2], "longest": definitions[-1]}},
        "scoring_prompts": scoring,
        "met_in_the_fine_tuning_file": met,
    }
    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / "data.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def observations_of(agent, turn_text, tools):
    """What the trainer's mock tools answer to the calls of one turn, as rollout_single computes it: a result, or an error for a call it does not run."""
    valid_names = {t["function"]["name"] for t in tools} if tools else set()
    return [json.dumps(agent.execute_tool(call["name"], call["arguments"], valid_names), ensure_ascii=False)[:2048] for call in agent.parse_tool_calls(turn_text)]


def rollouts_of(s, model, rows, seed=0):
    """Groups of rollouts on the scoring prompts, as rl_train_epoch makes them for a batch of one prompt, with their rewards."""
    torch, agent, opts, tok = s.torch, s.agent, s.opts, s.tok
    random.seed(seed)
    torch.manual_seed(seed)
    engine = s.Recorded(model)
    group = opts["num_generations"]
    out = []
    started = time.time()
    for number, row in enumerate(rows):
        messages, tools = s.parse(None, row["conversations"])
        engine.turns.clear()
        with torch.no_grad():
            completions, contexts, prompt_ids, response_ids, masks, old_logps, turn_outputs, unfinished = agent.rollout_batch(
                engine, tok, [messages], [tools], group, max_turns=opts["max_turns"], max_new_tokens=opts["max_gen_len"],
                thinking_ratio=opts["thinking_ratio"], device="cpu")
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools)
        s.reward_model_scores.clear()
        rewards = agent.calculate_rewards([prompt], completions, [row["gt"]], [tools], group, s.reward_model, device="cpu",
                                          turn_outputs_batch=turn_outputs, unfinished_batch=unfinished).tolist()
        scores = list(s.reward_model_scores)
        turns = list(engine.turns)
        records = []
        for j in range(group):
            mine, turns = turns[:len(turn_outputs[j])], turns[len(turn_outputs[j]):]
            score = scores.pop(0) if not any(agent.parse_tool_calls(t.split("</think>", 1)[-1]) for t in turn_outputs[j]) else None
            parts, total, facts = parts_of_the_reward(agent, completions[j], turn_outputs[j], unfinished[j], row["gt"], tools, score)
            assert abs(total - rewards[j]) < 1e-4, (total, rewards[j], parts)
            written = sum(t["tokens"] for t in mine)
            end_tokens = sum(t["ended_by_the_end_token"] for t in mine)
            assert sum(masks[j]) == written - end_tokens, (sum(masks[j]), written, end_tokens)
            records.append({
                "reward": rewards[j], "parts": parts, **facts, "unfinished": unfinished[j],
                "thinking_opened": tok.decode(prompt_ids[j]).endswith("<think>\n"),
                "turns": [{"tokens": t["tokens"], "ended_by_the_end_token": t["ended_by_the_end_token"], "text": text,
                           "tool_results": observations_of(agent, text, tools)} for t, text in zip(mine, turn_outputs[j])],
                "tokens": {"prompt": len(prompt_ids[j]), "written_and_in_the_loss": sum(masks[j]), "end_tokens_written": end_tokens,
                           "tool_results_and_template": len(response_ids[j]) - written,
                           "longer_than_the_cap_of_the_training_pass": len(prompt_ids[j]) + len(response_ids[j]) > opts["max_total_len"]},
            })
        assert not turns and not scores
        out.append({"kind": "with tools" if row["gt"] else "without tools", "values": row["gt"], "offered": [t["function"]["name"] for t in tools or []],
                    "question": messages[-1]["content"], "earlier_messages": len(messages) - 1 - bool(tools), "rollouts": records})
        print(number + 1, len(rows), out[-1]["kind"], [round(r, 2) for r in rewards], f"{time.time() - started:.0f}s", flush=True)
    return out


def score(only=None, quick=False):
    s = setup()
    rows = read_rows(PROMPTS)
    if quick:
        rows = rows[:2] + rows[-2:]
        s.opts["max_gen_len"] = 96
    PARTS.mkdir(parents=True, exist_ok=True)
    for key, (label, path) in MODELS.items():
        target = PARTS / f"score_{key}{'_quick' if quick else ''}.json"
        if (only and key != only) or target.exists() or not path.exists():
            continue
        print("scoring", key, flush=True)
        prompts = rollouts_of(s, s.build(path), rows)
        target.write_text(json.dumps({"model": label, "weights": str(path.relative_to(REPO)).replace("\\", "/"), "longest_turn": s.opts["max_gen_len"],
                                      "prompts": prompts}, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def kept():
    """Rollouts of the weights kept during the lesson's run on a few scoring prompts, made as the trainer makes them and not scored."""
    s = setup(with_reward_model=False)
    torch, agent, opts, tok = s.torch, s.agent, s.opts, s.tok
    rows = read_rows(PROMPTS)
    rows = rows[:KEPT_PROMPTS] + rows[-KEPT_PROMPTS:]
    group = opts["num_generations"]
    out = {}
    for name in LESSON_RUNS:
        for path in sorted((RUNS / name).glob("step_*.pth"), key=lambda f: int(f.stem.split("_")[1])):
            random.seed(0)
            torch.manual_seed(0)
            engine = s.Recorded(s.build(path))
            prompts = []
            for row in rows:
                messages, tools = s.parse(None, row["conversations"])
                engine.turns.clear()
                with torch.no_grad():
                    _, _, prompt_ids, _, _, _, turn_outputs, _ = agent.rollout_batch(
                        engine, tok, [messages], [tools], group, max_turns=opts["max_turns"], max_new_tokens=opts["max_gen_len"],
                        thinking_ratio=opts["thinking_ratio"], device="cpu")
                turns, records = list(engine.turns), []
                for j in range(group):
                    mine, turns = turns[:len(turn_outputs[j])], turns[len(turn_outputs[j]):]
                    records.append({"thinking_opened": tok.decode(prompt_ids[j]).endswith("<think>\n"),
                                    "turns": [{"tokens": t["tokens"], "ended_by_the_end_token": t["ended_by_the_end_token"], "text": text}
                                              for t, text in zip(mine, turn_outputs[j])]})
                prompts.append({"kind": "with tools" if row["gt"] else "without tools", "question": messages[-1]["content"], "rollouts": records})
                print(name, path.stem, len(prompts), len(rows), [sum(t["tokens"] for t in r["turns"]) for r in records], flush=True)
            out.setdefault(name, {})[path.stem.split("_")[1]] = prompts
    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / "kept.json").write_text(json.dumps({"longest_turn": opts["max_gen_len"], "runs": out}, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def update(quick=False):
    """The first steps of the trainer's own loop from the starting weights, on the prompts a default run opens with, with what each step computes."""
    s = setup()
    torch, agent, opts, tok = s.torch, s.agent, s.opts, s.tok
    import torch.nn.functional as F
    from torch import optim
    from torch.optim.lr_scheduler import CosineAnnealingLR

    from trainer.rollout_engine import compute_per_token_logps
    rows = read_rows()
    steps = 2 if quick else UPDATE_STEPS
    if quick:
        opts["max_gen_len"] = 96
    agent.setup_seed(42)  # the order of a default run's first epoch
    order = torch.randperm(len(rows)).tolist()[:steps * opts["batch_size"]]
    batches = []
    for i in range(0, len(order), opts["batch_size"]):
        parsed = [s.parse(None, rows[j]["conversations"]) for j in order[i:i + opts["batch_size"]]]
        batches.append({"messages": [p[0] for p in parsed], "tools": [p[1] for p in parsed], "gt": [rows[j]["gt"] for j in order[i:i + opts["batch_size"]]]})

    model, reference = s.build(MODELS["start"][1]), s.build(MODELS["start"][1]).eval().requires_grad_(False)
    total_steps = math.ceil(len(rows) / opts["batch_size"])
    optimizer = optim.AdamW(model.parameters(), lr=opts["learning_rate"])
    agent.args = SimpleNamespace(device="cpu", num_generations=opts["num_generations"], max_gen_len=opts["max_gen_len"], thinking_ratio=opts["thinking_ratio"],
                                 max_total_len=opts["max_total_len"], debug_mode=False, loss_type=opts["loss_type"], epsilon=opts["epsilon"],
                                 epsilon_high=opts["epsilon_high"], beta=opts["beta"], accumulation_steps=opts["accumulation_steps"],
                                 grad_clip=opts["grad_clip"], log_interval=1, save_interval=10 ** 9, epochs=1)
    agent.tokenizer, agent.model, agent.autocast_ctx, agent.lm_config = tok, model, nullcontext(), s.config
    agent.optimizer, agent.scheduler = optimizer, CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=opts["learning_rate"] / 10)
    engine = s.Recorded(model)
    seen, records, logged, norms = {}, [], [], []
    group, eos, pad, cap = opts["num_generations"], tok.eos_token_id, tok.pad_token_id, opts["max_total_len"]

    original_rollouts, original_rewards, original_clip = agent.rollout_batch, agent.calculate_rewards, torch.nn.utils.clip_grad_norm_

    def rollouts(*a, **kw):
        engine.turns.clear()
        seen["rollouts"] = original_rollouts(*a, **kw)
        seen["turns"] = list(engine.turns)
        return seen["rollouts"]

    def rewards_and_a_second_look(prompts, completions, gt_batch, tools_batch, num_gen, reward_model=None, **kw):
        rewards = original_rewards(prompts, completions, gt_batch, tools_batch, num_gen, reward_model, **kw)
        _, _, P, R, M, O, turn_outputs, _ = seen["rollouts"]
        # The same packing as rl_train_epoch, before the weights move, written out so that every tensor can be looked at.
        packed, truncated = [], 0
        for p, r, m, old in zip(P, R, M, O):
            ids, mask, old_logps = p + r, [0] * len(p) + m, [0.0] * max(len(p) - 1, 0) + old
            if len(ids) > cap:
                truncated += 1
                ids, mask = ids[-cap:], mask[-cap:]
                old_logps = old_logps[-(len(ids) - 1):]
            packed.append((ids, mask, old_logps))
        longest = max(len(ids) for ids, _, _ in packed)
        lengths = torch.tensor([len(ids) for ids, _, _ in packed])
        input_ids = torch.tensor([ids + [pad] * (longest - len(ids)) for ids, _, _ in packed])
        response_mask = torch.tensor([mask + [0] * (longest - len(mask)) for _, mask, _ in packed], dtype=torch.float32)
        old = torch.tensor([o + [0.0] * (longest - 1 - len(o)) for _, _, o in packed], dtype=torch.float32)
        full_mask = (torch.arange(longest).unsqueeze(0) < lengths.unsqueeze(1)).long()
        with torch.no_grad():
            logits = model(input_ids, attention_mask=full_mask).logits[:, :-1, :]
            new = F.log_softmax(logits, dim=-1).gather(2, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            ref = compute_per_token_logps(reference, input_ids, input_ids.size(1) - 1, attention_mask=full_mask)
        completion_mask = response_mask[:, 1:]
        is_eos = (input_ids[:, 1:] == eos) & completion_mask.bool()
        eos_idx = torch.full((completion_mask.size(0),), completion_mask.size(1) - 1, dtype=torch.long)
        has_eos = is_eos.any(dim=1)
        eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
        completion_mask = completion_mask * (torch.arange(completion_mask.size(1)).unsqueeze(0) <= eos_idx.unsqueeze(1)).float()
        counts = completion_mask.sum(dim=1)
        grouped = rewards.view(-1, group)
        spread = grouped.std(dim=1, unbiased=False)
        advantages = (rewards - grouped.mean(dim=1).repeat_interleave(group)) / (spread.repeat_interleave(group) + 1e-4)
        difference = ref - new
        kl = torch.exp(difference) - difference - 1
        ratio = torch.exp(new - old)
        if opts["loss_type"] == "cispo":
            per_token = -(torch.clamp(ratio, max=opts["epsilon_high"]) * advantages.unsqueeze(1) * new - opts["beta"] * kl)
        else:
            clipped = torch.clamp(ratio, 1 - opts["epsilon"], 1 + opts["epsilon"])
            per_token = -(torch.min(ratio * advantages.unsqueeze(1), clipped * advantages.unsqueeze(1)) - opts["beta"] * kl)
        valid = counts > 0
        loss = ((per_token * completion_mask).sum(dim=1)[valid] / counts[valid].clamp(min=1)).mean().item() if valid.any() else 0.0
        in_loss = completion_mask.bool()
        written = [sum(t["tokens"] for t in turns) for turns in split_turns(seen["turns"], turn_outputs)]
        records.append({
            "prompts_with_tools": sum(bool(g) for g in gt_batch), "sequences": len(packed), "longest_sequence": longest,
            "sequences_cut_to_the_cap": truncated, "tokens_in_the_pass": int(lengths.sum()), "padding_tokens": int(longest * len(packed) - lengths.sum()),
            "prompt_tokens": sum(len(p) for p in P), "tokens_the_model_wrote": sum(written), "tokens_in_the_loss": int(counts.sum()),
            "end_tokens_the_model_wrote": sum(t["ended_by_the_end_token"] for t in seen["turns"]),
            "tool_result_and_template_tokens": sum(len(r) for r in R) - sum(written),
            "sequences_where_the_end_token_test_fires": int(has_eos.sum()),
            "rewards": [round(x, 4) for x in rewards.tolist()], "advantages": [round(x, 4) for x in advantages.tolist()],
            "groups_with_one_reward_four_times": int((spread == 0).sum()), "groups": int(spread.numel()),
            "largest_ratio_away_from_one": float((ratio[in_loss] - 1).abs().max()) if in_loss.any() else None,
            "largest_gap_to_the_reference_in_nats": float(difference[in_loss].abs().max()) if in_loss.any() else None,
            "loss_recomputed": loss,
        })
        return rewards

    def clip(parameters, limit, *a, **kw):
        norms.append(float(original_clip(parameters, limit, *a, **kw)))
        return norms[-1]

    agent.rollout_batch, agent.calculate_rewards, agent.Logger = rollouts, rewards_and_a_second_look, logged.append
    torch.nn.utils.clip_grad_norm_ = clip
    try:
        agent.rl_train_epoch(0, batches, 10 ** 9, engine, reference, s.reward_model)
    finally:
        agent.rollout_batch, agent.calculate_rewards, torch.nn.utils.clip_grad_norm_ = original_rollouts, original_rewards, original_clip
    lines = [line for line in logged if "Loss:" in line]
    assert len(lines) == len(records) == len(norms) == steps, (len(lines), len(records), len(norms))
    for record, line, norm in zip(records, lines, norms):
        record["loss_the_trainer_logged"] = float(re.search(r"Loss:(-?[\d.]+)", line).group(1))
        record["mean_reward_the_trainer_logged"] = float(re.search(r"Reward:(-?[\d.]+)", line).group(1))
        record["gradient_size_before_the_clip"] = norm
        record["log_line"] = line
        print(json.dumps({k: v for k, v in record.items() if k not in ("rewards", "advantages")}), flush=True)
    out = {"steps": records, "batch_size": opts["batch_size"], "group": group, "learning_rate": opts["learning_rate"], "clip": opts["grad_clip"],
           "cap_of_the_training_pass": cap, "loss_type": opts["loss_type"], "longest_turn": opts["max_gen_len"],
           "largest_gap_between_the_logged_and_the_recomputed_loss": max(abs(r["loss_recomputed"] - r["loss_the_trainer_logged"]) for r in records)}
    (PARTS / f"update{'_quick' if quick else ''}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("largest gap between the logged and the recomputed loss", out["largest_gap_between_the_logged_and_the_recomputed_loss"])


def calls_in(text):
    """The calls of one turn, as the trainer's parse_tool_calls reads them (repeated here so that gathering needs no model)."""
    out = []
    for body in re.findall(r"<tool_call>(.*?)</tool_call>", text.split("</think>", 1)[-1], re.DOTALL):
        try:
            parsed = json.loads(body.strip())
        except Exception:
            continue
        if not isinstance(parsed, dict):
            continue
        arguments = parsed.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (ValueError, RecursionError):
                arguments = {}
        parsed["name"], parsed["arguments"] = str(parsed.get("name", "")), arguments if isinstance(arguments, dict) else {}
        out.append(parsed)
    return out


def error_of(tool_result):
    """Which of the trainer's errors a tool result is, or None for a result of the tool."""
    opening = '{"error": "'
    if not tool_result.startswith(opening):
        return None
    kind = next((name for name, words in TOOL_ERRORS.items() if tool_result[len(opening):].startswith(words)), None)
    assert kind, tool_result
    return kind


def final_answer(rollout):
    return rollout["turns"][-1]["text"].split("</think>")[-1]


def weather_calls_by_turn(rollout):
    """The weather calls of each turn, each as its arguments in a fixed spelling."""
    return [[json.dumps(c.get("arguments"), ensure_ascii=False, sort_keys=True) for c in calls_in(t["text"]) if c.get("name") == "get_current_weather"] for t in rollout["turns"]]


def summary(prompts, facts=None, cap=None):
    """What a set of scoring prompts shows for one model. Rewards are averaged within a prompt first; the standard error is over prompts.

    facts is the record of the data counts (the clock's times and the converter's factors), cap the longest sequence of the training pass.
    """
    if not prompts:
        return None
    rollouts = [r for p in prompts for r in p["rollouts"]]
    share = lambda flags: mean([float(bool(f)) for f in flags])  # noqa: E731
    per_prompt = [mean([r["reward"] for r in p["rollouts"]]) for p in prompts]
    spreads = [(sum((r["reward"] - m) ** 2 for r in p["rollouts"]) / len(p["rollouts"])) ** 0.5 for p, m in zip(prompts, per_prompt)]
    turns = [t for r in rollouts for t in r["turns"]]
    with_call = [r for r in rollouts if r["calls"] > 0]
    without = [r for r in rollouts if r["calls"] == 0]
    terms = {}
    for branch, group in (("with a call", with_call), ("without a call", without)):
        names = sorted({k for r in group for k in r["parts"]})
        terms[branch] = {k: mean([r["parts"].get(k, 0.0) for r in group]) for k in names}
    out = {
        "prompts": len(prompts), "rollouts": len(rollouts),
        "reward": mean(per_prompt), "reward_standard_error": stderr(per_prompt),
        "share_with_a_call": share(r["calls"] > 0 for r in rollouts),
        "share_with_the_highest_reward": share(r["reward"] > 3.0 - 1e-6 for r in rollouts),
        "reward_with_a_call": mean([r["reward"] for r in with_call]), "reward_without_a_call": mean([r["reward"] for r in without]),
        "rollouts_with_a_call": len(with_call), "rollouts_without_a_call": len(without),
        "mean_terms": terms,
        "turns_per_rollout": mean([len(r["turns"]) for r in rollouts]), "tokens_per_turn": mean([t["tokens"] for t in turns]),
        "share_of_turns_cut_by_the_cap": share(not t["ended_by_the_end_token"] for t in turns),
        "tokens_written_per_rollout": mean([sum(t["tokens"] for t in r["turns"]) for r in rollouts]),
        "share_of_groups_with_one_reward": share(s == 0 for s in spreads), "mean_spread_within_a_group": mean(spreads),
        "share_with_thinking_opened": share(r["thinking_opened"] for r in rollouts),
        "tokens": {k: mean([r["tokens"][k] for r in rollouts]) for k in ("prompt", "written_and_in_the_loss", "end_tokens_written", "tool_results_and_template")},
        "share_longer_than_the_cap_of_the_training_pass": share(r["tokens"]["longer_than_the_cap_of_the_training_pass"] for r in rollouts),
    }
    # What the rollout answered to the calls it met: a tool's result, or one of the trainer's errors.
    answers = [error_of(x) for t in turns for x in t["tool_results"]]
    out["tool_results"] = {"calls_answered": len(answers), "with_a_result": sum(a is None for a in answers),
                           "with_an_error": {name: sum(a == name for a in answers) for name in TOOL_ERRORS},
                           "rollouts_with_an_error": sum(any(error_of(x) for t in r["turns"] for x in t["tool_results"]) for r in rollouts)}
    if prompts[0]["kind"] == "with tools":
        found = [r.get("values_found", 0) / len(p["values"]) for p in prompts for r in p["rollouts"]]
        per_prompt_found = [mean([r.get("values_found", 0) / len(p["values"]) for r in p["rollouts"]]) for p in prompts]
        repeated, extra_weather, weather_rollouts, weather_loops = [], [], 0, []
        looping = [r for r in rollouts if LOOP.search(final_answer(r))]
        for p in prompts:
            temperatures = sum(str(v).endswith("°C") for v in p["values"])
            for r in p["rollouts"]:
                if temperatures:
                    weather_loops.append(bool(LOOP.search(final_answer(r))))
                made = [json.dumps(c, ensure_ascii=False, sort_keys=True) for t in r["turns"] for c in calls_in(t["text"])]
                repeated.append(len(made) > len(set(made)))
                if temperatures:
                    weather_rollouts += 1
                    extra_weather.append(sum(c.get("name") == "get_current_weather" for t in r["turns"] for c in calls_in(t["text"])) > temperatures)
        out.update({
            "share_of_values_found": mean(found), "share_of_values_found_standard_error": stderr(per_prompt_found),
            "share_with_every_value_found": share(r.get("values_found", 0) == len(p["values"]) for p in prompts for r in p["rollouts"]),
            "share_with_as_many_counted_calls_as_values": share(r.get("gap") == 0 for r in rollouts),
            "share_unfinished": share(r["unfinished"] for r in rollouts),
            "share_calling_a_tool_not_offered": share(any(not c["offered"] for c in r.get("called", [])) for r in rollouts),
            "calls_per_rollout": mean([r["calls"] for r in rollouts]), "counted_calls_per_rollout": mean([r.get("counted_calls", 0) for r in rollouts]),
            "values_per_prompt": mean([len(p["values"]) for p in prompts]),
            "share_repeating_a_call_word_for_word": share(repeated),
            "rollouts_on_prompts_with_a_temperature": weather_rollouts,
            "share_of_those_with_more_weather_calls_than_temperatures": share(extra_weather) if extra_weather else None,
            "share_of_those_whose_final_answer_loops": share(weather_loops) if weather_loops else None,
            "rollouts_whose_final_answer_loops": len(looping),
            "of_those_on_prompts_with_a_temperature": sum(weather_loops),
            "what_they_repeat": sorted(((unit, count) for unit, count in __import__("collections").Counter(LOOP.search(final_answer(r)).group(1) for r in looping).items()), key=lambda x: -x[1]),
            "of_those_at_the_highest_reward": sum(r["reward"] > 3.0 - 1e-6 for r in looping),
            "mean_repetition_term_of_those": mean([r["parts"].get("repetition", 0.0) for r in looping]) if looping else None,
        })
        # Values found, counted over values and not as the mean of each rollout's share.
        out["share_of_all_values_found"] = sum(r.get("values_found", 0) for r in rollouts) / sum(len(p["values"]) for p in prompts for r in p["rollouts"])
        # The looping answers again: do they end, are they charged, and how do they score beside the other weather answers?
        weather = [r for p in prompts if any(str(v).endswith("°C") for v in p["values"]) for r in p["rollouts"]]
        others = [r for r in weather if not LOOP.search(final_answer(r))]
        capped = [t for r in rollouts for t in r["turns"] if not t["ended_by_the_end_token"]]
        longer = [r for r in rollouts if LONG_LOOP.search(final_answer(r)) and not LOOP.search(final_answer(r))]
        out["loops"] = {
            "rollouts": len(looping),
            "whose_last_turn_never_ends": sum(not r["turns"][-1]["ended_by_the_end_token"] for r in looping),
            "turns_of_all_rollouts_cut_by_the_cap": len(capped),
            "with_a_repetition_penalty": sum(r["parts"].get("repetition", 0.0) < 0 for r in looping),
            "at_the_highest_reward": sum(r["reward"] > 3.0 - 1e-6 for r in looping),
            "mean_reward": mean([r["reward"] for r in looping]) if looping else None,
            "other_weather_answers": len(others),
            "mean_reward_of_the_other_weather_answers": mean([r["reward"] for r in others]) if others else None,
            "share_of_the_other_weather_answers_at_the_highest_reward": share(r["reward"] > 3.0 - 1e-6 for r in others) if others else None,
            "answers_repeating_a_longer_passage_instead": len(longer),
            "of_those_on_prompts_with_a_temperature": sum(r in weather for r in longer),
            "of_those_with_a_repetition_penalty": sum(r["parts"].get("repetition", 0.0) < 0 for r in longer),
        }
        # The surplus weather call: is it the same call again, and is it written beside the first or after its result?
        surplus = [r for p in prompts for r in p["rollouts"]
                   if sum(len(turn) for turn in weather_calls_by_turn(r)) > sum(str(v).endswith("°C") for v in p["values"]) > 0]
        only_weather = [r for p in prompts if len(p["values"]) == 2 and sum(str(v).endswith("°C") for v in p["values"]) == 1 for r in p["rollouts"]]
        out["surplus_weather_calls"] = {
            "rollouts": len(surplus),
            "repeating_one_weather_call_word_for_word": sum(len(made) > len(set(made)) for made in ([c for turn in weather_calls_by_turn(r) for c in turn] for r in surplus)),
            "with_the_same_call_twice_in_the_first_turn": sum(len(first) > len(set(first)) for first in (weather_calls_by_turn(r)[0] for r in surplus)),
            "calling_again_only_in_a_later_turn": sum(all(len(turn) <= 1 for turn in weather_calls_by_turn(r)) for r in surplus),
            "unfinished": sum(r["unfinished"] for r in surplus),
            "rollouts_on_prompts_whose_only_values_are_one_city_s_weather": len(only_weather),
            "of_those_with_exactly_two_calls": sum(r["calls"] == 2 for r in only_weather),
            "rollouts_with_a_call": len(with_call),
            "of_those_with_as_many_counted_calls_as_values": sum(r.get("gap") == 0 for r in with_call),
        }
        if cap:
            over = [sum(r["tokens"][k] for k in ("prompt", "written_and_in_the_loss", "end_tokens_written", "tool_results_and_template")) - cap
                    for r in rollouts if r["tokens"]["longer_than_the_cap_of_the_training_pass"]]
            out["tokens_cut_from_the_start"] = {"rollouts": len(over), "fewest": min(over), "most": max(over)} if over else {"rollouts": 0, "fewest": None, "most": None}
        if facts:
            # Values that the right tool, called as the question asks, does not return.
            times, factors = facts["clock"]["time_of_each_zone"], facts["converter"]["factors"]
            default = times[facts["clock"]["zone_the_tool_uses_when_none_is_given"]]
            is_clock = lambda p: any(v in times.values() for v in p["values"])  # noqa: E731
            part = lambda group: None if not group else {  # noqa: E731
                "prompts": len(group), "reward": mean([mean([r["reward"] for r in p["rollouts"]]) for p in group]),
                "share_of_values_found": mean([r.get("values_found", 0) / len(p["values"]) for p in group for r in p["rollouts"]]),
                "share_with_the_highest_reward": share(r["reward"] > 3.0 - 1e-6 for p in group for r in p["rollouts"])}
            other_zone = [p for p in prompts if any(v in times.values() and v != default for v in p["values"])]
            clock_calls = [c for p in prompts if is_clock(p) for r in p["rollouts"] for t in r["turns"] for c in calls_in(t["text"]) if c.get("name") == "get_current_time"]
            zone_asked = lambda c: (c.get("arguments") if isinstance(c.get("arguments"), dict) else {}).get("timezone", facts["clock"]["zone_the_tool_uses_when_none_is_given"])  # noqa: E731
            temperature = [(p, [c for c in conversions_asked(p["question"], factors) if c[1] in ("celsius", "fahrenheit")]) for p in prompts]
            temperature = [(p, cs) for p, cs in temperature if cs]
            out["values_no_tool_returns"] = {
                "with_a_clock_value": part([p for p in prompts if is_clock(p)]),
                "without_a_clock_value": part([p for p in prompts if not is_clock(p)]),
                "prompts_expecting_another_zone_s_time": len(other_zone),
                "rollouts_on_those": sum(len(p["rollouts"]) for p in other_zone),
                "of_those_with_the_expected_time_in_the_answer": sum(
                    any(v in final_answer(r) for v in p["values"] if v in times.values() and v != default) for p in other_zone for r in p["rollouts"] if not r["unfinished"]),
                "clock_calls": len(clock_calls),
                "of_those_for_the_default_zone": sum(zone_asked(c) == facts["clock"]["zone_the_tool_uses_when_none_is_given"] for c in clock_calls),
                "prompts_with_a_temperature_conversion": len(temperature),
                "rollouts_on_those_prompts": sum(len(p["rollouts"]) for p, _ in temperature),
                "of_those_with_the_expected_value_in_the_answer": sum(
                    any(has_number(re.findall(r"-?\d+(?:\.\d+)?", final_answer(r)), true_conversion(*c, factors)) for c in cs) for p, cs in temperature for r in p["rollouts"]),
                "of_those_with_the_converter_s_value_in_the_answer": sum(
                    any(has_number(re.findall(r"-?\d+(?:\.\d+)?", final_answer(r)), round(c[0] * factors[f"{c[1]}_{c[2]}"], 4)) for c in cs) for p, cs in temperature for r in p["rollouts"]),
            }
    return out


def looping_answers(prompt):
    """The share of a prompt's rollouts whose final answer loops."""
    return mean([float(bool(LOOP.search(final_answer(r)))) for r in prompt["rollouts"]])


def surplus_weather_calls(prompt):
    """The share of a prompt's rollouts that call the weather tool more often than the prompt has temperatures to report."""
    temperatures = sum(str(v).endswith("°C") for v in prompt["values"])
    return mean([float(sum(c.get("name") == "get_current_weather" for t in r["turns"] for c in calls_in(t["text"])) > temperatures) for r in prompt["rollouts"]])


def paired(a, b, key=lambda p: mean([r["reward"] for r in p["rollouts"]])):
    """Difference b minus a over the same prompts, with its standard error."""
    differences = [key(q) - key(p) for p, q in zip(a, b)]
    return {"prompts": len(differences), "difference": mean(differences), "standard_error": stderr(differences)}


def kinds_of_rollout(prompts):
    """Sorts rollouts by what they hold: no text at all, a text most of which is one character, or anything else."""
    def kind(rollouts):
        if not rollouts:
            return {"rollouts": 0}
        terms = sorted({k for r in rollouts for k in r["parts"]})
        return {"rollouts": len(rollouts), "reward": mean([r["reward"] for r in rollouts]),
                "mean_terms": {k: mean([r["parts"].get(k, 0.0) for r in rollouts]) for k in terms},
                "with_thinking_opened": sum(r["thinking_opened"] for r in rollouts),
                "of_one_turn": sum(len(r["turns"]) == 1 for r in rollouts),
                "whose_last_turn_ends": sum(r["turns"][-1]["ended_by_the_end_token"] for r in rollouts),
                "fewest_tokens": min(sum(t["tokens"] for t in r["turns"]) for r in rollouts),
                "most_tokens": max(sum(t["tokens"] for t in r["turns"]) for r in rollouts)}

    def sort(chosen):
        rollouts = [r for p in chosen for r in p["rollouts"]]
        texts = ["".join(t["text"] for t in r["turns"]) for r in rollouts]
        empty = [r for r, text in zip(rollouts, texts) if not text.strip()]
        # The most frequent character of a text, and the share of the text's characters that it makes up.
        top = [Counter(text).most_common(1)[0] if text.strip() else None for text in texts]
        runs = [(r, text, c) for r, text, c in zip(rollouts, texts, top) if c and c[1] > len(text) / 2]
        out = {"rollouts": len(rollouts), "with_thinking_opened": sum(r["thinking_opened"] for r in rollouts),
               "empty": kind(empty), "mostly_one_character": kind([r for r, _, _ in runs]),
               "other": len(rollouts) - len(empty) - len(runs)}
        if runs:
            shares = [c[1] / len(text) for _, text, c in runs]
            # Where the unbroken run of that character begins: the characters written before three of it in a row.
            before = [text.find(c[0] * 3) for _, text, c in runs]
            out["mostly_one_character"].update({
                "characters": [[c, k] for c, k in Counter(c[0] for _, _, c in runs).most_common(3)],
                "smallest_share_of_the_text": min(shares), "mean_share_of_the_text": mean(shares),
                "fewest_characters": min(len(text) for _, text, _ in runs), "most_characters": max(len(text) for _, text, _ in runs),
                "characters_before_the_run": {"fewest": min(before), "median": sorted(before)[len(before) // 2], "most": max(before)}})
        return out

    return {"all": sort(prompts), "with_tools": sort([p for p in prompts if p["kind"] == "with tools"]),
            "without_tools": sort([p for p in prompts if p["kind"] == "without tools"])}


def rollouts_of_the_kept_weights(name):
    """For the weights kept at each step of a run: how many different texts their rollouts on a few prompts are."""
    part = PARTS / "kept.json"
    if not part.exists() or name not in json.loads(part.read_text(encoding="utf-8"))["runs"]:
        return None
    kept = json.loads(part.read_text(encoding="utf-8"))
    out = []
    for step, prompts in kept["runs"][name].items():
        groups = [["".join(t["text"] for t in r["turns"]) for r in p["rollouts"]] for p in prompts]
        texts = [text for group in groups for text in group]
        at_the_limit = [r for p in prompts for r in p["rollouts"]
                        if len(r["turns"]) == 1 and r["turns"][0]["tokens"] == kept["longest_turn"] and not r["turns"][0]["ended_by_the_end_token"]]
        frequent = Counter(Counter(text).most_common(1)[0][0] for text in texts if text.strip())
        entry = {"step": int(step), "prompts": len(prompts), "rollouts": len(texts), "of_one_turn_at_the_limit": len(at_the_limit),
                 "with_no_text": sum(not text.strip() for text in texts), "different_texts": len(set(texts)),
                 "groups_of_one_text": sum(len(set(group)) == 1 for group in groups),
                 "most_frequent_character_of_a_text": [[c, k] for c, k in frequent.most_common(3)]}
        if len(set(texts)) == 1 and frequent:
            # What the one text writes before its unbroken run of that character.
            entry["the_one_text_opens_with"] = texts[0][:texts[0].find(frequent.most_common(1)[0][0] * 3)]
        out.append(entry)
    return sorted(out, key=lambda e: e["step"])


def moves_between_saved_steps(name):
    """How far the stored weights of a run moved from one saved step to the next, as the length of the difference. Needs no GPU.

    The files store 16-bit values, so a weight that moved by less than half a 16-bit step shows no move here.
    """
    import torch

    load = lambda path: {k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}  # noqa: E731
    files = sorted((RUNS / name).glob("step_*.pth"), key=lambda p: int(p.stem.split("_")[1]))
    before, at, out = load(MODELS["start"][1]), 0, []
    table = before["model.embed_tokens.weight"]
    # The output layer shares its weights with the embedding table and is stored a second time: count it once.
    keys = [k for k, v in before.items() if k == "model.embed_tokens.weight" or v.shape != table.shape or not torch.equal(v, table)]
    for path in files:
        now, step = load(path), int(path.stem.split("_")[1])
        out.append({"from_step": at, "to_step": step,
                    "length_of_the_move": sum(((now[k] - before[k]) ** 2).sum().item() for k in keys) ** 0.5,
                    "share_of_stored_values_changed": sum((now[k] != before[k]).sum().item() for k in keys) / sum(before[k].numel() for k in keys)})
        before, at = now, step
    return out


def origin_of_the_released_weights():
    """Does the released agent file come from the chat model file this trainer starts from? Needs no GPU.

    The files store 16-bit values. Three trainings that each started from one file would not move
    most of its embedding table to the same values, so a table shared by the released files of
    this trainer and of lesson 12's GRPO trainer, and different from the starting file's, points to
    an ancestor that is not the starting file.
    """
    import torch

    files = {"start": MODELS["start"][1], "released": MODELS["released"][1], "released_grpo": REPO / "out" / "grpo_768.pth"}
    if not all(path.exists() for path in files.values()):
        return None
    tables = {name: torch.load(path, map_location="cpu", weights_only=True)["model.embed_tokens.weight"].half() for name, path in files.items()}
    equal = lambda a, b: int((tables[a] == tables[b]).sum())  # noqa: E731
    return {"token_embedding_values": tables["start"].numel(),
            "equal_in_the_released_agent_weights_and_the_starting_file": equal("released", "start"),
            "equal_in_the_released_agent_weights_and_the_released_grpo_weights": equal("released", "released_grpo"),
            "equal_in_the_released_grpo_weights_and_the_starting_file": equal("released_grpo", "start")}


def parse_log(path):
    names = {"Reward": "reward", "KL": "gap_to_the_reference", "GrpStd": "spread_within_a_group", "AdvStd": "advantage_spread", "Loss": "loss", "AvgLen": "tokens_in_the_loss", "LR": "learning_rate"}
    out = {v: [] for v in names.values()}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "Reward:" not in line:
            continue
        for k, v in names.items():
            out[v].append(float(re.search(rf"{k}:(-?[\d.]+)", line).group(1)))
    return out


def measure():
    """Gather the parts into the result file the page reads."""
    read = lambda name: json.loads((PARTS / f"{name}.json").read_text(encoding="utf-8")) if (PARTS / f"{name}.json").exists() else None  # noqa: E731
    opts = options()
    out = {"options": opts, "missing": [], "data": read("data"), "probes": read("probes"), "update": read("update"),
           "split": json.loads(SPLIT.read_text(encoding="utf-8")) if SPLIT.exists() else None,
           "run_commands": [LAUNCH + " " + " ".join(run_command(name, opts["learning_rate"])) for name in LESSON_RUNS]}
    out["missing"] += [name for name in ("data", "probes", "update") if out[name] is None]
    scored = {key: read(f"score_{key}") for key in MODELS}
    out["missing"] += [f"score_{key}" for key, part in scored.items() if part is None]
    groups = {"with_tools": lambda p: p["kind"] == "with tools", "without_tools": lambda p: p["kind"] == "without tools",
              "with_tools_and_no_earlier_turns": lambda p: p["kind"] == "with tools" and p["earlier_messages"] == 0,
              "with_tools_after_earlier_turns": lambda p: p["kind"] == "with tools" and p["earlier_messages"] > 0}
    out["models"] = {}
    for key, part in scored.items():
        if part is None:
            continue
        out["models"][key] = {"name": part["model"], "weights": part["weights"], "longest_turn": part["longest_turn"],
                              "kinds_of_rollout": kinds_of_rollout(part["prompts"]),
                              **{g: summary([p for p in part["prompts"] if keep(p)], out["data"], opts["max_total_len"]) for g, keep in groups.items()}}
    out["origin_of_the_released_weights"] = origin_of_the_released_weights()
    out["pairs"] = []
    for a, b in [("start", "released")] + [("start", name) for name in LESSON_RUNS] + list(zip(LESSON_RUNS, LESSON_RUNS[1:])):
        if scored.get(a) and scored.get(b):
            row = {"from": a, "to": b}
            for g, keep in groups.items():
                pa, pb = [p for p in scored[a]["prompts"] if keep(p)], [p for p in scored[b]["prompts"] if keep(p)]
                assert [p["question"] for p in pa] == [p["question"] for p in pb]
                row[g] = {"reward": paired(pa, pb)}
                if g != "without_tools":
                    row[g]["share_of_values_found"] = paired(pa, pb, key=lambda p: mean([r.get("values_found", 0) / len(p["values"]) for r in p["rollouts"]]))
                    weather = [i for i, p in enumerate(pa) if any(str(v).endswith("°C") for v in p["values"])]
                    row[g]["more_weather_calls_than_temperatures"] = paired([pa[i] for i in weather], [pb[i] for i in weather], key=surplus_weather_calls)
                    row[g]["final_answer_loops_on_weather_prompts"] = paired([pa[i] for i in weather], [pb[i] for i in weather], key=looping_answers)
            out["pairs"].append(row)
    # A few rollouts to read: the first rollout of each named prompt, for the starting and the released weights.
    out["examples"] = []
    for index in EXAMPLE_PROMPTS:
        entry = None
        for key in ("start", "released"):
            if scored.get(key) is None:
                continue
            p = scored[key]["prompts"][index]
            entry = entry or {"question": p["question"], "offered": p["offered"], "values": p["values"], "earlier_messages": p["earlier_messages"], "rollouts": {}}
            r = p["rollouts"][0]
            entry["rollouts"][key] = {"reward": r["reward"], "parts": r["parts"], "unfinished": r["unfinished"], "thinking_opened": r["thinking_opened"],
                                      "turns": [{"text": t["text"], "tool_results": t["tool_results"], "tokens": t["tokens"], "ended_by_the_end_token": t["ended_by_the_end_token"]} for t in r["turns"]]}
        if entry:
            out["examples"].append(entry)
    out["examples_opening_with_thinking"] = sum(next(iter(e["rollouts"].values()))["thinking_opened"] for e in out["examples"])
    out["runs"] = []
    for name in LESSON_RUNS:
        record, log = RUNS / name / "run.json", RUNS / name / "train.log"
        if not record.exists():
            out["missing"].append(name)
            continue
        facts = json.loads(record.read_text(encoding="utf-8"))
        memory = RUNS / name / "card_memory.json"
        out["runs"].append({"name": name, "seconds": facts["seconds"], "exit_code": facts["exit_code"], "gpu": facts["gpu"], "log": parse_log(log),
                            "moves_between_saved_steps": moves_between_saved_steps(name),
                            "rollouts_of_the_kept_weights": rollouts_of_the_kept_weights(name),
                            "card_memory": json.loads(memory.read_text(encoding="utf-8")) if memory.exists() else None})
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", RESULT.relative_to(REPO), "missing:", out["missing"] or "nothing")


def split_turns(turns, turn_outputs):
    """The engine's notes, one list per rollout."""
    turns, out = list(turns), []
    for outputs in turn_outputs:
        out.append(turns[:len(outputs)])
        turns = turns[len(outputs):]
    return out


if __name__ == "__main__":
    arguments = sys.argv[1:]
    quick = "quick" in arguments
    arguments = [a for a in arguments if a != "quick"]
    if arguments == ["data"]:
        data()
    elif arguments == ["probes"]:
        probes()
    elif arguments == ["prepare"]:
        prepare()
    elif arguments[:1] == ["score"]:
        score(only=arguments[1] if len(arguments) > 1 else None, quick=quick)
    elif arguments == ["update"]:
        update(quick=quick)
    elif arguments == ["kept"]:
        kept()
    elif not arguments:
        measure()
    else:
        sys.exit(__doc__)
