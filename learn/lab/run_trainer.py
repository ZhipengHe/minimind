"""Run one of the repository's trainers, unmodified, and keep what the lessons need from it.

Run from the repository root:

    uv run --python .venv python learn/lab/run_trainer.py NAME [--keep 500,1000,2000] [--only_kept_steps] -- train_pretrain.py --save_weight NAME ...

Everything after "--" is the trainer's own command line. The trainer runs with its working
directory set to trainer/, as its relative paths expect. This script adds nothing to the
training itself. It does three things around it:

- writes the trainer's output to out/runs/NAME/train.log, next to the exact command used;
- copies the weights the trainer saves (out/<save_weight>_<hidden>.pth) to
  out/runs/NAME/step_<global step>.pth, for the steps named in --keep and for the last save
  of each epoch, so that a lesson can show what the model could do at several points of
  training (--only_kept_steps leaves the ends of epochs out, for runs whose epochs are a few
  steps long and end faster than a copy can be made). A save is taken as finished when the
  resume file in checkpoints/ changes, which the trainer writes last and replaces atomically.
  The LoRA trainer saves only its adapters, so for it the whole model is read from the
  resume file and stored in 16 bits, as the other trainers store theirs;
- records wall-clock time and the GPU in out/runs/NAME/run.json.

Stopping and starting again with the trainer's own --from_resume 1 continues the same run.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOG_LINE = re.compile(r"Epoch:\s*\[(\d+)/(\d+)\]\((\d+)/(\d+)\)")


def option(args, name, default):
    return args[args.index(name) + 1] if name in args else default


def last_progress(log_path):
    """The latest (epoch, epochs, step, steps per epoch) the trainer has logged."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 4000))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    found = LOG_LINE.findall(tail)
    return tuple(int(x) for x in found[-1]) if found else None


def main():
    if "--" not in sys.argv:
        sys.exit(__doc__)
    split = sys.argv.index("--")
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--keep", default="", help="global steps whose weights to keep, comma separated")
    parser.add_argument("--only_kept_steps", action="store_true", help="do not also keep the last save of each epoch")
    own = parser.parse_args(sys.argv[1:split])
    trainer_args = sys.argv[split + 1:]

    run_dir = REPO / "out" / "runs" / own.name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    keep = {int(x) for x in own.keep.split(",") if x}
    weight = option(trainer_args, "--save_weight", None) or option(trainer_args, "--lora_name", own.name)
    # The distillation trainer names the saved model's size and kind after the student.
    hidden = option(trainer_args, "--hidden_size", None) or option(trainer_args, "--student_hidden_size", "768")
    moe = "_moe" if (option(trainer_args, "--use_moe", None) or option(trainer_args, "--student_use_moe", "0")) == "1" else ""
    saved = (REPO / "trainer" / option(trainer_args, "--save_dir", "../out") / f"{weight}_{hidden}{moe}.pth").resolve()
    resume = REPO / "checkpoints" / f"{weight}_{hidden}{moe}_resume.pth"
    adapters_only = Path(trainer_args[0]).name == "train_lora.py"
    every = int(option(trainer_args, "--save_interval", "1000"))

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    (run_dir / "command.txt").write_text("cd trainer && python " + " ".join(trainer_args) + "\n", encoding="utf-8")

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    started = time.time()
    with open(log_path, "ab") as log:
        child = subprocess.Popen([sys.executable, *trainer_args], cwd=REPO / "trainer", env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        seen = resume.stat().st_mtime if resume.exists() else 0.0
        kept = []
        previous = None  # the newest save of the epoch in progress, kept if the epoch ends there
        while True:
            finished = child.poll() is not None
            if resume.exists() and resume.stat().st_mtime != seen:
                seen = resume.stat().st_mtime
                progress = last_progress(log_path)
                if progress:
                    epoch, _, step, per_epoch = progress
                    # The log may already be a few lines past the save; saves fall on
                    # multiples of the save interval, or on the last step of an epoch.
                    if step != per_epoch:
                        step -= step % every
                    global_step = (epoch - 1) * per_epoch + step
                    if global_step in keep or (step == per_epoch and not own.only_kept_steps):
                        target = run_dir / f"step_{global_step}.pth"
                        if adapters_only:
                            import torch
                            whole = torch.load(resume, map_location="cpu")["model"]
                            torch.save({k: v.half() for k, v in whole.items()}, target)
                        else:
                            shutil.copyfile(saved, target)
                        kept.append(global_step)
                    previous = global_step
            if finished:
                break
            time.sleep(2)

    (run_dir / "run.json").write_text(json.dumps({
        "name": own.name,
        "trainer_command": trainer_args,
        "gpu": gpu,
        "seconds": round(time.time() - started),
        "exit_code": child.returncode,
        "weights_kept_at_steps": sorted(set(kept)),
        "last_saved_step": previous,
    }, indent=2), encoding="utf-8")
    sys.exit(child.returncode)


if __name__ == "__main__":
    main()
