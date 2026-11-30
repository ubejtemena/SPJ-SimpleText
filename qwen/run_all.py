import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["sentence", "document"]


def run(script, *arguments):
    command = [sys.executable, str(ROOT / "qwen" / script), *map(str, arguments)]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "zeroshot", "train", "evaluate"], required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--task", choices=["sentence", "document", "all"], default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    tasks = TASKS if args.task == "all" else [args.task]
    for task in tasks:
        if args.mode == "smoke":
            run("train.py", "--task", task, "--train-limit", 12, "--val-limit", 4,
                "--max-steps", 2, "--output-dir", f"qwen/checkpoints/v2_smoke_{task}")
        elif args.mode == "zeroshot":
            arguments = ["--task", task, "--split", args.split, "--output-dir", f"qwen/results/{task}/zeroshot_v2_{args.split}"]
            if args.limit:
                arguments += ["--limit", args.limit]
            if args.resume:
                arguments.append("--resume")
            run("evaluate.py", *arguments)
        elif args.mode == "train":
            run("train.py", "--task", task, "--output-dir", f"qwen/checkpoints/v2_{task}")
        else:
            arguments = ["--task", task, "--split", args.split,
                         "--adapter", f"qwen/checkpoints/v2_{task}/adapter",
                         "--output-dir", f"qwen/results/{task}/finetuned_v2_{args.split}"]
            if args.limit:
                arguments += ["--limit", args.limit]
            if args.resume:
                arguments.append("--resume")
            run("evaluate.py", *arguments)


if __name__ == "__main__":
    main()
