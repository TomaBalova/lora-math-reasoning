import argparse
import logging
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger(__name__)

STEPS = {
    "prep": ["src/data_prep.py", "--pool", "50000", "--size", "20000",
             "--output", "data/processed/metamath_20k"],
    "golden":  ["src/make_golden.py", "--input", "data/processed/metamath_20k",
                "--output", "data/processed/split", "--n", "500"],
    "train":   ["src/train_lora.py", "--input", "data/processed/split/train",
                "--rank", "16", "--alpha", "32", "--tag", "r16_a32_full"],
    "eval_base":  ["src/evaluate.py", "--input", "data/processed/split/golden",
                   "--output", "data/outputs/eval_base.jsonl"],
    "eval_adapter": ["src/evaluate.py", "--input", "data/processed/split/golden",
                     "--adapter", "data/outputs/adapter-r16_a32_full",
                     "--output", "data/outputs/eval_r16_a32_full.jsonl"],
    "score":   ["src/score.py", "--input_base", "data/outputs/eval_base.jsonl",
                "--input_adapter", "data/outputs/eval_r16_a32_full.jsonl"],
}

def parse_args():
    p = argparse.ArgumentParser(description="оркестратор пайплайна lora-math-reasoning")
    p.add_argument("--steps", type=str, default=None, help="prep, golden, train, eval_base, eval_adapter, score")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()

def resolve_steps(args):
    steps = args.steps
    if steps is None:
        steps = ",".join(STEPS.keys())
    steps_list = [w.strip() for w in steps.split(",") if w.strip()]
    missing = [w for w in steps_list if w not in STEPS]
    if missing:
        available = ",".join(STEPS.keys())
        raise SystemExit(
            f"Неизвестные Слова: {','.join(missing)}. Доступные ключи: {available}"
        )
    order = {key: i for i, key in enumerate(STEPS)}
    return sorted(set(steps_list), key=order.__getitem__)

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    steps = resolve_steps(args)
    total = len(steps)
    for i, name in enumerate(steps, start=1):
        cmd = STEPS[name]
        print(f"\n[{i}/{total}] {name}")
        print(" ".join([sys.executable, *cmd]))
        print(f"(cwd: {REPO_ROOT})")
        if args.dry_run:
            continue
        result = subprocess.run([sys.executable, *cmd], check=False, cwd=REPO_ROOT)
        if result.returncode != 0:
            raise SystemExit(f"Шаг '{name}' упал с кодом {result.returncode}. Пайплайн остановлен.")


if __name__ == "__main__":
    main()