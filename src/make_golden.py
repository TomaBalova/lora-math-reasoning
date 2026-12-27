import argparse
import logging
import random
from pathlib import Path

from datasets import load_from_disk

logger = logging.getLogger(__name__)

def parse_args():
    p = argparse.ArgumentParser(description="создание golden dataset")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input", type=str, required=True, help="путь к уже очищенному датасету")
    p.add_argument("--output", type=str, required=True, help="путь для сохранения датасета")
    return p.parse_args()

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    ds = load_from_disk(args.input)
    questions = list(set(ds["original_question"]))
    logger.info("original questions: %d from %d", len(questions), len(ds))
    random.seed(args.seed)
    random.shuffle(questions)
    eval_questions = questions[:args.n]
    train_questions = questions[args.n:]
    logger.info("eval original questions: %d train original questions: %d", len(eval_questions), len(train_questions))

    eval_set = set(eval_questions)
    train_set = set(train_questions)

    eval_ds = ds.filter(lambda x: x["original_question"] in eval_set)
    train_ds = ds.filter(lambda x: x["original_question"] in train_set)
    logger.info("eval: %d train: %d", len(eval_ds), len(train_ds))

    overlap = set(eval_ds["original_question"]) & set(train_ds["original_question"])
    assert len(overlap) == 0, f"утечка: {len(overlap)} вопросов в обоих датасетах"

    out = Path(args.output)
    eval_ds.save_to_disk(out / "golden")
    train_ds.save_to_disk(out / "train")

if __name__ == "__main__":
    main()