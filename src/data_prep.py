import argparse
import logging

from datasets import load_dataset
from transformers import AutoTokenizer

from config import DATASET_NAME, MODEL_NAME

logger = logging.getLogger(__name__)

def parse_args():
    p = argparse.ArgumentParser(description="Подготовка данных")
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-tokens", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--output", type=str, required=True, help="путь для сохранения датасета")
    p.add_argument("--pool", type=int, default=None, help="сколько строк сырого датасета сканировать; None = весь train")
    return p.parse_args()

def is_valid(val):
    q, r = val.get("query"), val.get("response")
    return (
        isinstance(q, str) and isinstance(r, str)
        and q.strip() != "" and r.strip() != ""
    )

def pair_dedup_indices(ds):
    seen = set()
    keep = []
    for i, row in enumerate(ds):
        key = (row["query"], row["response"])
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return keep


def build_length_filter(tokenizer, min_tokens, max_tokens, template_margin=16):
    def ok(example):
        n = (len(tokenizer(example["query"]).input_ids)
            + len(tokenizer(example["response"]).input_ids)
            + template_margin) # запас на chat template и спецтокены
        return min_tokens <= n <= max_tokens
    return ok

def prepare_subset(ds, tokenizer, size, seed, min_tokens, max_tokens):
    ds_valid = ds.filter(is_valid)

    logger.info("validate: %d -> %d", len(ds), len(ds_valid))

    ds_dedup = ds_valid.select(pair_dedup_indices(ds_valid))

    logger.info("dedup: %d -> %d", len(ds_valid), len(ds_dedup))

    ds_lenfil = ds_dedup.filter(build_length_filter(tokenizer=tokenizer, min_tokens=min_tokens, max_tokens=max_tokens))

    logger.info("length filter [%d..%d]: %d -> %d", min_tokens, max_tokens, len(ds_dedup), len(ds_lenfil))

    assert len(ds_lenfil) >= size, f"после чистки {len(ds_lenfil)} < запрошенных {size}"

    ds_sampl = ds_lenfil.shuffle(seed=seed).select(range(size))
    return ds_sampl

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    split = f"train[:{args.pool}]" if args.pool else "train"
    ds = load_dataset(DATASET_NAME, split=split)
    logger.info("raw: %d", len(ds))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = prepare_subset(ds, tokenizer, args.size, args.seed, args.min_tokens, args.max_tokens)
    logger.info("prepared: %d", len(ds))
    ds.save_to_disk(args.output)

if __name__ == "__main__":
    main()