import argparse
import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from config import BATCH_SIZE, MODEL_NAME

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="eval")
    p.add_argument("--model", type=str, default=MODEL_NAME)
    p.add_argument("--adapter", type=str, required=False, help="путь к adapter LoRA")
    p.add_argument("--input", type=str, required=True, help="путь к golden датасету")
    p.add_argument("--output", type=str, required=True, help="путь для сохранения json")
    return p.parse_args()

def load_done_ids(out_path):
    """Читает существующий JSONL и возвращает множество уже сгенерированных id."""
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["id"])
                except json.JSONDecodeError:
                    logger.warning("пропущена битая строка: %s...", line[:50])
    return done

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    golden_ds = load_from_disk(args.input)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb_config, device_map="auto", use_kernels=False
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.eval()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = load_done_ids(out_path)
    if done_ids:
        logger.info("resume: уже готово %d из %d sample", len(done_ids), len(golden_ds))

    with open(out_path, "a", encoding="utf-8") as f:
        count_batch = 0
        for start in range(0, len(golden_ds), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(golden_ds))
            batch_rows = golden_ds.select(range(start, end))
            batch_ids = range(start, start + len(batch_rows))
            if all(i in done_ids for i in batch_ids):
                logger.info("batch id %d–%d: всё готово, пропуск", start, start + len(batch_rows) - 1)
                continue
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["query"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for row in batch_rows
            ]
            t0 = time.time()

            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True, padding_side="left"
            ).to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id or tokenizer.pad_token_id,
                )
            elapsed = time.time() - t0
            count_batch = count_batch + 1
            logger.info("batch %d done in %.1fs", count_batch, elapsed)
            for j, row in enumerate(batch_rows):
                i = start + j
                if i in done_ids:
                    continue
                new_tokens = outputs[j, inputs.input_ids.shape[1] :]
                generated = tokenizer.decode(new_tokens, skip_special_tokens=True)
                record = {
                    "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                    "model": args.model,
                    "adapter": os.path.basename(args.adapter) if args.adapter else None,
                    "batch": count_batch,
                    "id": i,
                    "original_question": row.get("original_question"),
                    "type": row.get("type"),
                    "reference": row.get("response"),
                    "generated": generated,
                    "duration_batch_sec": round(elapsed, 1),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
