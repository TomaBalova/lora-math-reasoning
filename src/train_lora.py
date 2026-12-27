import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

from config import MODEL_NAME

REPO_ROOT = Path(__file__).resolve().parents[1]

def to_chat_format(data):
    return {
        "messages":[
            {"role": "user", "content": data["query"]},
            {"role": "assistant", "content": data["response"]},
        ]
    }

def parse_args():
    p = argparse.ArgumentParser(description="Один прогон LoRA на подготовленном датасете")
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--alpha", type=int, required=True)
    p.add_argument("--tag", type=str, required=True, help="имя прогона, напр. r16_a32")
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--input", type=str, required=True,
        help="путь к подготовленному train-датасету, напр. data/processed/split/train")
    return p.parse_args()

def main():
    args = parse_args()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    ds = load_from_disk(args.input)
    if args.samples is not None:
        ds = ds.shuffle(seed=42)
        ds = ds.select(range(min(args.samples, len(ds))))

    ds = ds.map(to_chat_format)

    training_args = TrainingArguments(
        output_dir=str(REPO_ROOT / "data" / "outputs"),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="no",
        fp16=False,
        bf16=True,
        report_to="none",
        seed=42
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    trainer = SFTTrainer(
        model=model,
        train_dataset=ds,
        args=training_args
    )

    result = trainer.train()

    elapsed = time.time() - t0

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    record = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "tag": args.tag,
        "model": MODEL_NAME,
        "rank": args.rank,
        "alpha": args.alpha,
        "scale_alpha_over_r": args.alpha / args.rank,
        "samples": args.samples,
        "epochs": args.epochs,
        "target_modules": ["q_proj", "v_proj"],
        "train_source": args.input,
        "trainable_params": trainable,
        "trainable_pct": round(100 * trainable / total, 4),
        "train_loss": round(result.metrics["train_loss"], 4),
        "duration_sec": round(elapsed, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    log_path = REPO_ROOT / "data" / "experiment_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    adapter_dir = REPO_ROOT / "data" / "outputs" / f"adapter-{args.tag}"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

if __name__ == "__main__":
    main()