import argparse
import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

def parse_args():
    p = argparse.ArgumentParser(description="оценка")
    p.add_argument("--input_base", type=str, required=True, help="путь к JSONL с генерациями base")
    p.add_argument("--input_adapter", type=str, required=True, help="путь к JSONL с генерациями adapter")
    p.add_argument("--show", type=int, default=0, help="сколько примеров вывести")
    return p.parse_args()

def normalize(ans: str) -> str:
    ans = ans.strip().rstrip(".")
    ans = ans.replace(",", "")
    ans = ans.replace("$", "").replace(" ", "")
    ans = ans.lower()
    return ans

def extract_answer(text: str):
    for pattern in [r"####\s*(.+)", r"\\boxed\{(.+?)\}", r"[Tt]he answer is:?\s*(.+)", r"\*\*[Aa]nswer:?\s*(.+)\*\*", r"[Aa]nswer:?\s*\*\*(.+?)\*\*", r"\*\*[Ff]inal [Aa]nswer:?\s*(.+)\*\*"]:
        m = re.search(pattern, text)
        if m:
            return normalize(m.group(1).strip())
    return None

def load_jsonl(path: Path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("битая строка пропущена: %s...", line[:60])
    return records

def one_match(records, show, model):
    total = 0
    extracted = 0
    matched = 0
    truncated = 0


    for rec in records:
        total += 1
        pred = extract_answer(rec.get("generated", ""))
        ref_raw = rec.get("reference")
        ref = extract_answer(ref_raw)

        if pred is not None:
            extracted += 1
        else:
            truncated += 1
        is_match = (pred is not None and ref is not None and pred == ref)
        if is_match:
            matched += 1

        if total <= show:
            logger.info(
                "id=%s\n  ref=%r\n  pred=%r\n  match=%s",
                rec.get("id"), ref, pred, is_match,
            )

    logger.info(
        model + " итого: %d, извлечено ответов: %d, совпало с оригиналом: %d (%.1f%%)",
        total, extracted, matched, 100.0 * matched / total if total else 0.0,
    )

def both_score(records_base, records_adapter):
    base_by_id = {r["id"]: r for r in records_base}
    adapter_by_id = {r["id"]: r for r in records_adapter}

    both_match = both_wrong = adapter_better = base_better = 0

    for i in sorted(base_by_id):
        base_rec = base_by_id[i]
        adapter_rec = adapter_by_id.get(i)
        if adapter_rec is None:
            logger.warning("id %s нет в adapter-файле", i)
            continue

        base_pred = extract_answer(base_rec.get("generated", ""))
        adapter_pred = extract_answer(adapter_rec.get("generated", ""))
        ref = extract_answer(base_rec.get("reference", ""))

        base_ok = base_pred is not None and base_pred == ref
        adapter_ok = adapter_pred is not None and adapter_pred == ref

        if base_ok and adapter_ok:
            both_match += 1
        elif adapter_ok and not base_ok:
            adapter_better += 1
        elif base_ok and not adapter_ok:
            base_better += 1
        else:
            both_wrong += 1

    n = len(base_by_id)
    logger.info("both_match=%d  adapter_better=%d  base_better=%d  both_wrong=%d  (n=%d)",
                both_match, adapter_better, base_better, both_wrong, n)



def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    records_base = load_jsonl(Path(args.input_base))
    records_adapter = load_jsonl(Path(args.input_adapter))
    logger.info("загружено записей: base - %d; adapter - %d", len(records_base), len(records_adapter))

    one_match(records_base, args.show, "Base")
    one_match(records_adapter, args.show, "Adapter")

    both_score(records_base, records_adapter)

if __name__ == "__main__":
    main()