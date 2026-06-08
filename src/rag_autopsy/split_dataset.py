import json
import random
import sys
from pathlib import Path
from collections import Counter

random.seed(42)


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def show_distribution(rows):
    stages = Counter(row["autopsy"]["pipeline_stage"] for row in rows)
    types = Counter(row["autopsy"]["failure_type"] for row in rows)
    domains = Counter(row["domain"] for row in rows)

    print("\nPipeline stages:")
    for k, v in stages.most_common():
        print(f"  {k}: {v}")

    print("\nFailure types:")
    for k, v in types.most_common():
        print(f"  {k}: {v}")

    print("\nDomains:")
    for k, v in domains.most_common():
        print(f"  {k}: {v}")


def main():
    if len(sys.argv) != 2:
        print("Usage: python -m rag_autopsy.split_dataset <input.jsonl>")
        raise SystemExit(2)

    input_path = Path(sys.argv[1])
    rows = list(load_jsonl(input_path))
    random.shuffle(rows)

    show_distribution(rows)

    n = len(rows)
    train_end = int(n * 0.8)
    valid_end = int(n * 0.9)

    train = rows[:train_end]
    valid = rows[train_end:valid_end]
    test = rows[valid_end:]

    out_dir = Path("data/splits")
    stem = input_path.stem

    write_jsonl(out_dir / f"{stem}_train.jsonl", train)
    write_jsonl(out_dir / f"{stem}_valid.jsonl", valid)
    write_jsonl(out_dir / f"{stem}_test.jsonl", test)

    print("\nWrote:")
    print(out_dir / f"{stem}_train.jsonl", len(train))
    print(out_dir / f"{stem}_valid.jsonl", len(valid))
    print(out_dir / f"{stem}_test.jsonl", len(test))


if __name__ == "__main__":
    main()