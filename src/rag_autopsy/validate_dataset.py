import json
import sys
from pathlib import Path
from jsonschema import Draft202012Validator

def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if line.strip():
                yield i, json.loads(line)

def main():
    if len(sys.argv) != 3:
        print("Usage: python -m rag_autopsy.validate_dataset <schema.json> <data.jsonl>")
        raise SystemExit(2)

    schema_path = Path(sys.argv[1])
    data_path = Path(sys.argv[2])

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)

    errors = 0
    for line_no, row in load_jsonl(data_path):
        row_errors = sorted(validator.iter_errors(row), key=lambda e: e.path)
        for err in row_errors:
            errors += 1
            path = ".".join(str(p) for p in err.path)
            print(f"[line {line_no}] {path}: {err.message}")

    if errors:
        print(f"Validation failed: {errors} error(s)")
        raise SystemExit(1)

    print(f"Validation passed: {data_path}")

if __name__ == "__main__":
    main()
