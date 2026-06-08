import json
import sys
from pathlib import Path


def load_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    if len(sys.argv) != 3:
        print("Usage: python -m rag_autopsy.analyze_errors <gold.jsonl> <pred.jsonl>")
        raise SystemExit(2)

    gold_rows = list(load_jsonl(sys.argv[1]))
    pred_rows = list(load_jsonl(sys.argv[2]))

    errors = []

    for gold, pred_row in zip(gold_rows, pred_rows):
        g = gold["autopsy"]
        p = pred_row.get("autopsy", pred_row)

        problems = []

        for field in ["pipeline_stage", "failure_type", "severity"]:
            if g.get(field) != p.get(field):
                problems.append({
                    "field": field,
                    "gold": g.get(field),
                    "pred": p.get(field),
                })

        gold_evidence = set(g.get("evidence_chunk_ids", []))
        pred_evidence = set(p.get("evidence_chunk_ids", []))

        if gold_evidence != pred_evidence:
            problems.append({
                "field": "evidence_chunk_ids",
                "gold": sorted(gold_evidence),
                "pred": sorted(pred_evidence),
            })

        if problems:
            errors.append({
                "id": gold["id"],
                "domain": gold["domain"],
                "query": gold["query"],
                "generated_answer": gold["generated_answer"],
                "gold_autopsy": g,
                "pred_autopsy": p,
                "problems": problems,
            })

    print(f"Total errors: {len(errors)}")

    out = Path("eval/error_report_v2.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for item in errors:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {out}")

    for item in errors[:10]:
        print("\n---")
        print("ID:", item["id"])
        print("Query:", item["query"])
        print("Problems:", item["problems"])


if __name__ == "__main__":
    main()