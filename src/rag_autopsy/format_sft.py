import json
import sys
from pathlib import Path

SYSTEM_PROMPT = (
    "You are RAG-Autopsy, a diagnostic model that identifies root causes of "
    "failed retrieval-augmented generation pipelines. Always return valid JSON."
)

def row_to_user(row: dict) -> str:
    contexts = "\n".join(
        f"[{c.get('chunk_id')}] rank={c.get('rank', '?')} source={c.get('source', '?')}\n{c['text']}"
        for c in row["retrieved_contexts"]
    )
    gold = row.get("gold_answer")
    gold_block = gold if gold is not None else "N/A"

    return (
        f"Domain: {row['domain']}\n"
        f"Query: {row['query']}\n\n"
        f"Retrieved contexts:\n{contexts}\n\n"
        f"Generated answer:\n{row['generated_answer']}\n\n"
        f"Gold answer:\n{gold_block}\n\n"
        "Return the RAG autopsy as valid JSON."
    )

def main():
    if len(sys.argv) != 3:
        print("Usage: python -m rag_autopsy.format_sft <input.jsonl> <output.sft.jsonl>")
        raise SystemExit(2)

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            sample = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": row_to_user(row)},
                    {"role": "assistant", "content": json.dumps(row["autopsy"], ensure_ascii=False)}
                ]
            }
            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"Wrote SFT data: {output_path}")

if __name__ == "__main__":
    main()
