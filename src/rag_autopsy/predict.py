import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SYSTEM_PROMPT = (
    "You are RAG-Autopsy, a diagnostic model that identifies root causes of "
    "failed retrieval-augmented generation pipelines. Always return valid JSON."
)

def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def row_to_user(row: dict) -> str:
    contexts = "\n".join(
        f"[{c.get('chunk_id')}] rank={c.get('rank', '?')} source={c.get('source', '?')}\n{c['text']}"
        for c in row["retrieved_contexts"]
    )

    gold = row.get("gold_answer") or "N/A"

    return (
        f"Domain: {row['domain']}\n"
        f"Query: {row['query']}\n\n"
        f"Retrieved contexts:\n{contexts}\n\n"
        f"Generated answer:\n{row['generated_answer']}\n\n"
        f"Gold answer:\n{gold}\n\n"
        "Return the RAG autopsy as valid JSON."
    )


def extract_json(text: str) -> dict:
    text = text.strip()

    # Remove markdown code fences if present.
    text = text.replace("```json", "").replace("```", "").strip()

    # First try direct parse.
    try:
        return json.loads(text)
    except Exception:
        pass

    # Then try first JSON object in output.
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass

    return {
        "pipeline_stage": "parse_error",
        "failure_type": "parse_error",
        "root_cause": text[:500],
        "evidence_chunk_ids": [],
        "severity": "medium",
        "repair_action": "Model output was not valid JSON.",
        "new_retrieval_plan": [],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="Qwen/Qwen3-8B")
    parser.add_argument("--adapter_dir", default="outputs/rag-autopsy-qwen3-8b-lora-v1")
    parser.add_argument("--input_file", default="data/splits/rag_autopsy_v1_1000_realistic_test.jsonl")
    parser.add_argument("--output_file", default="eval/predictions_v1_test.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=350)
    parser.add_argument("--no_adapter", action="store_true")
    args = parser.parse_args()

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer...")
    tokenizer_source = args.base_model if args.no_adapter else args.adapter_dir
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map={"": 0},
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    if args.no_adapter:
        print("Running base model without LoRA adapter...")
        model = base_model
    else:
        print("Loading LoRA adapter...")
        model = PeftModel.from_pretrained(base_model, args.adapter_dir)

    model.eval()

    rows = list(load_jsonl(Path(args.input_file)))
    if args.limit:
        rows = rows[: args.limit]

    print(f"Running inference on {len(rows)} rows...")

    with Path(args.output_file).open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(rows, start=1):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row_to_user(row)},
            ]

            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
            decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)

            pred = extract_json(decoded)

            fout.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "autopsy": pred,
                        "raw_output": decoded,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

            if idx % 10 == 0:
                print(f"Completed {idx}/{len(rows)}")

    print(f"Wrote predictions to {args.output_file}")


if __name__ == "__main__":
    main()