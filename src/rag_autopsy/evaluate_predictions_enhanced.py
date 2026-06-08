
import argparse
import json
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from rag_autopsy.taxonomy import invalid_taxonomy_labels

MISSING = "__missing__"


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def safe_label(value):
    return MISSING if value is None else str(value)


def label_f1_scores(golds, preds):
    golds = [safe_label(x) for x in golds]
    preds = [safe_label(x) for x in preds]
    labels = sorted(set(golds) | set(preds))
    scores = {}
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(golds, preds))
        fp = sum(g != label and p == label for g, p in zip(golds, preds))
        fn = sum(g == label and p != label for g, p in zip(golds, preds))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(g == label for g in golds),
        }
    return scores


def macro_f1(golds, preds):
    scores = label_f1_scores(golds, preds)
    f1s = [score["f1"] for score in scores.values()]
    return sum(f1s) / len(f1s) if f1s else 0.0


def set_prf(gold_ids, pred_ids):
    gold_ids = gold_ids if isinstance(gold_ids, list) else []
    pred_ids = pred_ids if isinstance(pred_ids, list) else []
    g, p = set(gold_ids), set(pred_ids)
    if not g and not p:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "minimality": 1.0,
            "exact_match": 1.0,
        }
    if not g or not p:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "minimality": 0.0,
            "exact_match": 0.0,
        }
    tp = len(g & p)
    precision = tp / len(p)
    recall = tp / len(g)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "minimality": 1.0 if p <= g else precision,
        "exact_match": 1.0 if g == p else 0.0,
    }


def has_required_fields(pred):
    required = ["pipeline_stage", "failure_type", "root_cause", "evidence_chunk_ids", "severity", "repair_action"]
    return isinstance(pred, dict) and all(k in pred and pred[k] is not None for k in required)


def text_similarity(a, b):
    a = "" if a is None else str(a).strip().lower()
    b = "" if b is None else str(b).strip().lower()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def confusion_matrix(golds, preds):
    matrix = defaultdict(lambda: defaultdict(int))
    for gold, pred in zip(golds, preds):
        matrix[safe_label(gold)][safe_label(pred)] += 1
    return {
        gold: dict(sorted(pred_counts.items()))
        for gold, pred_counts in sorted(matrix.items())
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gold_file")
    parser.add_argument("pred_file")
    parser.add_argument("--output_file", default=None)
    args = parser.parse_args()

    gold_rows = list(load_jsonl(Path(args.gold_file)))
    pred_rows = list(load_jsonl(Path(args.pred_file)))

    if len(gold_rows) != len(pred_rows):
        raise ValueError("Gold and prediction files must have the same number of rows.")

    stage_gold, stage_pred = [], []
    type_gold, type_pred = [], []
    severity_gold, severity_pred = [], []
    evidence_scores, root_scores, repair_scores = [], [], []
    valid_json = 0
    schema_valid = 0
    taxonomy_valid = 0
    invalid_label_count = 0
    invalid_labels_by_field = defaultdict(int)
    invalid_label_examples = []

    for gold, pred_row in zip(gold_rows, pred_rows):
        g = gold["autopsy"]
        p = pred_row.get("autopsy", pred_row)
        if isinstance(p, dict):
            valid_json += 1
        if has_required_fields(p):
            schema_valid += 1
        invalid_labels = invalid_taxonomy_labels(p)
        if invalid_labels:
            invalid_label_count += len(invalid_labels)
            for item in invalid_labels:
                invalid_labels_by_field[item["field"]] += 1
            if len(invalid_label_examples) < 10:
                invalid_label_examples.append({
                    "id": pred_row.get("id", gold.get("id")) if isinstance(pred_row, dict) else gold.get("id"),
                    "invalid_labels": invalid_labels,
                })
        else:
            taxonomy_valid += 1
        if not isinstance(p, dict):
            p = {}

        stage_gold.append(g.get("pipeline_stage"))
        stage_pred.append(p.get("pipeline_stage"))
        type_gold.append(g.get("failure_type"))
        type_pred.append(p.get("failure_type"))
        severity_gold.append(g.get("severity"))
        severity_pred.append(p.get("severity"))
        evidence_scores.append(set_prf(g.get("evidence_chunk_ids", []), p.get("evidence_chunk_ids", [])))
        root_scores.append(text_similarity(g.get("root_cause"), p.get("root_cause")))
        repair_scores.append(text_similarity(g.get("repair_action"), p.get("repair_action")))

    n = len(gold_rows)
    failure_type_scores = label_f1_scores(type_gold, type_pred)
    results = {
        "valid_json_rate": valid_json / n if n else 0.0,
        "schema_valid_rate": schema_valid / n if n else 0.0,
        "taxonomy_valid_rate": taxonomy_valid / n if n else 0.0,
        "invalid_label_count": invalid_label_count,
        "invalid_labels_by_field": dict(sorted(invalid_labels_by_field.items())),
        "invalid_label_examples": invalid_label_examples,
        "stage_accuracy": sum(safe_label(g) == safe_label(p) for g, p in zip(stage_gold, stage_pred)) / n if n else 0.0,
        "failure_type_macro_f1": macro_f1(type_gold, type_pred),
        "per_failure_type_f1": failure_type_scores,
        "severity_accuracy": sum(safe_label(g) == safe_label(p) for g, p in zip(severity_gold, severity_pred)) / n if n else 0.0,
        "evidence_precision": sum(score["precision"] for score in evidence_scores) / n if n else 0.0,
        "evidence_recall": sum(score["recall"] for score in evidence_scores) / n if n else 0.0,
        "evidence_chunk_f1": sum(score["f1"] for score in evidence_scores) / n if n else 0.0,
        "evidence_minimality": sum(score["minimality"] for score in evidence_scores) / n if n else 0.0,
        "evidence_exact_match_rate": sum(score["exact_match"] for score in evidence_scores) / n if n else 0.0,
        "root_cause_text_similarity": sum(root_scores) / n if n else 0.0,
        "repair_action_text_similarity": sum(repair_scores) / n if n else 0.0,
        "pipeline_stage_confusion_matrix": confusion_matrix(stage_gold, stage_pred),
        "failure_type_confusion_matrix": confusion_matrix(type_gold, type_pred),
        "n": n,
    }
    output = json.dumps(results, indent=2)
    print(output)

    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
