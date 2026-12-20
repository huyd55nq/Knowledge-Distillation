#!/usr/bin/env python3
"""Audit saved evaluation counts without running a model (Python standard library)."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ARMS = ("M1_baseline", "M2_teacher", "M3_SFT", "M4_KD")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(rows, n, label):
    by_id = {row["idx"]: row for row in rows}
    require(len(rows) == n and set(by_id) == set(range(n)),
            f"{label}: missing or duplicated query indices")
    return by_id


def scores(rows):
    rows = list(rows)
    tp, fp, fn = (sum(row[k] for row in rows) for k in ("tp", "fp", "fn"))
    ratios = (tp / (tp + fp) if tp + fp else 0,
              tp / (tp + fn) if tp + fn else 0,
              2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
    return (tp, fp, fn), tuple(100 * x for x in ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    test_path = args.root / "datasets" / "test_dataset.jsonl"
    test_rows = read_jsonl(test_path)
    n = len(test_rows)
    require(n > 0, "Empty test dataset")
    digest = hashlib.sha256(test_path.read_bytes()).hexdigest()
    if digest != "534d71301246cc086c412aad3c14c8ce2d09be9d46c8e30a8507775e96c176db":
        print("Note: test file does not match the published run's SHA-256.")
    references = [(json.loads(r["messages"][0]["content"]),
                   json.loads(r["messages"][1]["content"])["tasks"]) for r in test_rows]
    all_details = {}
    common_prompt = None
    print(f"Test queries: {n}; SHA-256: {digest}")
    print("Model         TP   FP   FN    P (%)    R (%)   F1 (%)  Valid")
    for arm in ARMS:
        folder = args.root / "results" / arm
        settings = read_json(folder / "settings.json")
        summary = read_json(folder / "metrics.json")
        require(settings["data"] == digest, f"{arm}: test file hash mismatch")
        if common_prompt is None:
            common_prompt = settings["prompt"]
        require(settings["prompt"] == common_prompt, f"{arm}: different test prompt")
        details = index(read_jsonl(folder / "details.jsonl"), n, arm)
        predictions = index(read_jsonl(folder / "predictions.jsonl"), n, arm)
        for i, (input_, ref) in enumerate(references):
            d, p = details[i], predictions[i]
            require(d["run_id"] == p["run_id"] == summary["run_id"],
                    f"{arm}/{i}: run ID mismatch")
            require(d["question"] == input_["question"] and d["history"] == input_["history"]
                    and d["reference"] == ref, f"{arm}/{i}: input or reference mismatch")
            require(d["raw_output"] == p["raw"], f"{arm}/{i}: raw output mismatch")
            require(d["tp"] + d["fn"] == len(ref)
                    and d["tp"] + d["fp"] == d["predicted_task_count"],
                    f"{arm}/{i}: inconsistent task counts")
            if not d["schema_valid"]:
                require(d["tp"] == d["fp"] == 0, f"{arm}/{i}: invalid plan counted as prediction")
        counts, (precision, recall, f1) = scores(details.values())
        valid = sum(bool(d["schema_valid"]) for d in details.values())
        require(summary["n"] == n and summary["valid_count"] == valid
                and tuple(summary[k] for k in ("tp", "fp", "fn")) == counts,
                f"{arm}: summary count mismatch")
        for k, v in zip(("task_precision_pct", "task_recall_pct", "task_f1_pct"),
                        (precision, recall, f1)):
            require(math.isclose(summary[k], v, abs_tol=1e-8), f"{arm}: {k} mismatch")
        all_details[arm] = details
        print(f"{arm:12s} {counts[0]:4d} {counts[1]:4d} {counts[2]:4d}"
              f" {precision:8.2f} {recall:8.2f} {f1:8.2f} {valid:4d}/{n}")

    common = [i for i in range(n) if all(d[i]["schema_valid"] for d in all_details.values())]
    print(f"\nShared schema-valid subset: {len(common)}/{n} queries")
    if common:
        for arm, details in all_details.items():
            _, (_, _, f1) = scores(details[i] for i in common)
            print(f"{arm:12s} F1 = {f1:.2f}%")
    print("\nAudit passed. Scores were reconstructed from stored task matches,")
    print("not from a new inference or embedding/matching run.")


if __name__ == "__main__":
    main()
