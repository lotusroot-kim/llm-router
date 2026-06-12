#!/usr/bin/env python3
"""Merge synthetic B (with measured tokens) into the multi-head train set.

Output schema matches router_multihead_train.jsonl so train_multihead.py can
consume it unchanged. Synthetic rows carry haiku_perf=0, opus_perf=1 (verified
B) plus the measured haiku/opus output tokens, so BOTH heads get supervision.
"""
import json


def main():
    base = "router_multihead_train.jsonl"
    syn = "synthetic_B_tokens.jsonl"
    out = "router_multihead_train_aug.jsonl"

    n_base = n_syn = 0
    with open(out, "w") as o:
        for line in open(base):
            o.write(line)
            n_base += 1
        for line in open(syn):
            r = json.loads(line)
            rec = {
                "id": r["id"],
                "query": r["query"],
                "haiku_perf": r["haiku_perf"],
                "opus_perf": r["opus_perf"],
                "haiku_out": r["haiku_out"],
                "opus_out": r["opus_out"],
                "haiku_cost": r["haiku_cost"],
                "opus_cost": r["opus_cost"],
                "input_tokens_h": r["haiku_in"],
                "input_tokens_o": r["opus_in"],
                "task_name": r.get("task_name"),
                "difficulty": r.get("difficulty"),
                "synthetic": True,
            }
            o.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_syn += 1
    print(f"{out}: {n_base} base + {n_syn} synthetic = {n_base + n_syn} rows")


if __name__ == "__main__":
    main()
