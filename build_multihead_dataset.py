#!/usr/bin/env python3
"""Build the multi-head router dataset: query + 4 regression/classification targets.

Each row carries:
  - query text
  - haiku_perf, opus_perf  in {0,1}  -> routing head (independent sigmoids)
  - haiku_out, opus_out    (tokens)  -> token-length head (log1p MSE)

Unlike the SFT datasets we KEEP both-wrong queries here: even when neither model
is correct, the token-length targets are still valid supervision for the cost
head, and the routing head simply learns "both low".
"""
import json
from collections import defaultdict


def build(in_path, out_path):
    by_id = defaultdict(dict)
    meta = {}
    with open(in_path) as f:
        for line in f:
            r = json.loads(line)
            by_id[r["id"]][r["model_name"]] = r
            meta[r["id"]] = r
    H, O = "claude-haiku-4-5", "claude-opus-4-8"
    n = 0
    with open(out_path, "w") as out:
        for qid, d in by_id.items():
            if H not in d or O not in d:
                continue
            rec = {
                "id": qid,
                "query": meta[qid]["query"],
                "haiku_perf": float(d[H]["performance"]),
                "opus_perf": float(d[O]["performance"]),
                "haiku_out": int(d[H]["output_tokens"]),
                "opus_out": int(d[O]["output_tokens"]),
                "haiku_cost": d[H]["cost_usd"],
                "opus_cost": d[O]["cost_usd"],
                "input_tokens_h": int(d[H]["input_tokens"]),
                "input_tokens_o": int(d[O]["input_tokens"]),
                "task_name": meta[qid]["task_name"],
                "difficulty": meta[qid].get("difficulty"),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def main():
    for split, src, out in [
        ("train", "routing_train.jsonl", "router_multihead_train.jsonl"),
        ("test", "routing_test.jsonl", "router_multihead_test.jsonl"),
    ]:
        n = build(src, out)
        print(f"[{split}] -> {out}: {n} rows")


if __name__ == "__main__":
    main()
