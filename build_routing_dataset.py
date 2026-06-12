#!/usr/bin/env python3
"""Build an Opus-vs-Haiku routing fine-tuning dataset.

For each query we look at whether claude-haiku-4-5 and claude-opus-4-8 solved it
(performance == 1.0). The routing label is the cheapest model that got it right:

    haiku correct                -> "claude-haiku-4-5"   (cheapest)
    haiku wrong, opus correct    -> "claude-opus-4-8"
    both wrong                   -> dropped from the dataset

Output is SFT-style chat jsonl ready for fine-tuning Qwen3.5-0.8B.
"""
import json
from collections import defaultdict

# Only these two models participate in routing. Order = cheapest first.
ROUTING_MODELS = ["claude-haiku-4-5", "claude-opus-4-8"]

# Single-token routing labels. "A" = cheapest correct model (haiku),
# "B" = opus. A/B are each exactly one token in the Qwen tokenizer, so the
# router's confidence is just softmax over the two first-token logits.
LABEL_TOKEN = {"claude-haiku-4-5": "A", "claude-opus-4-8": "B"}

SYSTEM_PROMPT = (
    "You are a routing model. Given a user query, pick the cheapest model that "
    "can answer it correctly. Reply with a single letter:\n"
    "A = claude-haiku-4-5 (cheap)\n"
    "B = claude-opus-4-8 (expensive, more capable)\n"
    "Answer with exactly one character: A or B."
)


def build(in_path, out_path, keep_unsolved=False):
    """Build a routing dataset.

    keep_unsolved=False (train): drop queries no routing model solved.
    keep_unsolved=True  (test):  keep every query; both-wrong cases get
                                  label=null and no assistant turn, so the
                                  eval reflects the real deployment mix.
    """
    # group records by query id
    by_id = defaultdict(dict)
    meta = {}
    with open(in_path) as f:
        for line in f:
            r = json.loads(line)
            by_id[r["id"]][r["model_name"]] = r["performance"]
            meta[r["id"]] = r  # keep one record for query text / task info

    kept, dropped, unsolved = 0, 0, 0
    with open(out_path, "w") as out:
        for qid, perf in by_id.items():
            # pick cheapest model with performance == 1.0
            label = None
            for m in ROUTING_MODELS:
                if perf.get(m, 0.0) == 1.0:
                    label = m
                    break

            if label is None and not keep_unsolved:
                dropped += 1
                continue

            rec = meta[qid]
            token = LABEL_TOKEN[label] if label is not None else None
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": rec["query"]},
            ]
            if token is not None:
                messages.append({"role": "assistant", "content": token})
            else:
                unsolved += 1

            sample = {
                "messages": messages,
                "label_token": token,  # "A"/"B", null = neither model solved it
                "label_model": label,  # full model name, null = unsolved
                "id": qid,
                "task_name": rec["task_name"],
                "difficulty": rec.get("difficulty"),
            }
            out.write(json.dumps(sample, ensure_ascii=False) + "\n")
            kept += 1

    return kept, dropped, unsolved


def main():
    # train: drop unsolved.  test: keep every query (label=null when unsolved).
    configs = [
        ("train", "routing_train.jsonl", "router_sft_train.jsonl", False),
        ("test", "routing_test.jsonl", "router_sft_test.jsonl", True),
    ]
    for split, src, out, keep_unsolved in configs:
        kept, dropped, unsolved = build(src, out, keep_unsolved=keep_unsolved)
        # label distribution
        dist = defaultdict(int)
        with open(out) as f:
            for line in f:
                dist[str(json.loads(line)["label_token"])] += 1
        print(f"[{split}] -> {out}: kept={kept} dropped={dropped} unsolved(label=null)={unsolved}")
        print(f"         label dist: {dict(dist)}")


if __name__ == "__main__":
    main()
