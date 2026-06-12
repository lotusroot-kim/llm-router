#!/usr/bin/env python3
"""Build a cost-aware routing SFT dataset.

The assistant learns to emit, for each query:
    <route><newline>h=<haiku_out_tokens> o=<opus_out_tokens>

  - First token is the routing letter A (haiku) or B (opus) = the cheapest model
    that answers correctly. Keeping it first means we can still read a clean
    P(opus) confidence from the first-token logits (softmax over "A","B").
  - The second line is the predicted OUTPUT token count for each model. Cost is
    a fixed linear function of output tokens (haiku $5/M, opus $25/M out), so
    predicting output length === predicting cost. We round to log-spaced bins so
    the model isn't punished for tiny numeric errors and the targets tokenize short.

At inference:
    P(opus)        from first-token logits
    pred_h, pred_o from parsing "h=.. o=.."
    extra_cost     = opus_cost(pred_o) - haiku_cost(pred_h)
    score          = P(opus) / max(extra_cost, eps)
and we upgrade the highest-score queries to opus within a budget.

Train drops both-wrong queries (no routing label); test keeps everything.
"""
import json
from collections import defaultdict

ROUTING_MODELS = ["claude-haiku-4-5", "claude-opus-4-8"]
LABEL_TOKEN = {"claude-haiku-4-5": "A", "claude-opus-4-8": "B"}

SYSTEM_PROMPT = (
    "You are a routing model. For the user query, decide the cheapest model that "
    "can answer it correctly and estimate each model's output length.\n"
    "Reply in exactly this format:\n"
    "<LETTER>\n"
    "h=<haiku output tokens> o=<opus output tokens>\n"
    "where LETTER is A (claude-haiku-4-5, cheap) or B (claude-opus-4-8, "
    "expensive, more capable)."
)


def round_bin(n):
    """Round a token count to a coarse log-spaced bin to denoise the target.

    Bins: 0,10,20,...,100,150,...,1000,1500,...,10000,15000,... This keeps the
    label short and tolerant of small estimation errors.
    """
    n = max(0, int(n))
    if n <= 100:
        return int(round(n / 10) * 10)
    if n <= 1000:
        return int(round(n / 50) * 50)
    if n <= 10000:
        return int(round(n / 500) * 500)
    return int(round(n / 2500) * 2500)


def build(in_path, out_path, keep_unsolved=False):
    by_id = defaultdict(dict)
    meta = {}
    with open(in_path) as f:
        for line in f:
            r = json.loads(line)
            by_id[r["id"]][r["model_name"]] = r
            meta[r["id"]] = r
    H, O = "claude-haiku-4-5", "claude-opus-4-8"

    kept = dropped = unsolved = 0
    with open(out_path, "w") as out:
        for qid, d in by_id.items():
            if H not in d or O not in d:
                continue
            # cheapest correct model -> routing letter
            label = None
            for m in ROUTING_MODELS:
                if d[m]["performance"] == 1.0:
                    label = m
                    break
            if label is None and not keep_unsolved:
                dropped += 1
                continue

            rec = meta[qid]
            h_out = round_bin(d[H]["output_tokens"])
            o_out = round_bin(d[O]["output_tokens"])
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": rec["query"]},
            ]
            if label is not None:
                letter = LABEL_TOKEN[label]
                completion = f"{letter}\nh={h_out} o={o_out}"
                messages.append({"role": "assistant", "content": completion})
            else:
                unsolved += 1

            sample = {
                "messages": messages,
                "label_token": LABEL_TOKEN[label] if label else None,
                "label_model": label,
                "haiku_out": d[H]["output_tokens"],
                "opus_out": d[O]["output_tokens"],
                "haiku_out_bin": h_out,
                "opus_out_bin": o_out,
                "haiku_cost": d[H]["cost_usd"],
                "opus_cost": d[O]["cost_usd"],
                "haiku_perf": d[H]["performance"],
                "opus_perf": d[O]["performance"],
                "id": qid,
                "task_name": rec["task_name"],
                "difficulty": rec.get("difficulty"),
            }
            out.write(json.dumps(sample, ensure_ascii=False) + "\n")
            kept += 1
    return kept, dropped, unsolved


def main():
    for split, src, out, keep in [
        ("train", "routing_train.jsonl", "router_costaware_train.jsonl", False),
        ("test", "routing_test.jsonl", "router_costaware_test.jsonl", True),
    ]:
        kept, dropped, unsolved = build(src, out, keep_unsolved=keep)
        print(f"[{split}] -> {out}: kept={kept} dropped={dropped} unsolved={unsolved}")


if __name__ == "__main__":
    main()
