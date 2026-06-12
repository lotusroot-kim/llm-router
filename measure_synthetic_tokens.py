#!/usr/bin/env python3
"""Measure haiku/opus output (and input) token counts for synthetic B problems.

The synthetic_B.jsonl rows have routing labels but no token counts, which the
multi-head token-regression head needs. Here we have each model solve the
problem once (same prompt as verification) and record the usage token counts,
matching the schema of routing_train.jsonl's records.

Writes synthetic_B_tokens.jsonl with, per problem:
    id, query, haiku_out, opus_out, haiku_in, opus_in,
    haiku_cost, opus_cost, haiku_perf=0, opus_perf=1, task_name, difficulty
(perf is fixed from the verified routing label: haiku wrong, opus right.)

Resumable: skips problems already present in the output.
"""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config

REGION = "us-west-2"
OPUS = "us.anthropic.claude-opus-4-8"
HAIKU = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
OUT_RATE = {"h": 5e-6, "o": 25e-6}
IN_RATE = {"h": 1e-6, "o": 5e-6}

SOLVE = ("Solve the following problem. Think step by step, then give the final "
         "answer on its own line as \\boxed{{...}}.\n\nProblem:\n{problem}")

br = boto3.client("bedrock-runtime", region_name=REGION,
                  config=Config(read_timeout=600, max_pool_connections=128,
                                retries={"max_attempts": 12, "mode": "adaptive"}))


def solve_usage(model, problem):
    """Return (output_tokens, input_tokens) for one solve."""
    for attempt in range(8):
        try:
            r = br.converse(modelId=model,
                            messages=[{"role": "user",
                                       "content": [{"text": SOLVE.format(problem=problem)}]}],
                            inferenceConfig={"maxTokens": 8000})
            u = r["usage"]
            return u["outputTokens"], u["inputTokens"]
        except Exception:
            if attempt == 7:
                return None, None
            import time
            time.sleep(2 ** min(attempt, 5))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="synthetic_B.jsonl")
    ap.add_argument("--out", default="synthetic_B_tokens.jsonl")
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp)]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} synthetic B, {len(done)} already measured, {len(todo)} to do",
          flush=True)

    lock = threading.Lock()
    out_f = open(args.out, "a")
    n = [0]

    def work(r):
        problem = r["messages"][1]["content"]
        ho, hi = solve_usage(HAIKU, problem)
        oo, oi = solve_usage(OPUS, problem)
        if ho is None or oo is None:
            with lock:
                n[0] += 1
                print(f"[{n[0]}/{len(todo)}] FAILED {r['id']}", flush=True)
            return
        rec = {
            "id": r["id"], "query": problem,
            "haiku_out": ho, "opus_out": oo,
            "haiku_in": hi, "opus_in": oi,
            "haiku_cost": OUT_RATE["h"] * ho + IN_RATE["h"] * hi,
            "opus_cost": OUT_RATE["o"] * oo + IN_RATE["o"] * oi,
            "haiku_perf": 0.0, "opus_perf": 1.0,   # from the verified B label
            "task_name": r.get("task_name"), "difficulty": r.get("difficulty"),
            "synthetic": True,
        }
        with lock:
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n"); out_f.flush()
            n[0] += 1
            if n[0] % 20 == 0:
                print(f"[{n[0]}/{len(todo)}] ok (h_out={ho} o_out={oo})", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))

    out_f.close()
    print("DONE -> " + args.out, flush=True)


if __name__ == "__main__":
    main()
