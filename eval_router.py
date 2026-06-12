#!/usr/bin/env python3
"""Evaluate the router and draw the cost-vs-accuracy trade-off curve.

For each test query we read the router's P(opus) = softmax over the first-token
logits for "A"(=haiku) and "B"(=opus). Sweeping a threshold tau over that score
traces the curve between the two anchor points (all-haiku, all-opus).

Cost and correctness come from the original routing_test.jsonl (the cost_usd and
performance we already measured), so no Claude inference is needed here.

Outputs:
    router_curve.csv  - (tau, frac_opus, avg_cost, accuracy) points
    router_curve.png  - the plot with anchors, random baseline, oracle, router
"""
import json
import csv
import argparse
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
LABEL_A, LABEL_B = "A", "B"  # A=haiku, B=opus

SYSTEM_PROMPT = (
    "You are a routing model. Given a user query, pick the cheapest model that "
    "can answer it correctly. Reply with a single letter:\n"
    "A = claude-haiku-4-5 (cheap)\n"
    "B = claude-opus-4-8 (expensive, more capable)\n"
    "Answer with exactly one character: A or B."
)


def load_truth(path):
    """id -> {model_name: (performance, cost_usd)} plus query text."""
    truth = defaultdict(dict)
    query = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            truth[r["id"]][r["model_name"]] = (r["performance"], r["cost_usd"])
            query[r["id"]] = r["query"]
    return truth, query


@torch.no_grad()
def p_opus(model, tok, query, id_a, id_b, device):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    # transformers 5.x returns a BatchEncoding here; pull the ids tensor out.
    enc = tok.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    ids = enc["input_ids"].to(device)
    logits = model(input_ids=ids).logits[0, -1]  # first generated position
    la, lb = logits[id_a], logits[id_b]
    return torch.softmax(torch.stack([la, lb]), dim=0)[1].item()  # P(B=opus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="router_qwen3_5_0_8b_lora")
    ap.add_argument("--test", default="routing_test.jsonl")
    ap.add_argument("--steps", type=int, default=101)
    args = ap.parse_args()

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.adapter)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, device_map={"": 0}
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    id_a = tok.encode(LABEL_A, add_special_tokens=False)[0]
    id_b = tok.encode(LABEL_B, add_special_tokens=False)[0]

    truth, query = load_truth(args.test)
    H, O = "claude-haiku-4-5", "claude-opus-4-8"

    # router score per query
    scored = []
    for qid, q in query.items():
        if H not in truth[qid] or O not in truth[qid]:
            continue
        ph, ch = truth[qid][H]
        po, co = truth[qid][O]
        s = p_opus(model, tok, q, id_a, id_b, device)
        scored.append({"id": qid, "p_opus": s,
                       "h_perf": ph, "h_cost": ch,
                       "o_perf": po, "o_cost": co})
    n = len(scored)
    print(f"scored {n} queries")

    def point(route_fn):
        """route_fn(rec) -> 'h' or 'o'. returns (frac_opus, avg_cost, acc)."""
        cost = perf = nopus = 0.0
        for r in scored:
            if route_fn(r) == "o":
                cost += r["o_cost"]; perf += r["o_perf"]; nopus += 1
            else:
                cost += r["h_cost"]; perf += r["h_perf"]
        return nopus / n, cost / n, perf / n

    # anchors
    all_h = point(lambda r: "h")
    all_o = point(lambda r: "o")
    # oracle: cheapest correct model (matches our training label logic)
    def oracle(r):
        if r["h_perf"] == 1.0:
            return "h"
        if r["o_perf"] == 1.0:
            return "o"
        return "h"  # both wrong: cheapest, costs least for a guaranteed miss
    oracle_pt = point(oracle)

    # ------- router curve: route the highest-P(opus) queries to opus -------
    # Sweep by FRACTION sent to opus (rank queries by p_opus). This is the
    # honest control variable: cost is heavily skewed because the hard (B)
    # queries that deserve opus are also the most expensive on opus, so a
    # cost-x-axis makes any router look bad vs a straight-line "random" baseline.
    scored.sort(key=lambda r: r["p_opus"], reverse=True)
    n = len(scored)
    ps_sorted = [r["p_opus"] for r in scored]

    rows = []
    for k in range(n + 1):
        to_opus = set(range(k))  # top-k by p_opus go to opus
        cost = perf = 0.0
        for i, r in enumerate(scored):
            if i in to_opus:
                cost += r["o_cost"]; perf += r["o_perf"]
            else:
                cost += r["h_cost"]; perf += r["h_perf"]
        frac = k / n
        tau = ps_sorted[k - 1] if 0 < k <= n else (1.0 if k == 0 else 0.0)
        rows.append((tau, frac, cost / n, perf / n))

    with open("router_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tau", "frac_opus", "avg_cost_usd", "accuracy"])
        w.writerows(rows)

    # ------- summary metrics -------
    Ha, Hc = all_h[2], all_h[1]
    Oa, Oc = all_o[2], all_o[1]

    # ROC-AUC for "is this a B (opus-only-correct) query?"
    labels = [1 if (r["h_perf"] == 0.0 and r["o_perf"] == 1.0) else
              (0 if r["h_perf"] == 1.0 else -1) for r in scored]
    pos = [r["p_opus"] for r, l in zip(scored, labels) if l == 1]
    neg = [r["p_opus"] for r, l in zip(scored, labels) if l == 0]
    if pos and neg:
        wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
        auc = wins / (len(pos) * len(neg))
    else:
        auc = float("nan")

    # APGR: area between router and random, normalized by area between
    # oracle-ceiling (all-opus) and random — fraction of the gap recovered.
    router_gain = 0.0
    rand_at = lambda fr: Ha + fr * (Oa - Ha)
    for (_, fr, _, acc) in rows:
        router_gain += acc - rand_at(fr)
    apgr = router_gain / sum(((Oa) - rand_at(fr)) for (_, fr, _, _) in rows if (Oa - rand_at(fr)))

    print(f"all-haiku : cost={Hc:.5f} acc={Ha:.4f}")
    print(f"all-opus  : cost={Oc:.5f} acc={Oa:.4f}")
    print(f"oracle    : cost={oracle_pt[1]:.5f} acc={oracle_pt[2]:.4f} (frac_opus={oracle_pt[0]:.3f})")
    print(f"ROC-AUC (B detection): {auc:.4f}")
    print(f"APGR (gap recovered vs random, frac-axis): {apgr:.3f}")
    # operating points: accuracy gain over random at fixed opus fractions
    print("\n frac_opus  router_acc  random_acc  delta")
    for target in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
        k = int(round(n * target))
        acc = rows[k][3]
        print(f"  {target:.2f}      {acc:.4f}     {rand_at(k/n):.4f}    {acc-rand_at(k/n):+.4f}")

    # ------- plots: fraction-axis (honest) and cost-axis (for reference) -------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        fr = [r[1] for r in rows]; acc = [r[3] for r in rows]
        ax1.plot(fr, acc, "-", lw=2, label="LLM router (Qwen3.5-0.8B)")
        ax1.plot([0, 1], [Ha, Oa], "--", color="gray", label="random routing")
        ax1.scatter([0], [Ha], c="green", zorder=5, label="all haiku")
        ax1.scatter([1], [Oa], c="red", zorder=5, label="all opus")
        ax1.scatter([oracle_pt[0]], [oracle_pt[2]], c="black", marker="*",
                    s=160, zorder=5, label="oracle")
        ax1.set_xlabel("fraction routed to opus")
        ax1.set_ylabel("accuracy")
        ax1.set_title(f"Accuracy vs opus-usage  (AUC={auc:.3f}, APGR={apgr:.2f})")
        ax1.legend(); ax1.grid(alpha=0.3)

        cost = [r[2] for r in rows]
        ax2.plot(cost, acc, "-", lw=2, label="LLM router")
        ax2.plot([Hc, Oc], [Ha, Oa], "--", color="gray", label="random")
        ax2.scatter([Hc], [Ha], c="green", zorder=5)
        ax2.scatter([Oc], [Oa], c="red", zorder=5)
        ax2.scatter([oracle_pt[1]], [oracle_pt[2]], c="black", marker="*", s=160, zorder=5)
        ax2.set_xlabel("avg cost per query (USD)")
        ax2.set_ylabel("accuracy")
        ax2.set_title("Cost vs accuracy (cost skewed by expensive B queries)")
        ax2.legend(); ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig("router_curve.png", dpi=130)
        print("\nwrote router_curve.png and router_curve.csv")
    except Exception as e:
        print("plot skipped:", e, "(csv still written)")


if __name__ == "__main__":
    main()
