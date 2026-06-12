#!/usr/bin/env python3
"""Evaluate the cost-aware router and draw cost-vs-accuracy curves.

The model emits, for each query:
    <A|B>\nh=<haiku_out> o=<opus_out>

We extract:
  - P(opus): softmax over first-token logits for "A","B"
  - pred_h, pred_o: parsed predicted OUTPUT tokens for each model
  - pred extra-cost = opus_cost(pred_o) - haiku_cost(pred_h)
where cost(out, model) = OUT_RATE[model]*out + IN_RATE[model]*input_tokens.

Then we compare several routing orders on the cost-accuracy plane:
  - random
  - P(opus) only                       (ignores cost -> loses on cost axis)
  - cost-aware: P(opus) / pred_extra_cost
  - oracle: true (acc gain)/(true extra cost)
Cost/correctness come from routing_test.jsonl (already measured), so no Claude
calls are needed here.
"""
import argparse
import csv
import json
import re
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
# token -> cost rates recovered from the data (R^2=1.0)
OUT_RATE = {"h": 5e-6, "o": 25e-6}     # $ per output token
IN_RATE = {"h": 1e-6, "o": 5e-6}       # $ per input token

SYSTEM_PROMPT = (
    "You are a routing model. For the user query, decide the cheapest model that "
    "can answer it correctly and estimate each model's output length.\n"
    "Reply in exactly this format:\n"
    "<LETTER>\n"
    "h=<haiku output tokens> o=<opus output tokens>\n"
    "where LETTER is A (claude-haiku-4-5, cheap) or B (claude-opus-4-8, "
    "expensive, more capable)."
)


def load_truth(path):
    truth = defaultdict(dict)
    query = {}
    intoks = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            truth[r["id"]][r["model_name"]] = (r["performance"], r["cost_usd"])
            query[r["id"]] = r["query"]
            intoks[r["id"]] = r["input_tokens"]
    return truth, query, intoks


@torch.no_grad()
def route_and_predict(model, tok, query, id_a, id_b, device):
    """Return (p_opus, pred_haiku_out, pred_opus_out)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    ids = enc["input_ids"].to(device)
    # first-token logits -> P(opus)
    logits = model(input_ids=ids).logits[0, -1]
    p_opus = torch.softmax(torch.stack([logits[id_a], logits[id_b]]), 0)[1].item()
    # greedy-generate the short completion to read the predicted token counts
    out = model.generate(input_ids=ids, max_new_tokens=20, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    ph = po = None
    m = re.search(r"h\s*=\s*(\d+)", text)
    if m:
        ph = int(m.group(1))
    m = re.search(r"o\s*=\s*(\d+)", text)
    if m:
        po = int(m.group(1))
    return p_opus, ph, po, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="router_costaware_lora")
    ap.add_argument("--test", default="routing_test.jsonl")
    args = ap.parse_args()

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    id_a = tok.encode("A", add_special_tokens=False)[0]
    id_b = tok.encode("B", add_special_tokens=False)[0]

    truth, query, intoks = load_truth(args.test)
    H, O = "claude-haiku-4-5", "claude-opus-4-8"

    rows = []
    n_parse_ok = 0
    for qid, q in query.items():
        if H not in truth[qid] or O not in truth[qid]:
            continue
        hp, hc = truth[qid][H]
        op, oc = truth[qid][O]
        p, ph, po, _ = route_and_predict(model, tok, q, id_a, id_b, device)
        it = intoks[qid]
        # predicted costs from predicted output tokens (+ known input tokens)
        if ph is not None and po is not None:
            n_parse_ok += 1
            pred_hc = OUT_RATE["h"] * ph + IN_RATE["h"] * it
            pred_oc = OUT_RATE["o"] * po + IN_RATE["o"] * it
        else:
            pred_hc, pred_oc = hc, oc  # fallback
        rows.append(dict(p=p, ph=ph, po=po, hp=hp, hc=hc, op=op, oc=oc,
                         pred_hc=pred_hc, pred_oc=pred_oc, intok=it))

    n = len(rows)
    print(f"scored {n} queries, parsed token preds for {n_parse_ok} ({100*n_parse_ok/n:.0f}%)")

    arr = {k: np.array([r[k] for r in rows], float) for k in
           ["p", "hp", "hc", "op", "oc", "pred_hc", "pred_oc"]}
    Ha, Hc = arr["hp"].mean(), arr["hc"].mean()
    Oa, Oc = arr["op"].mean(), arr["oc"].mean()

    # prediction quality: how well do predicted output tokens track real cost?
    valid = np.array([r["po"] is not None for r in rows])
    if valid.any():
        corr_o = np.corrcoef(arr["pred_oc"][valid], arr["oc"][valid])[0, 1]
        corr_h = np.corrcoef(arr["pred_hc"][valid], arr["hc"][valid])[0, 1]
        print(f"corr(pred_opus_cost, true_opus_cost)  = {corr_o:.3f}")
        print(f"corr(pred_haiku_cost, true_haiku_cost) = {corr_h:.3f}")

    def curve(key, descending=True):
        idx = np.argsort(-key if descending else key)
        to_o = np.zeros(n, bool)
        pts = [(Hc, Ha)]
        for j in idx:
            to_o[j] = True
            pts.append((np.where(to_o, arr["oc"], arr["hc"]).mean(),
                        np.where(to_o, arr["op"], arr["hp"]).mean()))
        return np.array(sorted(pts))

    eps = 1e-6
    c_p = curve(arr["p"])                                   # P(opus) only
    c_ca = curve(arr["p"] / np.maximum(arr["pred_oc"] - arr["pred_hc"], eps))  # cost-aware (predicted)
    c_ideal = curve(arr["p"] / np.maximum(arr["oc"] - arr["hc"], eps))         # P/true-cost
    gain = arr["op"] - arr["hp"]
    addc = np.maximum(arr["oc"] - arr["hc"], eps)
    c_oracle = curve(np.where(gain > 0, gain / addc, -1e9))

    def acc_at(c, b):
        c = c[c[:, 0].argsort()]
        return float(np.interp(b, c[:, 0], c[:, 1]))

    print(f"\nall-haiku acc={Ha:.4f} cost={Hc:.5f}")
    print(f"all-opus  acc={Oa:.4f} cost={Oc:.5f}")
    print("\naccuracy at fixed COST budget:")
    print(f"{'budget':>8} {'random':>8} {'P(opus)':>8} {'cost-aware':>10} {'P/true$':>8} {'oracle':>8}")
    for b in [0.004, 0.005, 0.006, 0.007, 0.008]:
        rnd = Ha + (b - Hc) / (Oc - Hc) * (Oa - Ha)
        print(f"{b:8.4f} {rnd:8.4f} {acc_at(c_p,b):8.4f} {acc_at(c_ca,b):10.4f} "
              f"{acc_at(c_ideal,b):8.4f} {acc_at(c_oracle,b):8.4f}")

    np.savez("costaware_curves.npz", c_p=c_p, c_ca=c_ca, c_ideal=c_ideal,
             c_oracle=c_oracle, Ha=Ha, Hc=Hc, Oa=Oa, Oc=Oc)
    with open("costaware_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p_opus", "pred_h_out", "pred_o_out", "hp", "op",
                    "hc", "oc", "pred_hc", "pred_oc"])
        for r in rows:
            w.writerow([r["p"], r["ph"], r["po"], r["hp"], r["op"],
                        r["hc"], r["oc"], r["pred_hc"], r["pred_oc"]])
    print("\nsaved costaware_curves.npz and costaware_scores.csv")


if __name__ == "__main__":
    main()
