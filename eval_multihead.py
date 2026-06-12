#!/usr/bin/env python3
"""Evaluate the multi-head router and draw cost-vs-accuracy curves.

Loads the LoRA backbone + the two saved heads, then for each test query reads:
  p_haiku, p_opus     = sigmoid(routing head)
  pred_h_out, pred_o_out = expm1(token head)
  pred costs via the known linear token->cost map.

Compares routing policies on the cost-accuracy plane:
  random / P(opus) only / cost-aware (predicted) / P-true-cost / oracle
plus reports routing AUC and token-prediction correlations.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MAX_LEN = 1024
OUT_RATE = {"h": 5e-6, "o": 25e-6}
IN_RATE = {"h": 1e-6, "o": 5e-6}
SYSTEM_PROMPT = (
    "You are a routing model. Read the user query and assess which model can "
    "answer it and how long each answer will be."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="router_multihead")
    ap.add_argument("--test", default="router_multihead_test.jsonl")
    args = ap.parse_args()
    device = "cuda"

    tok = AutoTokenizer.from_pretrained(args.dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    backbone = AutoModel.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    backbone = PeftModel.from_pretrained(backbone, args.dir).to(device).eval()

    heads = torch.load(os.path.join(args.dir, "heads.pt"), map_location=device)
    hidden = heads["hidden"]
    routing_head = nn.Linear(hidden, 2).to(device, torch.bfloat16)
    token_head = nn.Linear(hidden, 2).to(device, torch.bfloat16)
    routing_head.load_state_dict(heads["routing_head"])
    token_head.load_state_dict(heads["token_head"])
    routing_head.eval(); token_head.eval()
    # token targets were z-score normalized in log space during training
    tok_mean = heads.get("tok_mean", [0.0, 0.0])
    tok_std = heads.get("tok_std", [1.0, 1.0])

    rows = []
    with open(args.test) as f:
        data = [json.loads(l) for l in f]

    @torch.no_grad()
    def infer(query):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      tokenize=True, truncation=True,
                                      max_length=MAX_LEN, return_dict=True,
                                      return_tensors="pt")
        ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        h = backbone(input_ids=ids, attention_mask=am).last_hidden_state[:, -1, :]
        rl = routing_head(h).float()[0]
        tp = token_head(h).float()[0].tolist()
        p_h, p_o = torch.sigmoid(rl).tolist()
        # invert the z-score + log1p normalization to get real token counts
        import math as _m
        out_h = _m.expm1(tp[0] * tok_std[0] + tok_mean[0])
        out_o = _m.expm1(tp[1] * tok_std[1] + tok_mean[1])
        return p_h, p_o, max(out_h, 0.0), max(out_o, 0.0)

    for r in data:
        p_h, p_o, oh, oo = infer(r["query"])
        rows.append(dict(
            p_h=p_h, p_o=p_o, pred_h_out=oh, pred_o_out=oo,
            hp=r["haiku_perf"], op=r["opus_perf"],
            hc=r["haiku_cost"], oc=r["opus_cost"],
            ho=r["haiku_out"], oo_true=r["opus_out"],
            it_h=r["input_tokens_h"], it_o=r["input_tokens_o"],
        ))

    a = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    n = len(rows)
    Ha, Hc = a["hp"].mean(), a["hc"].mean()
    Oa, Oc = a["op"].mean(), a["oc"].mean()

    pred_hc = OUT_RATE["h"] * a["pred_h_out"] + IN_RATE["h"] * a["it_h"]
    pred_oc = OUT_RATE["o"] * a["pred_o_out"] + IN_RATE["o"] * a["it_o"]

    # quality metrics
    def auc(score, label):
        pos, neg = score[label == 1], score[label == 0]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))

    isB = ((a["hp"] == 0) & (a["op"] == 1)).astype(int)
    # router B-score: prefer opus when p_o high and p_h low
    bscore = a["p_o"] - a["p_h"]
    print(f"routing AUC (B detection, p_o - p_h): {auc(bscore, isB):.4f}")
    print(f"routing AUC (p_o alone):             {auc(a['p_o'], isB):.4f}")
    print(f"corr(pred_opus_out, true_opus_out):  {np.corrcoef(a['pred_o_out'], a['oo_true'])[0,1]:.3f}")
    print(f"corr(pred_haiku_out, true_haiku_out):{np.corrcoef(a['pred_h_out'], a['ho'])[0,1]:.3f}")
    print(f"corr(pred_opus_cost, true_opus_cost):{np.corrcoef(pred_oc, a['oc'])[0,1]:.3f}")

    def curve(key, descending=True):
        idx = np.argsort(-key if descending else key)
        to_o = np.zeros(n, bool)
        pts = [(Hc, Ha)]
        for j in idx:
            to_o[j] = True
            pts.append((np.where(to_o, a["oc"], a["hc"]).mean(),
                        np.where(to_o, a["op"], a["hp"]).mean()))
        return np.array(sorted(pts))

    eps = 1e-6
    c_p = curve(a["p_o"] - a["p_h"])
    c_ca = curve((a["p_o"] - a["p_h"]) / np.maximum(pred_oc - pred_hc, eps))
    c_ideal = curve((a["p_o"] - a["p_h"]) / np.maximum(a["oc"] - a["hc"], eps))
    gain = a["op"] - a["hp"]
    c_oracle = curve(np.where(gain > 0, gain / np.maximum(a["oc"] - a["hc"], eps), -1e9))

    def acc_at(c, b):
        c = c[c[:, 0].argsort()]
        return float(np.interp(b, c[:, 0], c[:, 1]))

    print(f"\nall-haiku acc={Ha:.4f} cost={Hc:.5f}   all-opus acc={Oa:.4f} cost={Oc:.5f}")
    print("\naccuracy at fixed COST budget:")
    print(f"{'budget':>8} {'random':>8} {'P(route)':>9} {'cost-aware':>11} {'P/true$':>8} {'oracle':>8}")
    for b in [0.004, 0.005, 0.006, 0.007, 0.008]:
        rnd = Ha + (b - Hc) / (Oc - Hc) * (Oa - Ha)
        print(f"{b:8.4f} {rnd:8.4f} {acc_at(c_p,b):9.4f} {acc_at(c_ca,b):11.4f} "
              f"{acc_at(c_ideal,b):8.4f} {acc_at(c_oracle,b):8.4f}")

    np.savez("multihead_curves.npz", c_p=c_p, c_ca=c_ca, c_ideal=c_ideal,
             c_oracle=c_oracle, Ha=Ha, Hc=Hc, Oa=Oa, Oc=Oc)
    with open("multihead_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p_h", "p_o", "pred_h_out", "pred_o_out", "hp", "op",
                    "hc", "oc", "pred_hc", "pred_oc"])
        for i, r in enumerate(rows):
            w.writerow([r["p_h"], r["p_o"], r["pred_h_out"], r["pred_o_out"],
                        r["hp"], r["op"], r["hc"], r["oc"], pred_hc[i], pred_oc[i]])
    print("\nsaved multihead_curves.npz and multihead_scores.csv")


if __name__ == "__main__":
    main()
