# Cost-Aware LLM Router — Design (compact)

## Architecture
```
Qwen3.5-0.8B backbone (LoRA, FEATURE_EXTRACTION)
   → last-token hidden state h  [B, H=1024]   (left-padded → pos −1 is real)
        ├── routing_head: Linear(H→2) → BCEWithLogits(haiku_correct, opus_correct)
        └── token_head  : Linear(H→2) → MSE(z-score of log1p(haiku_out, opus_out))
```
**Inference score**: `p_opus − p_haiku` (routing) · `(p_opus−p_haiku)/(pred_cost_o−pred_cost_h)` (cost-aware).
Cost = OUT_RATE·pred_out + IN_RATE·in_tok (haiku 5/1, opus 25/5 $/Mtok; R²=1.0).

## Train data
Per query `q`, run both models → record `haiku_correct, opus_correct, haiku_out, opus_out`.
GSM8K/MATH/AIME/HMMT · train 2,400 / test 600 (no overlap) · B(opus-only)≈12.5% train, 15.7% test.
**Token targets z-scored in log space** (raw MSE was ~48× the BCE → starved routing head). Stats saved in `heads.pt`.

## Train procedure
LoRA r16/α32/dropout0.05 (q,k,v,o,gate,up,down) · 6.4M/859M params (0.74%) · bf16 (loss fp32).
AdamW lr 3e-4, cosine + 3% warmup, grad-clip 1.0, max_len 1024.
Effective batch 64 (4/GPU × accum2 × 8 GPU) · grad-checkpoint (non-reentrant) · 1–2 epochs.
8× L40S: DDP (`torchrun -nproc 8`) per config, or 1 exp/GPU for sweeps.

## Eval
600 test queries → AUC (B detection), corr(pred_cost, true_cost), cost-accuracy curve
(sweep threshold; uses measured cost/perf). Baselines: all-haiku, all-opus, random, P/true-cost, oracle.

## Results
| config | AUC | opus-cost corr |
|---|---|---|
| routing only | 0.78 | — |
| multi-head (no norm) | 0.74 | 0.44 |
| +synthetic / focal | 0.70 / 0.69 | 0.26 / 0.51 |
| **champion: orig + BCE + target-norm** | **0.75** | **0.50** |

Champion cost-aware curve beats random by **+4–6 pp**.
Lessons: (1) target-norm = biggest win; (2) must predict cost, not just route;
(3) need both cost heads (marginal = opus−haiku); (4) `p_o−p_h` already ~optimal for AUC;
(5) focal & naive synthetic-B both hurt (calibration / mode-collapse).
