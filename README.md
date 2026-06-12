# llm-router

A small **cost-aware LLM router**: fine-tune **Qwen3.5-0.8B** to decide, per
query, whether the cheap model (**claude-haiku-4-5**) or the expensive model
(**claude-opus-4-8**) should answer — and to *predict each model's cost* so you
can trade accuracy against dollars on a continuous curve.

See [`DESIGN.md`](DESIGN.md) for the full architecture, training, and findings.

## TL;DR

- **Multi-head** model on a shared Qwen3.5-0.8B (LoRA) hidden state:
  - `routing_head` → BCE(haiku_correct, opus_correct)
  - `token_head` → MSE on z-scored `log1p(output_tokens)` (→ predicted cost)
- Champion: **routing AUC 0.75**, opus-cost corr **0.50**, cost-aware curve
  beats random routing by **+4–6 pp** accuracy at matched budget.

## Repo layout

| File | Purpose |
|---|---|
| `build_routing_dataset.py` | single-token A/B SFT dataset (haiku=A, opus=B) |
| `build_multihead_dataset.py` | multi-head dataset: query + 4 targets (perf×2, out_tokens×2) |
| `build_costaware_dataset.py` | text-gen cost-aware dataset (`A\nh=.. o=..`) |
| `train_multihead.py` | **main** multi-head trainer (DDP or single-GPU) |
| `train_router.py` | baseline A/B SFT trainer (TRL) |
| `eval_multihead.py` | eval + cost-accuracy curves (AUC, cost corr) |
| `eval_router.py` | eval for the A/B SFT router |
| `gen_synthetic.py` | generate + verify synthetic "opus-only" (B) problems |
| `measure_synthetic_tokens.py` | measure haiku/opus output tokens for synthetic B |
| `merge_multihead_synthetic.py` | merge synthetic B into the multi-head train set |
| `*.jsonl` | datasets (routing_{train,test}, router_multihead_*, synthetic_B) |
| `*.png` | result plots (champion, summary, ablations) |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch transformers trl peft accelerate datasets matplotlib boto3

# 1. build the multi-head dataset from the raw (query, model) records
python build_multihead_dataset.py        # -> router_multihead_{train,test}.jsonl

# 2. train the multi-head router (8-GPU DDP)
torchrun --standalone --nproc_per_node=8 train_multihead.py \
    --train router_multihead_train.jsonl --out router_multihead --lr 3e-4 --epochs 2
# (single GPU: just `python train_multihead.py ...`)

# 3. evaluate + draw cost-accuracy curves
python eval_multihead.py --dir router_multihead --test router_multihead_test.jsonl
```

### Optional: synthetic B data (needs Bedrock access to Opus/Haiku)
```bash
python gen_synthetic.py --n 1000 --workers 64 --out synthetic_B.jsonl
python measure_synthetic_tokens.py --in synthetic_B.jsonl --out synthetic_B_tokens.jsonl
python merge_multihead_synthetic.py       # -> router_multihead_train_aug.jsonl
```

## Data

Each raw record is a `(query, model)` pair with `performance ∈ {0,1}`,
`output_tokens`, and `cost_usd`, over GSM8K / MATH / AIME / HMMT (exact-match).
Routing label per query = cheapest model that answers correctly
(haiku → opus; both-wrong dropped for SFT, kept for the multi-head token head).

Cost is linear in tokens (R²=1.0): haiku **$5/$1** per Mtok out/in, opus **$25/$5**.
