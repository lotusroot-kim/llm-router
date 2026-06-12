#!/usr/bin/env python3
"""Multi-head router: Qwen3.5-0.8B backbone (LoRA) + two linear heads on the
last-token hidden state.

  head 1 (routing): Linear(H -> 2) -> BCEWithLogits on (haiku_correct, opus_correct)
  head 2 (tokens) : Linear(H -> 2) -> MSE on (log1p(haiku_out), log1p(opus_out))

At inference:
  p_haiku, p_opus = sigmoid(routing logits)
  pred_h_out, pred_o_out = expm1(token outputs)
  cost(model) = OUT_RATE*pred_out + IN_RATE*input_tokens   (rates known, R^2=1.0)
  cost-aware score = p_opus / max(opus_cost - haiku_cost, eps)   (or any policy)

Run on the GPU box with 8-GPU DDP:
  conda activate /home/ubuntu/efs/youngeuk/llmrouter_exp/.conda
  torchrun --standalone --nproc_per_node=8 train_multihead.py
(Falls back to single-GPU if launched with plain `python`.)
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

import argparse

MODEL_ID = "Qwen/Qwen3.5-0.8B"
# defaults; overridable via CLI
TRAIN_FILE = "router_multihead_train_aug.jsonl"
OUTPUT_DIR = "router_multihead_aug_norm"

MAX_LEN = 1024
EPOCHS = 1
BATCH = 4          # per-GPU; 8 GPUs x 4 x ACCUM = effective batch
ACCUM = 2          # 8 * 4 * 2 = 64 effective batch
LR = 3e-4
TOKEN_LOSS_W = 1.0      # heads now balanced via target normalization, so 1.0

# token targets are z-score normalized in log space (filled in main())
TOK_MEAN = [0.0, 0.0]
TOK_STD = [1.0, 1.0]

SYSTEM_PROMPT = (
    "You are a routing model. Read the user query and assess which model can "
    "answer it and how long each answer will be."
)


def sigmoid_focal_loss(logits, targets, gamma=2.0, alpha=0.25):
    """Binary focal loss (Lin et al.) for the two independent routing labels.

    Down-weights easy examples (well-classified) by (1-p_t)^gamma so the model
    focuses on the rare/hard B cases instead of being swamped by the common A.
    alpha balances positive vs negative class. Returns mean over all elements.
    """
    p = torch.sigmoid(logits)
    ce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha is not None:
        a_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = a_t * loss
    return loss.mean()


class RouterDataset(Dataset):
    def __init__(self, path, tok):
        self.rows = [json.loads(l) for l in open(path)]
        self.tok = tok

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": r["query"]}]
        enc = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True,
            truncation=True, max_length=MAX_LEN, return_dict=True,
        )
        ids = enc["input_ids"]
        # z-score normalized log targets so the token MSE is on the same scale
        # as the routing BCE (raw log targets ~5-6 made MSE ~48x larger).
        h = (math.log1p(r["haiku_out"]) - TOK_MEAN[0]) / TOK_STD[0]
        o = (math.log1p(r["opus_out"]) - TOK_MEAN[1]) / TOK_STD[1]
        return {
            "input_ids": ids,
            "haiku_perf": r["haiku_perf"],
            "opus_perf": r["opus_perf"],
            "haiku_logout": h,
            "opus_logout": o,
        }


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, attn = [], []
    for b in batch:
        ids = b["input_ids"]
        pad = maxlen - len(ids)
        # left-pad so the LAST position is always a real token
        input_ids.append([pad_id] * pad + ids)
        attn.append([0] * pad + [1] * len(ids))
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attn),
        "routing": torch.tensor([[b["haiku_perf"], b["opus_perf"]] for b in batch]),
        "tokens": torch.tensor([[b["haiku_logout"], b["opus_logout"]] for b in batch]),
    }


class MultiHeadRouter(nn.Module):
    def __init__(self, backbone, hidden):
        super().__init__()
        self.backbone = backbone
        # heads in bf16 to match the backbone's hidden-state dtype
        self.routing_head = nn.Linear(hidden, 2).to(torch.bfloat16)
        self.token_head = nn.Linear(hidden, 2).to(torch.bfloat16)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state          # [B, T, H]
        # last real token is the final column (we left-padded)
        last = h[:, -1, :]                 # keep backbone dtype (bf16)
        return self.routing_head(last), self.token_head(last)


def main():
    global TRAIN_FILE, OUTPUT_DIR, LR, EPOCHS, TOK_MEAN, TOK_STD
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=TRAIN_FILE)
    ap.add_argument("--out", default=OUTPUT_DIR)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--loss", choices=["bce", "focal"], default="bce",
                    help="routing-head loss: plain BCE or focal (for B imbalance)")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    # alpha=0.5 => no positive/negative class preference; focal's hard-example
    # focus comes from gamma. Our labels are mostly-positive (both models often
    # correct), so the standard 0.25 (which down-weights positives) is wrong here.
    ap.add_argument("--focal-alpha", type=float, default=0.5)
    args = ap.parse_args()
    TRAIN_FILE, OUTPUT_DIR, LR, EPOCHS = args.train, args.out, args.lr, args.epochs

    # compute token-target normalization stats from the train file (log space)
    _ho, _oo = [], []
    for _l in open(TRAIN_FILE):
        _r = json.loads(_l)
        _ho.append(math.log1p(_r["haiku_out"]))
        _oo.append(math.log1p(_r["opus_out"]))
    import statistics as _st
    TOK_MEAN = [_st.mean(_ho), _st.mean(_oo)]
    TOK_STD = [_st.pstdev(_ho) or 1.0, _st.pstdev(_oo) or 1.0]

    # ---- DDP setup (works single-GPU too if env vars are absent) ----
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world = dist.get_world_size()
    else:
        rank, local_rank, world = 0, 0, 1
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    is_main = rank == 0

    def log(*a):
        if is_main:
            print(*a, flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    # AutoModel = backbone without LM head; gives last_hidden_state
    backbone = AutoModel.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="FEATURE_EXTRACTION",
    )
    backbone = get_peft_model(backbone, lora)
    # non-reentrant checkpointing plays nicely with DDP + static_graph
    backbone.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.enable_input_require_grads()
    cfg = backbone.config
    hidden = getattr(cfg, "hidden_size", None) or cfg.text_config.hidden_size

    model = MultiHeadRouter(backbone, hidden).to(device)
    if is_main:
        model.backbone.print_trainable_parameters()
    if ddp:
        # gradient checkpointing + DDP: disable the reentrant find-unused check
        model = DDP(model, device_ids=[local_rank],
                    find_unused_parameters=False, static_graph=True)
    core = model.module if ddp else model

    ds = RouterDataset(TRAIN_FILE, tok)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) \
        if ddp else None
    dl = DataLoader(ds, batch_size=BATCH, shuffle=(sampler is None),
                    sampler=sampler, collate_fn=lambda b: collate(b, pad_id))

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LR)
    steps = (len(dl) // ACCUM) * EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, int(0.03 * steps), steps)

    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()
    if args.loss == "focal":
        routing_loss = lambda lo, ta: sigmoid_focal_loss(
            lo, ta, gamma=args.focal_gamma, alpha=args.focal_alpha)
        log(f"routing loss: focal (gamma={args.focal_gamma}, alpha={args.focal_alpha})")
    else:
        routing_loss = bce
        log("routing loss: BCE")

    model.train()
    step = 0
    for ep in range(EPOCHS):
        if sampler is not None:
            sampler.set_epoch(ep)
        for it, b in enumerate(dl):
            ids = b["input_ids"].to(device)
            am = b["attention_mask"].to(device)
            rt = b["routing"].to(device)
            tk = b["tokens"].to(device)

            rlogits, tpred = model(ids, am)
            loss_r = routing_loss(rlogits.float(), rt)
            loss_t = mse(tpred.float(), tk)
            loss = (loss_r + TOKEN_LOSS_W * loss_t) / ACCUM
            loss.backward()

            if (it + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    log(f"ep{ep} step{step}/{steps} "
                        f"loss_r={loss_r.item():.4f} loss_t={loss_t.item():.4f}")

    if is_main:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        core.backbone.save_pretrained(OUTPUT_DIR)
        torch.save({"routing_head": core.routing_head.state_dict(),
                    "token_head": core.token_head.state_dict(),
                    "hidden": hidden,
                    "tok_mean": TOK_MEAN, "tok_std": TOK_STD},
                   os.path.join(OUTPUT_DIR, "heads.pt"))
        tok.save_pretrained(OUTPUT_DIR)
        log("saved to " + OUTPUT_DIR)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
