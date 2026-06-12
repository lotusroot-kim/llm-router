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

MODEL_ID = "Qwen/Qwen3.5-0.8B"
TRAIN_FILE = "router_multihead_train_aug.jsonl"
OUTPUT_DIR = "router_multihead_aug"

MAX_LEN = 1024
EPOCHS = 4
BATCH = 4          # per-GPU; 8 GPUs x 4 x ACCUM = effective batch
ACCUM = 2          # 8 * 4 * 2 = 64 effective batch
LR = 3e-4          # scaled up slightly for the larger effective batch
TOKEN_LOSS_W = 0.3      # weight on the token-regression loss vs routing BCE

SYSTEM_PROMPT = (
    "You are a routing model. Read the user query and assess which model can "
    "answer it and how long each answer will be."
)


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
        return {
            "input_ids": ids,
            "haiku_perf": r["haiku_perf"],
            "opus_perf": r["opus_perf"],
            # regress in log space; tokens span 3..32768
            "haiku_logout": math.log1p(r["haiku_out"]),
            "opus_logout": math.log1p(r["opus_out"]),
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
            loss_r = bce(rlogits.float(), rt)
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
                    "hidden": hidden}, os.path.join(OUTPUT_DIR, "heads.pt"))
        tok.save_pretrained(OUTPUT_DIR)
        log("saved to " + OUTPUT_DIR)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
