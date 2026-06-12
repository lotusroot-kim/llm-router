#!/usr/bin/env python3
"""Fine-tune Qwen3.5-0.8B as an Opus-vs-Haiku router via SFT (LoRA).

The dataset (router_sft_train.jsonl) is chat-formatted; the assistant turn is a
single token "A" (route to haiku) or "B" (route to opus). We train on the
completion only so the model learns to emit that one token after the prompt.

Run on the GPU box:
    conda activate /home/ubuntu/efs/youngeuk/llmrouter_exp/.conda
    python train_router.py
"""
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_ID = "Qwen/Qwen3.5-0.8B"
TRAIN_FILE = "router_costaware_train.jsonl"
OUTPUT_DIR = "router_costaware_lora"


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Qwen3.5-0.8B is a VLM checkpoint; we only use the text path. Load the
    # causal-LM view so the head/logits are over the text vocab.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False

    ds = load_dataset("json", data_files=TRAIN_FILE, split="train")

    # LoRA keeps it light; 0.8B full-FT also fits on one L40S but LoRA is plenty
    # for a 2-class routing head and trains fast.
    from peft import LoraConfig
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    cfg = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        # Qwen3.5 has a 248K vocab. TRL logs per-token entropy over the full
        # vocab, so a [batch*seq, 248320] float tensor blows up VRAM. Keep the
        # batch modest and recover the effective size via grad accumulation.
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,   # effective batch = 16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        # prompts are ~160 tokens; cap tight to save memory
        max_length=1024,
        # train only on the assistant completion (the A/B token), not the prompt
        completion_only_loss=True,
        report_to="none",
        dataset_num_proc=4,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tok.save_pretrained(OUTPUT_DIR)
    print("saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
