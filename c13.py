# ==============================================================================
# Step 6: QLoRA SFT on 81 Pure Distilled Traces (r=16, lora_alpha=16, Scale 1.0)
# Kaggle Forum #750713 Calibration: lora_alpha=16 eliminates repetition loops!
# ==============================================================================
import os
import gc
import json
import shutil
import zipfile
from pathlib import Path
import torch
from torch.utils.data import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments

gc.collect()
torch.cuda.empty_cache()

training_jsonl = Path("/content/gold_path_distilled_81.jsonl")
if not training_jsonl.exists():
    training_jsonl = Path("/content/gold_path_unified_multirepo.jsonl")
assert training_jsonl.exists(), f"Missing {training_jsonl}! Upload gold_path_distilled_81.jsonl first."

shutil.rmtree("/content/adapters_short", ignore_errors=True)
shutil.rmtree("/content/training_checkpoints_short", ignore_errors=True)
OUTPUT_DIR = Path("/content/adapters_short/main_lora")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

class CompletionOnlySurgicalDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=4096):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        # Auto-detect turn markers for the loaded Gemma tokenizer
        test_txt = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}, {"role": "model", "content": "hello"}], tokenize=False)
        if "<start_of_turn>model" in test_txt:
            self.model_start_seq = tokenizer.encode("<start_of_turn>model\n", add_special_tokens=False)
            self.end_of_turn_id = tokenizer.encode("<end_of_turn>", add_special_tokens=False)[0]
        else:
            self.model_start_seq = tokenizer.encode("<|turn>model\n", add_special_tokens=False)
            self.end_of_turn_id = tokenizer.encode("<turn|>", add_special_tokens=False)[0]

        with open(jsonl_path, "r", encoding="utf-8") as f:
            raw_data = [json.loads(line) for line in f if line.strip()]

        print(f"Building completion-only masks for {len(raw_data)} trajectories (max_length={max_length})...")
        compacted_count = 0
        for entry in raw_data:
            msgs = list(entry["messages"])
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            input_ids = tokenizer.encode(text, add_special_tokens=False)

            # Deterministic Head+Tail Turn-Pair Compaction if sequence exceeds max_length:
            # Preserves Turn 0 (Problem Statement) + First 2 exploration turns + Final K turns (Read -> Edit -> Verify -> Submit)
            if len(input_ids) > self.max_length and len(msgs) > 7:
                compacted_count += 1
                head = msgs[:5]  # user_0 + first 2 (model, user) pairs
                tail = msgs[5:]
                while len(tail) > 4:
                    cand_msgs = head + tail
                    cand_txt = tokenizer.apply_chat_template(cand_msgs, tokenize=False, add_generation_prompt=False)
                    cand_ids = tokenizer.encode(cand_txt, add_special_tokens=False)
                    if len(cand_ids) <= self.max_length:
                        input_ids = cand_ids
                        break
                    # Drop the oldest (model, user) pair from the middle
                    tail = tail[2:]
                else:
                    cand_msgs = [msgs[0]] + tail[-6:]
                    cand_txt = tokenizer.apply_chat_template(cand_msgs, tokenize=False, add_generation_prompt=False)
                    input_ids = tokenizer.encode(cand_txt, add_special_tokens=False)[:self.max_length]

            input_ids = input_ids[:self.max_length]
            attention_mask = [1] * len(input_ids)
            labels = [-100] * len(input_ids)

            i = 0
            n = len(input_ids)
            m_len = len(self.model_start_seq)
            while i < n:
                if input_ids[i:i + m_len] == self.model_start_seq:
                    start_idx = i + m_len
                    end_idx = start_idx
                    while end_idx < n:
                        if input_ids[end_idx] == self.end_of_turn_id:
                            end_idx += 1
                            if end_idx < n and input_ids[end_idx] == 107:
                                end_idx += 1
                            break
                        end_idx += 1
                    for idx in range(start_idx, min(end_idx, n)):
                        labels[idx] = input_ids[idx]
                    i = end_idx
                else:
                    i += 1

            self.examples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)
            })

        total_toks = sum(len(ex["input_ids"]) for ex in self.examples)
        active_toks = sum((ex["labels"] != -100).sum().item() for ex in self.examples)
        max_seen = max(len(ex["input_ids"]) for ex in self.examples)
        print(f"[DATASET READY] {len(self.examples)} traces | Max seq len: {max_seen} tokens | Total: {total_toks:,} | Active model tokens: {active_toks:,} ({100*active_toks/total_toks:.1f}%)")
        assert active_toks > 0, "FATAL: Active tokens count is 0! Check chat template turn markers."

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

def pad_collate_fn(batch):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad_len = max_len - len(x["input_ids"])
        input_ids.append(torch.cat([x["input_ids"], torch.zeros(pad_len, dtype=torch.long)]))
        attention_mask.append(torch.cat([x["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
        labels.append(torch.cat([x["labels"], torch.full((pad_len,), -100, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels)
    }

train_dataset = CompletionOnlySurgicalDataset(str(training_jsonl), tokenizer=tokenizer, max_length=6144)

# Unwrap any previous PEFT wrapper if re-running in same session
base_m = model.unload() if hasattr(model, "unload") else model
prep_model = prepare_model_for_kbit_training(base_m, use_gradient_checkpointing=True)

peft_config = LoraConfig(
    r=16,
    lora_alpha=16,  # Scale 1.0 (Eliminates repetition loops per Kaggle Forum #750713)
    target_modules=r"model\.language_model\..*(q_proj|k_proj|v_proj|o_proj)",
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
peft_model = get_peft_model(prep_model, peft_config)
peft_model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir="/content/training_checkpoints_short",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=1.0e-4,
    weight_decay=0.01,
    max_grad_norm=0.5,
    lr_scheduler_type="cosine",
    warmup_steps=4,
    num_train_epochs=2,
    logging_steps=4,
    save_strategy="no",
    bf16=True,
    optim="paged_adamw_8bit",
    report_to="none"
)

trainer = Trainer(
    model=peft_model,
    train_dataset=train_dataset,
    args=training_args,
    data_collator=pad_collate_fn
)

print("\n[TRAIN] Starting Gold-Path End-to-End QLoRA SFT (Zero Window Slicing)...")
trainer.train()

# Audit lora_B weight norms to verify we stay in the 1810-qlora sweet spot (<= 0.18)
lora_b_norms = [
    p.detach().float().norm().item()
    for n, p in peft_model.named_parameters()
    if "lora_B" in n
]
if lora_b_norms:
    print(f"[NORM AUDIT] lora_B L2 norm: mean={sum(lora_b_norms)/len(lora_b_norms):.4f}, max={max(lora_b_norms):.4f} (1810-qlora target: ~0.172)")

print(f"\nSaving Pure Distilled Adapter to {OUTPUT_DIR}...")
peft_model.save_pretrained(str(OUTPUT_DIR))

cfg_path = OUTPUT_DIR / "adapter_config.json"
if cfg_path.exists():
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = "google/gemma-4-31b-it-qat-w4a16-ct"
    cfg["lora_alpha"] = 16
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

zip_path = Path("/content/short_adapters.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(str(OUTPUT_DIR.parent)):
        for file in files:
            p = Path(root) / file
            rel = p.relative_to(OUTPUT_DIR.parent)
            zf.write(p, arcname=f"adapters/{rel.as_posix()}")

print(f"[DONE] Saved {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)!")
