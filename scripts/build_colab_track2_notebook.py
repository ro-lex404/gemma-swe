"""Build and AST-verify the turnkey Colab A100 Track 2 notebook (Late-Layer Surgical Edit-Only LoRA)."""

import ast
import json
from pathlib import Path

BASE = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
OUT_NB = BASE / "notebooks" / "colab_track2_surgical_edit_lora.ipynb"
BPLUS_DIR = BASE / "submission_template_bplus_t04"

EXCLUDED_SEED42_TASKS = [
    "fastapi_11194", "fastapi_13713", "fastapi_13786", "fastapi_14099", "fastapi_14246",
    "fastapi_14266", "fastapi_14306", "fastapi_14361", "fastapi_14371", "fastapi_14419",
    "fastapi_14430", "fastapi_14455", "fastapi_14458", "fastapi_14583", "fastapi_14791",
    "fastapi_14851", "fastapi_14953", "fastapi_14964", "fastapi_15023", "fastapi_15280",
    "fastapi_15589", "fastapi_15763", "fastapi_15785", "fastapi_15800", "fastapi_9425",
    "httpx_3672", "requests_6589", "requests_6757", "requests_7315", "requests_7328",
    "requests_7427", "rich_2943", "rich_3006", "rich_3061", "rich_3064", "rich_3067",
    "rich_3296", "rich_3454", "rich_3468", "rich_3469", "rich_3470", "rich_3472",
    "rich_3718", "rich_3930", "rich_3938", "rich_3953", "rich_4006", "rich_4076",
]


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def main():
    bplus_agent = (BPLUS_DIR / "agent.yaml").read_text(encoding="utf-8")
    # Inject adapter: main_lora cleanly right after model: line
    assert "model: gemma-4-31b-it-qat-w4a16-ct" in bplus_agent
    bplus_lora_agent = bplus_agent.replace(
        "model: gemma-4-31b-it-qat-w4a16-ct\n",
        "model: gemma-4-31b-it-qat-w4a16-ct\nadapter: main_lora\n",
    )
    bplus_sampling = (BPLUS_DIR / "configs" / "sampling.yaml").read_text(encoding="utf-8")
    bplus_eval = (BPLUS_DIR / "eval_config.yaml").read_text(encoding="utf-8")
    bplus_prompt = (BPLUS_DIR / "prompts" / "system.md").read_text(encoding="utf-8")

    cells = [
        md_cell(
            """# Track 2: Late-Layer Surgical `Edit-Only` LoRA for Gemma 4 31B (Google Colab A100)

**Why this adapter is built differently from generic SFT LoRAs:**
1. **Late-Layer Surgical Scope (`layers 30..59`, `q_proj`, `o_proj`, `down_proj`, `r=16`)**: Only **90 LoRA modules** (~62% fewer than full-depth 240-module LoRAs), sharply cutting vLLM decode overhead while preserving early-layer comprehension.
2. **Edit-Only Loss Masking**: Cross-entropy loss is computed **strictly on `<|tool_call>call:edit_file{...}` tokens targeting source files** (never training on `grep`, `read_file`, tests, scratch scripts, or triple-quoted `old_string` parser traps).
3. **100% Leak-Free Validation**: Strictly excludes all **48 `SEED=42` benchmark tasks** so our Kaggle 4×L4 evaluation stays completely unbiased, and tracks held-out loss across **24 disjoint-repository examples** every 20 optimizer updates to save the **best non-overfit checkpoint**.
4. **Zero HF Token Required**: Pulls both `dmitriigluzdov/gemma-4-serving-and-lora-verification-kit` (1,670 resolved trajectories) and `google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2` directly via `kagglehub`.

### Before Running
1. **Runtime → Change runtime type → A100 GPU (High-RAM)** (~35–40 Colab credits for a 3-hour run).
2. Add Colab Secrets `KAGGLE_USERNAME` and `KAGGLE_KEY` (or upload `kaggle.json` when prompted in Cell 2).
3. Run all cells (`Ctrl+F9`)."""
        ),
        code_cell(
            """# ── Cell 1: Settings, GPU Check & Dependencies ───────────────────────────────
TRAIN_HOURS = 3.0          # Set 0.25 for a 15-min smoke test; 3.0 for full A100 run (~35-40 credits)
MAX_CONTEXT = 12288        # Max total sequence tokens (fits cleanly on A100 40GB/80GB with chunked_sdpa)
MAX_TARGET = 1536          # Max completion tokens for edit_file call
RANK = 16
LORA_ALPHA = 16            # Matches forward: base(x) + B(A(x)) (1.0x scaling; can also be adjusted at inference)
LAYERS = list(range(30, 60))
TARGETS = {"q_proj": "self_attn", "o_proj": "self_attn", "down_proj": "mlp"}
LEARNING_RATE = 1.5e-4
WEIGHT_DECAY = 0.01
ACCUMULATE = 8             # Effective batch size = 8 edit calls per optimizer step
EVAL_EVERY_UPDATES = 20    # Check disjoint-repo held-out loss and save best_adapter
SAVE_EVERY_MINUTES = 20
HELD_OUT = 24              # Disjoint-repo held-out examples for best-checkpoint selection
SEED = 42
ATTN_CHUNK = 2048
USE_4BIT = True            # NF4 4-bit QAT weights (~20 GB VRAM on A100)

import os, subprocess, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

import torch
assert torch.cuda.is_available(), "No CUDA GPU detected! Switch Runtime to A100 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | torch {torch.__version__}")

# Install required packages cleanly if missing or outdated
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-U",
    "transformers>=4.51.0", "accelerate", "bitsandbytes", "safetensors", "kagglehub", "kaggle", "pyyaml"
])
import transformers
print(f"transformers {transformers.__version__} ready.")
"""
        ),
        code_cell(
            """# ── Cell 2: Kaggle Auth, Optional Google Drive Backup & Downloads ────────────
import json
from pathlib import Path

WORK = Path("/content/track2_work")
WORK.mkdir(parents=True, exist_ok=True)

# Optional Google Drive mount for crash-proof checkpoint backup
DRIVE_BACKUP = None
try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    DRIVE_BACKUP = Path("/content/drive/MyDrive/gemma4_track2_lora")
    DRIVE_BACKUP.mkdir(parents=True, exist_ok=True)
    print("Google Drive backup enabled:", DRIVE_BACKUP)
except Exception as e:
    print("Drive not mounted (local /content storage only):", e)

# Authenticate Kaggle (Colab Secrets -> existing ~/.kaggle/kaggle.json -> interactive upload)
kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
if not kaggle_json.is_file():
    loaded = False
    try:
        from google.colab import userdata
        u = userdata.get("KAGGLE_USERNAME")
        k = userdata.get("KAGGLE_KEY")
        if u and k:
            kaggle_json.parent.mkdir(parents=True, exist_ok=True)
            kaggle_json.write_text(json.dumps({"username": u, "key": k}))
            os.chmod(kaggle_json, 0o600)
            os.environ["KAGGLE_USERNAME"] = u
            os.environ["KAGGLE_KEY"] = k
            loaded = True
            print("Authenticated Kaggle via Colab Secrets.")
    except Exception:
        pass
    if not loaded:
        print("Upload your kaggle.json file now...")
        from google.colab import files
        uploaded = files.upload()
        key_bytes = next(iter(uploaded.values()))
        kaggle_json.parent.mkdir(parents=True, exist_ok=True)
        kaggle_json.write_bytes(key_bytes)
        os.chmod(kaggle_json, 0o600)
        creds = json.loads(key_bytes.decode("utf-8"))
        os.environ["KAGGLE_USERNAME"] = creds["username"]
        os.environ["KAGGLE_KEY"] = creds["key"]
        print("Authenticated Kaggle via uploaded kaggle.json.")
else:
    creds = json.loads(kaggle_json.read_text(encoding="utf-8"))
    os.environ["KAGGLE_USERNAME"] = creds["username"]
    os.environ["KAGGLE_KEY"] = creds["key"]
    print("Using existing ~/.kaggle/kaggle.json.")

import kagglehub
print("Downloading dmitriigluzdov/gemma-4-serving-and-lora-verification-kit...")
DATA_DIR = Path(kagglehub.dataset_download("dmitriigluzdov/gemma-4-serving-and-lora-verification-kit"))
print("Dataset ready at:", DATA_DIR)

print("Downloading google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2...")
MODEL_DIR = Path(kagglehub.model_download("google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2"))
print("Model ready at:", MODEL_DIR)
"""
        ),
        code_cell(
            """# ── Cell 3: Load Gemma 4 31B QAT Base Model (4-bit NF4 + chunked_sdpa) ───────
import gc, time
import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask


def chunked_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    \"\"\"Chunk global-attention layers to prevent OOM on 12k+ token sequences.\"\"\"
    q_len, kv_len = query.shape[2], key.shape[2]
    if q_len <= ATTN_CHUNK:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw
        )
    outs = []
    for s in range(0, q_len, ATTN_CHUNK):
        e = min(q_len, s + ATTN_CHUNK)
        if attention_mask is not None:
            m = attention_mask[:, :, s:e, :]
        else:
            qi = torch.arange(s, e, device=query.device)[:, None] + (kv_len - q_len)
            m = (torch.arange(kv_len, device=query.device)[None, :] <= qi)[None, None]

        def f(q, k, v, mm):
            return sdpa_attention_forward(module, q, k, v, mm, dropout=dropout, scaling=scaling, is_causal=False, **kw)[0]

        if torch.is_grad_enabled():
            outs.append(torch.utils.checkpoint.checkpoint(f, query[:, :, s:e], key, value, m, use_reentrant=False))
        else:
            outs.append(f(query[:, :, s:e], key, value, m))
    return torch.cat(outs, dim=1), None


AttentionInterface.register("chunked_sdpa", chunked_sdpa)
AttentionMaskInterface.register("chunked_sdpa", sdpa_mask)

tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
t0 = time.time()

load_kwargs = dict(
    device_map={"": 0},
    torch_dtype=torch.bfloat16,
    attn_implementation="chunked_sdpa",
)
if USE_4BIT:
    load_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head", "multi_modal_projector"],
    )

model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), **load_kwargs)
print(f"Loaded 31B QAT model in {(time.time() - t0) / 60:.1f} min | VRAM used: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
"""
        ),
        code_cell(
            f"""# ── Cell 4: Curate Leak-Free Source-Only edit_file Examples ──────────────────
import json, random, re
from array import array

EXCLUDED_EVAL_TASKS = set({EXCLUDED_SEED42_TASKS!r})

JSONL_FILES = sorted(DATA_DIR.glob("lora_*.jsonl"))
print("Found dataset shards:", [p.name for p in JSONL_FILES])

EDIT_CALL = re.compile(r"<\\|tool_call>call:edit_file\\{{")
PATH_RE = re.compile(r'filepath:<\\|"\\|>(.*?)<\\|"\\|>')
OLD_STR_RE = re.compile(r'old_string:<\\|"\\|>(.*?)<\\|"\\|>', re.S)
NOT_SOURCE = re.compile(
    r"(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_test\\.py$|^/?tmp/|conftest\\.py$"
    r"|(^|/)(repro|reproduce|verify|debug|check|scratch|demo)[^/]*$"
)
TOOL_CALL_ID = tok.convert_tokens_to_ids("<|tool_call>")
assert TOOL_CALL_ID is not None and TOOL_CALL_ID >= 0, "Could not resolve <|tool_call> token id!"


def load_clean_edit_examples():
    examples = []
    skipped = {{"excluded_eval_task": 0, "not_source_edit": 0, "triple_quote_trap": 0, "too_long_or_no_ids": 0}}
    for fp in JSONL_FILES:
        is_native = "native" in fp.name
        with fp.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                inst_id = str(rec.get("instance_id") or rec.get("task_id") or "")
                if inst_id in EXCLUDED_EVAL_TASKS:
                    skipped["excluded_eval_task"] += len(rec.get("sft_examples", []))
                    continue
                repo = rec.get("repository") or rec.get("repo") or "unknown"
                for ex in rec.get("sft_examples", []):
                    text = ex.get("completion", "")
                    m_path = PATH_RE.search(text)
                    if text.count("<|tool_call>") != 1 or not EDIT_CALL.search(text) or not m_path or NOT_SOURCE.search(m_path.group(1)):
                        skipped["not_source_edit"] += 1
                        continue
                    # Do not teach vLLM's triple-quote edit_file parser bug
                    m_old = OLD_STR_RE.search(text)
                    if m_old and ('\"\"\"' in m_old.group(1) or "'''" in m_old.group(1)):
                        skipped["triple_quote_trap"] += 1
                        continue
                    target = ex.get("completion_token_ids")
                    if not target:
                        target = tok(text, add_special_tokens=False)["input_ids"]
                    ctx_len = ex.get("context_tokens") or 0
                    if TOOL_CALL_ID not in target or ctx_len > MAX_CONTEXT or len(target) > MAX_TARGET:
                        skipped["too_long_or_no_ids"] += 1
                        continue
                    prompt = ex.get("prompt_token_ids")
                    if not prompt:
                        prompt = tok(ex["prefix"], add_special_tokens=False)["input_ids"]
                    if len(prompt) + len(target) > MAX_CONTEXT:
                        skipped["too_long_or_no_ids"] += 1
                        continue
                    examples.append({{
                        "ids": array("I", list(prompt) + list(target)),
                        "start": len(prompt) + target.index(TOOL_CALL_ID),
                        "repo": repo,
                        "native": is_native,
                    }})
    return examples, skipped


examples, skipped = load_clean_edit_examples()
print(f"Kept {{len(examples)}} clean source edit_file examples | Skipped: {{skipped}}")
assert len(examples) >= 50, "Too few training examples found!"

rng = random.Random(SEED)
rng.shuffle(examples)

# Hold out whole repositories for honest generalization tracking
repos = sorted({{e["repo"] for e in examples}})
rng.shuffle(repos)
held, held_repos = [], set()
for repo in repos:
    if len(held) >= HELD_OUT:
        break
    held_repos.add(repo)
    held.extend([e for e in examples if e["repo"] == repo])
held = held[:HELD_OUT]
pool = [e for e in examples if e["repo"] not in held_repos]

native_ex = [e for e in pool if e["native"]]
external_ex = [e for e in pool if not e["native"]]

# Balanced interleaving: alternate native Gemma 31B edits with external teacher edits (cap native repeats at 3x)
train = []
if native_ex and external_ex:
    for i in range(len(external_ex)):
        train.append(external_ex[i])
        if i % 2 == 0:
            train.append(native_ex[(i // 2) % len(native_ex)])
else:
    train = pool

sup_tokens = sum(len(e["ids"]) - e["start"] for e in train)
print(f"Train stream: {{len(train)}} examples ({{len(native_ex)}} unique native, {{len(external_ex)}} external) | Held-out: {{len(held)}} ({{len(held_repos)}} repos)")
print(f"Total supervised edit-call tokens per epoch: {{sup_tokens:,}}")
"""
        ),
        code_cell(
            """# ── Cell 5: Attach Surgical Late-Layer LoRA (Layers 30..59, 90 Modules) ──────
import math, re
from torch import nn


class LoraLinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        device = next(base.parameters()).device
        self.lora_A = nn.Linear(base.in_features, RANK, bias=False, device=device, dtype=torch.float32)
        self.lora_B = nn.Linear(RANK, base.out_features, bias=False, device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x, *args, **kwargs):
        return self.base(x, *args, **kwargs) + self.lora_B(self.lora_A(x)).to(x.dtype)


for p in model.parameters():
    p.requires_grad_(False)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

WRAP = re.compile(r".*language_model\\.layers\\.(\\d+)\\.(self_attn|mlp)\\.(\\w+_proj)$")
lora = {}
for name, module in list(model.named_modules()):
    m = WRAP.fullmatch(name)
    if m and int(m[1]) in LAYERS and TARGETS.get(m[3]) == m[2]:
        wrapped = LoraLinear(module)
        setattr(model.get_submodule(name.rsplit(".", 1)[0]), m[3], wrapped)
        lora[f"layers.{m[1]}.{m[2]}.{m[3]}"] = wrapped

assert len(lora) == len(LAYERS) * len(TARGETS), f"Expected {len(LAYERS) * len(TARGETS)} modules, got {len(lora)}"
params = [p for w in lora.values() for p in (w.lora_A.weight, w.lora_B.weight)]
print(f"Attached Surgical LoRA: {len(lora)} modules (layers {min(LAYERS)}..{max(LAYERS)}), {sum(p.numel() for p in params):,} trainable params")
"""
        ),
        code_cell(
            """# ── Cell 6: Train Edit-Only LoRA With Held-Out Repo Best-Checkpoint Tracking ─
import shutil, time
from safetensors.torch import save_file

SOFTCAP = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
lm_head = model.get_output_embeddings()
input_device = model.get_input_embeddings().weight.device
BEST_OUT = WORK / "best_adapter" / "main_lora"
LATEST_OUT = WORK / "latest_adapter" / "main_lora"


def example_loss(example):
    ids = torch.tensor(list(example["ids"]), device=input_device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(input_ids=ids[None]).last_hidden_state[0]
    positions = torch.arange(example["start"] - 1, len(ids) - 1, device=hidden.device)
    logits = lm_head(hidden[positions].to(lm_head.weight.device)).float()
    if SOFTCAP:
        logits = torch.tanh(logits / SOFTCAP) * SOFTCAP
    targets = ids[(positions + 1).to(ids.device)].to(logits.device)
    return torch.nn.functional.cross_entropy(logits, targets)


@torch.no_grad()
def eval_held_out_loss():
    model.eval()
    total = sum(example_loss(e).item() for e in held) / len(held)
    model.train()
    return total


def save_adapter(out_dir: Path, tag: str = ""):
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, wrapped in lora.items():
        prefix = f"base_model.model.model.language_model.{name}"
        tensors[f"{prefix}.lora_A.weight"] = wrapped.lora_A.weight.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f"{prefix}.lora_B.weight"] = wrapped.lora_B.weight.detach().to(torch.bfloat16).cpu().contiguous()
    save_file(tensors, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "google/gemma-4-31b-it-qat-w4a16-ct",
        "r": RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "use_dora": False,
        "use_rslora": False,
        "modules_to_save": None,
        "target_modules": sorted(TARGETS),
        "layers_to_transform": LAYERS,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "revision": None,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if DRIVE_BACKUP is not None and tag:
        dst = DRIVE_BACKUP / tag / "main_lora"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(out_dir, dst)
    return len(tensors)


model.train()
loss_before = eval_held_out_loss()
best_val_loss = loss_before
best_update = 0
print(f"Initial disjoint-repo held-out edit loss: {loss_before:.4f}", flush=True)
save_adapter(BEST_OUT, "best_adapter")

optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
limit = TRAIN_HOURS * 3600
started = last_save = time.time()
seen = tokens_done = updates = oom_skips = 0
running = []
history = [{"update": 0, "held_out_loss": round(loss_before, 4)}]

for example in (train[i % len(train)] for i in range(10 ** 9)):
    elapsed = time.time() - started
    if elapsed >= limit:
        break
    done = elapsed / limit
    lr_now = LEARNING_RATE * min(1.0, done / 0.05 + 0.05) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * done)))
    for group in optimizer.param_groups:
        group["lr"] = lr_now
    try:
        loss = example_loss(example)
        (loss / ACCUMULATE).backward()
    except torch.cuda.OutOfMemoryError:
        oom_skips += 1
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        continue

    if not torch.isfinite(loss):
        optimizer.zero_grad(set_to_none=True)
        continue

    seen += 1
    tokens_done += len(example["ids"])
    running.append(loss.item())

    if seen % ACCUMULATE == 0:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        updates += 1
        avg_loss = sum(running) / len(running)
        running = []
        print(
            f"{elapsed / 60:6.1f}m | upd {updates:4d} | ex {seen:5d} | lr {lr_now:.2e} | "
            f"train_loss {avg_loss:.4f} | {1000 * elapsed / max(tokens_done, 1):.2f} ms/tok",
            flush=True,
        )
        if updates % EVAL_EVERY_UPDATES == 0:
            val_loss = eval_held_out_loss()
            history.append({"update": updates, "held_out_loss": round(val_loss, 4)})
            marker = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_update = updates
                save_adapter(BEST_OUT, "best_adapter")
                marker = "  <-- NEW BEST SAVED!"
            print(f"   >>> [VAL upd {updates}] held_out_loss={val_loss:.4f} (best={best_val_loss:.4f} @ upd {best_update}){marker}", flush=True)

    if time.time() - last_save >= SAVE_EVERY_MINUTES * 60:
        save_adapter(LATEST_OUT, "latest_adapter")
        last_save = time.time()

save_adapter(LATEST_OUT, "latest_adapter")
final_val = eval_held_out_loss()
if final_val < best_val_loss:
    best_val_loss = final_val
    best_update = updates
    save_adapter(BEST_OUT, "best_adapter")

result = {
    "examples_seen": seen,
    "train_pool": len(train),
    "updates": updates,
    "oom_skips": oom_skips,
    "tokens": tokens_done,
    "held_out_loss_before": round(loss_before, 4),
    "held_out_loss_best": round(best_val_loss, 4),
    "best_update": best_update,
    "held_out_loss_final": round(final_val, 4),
    "history": history,
}
(WORK / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
if DRIVE_BACKUP is not None:
    (DRIVE_BACKUP / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print("=== TRAINING COMPLETE ===")
print(json.dumps(result, indent=2))
"""
        ),
        code_cell(
            f"""# ── Cell 7: Integrity Audit & Package Ready-to-Submit Track 2 Zip ────────────
import json, struct, zipfile
import numpy as np
from pathlib import Path

WEIGHTS_PATH = BEST_OUT / "adapter_model.safetensors"
CONFIG_PATH = BEST_OUT / "adapter_config.json"
raw = WEIGHTS_PATH.read_bytes()

# Strict safetensors check (BF16, zero NaN/Inf, non-zero lora_B, exact tensor count)
header_size = struct.unpack("<Q", raw[:8])[0]
header = json.loads(raw[8 : 8 + header_size])
header.pop("__metadata__", None)
names_a = [n for n in header if n.endswith(".lora_A.weight")]
names_b = [n for n in header if n.endswith(".lora_B.weight")]
assert len(names_a) == len(LAYERS) * len(TARGETS) and len(names_b) == len(names_a), f"Tensor mismatch: {{len(names_a)}} A, {{len(names_b)}} B"
assert all(h["dtype"] == "BF16" for h in header.values()), "All tensors must be BF16!"

from safetensors.torch import load_file
loaded = load_file(str(WEIGHTS_PATH))
b_norms = [float(t.float().norm().item()) for k, t in loaded.items() if k.endswith(".lora_B.weight")]
assert all(np.isfinite(float(t.float().norm().item())) for t in loaded.values()), "Found NaN/Inf in weights!"
assert max(b_norms) > 0.0, "lora_B is all zeros — adapter did not train!"
print(f"ADAPTER AUDIT PASSED: {{len(loaded)}} BF16 tensors ({{len(raw) / 2**20:.1f}} MB), mean lora_B norm={{np.mean(b_norms):.4f}}")

# Build submission_track2_lora.zip combining best_adapter with our #1 Single-Agent B_Bplus_T04_8m config!
SUB_FILES = {{
    "agent.yaml": {bplus_lora_agent!r},
    "configs/sampling.yaml": {bplus_sampling!r},
    "eval_config.yaml": {bplus_eval!r},
    "prompts/system.md": {bplus_prompt!r},
}}

ZIP_OUT = WORK / "submission_track2_lora.zip"
with zipfile.ZipFile(ZIP_OUT, "w", zipfile.ZIP_DEFLATED) as zf:
    for rel, txt in SUB_FILES.items():
        zf.writestr(rel, txt)
    zf.write(CONFIG_PATH, "adapters/main_lora/adapter_config.json")
    zf.write(WEIGHTS_PATH, "adapters/main_lora/adapter_model.safetensors")

with zipfile.ZipFile(ZIP_OUT) as zf:
    assert zf.testzip() is None
    print(f"PACKAGED: {{ZIP_OUT}} ({{ZIP_OUT.stat().st_size / 2**20:.1f}} MB)")
    for info in zf.infolist():
        print(f"  {{info.filename:48s}} {{info.file_size / 2**20:6.2f}} MB")

if DRIVE_BACKUP is not None:
    shutil.copy2(ZIP_OUT, DRIVE_BACKUP / "submission_track2_lora.zip")
    print("Copied zip to Google Drive:", DRIVE_BACKUP / "submission_track2_lora.zip")
"""
        ),
        code_cell(
            """# ── Cell 8 (Optional): Push Trained Adapter to Private Kaggle Dataset ────────
# Set PUSH_TO_KAGGLE_DATASET = True to upload best_adapter/main_lora/ directly to
# rohanalexbimal/gemma-developer-adapters so our Kaggle 4xL4 benchmark can load it!
PUSH_TO_KAGGLE_DATASET = False

if PUSH_TO_KAGGLE_DATASET:
    import subprocess
    stage = WORK / "kaggle_dataset_upload"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "adapters" / "main_lora").mkdir(parents=True)
    shutil.copy2(BEST_OUT / "adapter_config.json", stage / "adapters" / "main_lora" / "adapter_config.json")
    shutil.copy2(BEST_OUT / "adapter_model.safetensors", stage / "adapters" / "main_lora" / "adapter_model.safetensors")
    shutil.copy2(WORK / "result.json", stage / "track2_result.json")
    meta = {
        "title": "Gemma Developer Adapters",
        "id": "rohanalexbimal/gemma-developer-adapters",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    subprocess.run(
        ["kaggle", "datasets", "version", "-p", str(stage), "-m", "Track 2 Surgical Edit-Only LoRA (layers 30-59, r=16, leak-free)", "--dir-mode", "zip"],
        check=True,
    )
    print("Uploaded Track 2 adapter to rohanalexbimal/gemma-developer-adapters!")
else:
    print("Set PUSH_TO_KAGGLE_DATASET = True to push directly to Kaggle Dataset, or download submission_track2_lora.zip from /content/track2_work (or Google Drive).")
"""
        ),
    ]

    # AST-verify every single code cell!
    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            ast.parse(src, filename=f"colab_cell_{idx}.py")

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"SUCCESS: Built and AST-verified {len(cells)} cells -> {OUT_NB}")


if __name__ == "__main__":
    main()
