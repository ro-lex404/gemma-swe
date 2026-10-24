# Complete Execution Guide: Dual-LoRA Training & TIES-Merging for Gemma 4 31B SWE Agent

## Purpose & Scope
This document records the exact, step-by-step pipeline for building, training, merging, and evaluating a **Dual-LoRA SWE Agent** using **TIES-Merging (TRim, Elect sign, and Merge)** for the Kaggle Gemma 4 Developer Agent Competition.

---

## 1. Architectural Rationale: Fast-Surgical $\oplus$ Deep-Exploratory

Standard SWE agent fine-tuning forces an artificial compromise:
* **The "Fast-Only" Bias**: Models trained strictly on short, surgical fixes ($\le 8$ turns) achieve high precision on localized syntax/boundary bugs (`rich_4079`, `rich_3882`), but fail when bugs involve cross-module inheritance or multi-file dependencies (`rich_3718`).
* **The "Exploratory-Only" Bias**: Models trained on lengthy multi-hop traces ($15$–$25$ turns) learn an "exploratory inertia" (hesitation attractor), wasting turns running grep/read loops even when a bug is an obvious 1-line parameter error.

**The Solution**:
Train two specialized LoRA adapters on deliberately polarized datasets, then fuse their parameter update vectors:
1. **Adapter 1 (Fast Surgical Solver $\Delta \theta_{\text{fast}}$)**:
   - High-precision localization, zero hesitation, rapid single-file patch generation ($\le 8$ turns).
2. **Adapter 2 (Deep Exploratory Solver $\Delta \theta_{\text{deep}}$)**:
   - Structured multi-file exploration, caller-callee tracing across modules, handling complex dependencies without circular reading loops.

**Why TIES-Merging?**
* **Zero Extra Test-Time Latency**: Test-time speed remains 100% identical.
* **Zero VRAM / Quantization Friction**: Merges into a single rank-$r=16$ adapter ($180\text{ MB}$) that vLLM loads seamlessly via `--enable-lora`.
* **Zero Host-Sandbox Risk**: Operates purely offline before submission.

---

## 2. Step-by-Step Execution Protocol

```mermaid
flowchart TD
    subgraph Colab Preparation
        A1["Filter 629-task dataset into fast_surgical (<=8 turns)"]
        A2["Filter 629-task dataset into deep_exploratory (10-20 turns)"]
    end

    subgraph Dual QLoRA Fine-Tuning
        B1["Train Adapter 1: Fast Surgical (r=16, alpha=32, lr=2e-4, 3 epochs)"]
        B2["Train Adapter 2: Deep Exploratory (r=16, alpha=32, lr=1.5e-4, 3 epochs)"]
    end

    subgraph Parameter Fusion
        C1["Run scripts/merge_swe_loras.py with TIES density=0.25"]
        C2["Step 1: TRIM bottom 75% parameter noise"]
        C3["Step 2: ELECT coordinate-wise sign consensus"]
        C4["Step 3: DISJOINT weighted mean"]
        C5["Step 4: Truncated SVD back to rank-16 (B_merged, A_merged)"]
    end

    subgraph Packaging & Deployment
        D1["Verify unified 180 MB adapter_model.safetensors"]
        D2["Package into submission_template/adapters/main_lora"]
        D3["CRC verification & submission.zip build"]
        D4["Evaluate on 9-task held-out panel on Kaggle"]
    end

    A1 --> B1
    A2 --> B2
    B1 --> C1
    B2 --> C1
    C1 --> C2 --> C3 --> C4 --> C5
    C5 --> D1 --> D2 --> D3 --> D4
```

---

### Step 1: Trace Dataset Extraction & Polarization (on Colab)

From the accumulated 629-task trace database on Colab, filter the training trajectories into two distinct subsets:

#### A. Fast Surgical Dataset (`data/dataset_fast_surgical.jsonl`)
* **Filtering Criteria**:
  - `status == "RESOLVED"` or exit code 0 on tests.
  - Total agent turns: $N \le 8$.
  - Number of files modified: exactly $1$.
  - Total diff size: $\le 15$ lines added/removed.
  - Direct class/function localization within the first 2 read calls.
* **Target Count**: $40$ to $50$ clean trajectories.

#### B. Deep Exploratory Dataset (`data/dataset_deep_exploratory.jsonl`)
* **Filtering Criteria**:
  - `status == "RESOLVED"`.
  - Total agent turns: $10 \le N \le 20$.
  - Number of files inspected: $\ge 3$ distinct modules.
  - Number of files modified: $1$ to $3$ files (handling caller-callee pairs, e.g. `title` and `subtitle` in `rich/panel.py` and `rich/layout.py`).
  - Zero repetitive grep loops (filtered by checking unique tool call diversity $> 0.70$).
* **Target Count**: $40$ to $50$ clean trajectories.

---

### Step 2: Dual QLoRA Fine-Tuning Protocol

Both adapters are fine-tuned from the identical base weights: `google/gemma-4-31b-it`.

#### Training Hyperparameters:
| Hyperparameter | Adapter 1 (Fast Surgical) | Adapter 2 (Deep Exploratory) |
| :--- | :--- | :--- |
| **Quantization** | NF4 4-bit (`BitsAndBytesConfig`) | NF4 4-bit (`BitsAndBytesConfig`) |
| **LoRA Rank ($r$)** | $16$ | $16$ |
| **LoRA Alpha ($\alpha$)** | $32$ | $32$ |
| **Target Modules** | All attention & MLP projections | All attention & MLP projections |
| **Learning Rate** | $2.0 \times 10^{-4}$ | $1.5 \times 10^{-4}$ |
| **LR Scheduler** | Cosine with 5% warmup | Cosine with 5% warmup |
| **Batch Size / Acc** | Batch 1, Grad Acc 8 (Effective 8) | Batch 1, Grad Acc 8 (Effective 8) |
| **Epochs** | $3$ epochs | $3$ epochs |
| **Max Seq Length** | $4096$ tokens | $6144$ tokens |
| **Output Directory** | `/content/adapter_fast/` | `/content/adapter_deep/` |

*Estimated Run Time on Colab A100*:
- Adapter 1: ~12–15 minutes.
- Adapter 2: ~18–22 minutes.
- Total Colab credits consumed: $<10$ credits.

---

### Step 3: TIES Parameter Fusion Execution

Once both training runs finish, run the verified standalone merge engine:

```bash
python scripts/merge_swe_loras.py \
    --adapter1 /content/adapter_fast \
    --adapter2 /content/adapter_deep \
    --output /content/adapter_merged_ties \
    --weight1 0.55 \
    --weight2 0.45 \
    --density 0.25 \
    --rank 16 \
    --alpha 32.0 \
    --device cuda
```

#### What Happens Under the Hood:
1. **Full Delta Reconstruction**: Computes $\Delta W_1 = \frac{32}{16}(B_1 \cdot A_1)$ and $\Delta W_2 = \frac{32}{16}(B_2 \cdot A_2)$ for each of the 230 target projections.
2. **TRIM Step**: Zeros out the bottom $75\%$ lowest-magnitude noise coordinates.
3. **ELECT Step**: Calculates coordinate-wise sign consensus $\text{sgn}(0.55 \widehat{\Delta W}_1 + 0.45 \widehat{\Delta W}_2)$. Parameters that disagree with the consensus sign are masked out.
4. **DISJOINT MERGE**: Averages the remaining sign-aligned, non-zero coordinates.
5. **Truncated SVD Re-factorization**: Projects the merged full-rank delta $\Delta W_{\text{merged}}$ back into low-rank factor matrices:
   $$B_{\text{merged}} = U_{:, :16} \sqrt{\Sigma_{:16, :16}}, \quad A_{\text{merged}} = \sqrt{\Sigma_{:16, :16}} V^T_{:16, :}$$
6. **Output**: Writes `adapter_model.safetensors` ($\sim 180\text{ MB}$) and `adapter_config.json`.

---

### Step 4: Submission Packaging & Local Verification

Copy the merged adapter into the local submission tree:

```powershell
# Copy merged adapter into submission template
Copy-Item -Path "path/to/adapter_merged_ties/*" -Destination "submission_template/adapters/main_lora/" -Force

# Verify adapter size and CRC
Get-Item submission_template/adapters/main_lora/adapter_model.safetensors

# Package into submission.zip
python -c "import zipfile, os; ... [rebuild submission.zip]"
```

#### Sanity Checklist Before Dispatch:
- [ ] `submission.zip` is strictly $\le 500\text{ MB}$ (Expected: $\approx 158.9\text{ MB}$).
- [ ] `configs/sampling.yaml` has clean unpenalized sampling (`temperature: 0.4, top_p: 0.95`, no frequency/presence penalties).
- [ ] `prompts/system.md` contains the lean, domain-agnostic $<4\text{ KB}$ prompt with native compound verification (`python3 -m py_compile`).
- [ ] Exactly 8 files present inside `submission.zip`.

---

### Step 5: Benchmark Evaluation on 9-Task Panel

Deploy a test evaluation kernel on Kaggle:
1. Upload the merged adapter to the Kaggle dataset `rohanalexbimal/gemma-developer-adapters`.
2. Run benchmark evaluation against the 9 held-out panel tasks:
   * Target passes: `rich_4077`, `rich_4079`, `rich_3882`, `rich_3894` (Fast-Surgical passes preserved).
   * Target flips: `rich_3718` (Multi-file pass unlocked), `rich_4076` / `rich_3943` (Circular loops eliminated).
3. Target Resolution: $\ge 6 / 9$ ($66.7\%$).
