#!/usr/bin/env python3
"""
Asymmetric Layer-Wise DARE-TIES LoRA Adapter Merger for Gemma 4 31B SWE Agent
=============================================================================
Merges two complementary fine-tuned LoRA adapters:
  1. Adapter 1 (Short Surgical Solver): High-precision, 4-5 turn surgical bug fixes.
  2. Adapter 2 (Deep Exploratory Solver - 1810-qlora): Multi-repo semantic comprehension.

Mathematical Pipeline:
  1. Reconstruct full delta weights: ΔW_m = (α_m / r_m) * (B_m @ A_m)
  2. DARE (Drop And REscale): Randomly drop p% of small-gradient noise and rescale by 1/(1-p).
  3. TRIM: Keep top-k% (density τ) largest magnitude parameters in each ΔW.
  4. ELECT: Coordinate-wise sign consensus weighted by Asymmetric Layer-Wise routing:
     - Layers 0-23 (Semantic Comprehension): 35% Short Surgical / 65% Long Exploratory
     - Layers 24-47+ (Action & Tool Formatting): 70% Short Surgical / 30% Long Exploratory
  5. DISJOINT MERGE: Compute weighted mean over non-zero, sign-aligned weights.
  6. SVD PROJECTION: Truncate back to target rank r=16, alpha=16 (Scale 1.0 per Kaggle Forum #750713).
"""

import argparse
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors.torch import load_file, save_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DARE-TIES-LoRA-Merger")


def parse_lora_keys(keys: List[str]) -> Dict[str, Dict[str, str]]:
    """Group safetensors keys into pairs of lora_A and lora_B for each module."""
    modules = {}
    for k in keys:
        if ".lora_A.weight" in k:
            prefix = k.replace(".lora_A.weight", "")
            modules.setdefault(prefix, {})["lora_A"] = k
        elif ".lora_B.weight" in k:
            prefix = k.replace(".lora_B.weight", "")
            modules.setdefault(prefix, {})["lora_B"] = k
    return modules


def extract_layer_index(prefix: str) -> int:
    """Extract transformer layer index from module prefix (e.g. model.language_model.layers.25...)."""
    m = re.search(r"\.layers\.(\d+)\.", prefix)
    return int(m.group(1)) if m else 0


def get_asymmetric_layer_weights(
    layer_idx: int,
    num_layers: int = 48,
    early_short_w: float = 0.35,
    late_short_w: float = 0.70,
) -> Tuple[float, float]:
    """
    Returns (w_short, w_long) based on transformer depth:
    - Early/Middle layers (0 to num_layers//2 - 1): Prioritize Long Adapter (semantic comprehension).
    - Late layers (num_layers//2 to num_layers - 1): Prioritize Short Adapter (4-tool discipline & action horizon).
    """
    if layer_idx < (num_layers // 2):
        return early_short_w, round(1.0 - early_short_w, 4)
    return late_short_w, round(1.0 - late_short_w, 4)


def dare_drop_and_rescale(delta_w: torch.Tensor, drop_rate: float = 0.30, seed: int = 42) -> torch.Tensor:
    """Apply DARE (Drop And REscale) with deterministic seed before TIES trimming."""
    if drop_rate <= 0.0:
        return delta_w
    gen = torch.Generator(device=delta_w.device)
    gen.manual_seed(seed)
    keep_prob = 1.0 - drop_rate
    mask = (torch.rand(delta_w.shape, generator=gen, device=delta_w.device) < keep_prob).float()
    return (delta_w * mask) / keep_prob


def trim_topk(delta_w: torch.Tensor, density: float) -> torch.Tensor:
    """Retain only the top (density * 100)% absolute magnitude weights, zeroing the rest."""
    if density >= 1.0:
        return delta_w

    abs_w = delta_w.abs()
    # Fast quantile estimation on strided sample for large matrices (>1M elements) to avoid 29M-element sort overhead
    flat = abs_w.reshape(-1)
    if flat.numel() > 262144:
        stride = max(1, flat.numel() // 262144)
        sample = flat[::stride]
    else:
        sample = flat
    threshold = torch.quantile(sample, 1.0 - density)
    return torch.where(abs_w >= threshold, delta_w, torch.zeros_like(delta_w))


def ties_merge_matrices(
    delta_w_short: torch.Tensor,
    delta_w_long: torch.Tensor,
    w_short: float = 0.5,
    w_long: float = 0.5,
    density: float = 0.25,
    dare_drop: float = 0.30,
    seed: int = 42,
) -> torch.Tensor:
    """
    Apply DARE + TIES (Trim, Elect sign, and Disjoint Merge) to two coordinate-aligned delta weight matrices.
    """
    # Step 0: DARE Drop and Rescale
    d_short = dare_drop_and_rescale(delta_w_short, drop_rate=dare_drop, seed=seed)
    d_long = dare_drop_and_rescale(delta_w_long, drop_rate=dare_drop, seed=seed + 1)

    # Step 1: TRIM small-magnitude parameter noise
    w1_trimmed = trim_topk(d_short, density)
    w2_trimmed = trim_topk(d_long, density)

    # Step 2: ELECT coordinate-wise sign consensus
    combined_mass = w_short * w1_trimmed + w_long * w2_trimmed
    consensus_sign = torch.sign(combined_mass)

    mask1 = (torch.sign(w1_trimmed) == consensus_sign) & (consensus_sign != 0)
    mask2 = (torch.sign(w2_trimmed) == consensus_sign) & (consensus_sign != 0)

    w1_aligned = w1_trimmed * mask1
    w2_aligned = w2_trimmed * mask2

    # Step 3: DISJOINT MERGE (weighted mean of active coordinates)
    active_weights = (w_short * mask1.float()) + (w_long * mask2.float())
    numerator = (w_short * w1_aligned) + (w_long * w2_aligned)

    safe_denominator = torch.where(active_weights > 0, active_weights, torch.ones_like(active_weights))
    merged_delta = torch.where(active_weights > 0, numerator / safe_denominator, torch.zeros_like(numerator))

    return merged_delta


def factorize_svd(delta_w: torch.Tensor, target_rank: int, alpha: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Factorize ΔW into B and A via randomized low-rank SVD (torch.svd_lowrank)
    such that (α / target_rank) * (B @ A) ≈ ΔW.
    Avoids Windows LAPACK gesdd access violations on 5376x5376 matrices and runs 100x faster.
    """
    scale = target_rank / alpha
    scaled_w = delta_w.float() * scale

    q = min(target_rank + 8, min(scaled_w.shape))
    torch.manual_seed(42)
    U, S, V = torch.svd_lowrank(scaled_w, q=q, niter=4)

    k = min(target_rank, len(S))
    Uk = U[:, :k]
    Sk = S[:k]
    Vhk = V[:, :k].T

    sqrt_S = torch.sqrt(torch.clamp(Sk, min=0.0))
    B = Uk * sqrt_S.unsqueeze(0)
    A = sqrt_S.unsqueeze(1) * Vhk

    if k < target_rank:
        B = torch.cat([B, torch.zeros(B.shape[0], target_rank - k, dtype=B.dtype, device=B.device)], dim=1)
        A = torch.cat([A, torch.zeros(target_rank - k, A.shape[1], dtype=A.dtype, device=A.device)], dim=0)

    return B, A


def merge_lora_adapters(
    adapter1_dir: Path,
    adapter2_dir: Path,
    output_dir: Path,
    weight1: float = 0.5,
    weight2: float = 0.5,
    asymmetric_layers: bool = True,
    num_layers: int = 48,
    dare_drop: float = 0.30,
    density: float = 0.25,
    target_rank: int = 16,
    target_alpha: float = 16.0,
    device: str = "cpu",
):
    """
    Merge Short Surgical LoRA (adapter1) + Long Exploratory LoRA (adapter2) into output_dir.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    file1 = adapter1_dir / "adapter_model.safetensors"
    file2 = adapter2_dir / "adapter_model.safetensors"
    cfg_file1 = adapter1_dir / "adapter_config.json"
    cfg_file2 = adapter2_dir / "adapter_config.json"

    if not file1.exists() or not file2.exists():
        raise FileNotFoundError(f"Missing adapter safetensors files: {file1} or {file2}")

    logger.info(f"Loading Short Surgical Adapter (Adapter 1) from {file1}...")
    tensors1 = load_file(str(file1), device=device)
    logger.info(f"Loading Long Exploratory Adapter (Adapter 2) from {file2}...")
    tensors2 = load_file(str(file2), device=device)

    with open(cfg_file1, "r", encoding="utf-8") as f:
        config1 = json.load(f)
    with open(cfg_file2, "r", encoding="utf-8") as f:
        config2 = json.load(f)

    r1, alpha1 = config1.get("r", 16), config1.get("lora_alpha", 16)
    r2, alpha2 = config2.get("r", 16), config2.get("lora_alpha", 16)
    scale1 = alpha1 / r1
    scale2 = alpha2 / r2

    modules1 = parse_lora_keys(list(tensors1.keys()))
    modules2 = parse_lora_keys(list(tensors2.keys()))

    all_prefixes = sorted(set(modules1.keys()) | set(modules2.keys()))
    common_prefixes = sorted(set(modules1.keys()) & set(modules2.keys()))
    logger.info(f"Found {len(common_prefixes)} common LoRA modules (total union: {len(all_prefixes)}).")

    merged_tensors = {}
    total_energy_preserved = 0.0

    for idx, prefix in enumerate(all_prefixes):
        if prefix in modules1 and prefix in modules2:
            key_A1, key_B1 = modules1[prefix]["lora_A"], modules1[prefix]["lora_B"]
            key_A2, key_B2 = modules2[prefix]["lora_A"], modules2[prefix]["lora_B"]

            A1, B1 = tensors1[key_A1].to(device).float(), tensors1[key_B1].to(device).float()
            A2, B2 = tensors2[key_A2].to(device).float(), tensors2[key_B2].to(device).float()

            delta_w1 = scale1 * (B1 @ A1)
            delta_w2 = scale2 * (B2 @ A2)

            layer_idx = extract_layer_index(prefix)
            if asymmetric_layers:
                w_short, w_long = get_asymmetric_layer_weights(layer_idx, num_layers=num_layers)
            else:
                w_short, w_long = weight1, weight2

            merged_delta = ties_merge_matrices(
                delta_w1,
                delta_w2,
                w_short=w_short,
                w_long=w_long,
                density=density,
                dare_drop=dare_drop,
                seed=42 + idx,
            )

            B_merged, A_merged = factorize_svd(merged_delta, target_rank=target_rank, alpha=target_alpha)

            recon_delta = (target_alpha / target_rank) * (B_merged @ A_merged)
            frob_orig = torch.norm(merged_delta)
            frob_recon = torch.norm(recon_delta)
            ratio = (frob_recon / (frob_orig + 1e-8)).item()
            total_energy_preserved += ratio

            merged_tensors[key_A1] = A_merged.to(torch.bfloat16)
            merged_tensors[key_B1] = B_merged.to(torch.bfloat16)
        elif prefix in modules1:
            # Module only in Short Adapter (e.g. if MLP projections included)
            key_A1, key_B1 = modules1[prefix]["lora_A"], modules1[prefix]["lora_B"]
            merged_tensors[key_A1] = tensors1[key_A1].to(torch.bfloat16)
            merged_tensors[key_B1] = tensors1[key_B1].to(torch.bfloat16)
            total_energy_preserved += 1.0

        if (idx + 1) % 50 == 0 or idx == len(all_prefixes) - 1:
            logger.info(f"Processed {idx + 1}/{len(all_prefixes)} modules...")

    avg_energy = total_energy_preserved / max(1, len(all_prefixes))
    logger.info(f"Asymmetric DARE-TIES Merge Complete! Avg Frobenius Energy Preserved: {avg_energy * 100:.2f}%")

    config1["r"] = target_rank
    config1["lora_alpha"] = int(target_alpha)
    config1["base_model_name_or_path"] = "google/gemma-4-31b-it-qat-w4a16-ct"
    with open(output_dir / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(config1, f, indent=2)

    if (adapter1_dir / "README.md").exists():
        shutil.copyfile(adapter1_dir / "README.md", output_dir / "README.md")

    out_safetensors = output_dir / "adapter_model.safetensors"
    logger.info(f"Saving merged weights to {out_safetensors}...")
    save_file(merged_tensors, str(out_safetensors))

    file_size_mb = out_safetensors.stat().st_size / (1024 * 1024)
    logger.info(f"Merged adapter created successfully! File size: {file_size_mb:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asymmetric DARE-TIES LoRA Merger for Dual SWE Adapters")
    parser.add_argument("--adapter1", type=Path, required=True, help="Path to Short-Surgical LoRA adapter directory")
    parser.add_argument("--adapter2", type=Path, required=True, help="Path to Long-Exploratory LoRA adapter directory")
    parser.add_argument("--output", type=Path, required=True, help="Path to output merged adapter directory")
    parser.add_argument("--weight1", type=float, default=0.5, help="Uniform fallback weight for Adapter 1")
    parser.add_argument("--weight2", type=float, default=0.5, help="Uniform fallback weight for Adapter 2")
    parser.add_argument("--no-asymmetric", action="store_true", help="Disable asymmetric layer-wise weighting")
    parser.add_argument("--dare-drop", type=float, default=0.30, help="DARE drop rate p (default 0.30)")
    parser.add_argument("--density", type=float, default=0.25, help="TIES density threshold tau (default 0.25)")
    parser.add_argument("--rank", type=int, default=16, help="Target LoRA rank (default 16)")
    parser.add_argument("--alpha", type=float, default=16.0, help="Target LoRA alpha (default 16.0, scale 1.0)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device")

    args = parser.parse_args()
    merge_lora_adapters(
        adapter1_dir=args.adapter1,
        adapter2_dir=args.adapter2,
        output_dir=args.output,
        weight1=args.weight1,
        weight2=args.weight2,
        asymmetric_layers=not args.no_asymmetric,
        dare_drop=args.dare_drop,
        density=args.density,
        target_rank=args.rank,
        target_alpha=args.alpha,
        device=args.device,
    )
