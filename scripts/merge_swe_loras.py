#!/usr/bin/env python3
"""
TIES LoRA Adapter Merger for Gemma 4 31B SWE Agent
=================================================
Merges two complementary fine-tuned LoRA adapters:
  1. Adapter 1 (Fast Surgical Solver): High-precision, low-turn, 1-shot bug fixes.
  2. Adapter 2 (Deep Exploratory Solver): Multi-hop caller/callee tracing & multi-file fixes.

Mathematical Pipeline:
  1. Reconstruct full delta weights: ΔW_m = (α_m / r_m) * (B_m @ A_m)
  2. TRIM: Keep top-k% (density ρ) largest magnitude parameters in each ΔW.
  3. ELECT: Calculate coordinate-wise sign consensus: sign(Σ ΔW_m). Mask out conflicting signs.
  4. DISJOINT MERGE: Compute weighted mean over non-zero, sign-aligned weights.
  5. SVD PROJECTION: Truncate back to target rank r=16: ΔW_merged ≈ U_r @ diag(S_r) @ V_r^T.
     Reconstruct B = U_r @ sqrt(S_r) and A = sqrt(S_r) @ V_r^T with α scaling.
  6. Output: Drop-in replacement `adapter_model.safetensors` compatible with vLLM / PEFT.
"""

import argparse
import json
import logging
import math
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors.torch import load_file, save_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TIES-LoRA-Merger")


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


def trim_topk(delta_w: torch.Tensor, density: float) -> torch.Tensor:
    """Retain only the top (density * 100)% absolute magnitude weights, zeroing the rest."""
    if density >= 1.0:
        return delta_w
    
    k = max(1, int(density * delta_w.numel()))
    abs_flat = delta_w.abs().view(-1)
    threshold = torch.kthvalue(abs_flat, abs_flat.numel() - k + 1).values
    
    mask = delta_w.abs() >= threshold
    return delta_w * mask


def ties_merge_matrices(
    delta_w1: torch.Tensor,
    delta_w2: torch.Tensor,
    w1: float = 0.5,
    w2: float = 0.5,
    density: float = 0.25,
) -> torch.Tensor:
    """
    Apply TIES (Trim, Elect sign, and Merge) to two coordinate-aligned delta weight matrices.
    """
    # Step 1: TRIM small-magnitude parameter noise
    w1_trimmed = trim_topk(delta_w1, density)
    w2_trimmed = trim_topk(delta_w2, density)

    # Step 2: ELECT coordinate-wise sign consensus
    combined_mass = w1 * w1_trimmed + w2 * w2_trimmed
    consensus_sign = torch.sign(combined_mass)

    # Filter out updates that oppose the consensus sign
    mask1 = (torch.sign(w1_trimmed) == consensus_sign) & (consensus_sign != 0)
    mask2 = (torch.sign(w2_trimmed) == consensus_sign) & (consensus_sign != 0)

    w1_aligned = w1_trimmed * mask1
    w2_aligned = w2_trimmed * mask2

    # Step 3: DISJOINT MERGE (weighted mean of active coordinates)
    active_weights = (w1 * mask1.float()) + (w2 * mask2.float())
    numerator = (w1 * w1_aligned) + (w2 * w2_aligned)
    
    # Avoid division by zero where neither adapter had an active consensus parameter
    safe_denominator = torch.where(active_weights > 0, active_weights, torch.ones_like(active_weights))
    merged_delta = torch.where(active_weights > 0, numerator / safe_denominator, torch.zeros_like(numerator))

    return merged_delta


def factorize_svd(delta_w: torch.Tensor, target_rank: int, alpha: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Factorize ΔW into B and A via truncated SVD such that (α / target_rank) * (B @ A) ≈ ΔW.
    delta_w: [d_out, d_in]
    Returns:
      lora_B: [d_out, target_rank]
      lora_A: [target_rank, d_in]
    """
    # Scale delta_w by inverse LoRA factor (target_rank / alpha)
    scale = target_rank / alpha
    scaled_w = delta_w.float() * scale

    U, S, Vh = torch.linalg.svd(scaled_w, full_matrices=False)
    
    k = min(target_rank, len(S))
    Uk = U[:, :k]
    Sk = S[:k]
    Vhk = Vh[:k, :]

    sqrt_S = torch.sqrt(Sk)
    B = Uk * sqrt_S.unsqueeze(0)  # [d_out, k]
    A = sqrt_S.unsqueeze(1) * Vhk  # [k, d_in]

    # If k < target_rank (e.g. very small layer), pad with zeros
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
    density: float = 0.25,
    target_rank: int = 16,
    target_alpha: float = 32.0,
    device: str = "cpu",
):
    """
    Main entrypoint to merge two LoRA adapter directories into a single unified adapter.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    file1 = adapter1_dir / "adapter_model.safetensors"
    file2 = adapter2_dir / "adapter_model.safetensors"
    cfg_file = adapter1_dir / "adapter_config.json"

    if not file1.exists() or not file2.exists():
        raise FileNotFoundError(f"Missing adapter safetensors files: {file1} or {file2}")

    logger.info(f"Loading Adapter 1 from {file1}...")
    tensors1 = load_file(str(file1), device=device)
    logger.info(f"Loading Adapter 2 from {file2}...")
    tensors2 = load_file(str(file2), device=device)

    # Load adapter config
    with open(cfg_file, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    r1 = config.get("r", 16)
    alpha1 = config.get("lora_alpha", 32)
    scale1 = alpha1 / r1

    # Ensure matching modules
    modules1 = parse_lora_keys(list(tensors1.keys()))
    modules2 = parse_lora_keys(list(tensors2.keys()))

    common_prefixes = sorted(set(modules1.keys()) & set(modules2.keys()))
    logger.info(f"Found {len(common_prefixes)} common LoRA projection modules to merge.")

    merged_tensors = {}
    total_energy_preserved = 0.0

    for idx, prefix in enumerate(common_prefixes):
        key_A1 = modules1[prefix]["lora_A"]
        key_B1 = modules1[prefix]["lora_B"]
        key_A2 = modules2[prefix]["lora_A"]
        key_B2 = modules2[prefix]["lora_B"]

        A1 = tensors1[key_A1].to(device).float()
        B1 = tensors1[key_B1].to(device).float()
        A2 = tensors2[key_A2].to(device).float()
        B2 = tensors2[key_B2].to(device).float()

        # Compute full-space deltas
        # Shape: B @ A -> [d_out, d_in]
        delta_w1 = scale1 * (B1 @ A1)
        delta_w2 = scale1 * (B2 @ A2)

        # Apply TIES-merge
        merged_delta = ties_merge_matrices(
            delta_w1, delta_w2, w1=weight1, w2=weight2, density=density
        )

        # Truncated SVD back to rank-r LoRA
        B_merged, A_merged = factorize_svd(merged_delta, target_rank=target_rank, alpha=target_alpha)

        # Track reconstruction quality
        recon_delta = (target_alpha / target_rank) * (B_merged @ A_merged)
        frob_orig = torch.norm(merged_delta)
        frob_recon = torch.norm(recon_delta)
        ratio = (frob_recon / (frob_orig + 1e-8)).item()
        total_energy_preserved += ratio

        # Store in output safetensors dict (convert back to bfloat16/float16)
        merged_tensors[key_A1] = A_merged.to(torch.bfloat16)
        merged_tensors[key_B1] = B_merged.to(torch.bfloat16)

        if (idx + 1) % 50 == 0 or idx == len(common_prefixes) - 1:
            logger.info(f"Merged {idx + 1}/{len(common_prefixes)} modules... (Energy preserved: {ratio:.3f})")

    avg_energy = total_energy_preserved / len(common_prefixes)
    logger.info(f"TIES Merging Complete! Average Frobenius Energy Preserved: {avg_energy * 100:.2f}%")

    # Update config
    config["r"] = target_rank
    config["lora_alpha"] = int(target_alpha)
    with open(output_dir / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Copy README if present
    if (adapter1_dir / "README.md").exists():
        shutil.copyfile(adapter1_dir / "README.md", output_dir / "README.md")

    # Save safetensors
    out_safetensors = output_dir / "adapter_model.safetensors"
    logger.info(f"Saving merged weights to {out_safetensors}...")
    save_file(merged_tensors, str(out_safetensors))

    file_size_mb = out_safetensors.stat().st_size / (1024 * 1024)
    logger.info(f"Merged adapter created successfully! File size: {file_size_mb:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TIES LoRA Merger for Dual SWE Adapters")
    parser.add_argument("--adapter1", type=Path, required=True, help="Path to Fast-Surgical LoRA adapter directory")
    parser.add_argument("--adapter2", type=Path, required=True, help="Path to Deep-Exploratory LoRA adapter directory")
    parser.add_argument("--output", type=Path, required=True, help="Path to output merged adapter directory")
    parser.add_argument("--weight1", type=float, default=0.5, help="Weight for Adapter 1 (Fast Surgical)")
    parser.add_argument("--weight2", type=float, default=0.5, help="Weight for Adapter 2 (Deep Exploratory)")
    parser.add_argument("--density", type=float, default=0.25, help="TIES density threshold (e.g. 0.25 for top 25%%)")
    parser.add_argument("--rank", type=int, default=16, help="Target LoRA rank")
    parser.add_argument("--alpha", type=float, default=32.0, help="Target LoRA alpha")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device")

    args = parser.parse_args()
    merge_lora_adapters(
        adapter1_dir=args.adapter1,
        adapter2_dir=args.adapter2,
        output_dir=args.output,
        weight1=args.weight1,
        weight2=args.weight2,
        density=args.density,
        target_rank=args.rank,
        target_alpha=args.alpha,
        device=args.device,
    )
