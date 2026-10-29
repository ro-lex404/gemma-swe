import json
from pathlib import Path

BASE_DIR = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
NB_PATH = BASE_DIR / "notebooks" / "getting-started-gemma-4-developer-agent.ipynb"

nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
cell_4_src = "".join(nb["cells"][4]["source"])

old_unpack_block_start = "# 4b. Discover"
old_unpack_block_end = 'print("Configured Asymmetric DARE-TIES Merged LoRA agent architecture successfully!")'
if old_unpack_block_end not in cell_4_src:
    old_unpack_block_end = 'print("Configured robust agent and subagent architecture successfully!")'

assert old_unpack_block_start in cell_4_src, "Could not find old_unpack_block_start"
assert old_unpack_block_end in cell_4_src, "Could not find old_unpack_block_end"

start_idx = cell_4_src.index(old_unpack_block_start)
end_idx = cell_4_src.index(old_unpack_block_end) + len(old_unpack_block_end)

new_merge_and_config_block = r'''# 4b. Discover Short Surgical LoRA + Long Exploratory LoRA and Execute Asymmetric DARE-TIES Merge on GPU
import re
import torch
from safetensors.torch import load_file, save_file

dest_main_lora = AGENT_DIR / 'adapters' / 'main_lora'
if dest_main_lora.exists():
    shutil.rmtree(dest_main_lora)
dest_main_lora.mkdir(parents=True, exist_ok=True)

tool_lora_dir = AGENT_DIR / 'adapters' / 'tool_lora'
if tool_lora_dir.exists():
    shutil.rmtree(tool_lora_dir)

def locate_adapter_files(tag: str, tmp_dir: Path):
    """Locate adapter_model.safetensors and adapter_config.json from either .zip or auto-unpacked Kaggle dataset dir."""
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # 1. Check for zip archive
    zips = [z for z in Path('/kaggle/input').rglob(f'*{tag}*.zip')]
    if zips:
        print(f"[DARE-TIES] Extracting {tag} archive: {zips[0]}")
        with zipfile.ZipFile(zips[0], 'r') as zf:
            zf.extractall(tmp_dir)
        sf = next(tmp_dir.rglob('adapter_model.safetensors'))
        cfg = next(tmp_dir.rglob('adapter_config.json'))
        return sf, cfg
    # 2. Check for auto-unpacked directory in /kaggle/input
    sfs = [
        p for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
        if tag in str(p).lower() and 'competitions' not in str(p)
    ]
    if sfs:
        sf = max(sfs, key=lambda p: p.stat().st_size)
        cfg = sf.parent / 'adapter_config.json'
        print(f"[DARE-TIES] Found unpacked {tag} safetensors: {sf}")
        return sf, cfg
    raise FileNotFoundError(f"Could not find {tag} adapter in /kaggle/input! Tree: {list(Path('/kaggle/input').rglob('*'))[:40]}")

short_sf, short_cfg_path = locate_adapter_files('short', Path('/tmp/short_lora_extract'))
long_sf, long_cfg_path = locate_adapter_files('long', Path('/tmp/long_lora_extract'))

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[DARE-TIES] Running Asymmetric Layer-Wise DARE-TIES Merger on {device}...")
t0_merge = time.time()

tensors_short = load_file(str(short_sf), device="cpu")
tensors_long = load_file(str(long_sf), device="cpu")

def parse_keys(keys):
    mods = {}
    for k in keys:
        if ".lora_A.weight" in k:
            mods.setdefault(k.replace(".lora_A.weight", ""), {})["lora_A"] = k
        elif ".lora_B.weight" in k:
            mods.setdefault(k.replace(".lora_B.weight", ""), {})["lora_B"] = k
    return mods

mods_s = parse_keys(list(tensors_short.keys()))
mods_l = parse_keys(list(tensors_long.keys()))
common_prefixes = sorted(set(mods_s.keys()) & set(mods_l.keys()))
print(f"[DARE-TIES] Merging {len(common_prefixes)} common LoRA projection modules...")

merged_tensors = {}
target_rank = 16
target_alpha = 16.0
density = 0.25
dare_drop = 0.30
keep_prob = 1.0 - dare_drop
total_energy = 0.0

for idx, prefix in enumerate(common_prefixes):
    As = tensors_short[mods_s[prefix]["lora_A"]].to(device, dtype=torch.float32)
    Bs = tensors_short[mods_s[prefix]["lora_B"]].to(device, dtype=torch.float32)
    Al = tensors_long[mods_l[prefix]["lora_A"]].to(device, dtype=torch.float32)
    Bl = tensors_long[mods_l[prefix]["lora_B"]].to(device, dtype=torch.float32)

    # Compute full-rank delta updates (normalized to scale 1.0)
    dw_s = Bs @ As
    dw_l = Bl @ Al

    # DARE drop and rescale
    torch.manual_seed(42 + idx)
    mask_d_s = (torch.rand_like(dw_s) < keep_prob).float()
    dw_s = (dw_s * mask_d_s) / keep_prob

    torch.manual_seed(1042 + idx)
    mask_d_l = (torch.rand_like(dw_l) < keep_prob).float()
    dw_l = (dw_l * mask_d_l) / keep_prob

    # TIES top-k% trimming (density = 0.25)
    k_num = max(1, int(density * dw_s.numel()))
    thresh_s = torch.topk(dw_s.abs().view(-1), k_num, largest=True, sorted=False).values.min()
    thresh_l = torch.topk(dw_l.abs().view(-1), k_num, largest=True, sorted=False).values.min()
    w_s_trim = dw_s * (dw_s.abs() >= thresh_s)
    w_l_trim = dw_l * (dw_l.abs() >= thresh_l)

    # 3-Band Domain-Preserving DARE-TIES Split (Kernel 120):
    # Band 1: Layers 0-35 (Domain & Repo Comprehension - django/sympy/sklearn/sphinx): 65% Short / 35% Long (Scale 1.0)
    # Band 2: Layers 36-47 (Surgical Planning & Verification Transition): 45% Short / 55% Long (Scale 1.0)
    # Band 3: Layers 48-59 (Final Token & Tool-Call Syntax Head): 25% Short / 75% Long (Scale 0.60 -> native <thought|> alignment)
    m_layer = re.search(r"\.layers\.(\d+)\.", prefix)
    layer_idx = int(m_layer.group(1)) if m_layer else 0
    if layer_idx < 36:
        ws, wl, layer_scale = 0.65, 0.35, 1.0
    elif layer_idx < 48:
        ws, wl, layer_scale = 0.45, 0.55, 1.0
    else:
        ws, wl, layer_scale = 0.25, 0.75, 0.60

    # TIES Sign Election & Disjoint Merge
    consensus_sign = torch.sign(ws * w_s_trim + wl * w_l_trim)
    m1 = (torch.sign(w_s_trim) == consensus_sign) & (consensus_sign != 0)
    m2 = (torch.sign(w_l_trim) == consensus_sign) & (consensus_sign != 0)

    active_w = (ws * m1.float()) + (wl * m2.float())
    num = (ws * w_s_trim * m1) + (wl * w_l_trim * m2)
    merged_dw = torch.where(active_w > 0, num / torch.clamp(active_w, min=1e-8), torch.zeros_like(num)) * layer_scale

    # Fast Randomized Low-Rank SVD on GPU (q=32, niter=2 -> ~3s total vs 2685s for full SVD)
    U, S, V = torch.svd_lowrank(merged_dw, q=32, niter=2)
    Uk = U[:, :target_rank].contiguous()
    Sk = S[:target_rank].contiguous()
    Vhk = V[:, :target_rank].T.contiguous()
    sqrt_S = torch.sqrt(torch.clamp(Sk, min=0.0))

    B_m = (Uk * sqrt_S.unsqueeze(0)).to(torch.bfloat16).contiguous().cpu()
    A_m = (sqrt_S.unsqueeze(1) * Vhk).to(torch.bfloat16).contiguous().cpu()

    recon = (B_m.float().to(device) @ A_m.float().to(device))
    ratio = (torch.norm(recon) / (torch.norm(merged_dw) + 1e-8)).item()
    total_energy += ratio

    merged_tensors[mods_s[prefix]["lora_A"]] = A_m.contiguous()
    merged_tensors[mods_s[prefix]["lora_B"]] = B_m.contiguous()

del tensors_short, tensors_long
torch.cuda.empty_cache()

avg_e = 100.0 * total_energy / max(1, len(common_prefixes))
print(f"[DARE-TIES] Merged {len(common_prefixes)} modules in {time.time()-t0_merge:.2f}s! Avg Energy Preserved: {avg_e:.2f}%")

for k in list(merged_tensors.keys()):
    if not merged_tensors[k].is_contiguous():
        merged_tensors[k] = merged_tensors[k].contiguous()

out_sf = dest_main_lora / 'adapter_model.safetensors'
save_file(merged_tensors, str(out_sf))

cfg_data = json.loads(short_cfg_path.read_text(encoding='utf-8'))
cfg_data['r'] = 16
cfg_data['lora_alpha'] = 16
cfg_data['base_model_name_or_path'] = 'google/gemma-4-31b-it-qat-w4a16-ct'
(dest_main_lora / 'adapter_config.json').write_text(json.dumps(cfg_data, indent=2), encoding='utf-8')
if (short_cfg_path.parent / 'README.md').exists():
    shutil.copy2(short_cfg_path.parent / 'README.md', dest_main_lora / 'README.md')

shutil.rmtree('/tmp/short_lora_extract', ignore_errors=True)
shutil.rmtree('/tmp/long_lora_extract', ignore_errors=True)
print(f"[DARE-TIES] Saved merged adapter to {out_sf} ({out_sf.stat().st_size / (1024*1024):.2f} MB)")

# 5. Refine prompts/system.md and prompts/analyzer.md (remove literal `<thought>` XML string + Anti-Repeat Grep & Edit-Before-Verify)
sys_md_path = AGENT_DIR / 'prompts' / 'system.md'
sys_txt = sys_md_path.read_text(encoding='utf-8')
sys_txt = sys_txt.replace(
    "2. **Concise Reasoning**: Keep `<thought>` direct and brief (1–2 sentences: target file, intended action, rationale). Avoid verbose monologues or reciting file contents in thoughts.",
    "2. **Concise Native Reasoning**: Keep your internal reasoning direct and brief (1–2 sentences: target file, intended action, rationale). Never wrap reasoning in custom XML/HTML angle-bracket tags, and ALWAYS emit a tool call in every turn."
)
if "Strict Anti-Repeat Grep Rule" not in sys_txt:
    sys_txt = sys_txt.replace(
        "   - **Sparse Issue Fallback**: When the issue description lacks distinctive code symbols or `git grep` yields 0 hits:",
        "   - **Strict Anti-Repeat Grep Rule**: NEVER run the same `git grep` or `grep` command twice! If a search returns `exit_code: 1` (0 matches), immediately broaden your search to a shorter substring (e.g. `'return'` or `'response'` instead of `'return_type'`) or use `read_file` on the target module.\n   - **Sparse Issue Fallback**: When the issue description lacks distinctive code symbols or `git grep` yields 0 hits:"
    )
if "Edit Before Verify" not in sys_txt:
    sys_txt = sys_txt.replace(
        "   - After applying your surgical edit to `<filepath>`, run the native verification command:",
        "   - **Edit Before Verify**: NEVER run the `py_compile` verification command or call `submit_patch()` until `edit_file` has modified at least one source file.\n   - After applying your surgical edit to `<filepath>`, run the native verification command:"
    )
sys_md_path.write_text(sys_txt, encoding='utf-8')

ana_md_path = AGENT_DIR / 'prompts' / 'analyzer.md'
if ana_md_path.exists():
    ana_txt = ana_md_path.read_text(encoding='utf-8')
    ana_txt = ana_txt.replace(
        "2. **Concise Reasoning**: Keep `<thought>` concise and focused (2–3 sentences max: target, action, rationale). Avoid verbose re-reading, redundant quotations, or lengthy monologues.",
        "2. **Concise Native Reasoning**: Keep your internal reasoning concise and focused (2–3 sentences max: target, action, rationale). Never wrap reasoning in custom XML/HTML angle-bracket tags."
    )
    ana_md_path.write_text(ana_txt, encoding='utf-8')

# 6. Configure agent.yaml with safety tool registration (prevents crash if Long Adapter calls get_status/write_file)
agent_yaml_lines = [
    "name: gemma_developer_agent",
    "model: gemma-4-31b-it-qat-w4a16-ct",
    "adapter: main_lora",
    "description: Autonomous software engineering agent",
    "generate_content_config: !include configs/sampling.yaml",
    "instruction: !include prompts/system.md",
    "tools:",
    "  - run_command",
    "  - submit_patch",
    "  - get_status",
    "  - read_file",
    "  - edit_file",
    "  - write_file",
]
(AGENT_DIR / 'agent.yaml').write_text("\n".join(agent_yaml_lines) + "\n", encoding='utf-8')

print("Configured Asymmetric DARE-TIES Merged LoRA agent architecture successfully!")'''

cell_4_src = cell_4_src[:start_idx] + new_merge_and_config_block + cell_4_src[end_idx:]
nb["cells"][4]["source"] = cell_4_src.splitlines(keepends=True)

# Compile-check every code cell in the notebook!
for idx, c in enumerate(nb["cells"]):
    if c.get("cell_type") == "code":
        compile("".join(c["source"]), f"<cell_{idx}>", "exec")
print("[VERIFY] All notebook code cells compiled with 0 syntax errors!")

NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"[SUCCESS] Updated {NB_PATH} for Kernel 117 (Asymmetric DARE-TIES Merged LoRA Benchmark)!")
