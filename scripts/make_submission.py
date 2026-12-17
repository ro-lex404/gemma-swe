"""
Submission packager and validator for Google - The Gemma 4 Developer Agent Competition.
Packages the submission directory into submission.zip for Kaggle upload after strict schema validation.
"""

import os
import sys
import zipfile
import yaml
from pathlib import Path

REQUIRED_FILES = [
    "agent.yaml",
]

FORBIDDEN_PATTERNS = [
    "__pycache__",
    ".git",
    ".DS_Store",
    "*.pyc",
    "*.log",
]

ALLOWED_LLM_AGENT_KEYS = {
    "agent_class", "name", "model", "adapter", "description", "instruction",
    "tools", "skills", "sub_agents", "output_key", "include_contents",
    "disallow_transfer_to_parent", "disallow_transfer_to_peers",
    "generate_content_config"
}

class CustomSafeLoader(yaml.SafeLoader):
    pass

CustomSafeLoader.add_constructor("!include", lambda loader, node: loader.construct_scalar(node))

def validate_and_package(source_dir: Path, output_zip: Path):
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory '{source_dir}' does not exist.")

    # 1. Check required files
    for req in REQUIRED_FILES:
        req_path = source_dir / req
        if not req_path.exists():
            raise ValueError(f"Missing required file: {req} in {source_dir}")

    # 2. Strict SandboxedAgentConfig schema validation for all agent YAMLs
    yaml_files = [source_dir / "agent.yaml"] + list(source_dir.glob("sub_agents/*.yaml"))
    for yf in yaml_files:
        if not yf.exists():
            continue
        content = yf.read_text(encoding="utf-8")
        data = yaml.load(content, Loader=CustomSafeLoader)
        if not isinstance(data, dict):
            continue

        extra_keys = set(data.keys()) - ALLOWED_LLM_AGENT_KEYS
        if extra_keys:
            raise ValueError(
                f"[SCHEMA ERROR] {yf.name} contains forbidden extra keys: {extra_keys}!\n"
                f"Note: generation parameters must use 'generate_content_config', and 'compaction_config' is forbidden on LlmAgent."
            )

        if "sampling_config" in data:
            raise ValueError(f"[SCHEMA ERROR] {yf.name} uses 'sampling_config'. Must use 'generate_content_config'!")
        if "compaction_config" in data:
            raise ValueError(f"[SCHEMA ERROR] {yf.name} contains 'compaction_config'. Compaction is managed by swegemma App instance!")

    # 3. Check model name across all LlmAgent YAML files
    import re
    llm_missing_model = []
    for yf in yaml_files:
        if not yf.exists():
            continue
        text = yf.read_text(encoding="utf-8")
        ydata = yaml.load(text, Loader=CustomSafeLoader)
        if isinstance(ydata, dict) and ydata.get("agent_class", "LlmAgent") == "LlmAgent":
            if "gemma-4-31b-it-qat-w4a16-ct" not in text:
                llm_missing_model.append(yf.name)
    if llm_missing_model:
        print(f"[WARNING] 'gemma-4-31b-it-qat-w4a16-ct' was not explicitly found in LlmAgent YAMLs: {llm_missing_model}. Verify model name.")

    # 4. Lint prompt templates for unsafe ADK curly-brace state substitutions
    allowed_template_vars = {"{analysis_report?}", "{coder_report?}", "{problem_description}", "{hints?}"}
    for pf in sorted((source_dir / "prompts").glob("*.md")):
        ptext = pf.read_text(encoding="utf-8")
        found_braces = set(re.findall(r"\{[^{}]*\}", ptext))
        if pf.name == "analyzer.md" and found_braces:
            raise ValueError(f"[TEMPLATE ERROR] {pf.name} must contain zero curly-brace expressions, found: {found_braces}")
        unexpected = found_braces - allowed_template_vars
        if unexpected:
            raise ValueError(f"[TEMPLATE ERROR] {pf.name} contains unexpected curly-brace expressions: {unexpected}")

    # 4. Create zip file without enclosing root directory
    print(f"Creating submission zip: {output_zip}")
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        file_count = 0
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                full_path = Path(root) / file
                rel_path = full_path.relative_to(source_dir)

                # Skip forbidden files
                if any(rel_path.match(pat) for pat in FORBIDDEN_PATTERNS):
                    continue

                print(f"  Adding: {rel_path.as_posix()}")
                zf.write(full_path, arcname=rel_path.as_posix())
                file_count += 1

    size_mb = output_zip.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] Successfully validated and packaged {file_count} files into {output_zip} ({size_mb:.2f} MB)")
    print("Ready for submission on Kaggle.")

if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    src = base_dir / "submission_template"
    out = base_dir / "submission.zip"
    validate_and_package(src, out)
