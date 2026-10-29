"""Generate prompt arms C and D from arm B by replacing section 5 (verification protocol).

Changes are deliberately repo-agnostic: they target failure *mechanisms* observed in K124
(hanging runtime checks, debugging a broken check instead of the code, unbounded verification),
not specific tasks.
"""
from pathlib import Path

HERE = Path(__file__).parent
B = (HERE / "arm_B_k124_two_tier.md").read_text(encoding="utf-8").splitlines(keepends=True)

start = next(i for i, l in enumerate(B) if l.startswith("5. **Targeted Verification"))
end = next(i for i, l in enumerate(B) if l.startswith("6. **Hard Deadline"))

COMMON_HEAD = """5. **Bounded Verification Protocol (Zero-Scratch, Time-Boxed)**:
   - **STRICT PROHIBITION ON SCRATCH FILES**: NEVER create, write, or save scratch test files on disk (e.g. `reproduce_*.py`, `test_*.py`, `/tmp/*.py`). Untracked files corrupt git diffs and fail evaluation.
   - **Tier 1 (Syntax Check)**: Run `run_command(command="python3 -m py_compile <filepath>")`. If a SyntaxError is reported, fix it with `edit_file` and re-run.
"""

TIER2_C = """   - **Tier 2 (One Behavioral Check, Time-Boxed)**: Run ONE check of the changed behavior, ALWAYS prefixed with `timeout 30` so a hang or infinite loop cannot stall the session:
     * *Existing test (preferred)*: find a test that exercises the changed code (`git grep -l "<symbol>" tests/`) and run `run_command(command="timeout 30 python3 -m pytest <test_file> -k '<symbol>' -x -q --tb=short")`.
     * *Inline check (fallback)*: a single-line import-and-call, no class definitions, no try/except: `run_command(command="timeout 30 python3 -c \\"from <module> import <symbol>; print(<call or expression>)\\"")`.
"""

TIER2_D = """   - **Tier 2 (One Existing-Test Check, Time-Boxed)**: Find an existing test that exercises the changed code (`git grep -l "<symbol>" tests/`). If one exists, run it ONCE, prefixed with `timeout 30` so a hang cannot stall the session: `run_command(command="timeout 30 python3 -m pytest <test_file> -k '<symbol>' -x -q --tb=short")`. If no relevant test exists, skip Tier 2. Do NOT write inline `python3 -c` checks.
"""

COMMON_TAIL = """   - **Interpreting the check**:
     * Check passes -> proceed to cleanup and submit.
     * Check fails with an assertion or wrong output that implicates YOUR change -> make at most ONE corrective edit, re-run Tier 1 and the same check once, then proceed to submit regardless of the outcome.
     * The check itself is broken (SyntaxError or ImportError inside the check command, fixture/collection errors, `timeout` exit code 124, or unrelated pre-existing failures) -> DISCARD the check. Do NOT debug the check, the test setup, or the environment. Proceed directly to submit.
   - **Budget**: At most 2 behavioral-check commands per task in total. Verification must never consume more turns than the fix itself.
   - **Purity Cleanup**: `run_command(command="git checkout -- tests/ 2>/dev/null && git status --short")`.
   - **Staging & Final Session Exit**: Call `submit_patch()`. In your very next turn, output a concise 1-paragraph summary of your fix to finalize the session. NEVER call `get_status()` or repeat `submit_patch()` once staged.
"""

for name, tier2 in [("arm_C_bounded_two_tier.md", TIER2_C), ("arm_D_bounded_tests_only.md", TIER2_D)]:
    out = "".join(B[:start]) + COMMON_HEAD + tier2 + COMMON_TAIL + "".join(B[end:])
    out = out.replace(
        "4. Run the Two-Tier Verification Gate (Syntax Gate + Behavioral Verification).",
        "4. Run the Bounded Verification Protocol (syntax check + at most one time-boxed behavioral check).",
    )
    (HERE / name).write_text(out, encoding="utf-8")
    print("wrote", name, len(out), "chars")
