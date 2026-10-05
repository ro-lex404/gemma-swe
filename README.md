# Google - The Gemma 4 Developer Agent Competition

Welcome to the central repository for competing in the **Google - The Gemma 4 Developer Agent Competition** on Kaggle.

---

## 🏆 Competition Snapshot

- **Platform**: [Kaggle Competition Page](https://www.kaggle.com/competitions/gemma-4-developer-agent)
- **Host**: Google DeepMind
- **Prize Pool**: $100,000 total ($65,000 Agent Track, $35,000 Paper Track)
- **Model**: `gemma-4-31b-it-qat-w4a16-ct` (quantized 31B Gemma 4)
- **Hardware**: 4x NVIDIA L4 GPUs (96 GB VRAM), offline execution, 12-hour total evaluation budget
- **Submission Limit**: **Strictly 1 submission per day**
- **Evaluation Set**: ~60 tasks on public test set (~120 total across public and private splits)
- **Leaderboard**: Top score **0.24**, baseline cluster **0.13–0.17**

---

## 📁 Repository Structure & Context Preservation

```
google-gemma4developer/
├── SKILLS.md                     # Master operational playbook & standard operating procedure (SOP)
├── README.md                     # Master workspace dashboard & competition brief
├── CELL_2_PROMPT_CELL.md         # Synchronized prompt cell code for Kaggle notebooks
├── submission.zip                # Generated submission package ready for Kaggle upload
├── docs/                         # Detailed research, meta analysis, and technical guides
│   ├── sota_research_and_experimental_roadmap.md # Master research roadmap, 6 SOTA pillars, 200 CU budget
│   ├── HARNESS_README.md         # Comprehensive local evaluation & harness guide
│   ├── competition_guide.md      # Rules, evaluation harness, dataset breakdown, 9 harness tools
│   ├── leaderboard_and_meta.md   # Leaderboard analysis and competitor differentiators
│   ├── known_bugs_and_workarounds.md # Critical environment pitfalls and workarounds
│   └── winning_architecture_proposal.md # System architecture blueprint
├── submission_template/          # Source files for compiled ADK agent
│   ├── agent.yaml                # Root ADK configuration
│   ├── eval_config.yaml          # Per-task runtime and turn budgets (8 min / 25 turns)
│   ├── configs/sampling.yaml     # Greedy LLM inference parameters (temperature 0.0)
│   ├── prompts/
│   │   ├── system.md             # Lead coder prompt with phase budgeting & fallback rule
│   │   └── analyzer.md           # Read-only code analyzer subagent prompt
│   ├── sub_agents/
│   │   └── code_analyzer.yaml    # Specialized graph analysis subagent
│   └── skills/repo_navigation/   # ADK Skill directory with SKILL.md
└── scripts/
    └── make_submission.py        # Automated validation and zip builder
```

---

## 🚀 Packaging a Submission

To validate and assemble your current configuration into `submission.zip`:

```bash
python scripts/make_submission.py
```

Then upload `submission.zip` directly to the Kaggle submission portal.

---

## 🔑 Key Strategic Principles

1. **Greedy Deterministic Sampling (`temperature: 0.0`)**:
   Eliminates run-to-run variance (e.g. 0.10 vs 0.06) caused by multi-turn stochastic branching.
2. **Root Coder + Analyzer Subagent Separation**:
   Delegating graph search and symbol localization to `code_analyzer` keeps raw search dumps out of the lead coder's context history.
3. **Phase-by-Phase Turn Budgeting**:
   Prevents repetitive command and search loops by bounding localization to 6–8 calls and reproduction to 3–4 calls.
4. **Mandatory Fallback Submission Rule**:
   Because scoring has zero negative penalties, an imperfect patch is infinitely better than an empty patch. If Turn 20 is reached, the agent applies its best-effort fix and calls `submit_patch()` before Turn 22.
5. **Exact Tool Signatures & Unescaped Disk Matching**:
   Uses the exact 9 tool definitions provided by Kaggle, leveraging `start_line` / `end_line` in `read_file` and matching raw disk text in `edit_file`.
