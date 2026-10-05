---
name: repo_navigation
description: Structured AST code navigation, graph neighbor traversal, and safe line-bounded file reading
---

# Repository Navigation & Graph Traversal Skill

This skill guides the agent in quickly locating defective code symbols across large Python repositories without overwhelming the limited context window.

## Guidelines
1. Always query `search_similar_code` before executing shell `find` or `grep`.
2. Inspect the AST call graph via `get_code_neighbors` to understand callers and callees.
3. Slice file inspection using 1-indexed line ranges in `read_file`. Keep slices under 100 lines.
