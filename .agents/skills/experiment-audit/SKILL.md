---
name: experiment-audit
description: >-
  Lightweight auxiliary engineering and sanity audit. Use when the user asks to review
  code, baselines, metrics, data splits, or scientific claims. Strictly advisory: the
  user owns all research direction, hypotheses, and modeling decisions.
---

# Experiment & Code Sanity Audit (Auxiliary Only)

**Role boundary**: The user makes all scientific judgments, research direction choices, and stop/go decisions. This skill only assists by catching silent code bugs, data leakage, unfair baselines, and unsupported claims.

## Checkpoints (Run Read-Only Before Finalizing Results or Claims)

1. **Code-vs-Math & Claim Alignment**
   - Verify line-by-line what training, inference, and metric scripts actually compute against stated equations or descriptions (e.g., whether an intercept/bias is fitted, what reference mean a delta uses, or whether a regularization term actually affects outputs).
2. **Data & Split Isolation**
   - Verify strict `train` / `val` / `test` separation: scaling, normalization, factor dictionaries, feature selection, and summary references (`ctrl_mean`, `sys_ref`) must be derived from `train` only, never `val`/`test`.
3. **Baseline & Metric Parity**
   - Confirm all compared methods run on identical splits, target/gene sets, and metric code.
   - Inspect pretrained/library baselines for silent setup issues (e.g., skipped attention weights, `valid_split` defaulting to `"test"`, uncentered Ridge without intercept, or extreme sample/epoch throttling) and disclose any remaining budget differences explicitly.
   - Preserve weak, null, or negative outcomes alongside positive ones without cherry-picking metrics or subsets.
4. **Local Compute & Reporting Hygiene**
   - Target GPU has **6,141 MiB VRAM**: run GPU workloads sequentially (never concurrent CUDA jobs), cap sequence/batch sizes cleanly to avoid WDDM thrashing, and verify `nvidia-smi` thermals on long runs.
   - When the user is iterating on ideas, verify cleanly on a fast single seed first unless multi-seed validation is requested.
   - Report only exact observed file paths, symbol names, command outputs, and metrics.

## Output Format (Keep Concise)

Report findings neutrally for the user to decide next steps:
- **Verified OK**: what matched across splits, math, and implementations.
- **Concrete Issues / Risks**: `file:line` + exact discrepancy or potential bias.
- **Suggested Minimal Check** (optional): fastest targeted check (`< 5 min`) if a bug or confounder is suspected.
