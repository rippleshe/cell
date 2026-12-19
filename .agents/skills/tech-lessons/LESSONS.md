# Technical Pitfalls & Engineering Lessons

> Lightweight technical guardrail log for the active workspace. Historical `cell-knockout` (`scFisher-KO`) lessons `L01–L13` and `CANDIDATE_BOARD.md` are archived in `../../.archive/reports/`.

---

### T01 — 6 GB Laptop GPU VRAM Thrashing & Thermal Guard
- **Trigger**: Heavy PyTorch/Transformer workloads saturating ~`5.7 / 6.1 GiB` VRAM on Windows WDDM cause severe slowdown, PCIe paging thrashing, and `>= 85°C` thermal throttling.
- **Guardrail**: Run GPU benchmarks sequentially (never concurrent CUDA processes), stay well below `6,141 MiB` VRAM, add short cooldown pauses between heavy epochs/runs when needed, and monitor via `nvidia-smi` on long jobs.
