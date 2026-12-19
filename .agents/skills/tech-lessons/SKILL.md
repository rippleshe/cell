---
name: tech-lessons
description: >-
  Lightweight technical and experimental pitfall memory (LESSONS.md) to avoid repeating
  verified library bugs, metric glitches, data leakage traps, and GPU OOM issues.
  Auxiliary memory only; contains no autonomous research decision or hypothesis gating.
---

# Technical Pitfalls & Engineering Lessons

A compact workspace notebook for verified implementation traps (silent library defaults, weight-loading mismatches, leakage bugs, and hardware limits). **No hypothesis boards or autonomous decision rules**—purely a technical checklist to save debugging time.

## Usage

1. Check [LESSONS.md](./LESSONS.md) when setting up training loops, external baselines, data splitters, or GPU jobs.
2. When a verified technical/evaluation bug is found and fixed, append a brief entry to `LESSONS.md` with:
   - **Trigger**: observed symptom or anomaly
   - **Root Cause**: exact code/library/data cause (`file:line` or parameter)
   - **Guardrail**: concrete check or pattern to prevent recurrence
3. Keep entries strictly technical and factual; never omit unfavorable results or alter metrics.
