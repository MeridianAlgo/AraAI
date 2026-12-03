# v9 candidates: measured, not shipped (2026-12-03)

Three upgrades were built behind switches and A/B tested on GitHub Actions
(`.github/workflows/ara-experiments.yml`, PR #188) on one fetched DB:
walk-forward, 4 folds, 2025-06-02 → 2026-12-02, 378 pooled test days.

| variant | names scored/day | IC | t |
|---|---|---|---|
| A  v8 (control) | 98 | +0.0208 | 2.50 |
| B  +universe (394 names) | 394 | +0.0209 | 3.20 |
| B  scored on v8's names | 98 | +0.0142 | 1.75 |
| C  +universe +features | 394 | +0.0220 | 3.33 |
| D  +universe +rank target | 394 | +0.0221 | 3.29 |
| E  all three | 394 | +0.0228 | 3.15 |
| E  scored on v8's names | 98 | +0.0176 | 2.17 |

The ship rule, written before the run: E becomes the default only if its t > 2
**and** it beats A when both are scored on the same 99 names. It failed the
second test. The higher t-stats on 394 names come from scoring 4× more names
per day (a more precise measurement), not from better ranking. Mean-IC
differences between variants (~0.002) are well inside one standard error
(~0.008). The defaults therefore stay on the v8 recipe. Every switch remains
available (`--universe v9 --features v9 --target rank`) for future runs.
