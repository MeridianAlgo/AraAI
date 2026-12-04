# Architecture bake-off (2026-12)

v8 is a gradient-boosted tree ensemble (`HistGradientBoostingRegressor`, 3
seeds). These are the alternatives, built in `ara/architectures.py` and
selected with `--model`:

| `--model` | architecture | why it might win |
|---|---|---|
| `hgb` | gradient-boosted regression trees (v8, **control**) | standard strong baseline for tabular data |
| `lgbm_rank` | LightGBM LambdaRank, one query group per day; a winners-up ranker minus a losers-up ranker | optimises the ranking directly, not squared error, so outlier returns cannot dominate the fit |
| `ridge` | linear model on per-day rank-gauss features | if trees cannot beat a linear model, they are fitting noise |
| `mlp` | neural net, 2 hidden layers (128, 64), SiLU, dropout, AdamW one-cycle, 5-net ensemble, on per-day rank-gauss features | smooth interactions that trees approximate with steps |
| `blend` | hgb + mlp + ridge, each scaled to unit prediction sd, averaged | different model classes make different mistakes |

`mlp` and `blend` are also run on the 396-name universe with the v9 features,
scored on v8's names only. Neural nets are the models most likely to benefit
from 4× more training rows.

## Ship rule (written before the run)

Every row is a 4-fold walk-forward on the same fetched data, scored on the
same names (v8's 98) and the same days as the control, A. Because both sides
cover identical days, the **paired** daily IC difference is the test. It is far
less noisy than comparing two mean ICs, each with a standard error of ~0.008.

A candidate becomes the default only if **all** of these hold:

1. its pooled IC t-stat is above 2,
2. the paired t-stat of (candidate − A) daily IC is at least 2.0,
3. it beats A's IC in at least 3 of the 4 folds.

If several pass, the one with the highest mean IC wins. If none pass, `hgb`
stays, and this file says so. There are six candidates, so a paired t just
above 2.0 is still weak evidence. If none of them were really better, the
chance that at least one of six clears it by luck is up to about 13%. Rule 3
is there to catch that.

## Results

_Filled in from the experiments run._
