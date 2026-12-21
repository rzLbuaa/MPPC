# Aggregate plots

The optional `clinical_ai.plots` module requires Matplotlib 3.6 or newer.
Each function returns a Matplotlib `Figure` in memory. The caller controls
display and export. There are no bundled tables or precomputed panels.
These are generic plot helpers. Binned score plots are optional legacy examples.
The manuscript figures require separately authorised inputs.

```python
from clinical_ai.plots import (
    proportion_intervals, retrieval_comparison, score_curves, site_comparison,
)

# All arguments below come from the caller's own aggregate analysis.
sites = site_comparison(match_rates)
curves = score_curves(bin_scores, positive_counts, negative_counts)
methods = retrieval_comparison(method_names, hits, fully_applicable, target_counts)
intervals = proportion_intervals(test_names, event_counts, total_counts)
```

## Inputs and interpretation

- `site_comparison(rates)` takes one row per site in display order and columns
  C0, C1, C2, C3. Each rate is a fraction from zero to one. Apply any reference
  label weighting within sites before plotting. The paired contrasts use
  percentage points. The interaction is (C3 − C1) − (C2 − C0). Each site
  contributes equally to the orange diamond.
- `score_curves(scores, positives, negatives, *, threshold=0.5)` takes one
  probability and two integer reference counts per bin. Both outcome classes
  must occur. Equal scores are merged, empty bins removed and the remaining
  bins ranked from high to low. The ROC area uses straight segments. Average
  precision weights precision at each step by the increase in recall. The PR
  baseline is the observed positive fraction. Diamonds mark the operating
  point for scores at or above the threshold. The PR diamond is omitted
  when precision is undefined. Orange bars and points in the bottom panels
  denote positive predictions. Bin ranks reflect the merged nonempty bins.
- `retrieval_comparison(methods, hits, applicable, targets, *, reference=0)`
  uses request counts by method. A hit requires at least one applicable
  fragment. A fully applicable return requires at least one fragment and all
  returned fragments to be applicable. Both counts use requests with an
  accessible target as their denominator. The right panel shows the difference
  from the chosen reference row in percentage points. To interpret an ablation,
  supply the same eligible requests to each method. Aggregate counts alone
  cannot determine paired switching frequencies.
- `proportion_intervals(labels, events, totals, *, confidence=0.95)` requires
  positive integer totals and draws two-sided Wilson score intervals. The
  calculation assumes independent binomial observations. It has no adjustment
  for clustering or repeated measures.

Only pass release-approved aggregates and anonymous, nonidentifying labels.
Labels are displayed verbatim in the returned figure.
