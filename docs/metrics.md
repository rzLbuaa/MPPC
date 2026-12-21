# Evaluation with caller-supplied arrays

`clinical_ai.metrics` operates on in-memory inputs. The caller controls alignment,
reference adjudication, permissions, grouping and the choice of endpoint.
There is no model invocation, file access, logging or network access in this
module. All rates and differences use fractions. Multiply rates by 100 for
percentages and changes by 100 for percentage points. Undefined proportions
return `None`. Empty cohorts, invalid counts or unequal input lengths raise errors.

## Legacy label-weighted exact matching

Use [participant metrics](participant.md) to count each participant once in the current validation analysis. The following weighted summaries are retained for users of the earlier v52 format.

For a participant with reference set Y, the denominator increases by |Y| and
the numerator increases by |Y| only for an exact set match. A partially correct
set contributes zero to the numerator. Repeated labels within a set count once.
The reference labels supply the same weights under all four conditions.

| Column | Input | Cross-site evidence |
| --- | --- | --- |
| C0 | Original description | Absent |
| C1 | Template | Absent |
| C2 | Original description | Present |
| C3 | Template | Present |

```python
from clinical_ai.metrics import site_counts, site_summary

def evaluate_sites(site_keys, reference_sets, four_predictions):
    totals, matched = site_counts(site_keys, reference_sets, four_predictions)
    return site_summary(totals, matched)
```

Each participant contributes one opaque string site key, one reference set and
four predicted sets in the column order above. Use unique, non-empty label
tokens. The negative label (`"A"` by default) must appear alone. Supply completed
decisions, including adjudicated decisions where appropriate. Empty sets and
missing predictions are rejected.

To work entirely from aggregates, pass a positive integer vector of reference
label totals and a matrix of matched label counts with one four-element row per
site directly to `site_summary`. It returns the following estimates.

- `rates` contains the equally weighted mean of site rates, its two-sided 95% t
  interval across sites and the pooled rate obtained by dividing summed counts.
- `comparisons` contains C2−C0, C3−C1, C1−C0, C3−C2, C3−C0 and the additive
  interaction (C3−C1)−(C2−C0). Differences are paired within each site.
  The exact two-sided sign test omits ties. All ties produce P = 1 by convention.
  Holm adjustment covers these six tests together.
- `average_evidence` and `average_template` average each factor's two simple
  effects within each site before averaging across sites.

These intervals assume independent sites. For one site the interval is
undefined. Intervals are untruncated, including for estimates near a boundary.

## Binary and paired outcomes

- `binary_metrics(tp, fn, fp, tn)` returns the counts, sensitivity, specificity,
  PPV, NPV, F1 and accuracy. The order groups counts by reference status.
- `paired_outcomes(before, after)` pairs binary success flags by position,
  reporting both successes, neither, gains, losses, the net change over all
  pairs and a two-sided exact McNemar test on discordant pairs.
- `holm(p_values)` accepts the raw P values in a predefined family and returns
  adjusted P values in the original order.
- `cluster_bootstrap(numerators, denominators, replicates=..., seed=...)`
  resamples entire clusters with replacement using NumPy PCG64. For equal-site
  changes supply one paired rate difference per site and a denominator of one.
  For a pooled change use the net gain count and eligible count per cluster.
  The interval uses the 2.5th and 97.5th percentiles of replicate ratios of sums.

## Grouped discrimination and calibration

`grouped_scores(scores, positives, negatives, threshold=0.5)` accepts one
probability and two non-negative integer outcome counts per bin. Use the
probabilities of the diagnostic endpoint. Retrieval relevance has a separate
meaning. Binning and calibration, if needed, precede this function.

The function merges identical scores, skips empty bins and processes ties in
descending blocks. ROC AUC gives cross-class ties half credit. Non-interpolated
average precision weights cumulative precision by the increase in recall at
each distinct score. Brier score uses the squared error of each bin probability
against binary outcomes. ECE weights the absolute difference between bin
probability and observed positive fraction by bin size. Within-bin score
variation cannot be recovered from these inputs.

The result includes `roc_auc`, `ap`, `brier`, `ece`, `mean_score`, `prevalence`
and all fields of `binary_metrics`. Scores at or above the threshold are positive.
Changing the threshold affects only the binary fields. ROC AUC requires both
outcome classes and AP requires at least one positive.

## Evidence retrieval

`retrieval_metrics(has_target, returned, other_returned=...)` takes one target
availability flag per request and zero to two applicability flags per response.
An empty sequence denotes abstention. The optional comparator sequence has one
non-empty-response flag per request. It affects only the common-return analysis.

| Output | Numerator | Denominator |
| --- | --- | --- |
| hit_at_2 | Requests with any applicable fragment | Requests with a target |
| effective_hit_rate | Requests with any applicable fragment | All requests |
| fully_applicable_given_target | Non-empty, entirely applicable returns | Requests with a target |
| fully_applicable_all | Non-empty, entirely applicable returns | All requests |
| coverage | Non-empty returns | All requests |
| fragment_applicability | Applicable fragments | Returned fragments |
| risk_all | Requests with any inapplicable fragment | All requests |
| risk_given_return | Requests with any inapplicable fragment | Non-empty returns |
| risk_common | Risky responses among common returns | Requests answered by both methods |

A mixed response contributes both a hit and a risk event. The function
rejects a request marked as having no applicable target if any fragment is
marked applicable.
