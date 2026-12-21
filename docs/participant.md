# Participant-level diagnostic validation

`clinical_ai.participant` evaluates completed decisions in memory. No patient
inputs, production models or hospital identifiers are included. The code
illustrates the analysis with synthetic labels. It cannot regenerate study
results without authorised, aligned observations.

## Minimal example

Run from the repository root with Python 3.10+, NumPy 1.23+ and SciPy.

```python
from clinical_ai.participant import (
    participant_metrics, multicentre_comparison, common_detection, retrieval_comparison,
)

sites = ["d", "d", "v1", "v1", "v2", "v2"]
reference = [{"x", "y"}, set(), {"x"}, {"A"}, {"y"}, set()]
before = [{"x"}, {"A"}, {"z"}, set(), set(), {"x"}]
after = [{"x", "y"}, set(), {"x"}, set(), {"y"}, set()]

baseline = participant_metrics(reference, before)
assert baseline["accuracy"] == 4 / 6
assert baseline["exact"] == 2 / 6
assert baseline["exact_positive"] == 0

comparison = multicentre_comparison(
    sites, reference, before, after, development_sites={"d"},
    seed=7, replicates=1_000,
)
assert comparison["after"]["n_exact_positive"] == 3
assert comparison["sign_tests"]["exact"]["gains"] == 3
limits = comparison["bootstrap"]["change"]["accuracy"]["ci95"]

# Restrict both methods and the reference to the same validation subset.
# The four selected tests illustrate a synthetic analysis plan.
paired = retrieval_comparison(
    reference[2:], before[2:], after[2:],
    holm_outcomes=("accuracy", "sensitivity", "specificity", "exact_positive"),
)
assert paired["accuracy"]["gains"] == 2
assert paired["exact_positive"]["gains"] == 2
assert paired["exact"]["p_holm"] is None

overlap = common_detection(reference[2:], before[2:], after[2:])
assert overlap["n"] == 1
assert overlap["gains"] == 1
assert overlap["exact_among_new_detections"] == 1
```

## Inputs and denominators

Each row represents one participant. Align the reference and both methods in
the same order before calling. The functions check lengths, but cannot detect
a permutation or a duplicated participant. Use opaque hospital codes.
`leave_one_out` returns those codes and aggregate counts. Review outputs
locally for small cells before sharing.

Supply sets or frozensets of canonical abnormality codes. Use an empty set
or the single category `{"A"}` for a completed negative decision. Category A
cannot coexist with an abnormality. In the study, the signed report provided
the reference and a score of at least 0.50 indicated an abnormal prediction.
Apply this decision rule upstream and supply the corresponding final label set.
A failed request, an unresolved decision or a missing reference cannot be
encoded as an empty set. The module rejects `None` and bare strings.

Each participant contributes to one binary cell. A positive prediction for a
reference-positive participant is a true positive even when the lesions
differ. Exact agreement requires set equality. One omitted, added or
substituted code makes the whole set discordant. Let M denote the number of
reference-positive participants with exact matches.

| Output | Calculation |
| --- | --- |
| `accuracy` | (TP + TN) / N |
| `exact` | (M + TN) / N |
| `exact_positive` | M / (TP + FN) |
| `sensitivity` | TP / (TP + FN) |
| `specificity` | TN / (TN + FP) |
| `ppv` | TP / (TP + FP) |
| `npv` | TN / (TN + FN) |
| `balanced_accuracy` | (sensitivity + specificity) / 2 |

Rates are fractions and changes are after minus before. Multiply changes by
100 for percentage points. Undefined rates and differences return `None`.
The older `metrics.site_counts` uses reference-label totals and gives a
multi-label examination extra weight. Use the participant functions for these
outcomes.

## Hospital comparisons

`multicentre_comparison` pools counts across hospitals before computing
rates. Each draw samples whole hospitals with replacement, separately within
the supplied development group and its complement. Each stratum retains its
observed number of hospitals, five and 34 for the full study. Both methods
use identical multiplicities. Each bootstrap replicate recomputes all
denominators, including the method-specific denominators of PPV and NPV.

The default is 100,000 draws. Site codes are sorted before sampling. The
default seed of 0 is a reproducible example setting. Supply an explicit seed
and record the NumPy version to repeat a run, or pass `seed=None` for new
randomness. Intervals use linearly interpolated 2.5th and 97.5th percentiles.
The output reports `n_defined` for each interval. If any replicate has an
undefined rate, the implementation leaves that interval unset to avoid
silently changing the bootstrap sample.

`leave_one_out` recomputes pooled rates and differences after removing each
hospital, without retraining. For a single hospital it is empty.
`sign_tests` counts hospitals with improvements, declines, ties or undefined
rates. Two-sided exact binomial sign tests exclude ties and undefined sites.
The five-test Holm family covers accuracy, overall exact agreement, positive
exact agreement, specificity and balanced accuracy. An all-tied outcome has
P = 1. If no hospital has a defined rate, both P values are unset and the
family retains five slots.

For the validation-only comparison against an all-negative rule, restrict
the inputs to the 34 non-development sites, pass `development_sites=set()`
and supply one empty set per participant for `before`. The gain in correct
classifications equals TP minus FP.

## Paired retrieval comparisons at validation hospitals

Use `retrieval_comparison` once per comparator. Filter out development
hospitals before the call. Pass the comparator as `before` and cross-hospital
retrieval as `after`. Each pair must refer to the same participant. Marginal
counts alone do not determine the discordant cells.

The function returns the five rows displayed in Fig. 3b. Accuracy and overall
exact agreement use everyone. Sensitivity and positive exact agreement use
all reference positives, including missed detections. Specificity uses all
reference negatives. Each row reports each method's rate, four paired counts,
the difference, its standard error and a 95% normal interval. A gain means
only the second method succeeded. A loss means only the comparator succeeded.

For `n` pairs with `g` gains and `l` losses, the difference is
`d = (g - l) / n`. The standard error is
`sqrt(((g + l) / n - d²) / (n - 1))`. Limits use `d ± 1.96 × SE`, with no
clipping. The standard error and interval are undefined for fewer than two
pairs. These intervals treat participants as independent and do not adjust
for hospital clustering. The all-negative benchmark above instead resamples
whole hospitals using `multicentre_comparison`.

Supply the four prespecified outcome names in `holm_outcomes`. The figure
shows five measures, and the statistical methods specify four tests without
identifying the excluded measure. The example above is illustrative. There
is no default family. Only selected rows receive two-sided exact McNemar
tests and Holm-adjusted P values. The adjustment is separate for each
comparator. A selected outcome with no discordances receives P = 1. For an
empty subgroup, the row retains its place in the family and returns no P
values. `in_family` distinguishes an empty selected subgroup from an untested
outcome.

## Common detection

For each comparator separately, `common_detection` restricts the denominator
to reference-positive participants called abnormal by both methods. It
counts exact matches for each method and returns the paired cells
`neither`, `gains`, `losses` and `both`. The exploratory exact McNemar
P value is unadjusted. An empty overlap has no rate, difference or P value.

`exact_among_new_detections` counts exact matches by the second method in
reference positives missed by the first. `exact_among_lost_detections` counts
the reverse. The overall change in positive exact match counts is gains minus
losses plus the first of these counts minus the second. Different comparators
can share participants, so their denominators cannot be summed.
