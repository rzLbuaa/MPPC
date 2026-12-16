# Optional aggregate-table reader

`clinical_ai.supplement.analyse_supplement(path)` accepts a trusted, separately
supplied local Word supplement using the v52 English or Chinese layout.
Install `python-docx` in the execution environment to use this reader. The
core numerical functions in [metrics.md](metrics.md) work independently.

```python
from clinical_ai.supplement import analyse_supplement

def evaluate_local_document(authorised_local_path):
    summary = analyse_supplement(authorised_local_path)
    return summary["grouped_scores"]
```

The Word parser loads the document into local memory. The analysis accesses
only the following aggregate tables. The function does not download a document,
persist results, log cells or return site keys. No Word files accompany this code.

| Output key | Input | Calculation |
| --- | --- | --- |
| sites | S15, S16 | Label-weighted matches, equal-site means, pooled rates and paired site comparisons |
| groups | S19 | Printed contributor and non-contributor rates and changes, converted to fractions |
| positive_pairs | S83 | Matched-set transitions among reference-positive participants |
| physician_pairs | S86 | Correctness transitions before and after assistance |
| grouped_scores | S88 | Per-condition discrimination, calibration and binary metrics from class counts and score bins |

The reader checks table count, caption numbers, column headers and orientation,
site key uniqueness, site subtotals, group totals, paired margins, score order
and class totals. It checks that the weighted contribution-group summaries
agree with the overall means to the precision of the printed percentages.
Group rates use the printed summaries because these count tables do not encode
individual site membership in contributor groups. The overall site estimates
use the integer matched-label counts. All rates and changes in the returned
dictionary use fractional units. Each paired block reports transition counts,
before and after success rates, and their net difference.

A layout or count inconsistency raises an exception. For other layouts, pass
validated aggregate arrays directly to the numerical functions. Aggregated
outputs can still be sensitive and remain subject to local disclosure rules.
