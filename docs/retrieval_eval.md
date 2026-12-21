# Retrieval and response quality

`clinical_ai.retrieval_eval` accepts aligned sequences for one method at a time.
All examples are synthetic. Rates are fractions. A missing denominator gives
`None`. No observations, source identifiers or model parameters are required.

## Query evaluation

```python
from clinical_ai.retrieval_eval import query_summary

q = query_summary([1, 5, 6, None], [True, False, True, False])
assert q["counts"] == {"top5": 2, "primary_agreement": 2, "joint": 1}
```

Use one-based target ranks and a separate primary-diagnosis agreement flag
per query. A missing candidate (`None`) is a miss. All three rates use every
query. The joint rate uses both flags from each query. The top five are for
evaluation only.

## Authorised target flow

```python
from clinical_ai.retrieval_eval import request_flow

flow = request_flow(
    authorised=[0, 1, 1, 1, 1],
    in_top20=[0, 0, 1, 1, 1],
    target_response=[None, None, None, "fully_applicable", "mixed"],
)
assert flow["rates_among_authorised"]["returned"] == 0.5
assert flow["outside_top20_among_misses"] == 0.5
```

Follow a designated target through authorisation, the eligible top 20 and the
final response. Use `None` whenever that target is absent, even if other evidence
was returned. Use `fully_applicable` when the target was returned and every
fragment applies, and `mixed` when an inapplicable fragment accompanied it.
These categories assume a response budget of up to two fragments and an
applicable designated target. Only authorised targets contribute to flow rates.
The conditional miss and return fractions use their own denominators.

The four terminal counts are outside the top 20, excluded later, fully
applicable and mixed. They sum to the authorised count. These summaries
describe requests. Multiple variants from a source case may be correlated.

## Restricted-field comparisons by source case

`case_sign_flip(deltas)` takes one signed integer per source case, bounded
by seven conditions. Positive values indicate more successes after rescoring
with visible fields than after scoring the full record and masking fields.
A success is a nonempty, fully applicable response for an authorised target.
Use the same eligibility rule under both strategies. An ineligible condition
contributes zero to a count contrast. Do not fill unknown measurements with zero.

`disclosure_family(case_deltas, contrasts)` takes seven named, case-aligned vectors
of differences in {-1, 0, 1} and three explicitly supplied ordered condition
pairs. For each pair, subtract right from left within case. For the pooled
test, sum across conditions within case. Each test flips each whole case once.
Integer dynamic programming counts the assignments for every reachable sum.
The two-sided tail includes ties in absolute value. Zero effects drop out of
the enumeration. All-zero inputs give a P value of one. The returned mapping
contains seven condition tests, three contrasts and one pooled test, with
raw and Holm-adjusted P values for that single family of eleven.

```python
from clinical_ai.retrieval_eval import disclosure_family

# Invented names and contrasts to demonstrate the API only.
columns = {key: [0, 0, 0] for key in "abcdefg"}
columns["b"] = [1, 0, -1]
results = disclosure_family(columns, [("b", "a"), ("b", "c"), ("c", "d")])
assert results["contrast", "b", "a"]["nonzero"] == 2
```

These count tests cannot reconstruct the study's paired contributions from
the marginal totals. Rates and percentage-point contrasts need independently
verified denominators.
