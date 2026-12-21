# Participant-level bounds from aggregate label counts

This optional legacy analysis bounds participant counts from label totals. For observed endpoints use [participant metrics](participant.md). Each row represents a disjoint site for a single input condition. The caller supplies the maximum number of distinct positive labels permitted for one participant.

```python
from clinical_ai.bounds import SiteCounts, exact_match_bounds, conservative_difference

def compare_conditions(before_sites, after_sites, vocabulary_limit):
    before = exact_match_bounds(before_sites, max_labels=vocabulary_limit)
    after = exact_match_bounds(after_sites, max_labels=vocabulary_limit)
    return conservative_difference(after.total, before.total)
```

Each input row is a `SiteCounts(positive, negative, labels, matched_labels)` object. The first two fields count participants by reference status. The third counts all reference labels. The fourth counts every reference label contributed by a participant whose entire predicted set equals the reference set. A partial match contributes zero labels to this fourth count.

## Feasibility

For one site, let $P$ and $a$ denote the positive and negative counts, $M$ and $X$ the two label counts, $k$ the label limit and $e=M-P-a$. A negative participant carries one reference label. A positive participant carries one to $k$ distinct reference labels. Among participants with exact matches, let $u$ and $v$ be the positive and negative counts and $s$ be the number of labels beyond the first per participant.

The constraints are $X=u+v+s$, $0\le u\le P$, $0\le v\le a$, $0\le s\le(k-1)u$ and $0\le e-s\le(k-1)(P-u)$. Eliminating $s$ gives the admissible integer range for $v$ at each $u$.

$$
\max(0, X-ku, X-u-e)\le v\le
\min(a, X-u, X-e+(k-1)P-ku).
$$

The six lines have integer coefficients. Between consecutive intersections the active lower and upper bounds stay linear and their order stays fixed. Every linear objective therefore attains its extrema at one of the two limits for $v$ at an integer next to a crossing or a domain endpoint. The implementation checks only those candidates using integer arithmetic. The number of candidates per site is independent of the participant count.

## Interpretation

- `positive`, `negative` and `total` give inclusive lower and upper bounds on participant counts. The code optimises each count separately.
- `equal_group_rate` gives the bounds on the mean of the two group-specific match fractions. Each site uses the same global group denominators. `equal_group_witnesses` gives a feasible pooled pair $(u,v)$ for each extreme. The marginal intervals alone can yield incompatible pairs.
- Sites containing a single group are valid. If a group is absent across all sites, both equal-group fields are `None`. The count intervals remain defined.
- Counts must be non-negative integers, each site must be nonempty and at least one site is required. Infeasible totals raise `ValueError`.
- Bounds are sharp under these count constraints alone. Additional information such as diagnosis co-occurrence restrictions can narrow the feasible range. The intervals express count uncertainty only. They do not quantify sampling uncertainty.
- `conservative_difference(after, before)` assumes the same participants and outcome definition. Its endpoints may require incompatible assignments across conditions. Individual changes of status require paired records.
