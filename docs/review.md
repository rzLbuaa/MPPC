# Evidence-first review

The `clinical_ai.review` module implements the order of disclosure in the four-stage review protocol. It operates on opaque tokens held in memory. The caller provides structured propositions from an authorised extractor. No language model, diagnostic rules or clinical records are supplied.

| Stage | Method | Invariant |
| --- | --- | --- |
| Observation | `observe`, then `lock` | Three distinct reviewers submit immutable sets. Disagreement requires a separate adjudication record. |
| Guidance | `guide` | One claim per atomic fact. The locked reference, full system prediction and diagnosing physician’s assessments are absent from the guidance. |
| Selection | `verify` | One recorded decision per claim, linked to a participating reviewer, fact, rationale and optional reason. |
| Decision | `decide` | The caller joins the separately stored prediction and physician pair only after all claims have been checked. The final record retains the initial observations and locked reference. |

An input `Fact` contains subject, time point, predicate, assertion, visibility, applicability, rationale, evidence role and a versioned `Source`. The source carries a fragment identifier and location. Preserve its origin as `Origin.CURRENT` or `Origin.RETRIEVED`. An unresolved criterion uses `assertion="missing"`, `Role.INSUFFICIENT` and `source=None`. An empty diagnosis set or empty claim list raises an error. Route failed attempts to a separate failure-handling workflow.

The following integration pattern assumes the caller has obtained the inputs under its own authorisation policy.

```python
from clinical_ai.review import Review

def run_review(authorize, independent, adjudication, facts, check, load_conclusions):
    review = Review(authorize)
    for reviewer, labels in independent:
        review.observe(reviewer, labels)
    review.lock(**adjudication)
    for claim in review.guide(facts):
        reviewer, correct, reason = check(claim)
        review.verify(claim.claim_id, reviewer, correct=correct, reason=reason)
    return review.decide(**load_conclusions())
```

Pass an empty mapping for unanimous adjudication or a mapping with `adjudicated` and `adjudicator` after disagreement. The final loader returns the keyword arguments `system`, `before`, `after` and `physician`. Compare the two physician assessments against the reference separately from system omissions and extras.

The authoriser must check the exact source and version for the current recipient, purpose and permissions. Only literal `True` permits disclosure. The module checks permissions during guidance, individual verification and final assembly. Previously viewed information cannot be revoked in memory. The host must isolate reviewers, authenticate users, validate provenance, enforce blinding and retain audit records. The local Python object provides sequencing only.
