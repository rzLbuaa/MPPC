# Evidence-first review and the final reference

Use [PanelReview](../clinical_ai/panel.py) to inspect the sequence in Fig. 1c.
One reviewer records an independent initial assessment. The reference for the
accuracy analysis comes from the **final signed report**. At sign-off the
panel can see both the system output and the treating clinician's assessments.
Agreement with this report can therefore reflect the review process itself.

| Phase | Call | What the example records |
| --- | --- | --- |
| Observe | `observe` | The first reviewer's immutable set of labels. No proposals have been passed to the object. |
| Guide | `guide` | Structured claims. Every supplied source must be authorised. |
| Select | `verify` | One binary judgement per claim from the initial reviewer, with an optional reason. |
| Decide | `reveal`, `check`, `sign` | System and physician assessments, additional reviewers' assessments, signer and final reference. |

## Run a disagreement example

Run this snippet from the repository root. All identifiers, labels and source
locations are arbitrary symbols.

```python
from clinical_ai.panel import PanelReview
from clinical_ai.review import Fact, Origin, Role, Source

source = Source("fragment-A", "version-A", "location-A", Origin.RETRIEVED)
fact = Fact("subject-A", "time-A", "feature-A", "present", "visible",
            "rule-A", "rationale-A", Role.SUPPORT, source)
panel = PanelReview({source}.__contains__)
panel.observe("first", {"x"})
claim, = panel.guide([fact])
panel.verify(claim.claim_id, "first", correct=True)
panel.reveal(system={"y"}, physician="treating", before={"x"}, after={"y"})
panel.check("second", {"x"})
panel.check("third", {"y"})
signed = panel.sign("third", {"y"}, adjudicated=True)
assert signed.initial == {"x"}
assert signed.reference == {"y"}
assert signed.adjudicator == "third"
```

The example retains the first assessment even when the final report differs.
The code never selects a diagnosis by vote. In the concordant path, a second
reviewer records a check and the signer explicitly supplies the reference.
For disagreements, at least three different reviewers must be on record,
including the initial reviewer. The signer must explicitly confirm adjudication.
The treating clinician is separate from panel members.

**Simulation choice.** The paper describes escalation for disagreements. This
demonstration conservatively escalates when any label set differs from the
first, including either physician assessment, the system proposal, any panel
check or the proposed final labels. The exact trigger is a test convention.
The host is responsible for authenticating the signer and checking that the
person is authorised to adjudicate.

## Interpretation and boundaries

- The source checker must return the literal value `True` for each versioned
  source. Permissions are checked at guidance, item verification, disclosure,
  additional review and sign-off. The example cannot recall information that
  someone has already seen.
- The host supplies facts and keeps conclusions out of the evidence text. A
  missing criterion uses `Role.INSUFFICIENT`, `assertion="missing"` and
  `source=None`. No model, patient identity or hospital connection is needed.
- This panel procedure is separate from the time-matched clinician reader
  study. The latter compares paired readings against the signed report.
- The legacy [Review](../clinical_ai/review.py) class retains its earlier
  contract for compatibility. It locks a reference from three assessments
  **before** evidence review. Its outputs cannot be used as the signed-report
  reference in the current manuscript.

Run the validation checks with
`python -m unittest discover -s tests -p test_panel.py -v`.

## Analyse aggregate review and reader data

The three functions in [reader_metrics.py](../clinical_ai/reader_metrics.py)
use different denominators. All examples below use synthetic counts.

```python
from clinical_ai.reader_metrics import claim_error_rate, cohen_kappa, paired_reader_change

# Rows and columns use the same category order for the two reviewers.
kappa = cohen_kappa([[4, 1], [2, 5]])
claim_rate = claim_error_rate(incorrect=1, reviewed=8)

# Each patient contributes to exactly one cell in each group.
assisted = paired_reader_change(both_correct=4, corrected=3, new_errors=1, both_incorrect=2)
unassisted = paired_reader_change(both_correct=4, corrected=2, new_errors=1, both_incorrect=3)
final_gap = unassisted["final_rate"] - assisted["final_rate"]
```

Cohen's κ requires the joint ratings of two reviewers on the same units.
A total count of incorrect claims cannot determine κ. The function returns
`None` when expected agreement is one.

For each reader group, compare both readings with the signed report.
`correction_rate` uses initially incorrect readings and `new_error_rate`
uses initially correct readings. An empty subgroup yields `None`.
`reduction` is the net number of corrections divided by all pairs. Its
`ci95` uses the sample variance of patient-level changes and a normal
approximation. Multiply the reduction and interval limits by 100 to express
them in percentage points. The time-matched groups read the same cases, so
the example reports their final error rate difference descriptively.

Run `python -m unittest discover -s tests -p test_reader_metrics.py -v`.
