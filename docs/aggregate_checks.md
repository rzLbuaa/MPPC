# Aggregate checks for the English diagnostic validation manuscript

Run from the repository root. Requires Python 3.10+
and its standard library. The tests create small synthetic tables in memory.
The DOCX command requires your own local, trusted aggregate manuscript.

```bash
python -m unittest discover -s tests -p 'test_verify_aggregates.py' -v
python -m clinical_ai verify-manuscript /path/to/manuscript.docx
python -m clinical_ai verify-manuscript /path/to/manuscript.docx --json
python -m clinical_ai verify-manuscript /path/to/manuscript.docx --tables-only
```

The parser identifies Tables 1 and 2 by header and obtains the denominators
from their legends. Physical table order can differ from numbering. A missing
or ambiguous required field stops the run with a nonzero status. The prose
patterns target the English version of the 39-hospital manuscript. After
editorial changes, update the patterns or explicitly use `--tables-only` to
restrict checks to the two tables and their legends.

- Table 1 checks both template configurations, all six paired point-estimate
  differences in percentage points and the denominators for predictive values.
  Differences use the underlying proportions before rounding.
- Table 2 verifies binary classifications and exact matches across five
  methods. Under the study's label convention an exact match for a
  reference-negative examination is a true negative. The program distinguishes
  that count from full agreement on all labels in positive examinations.
- Results text supplies the two discordant counts for the paired accuracy
  comparison with local retrieval. Common-positive subset counts are read
  separately for local, BM25 and dense comparisons. These overlapping subsets
  are never summed. The subset check relies on the cross-hospital method
  detecting every reference-positive case at the validation-only hospitals.
- The reader check reconciles the initial and final error counts, corrections,
  introduced errors and unchanged pairs. The assisted reduction uses a paired
  normal interval with sample variance of the per-pair changes. The comparison
  of the final reader groups is descriptive.

The default output lists the checks passed. JSON includes derived aggregates
and should be shared only when the underlying counts are authorised for release.
This tool reads the manuscript's main XML locally. It never contacts the
hospitals or services and cannot authenticate records or replay the trained
system. Site-resampled confidence intervals, patient-level pairing and model
performance against independent diagnoses cannot be verified from these
tables alone. The program does not infer missing joint counts.
