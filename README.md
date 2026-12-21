# MPPC | Cross-hospital clinical evidence retrieval

**Research code for _Decentralised Privacy-Preserving Expertise Sharing for Diagnosing Fetal Congenital Heart Disease: Real-World Validation Across 39 Hospitals_**

[Methods](docs/methods.md) · [Statistical analysis](docs/participant.md) · [Code availability](CODE_AVAILABILITY.md) · [Data handling](SECURITY.md)

What can a clinician learn from a previous examination when only one finding is available for comparison? This repository follows that finding through local training, evidence selection, field-level disclosure and specialist review. It also provides analysis code for the multicentre validation and reader studies.

The paper describes clinical validation across **39 hospitals**, including **34 outside development**. The executable example uses five fictitious sites, symbolic observations and a local callback. It runs entirely in one Python process. There are no clinical records, hospital clients, trained weights or study outputs in this distribution.

## Run an example

Use Python 3.10 or later in an isolated environment, from the repository root.

```sh
python -m pip install ".[all]"
python -m clinical_ai check
python -m clinical_ai demo
python -m clinical_ai demo --html > trace.html
python -m unittest discover -s tests -v
```

Open **trace.html** locally. Select C0–C3 to compare exactly what the callback receives. The page contains the synthetic trace and works offline. Use `python -m clinical_ai demo --json` for a machine-readable trace. The CLI is also available as `clinical-ai` after installation. The core install (`python -m pip install .`) includes NumPy and SciPy. Optional extras add plotting (`plots`) or the legacy Word reader (`supplement`).

### What the example demonstrates

| Source | Local rule | What the reader receives |
| --- | --- | --- |
| S1 | Permit the observation and its source location | A supporting observation |
| S2 | Permit a conflicting observation and its location | Counterevidence |
| S3 | Permit matching only | No fragment |
| S4 | Deny matching | No fragment |
| S5 | Expired grant | No fragment |

The [example](clinical_ai/demo.py) changes a hidden observation and checks that the **visible results stay identical**. It then revokes S1, checks that the old citation is rejected and repeats the query. Only S2 remains. These are regression tests with synthetic inputs. The diagnostic symbols and expert judgements are scripted.

## Explore the methods

| Question | Public implementation | Worked example or specification |
| --- | --- | --- |
| How are omissions distinguished from explicit negatives and limited views? | [Observations](clinical_ai/observations.py) and [training variants](clinical_ai/variants.py) | [Sparse observations](docs/ranking.md) |
| When should a counterfactual reverse the evidence ranking? | [Encoder, reranker and loss functions](clinical_ai/ranker.py) | [Local training](docs/ranking.md) |
| How do the sites combine updates? | [Plaintext numerical reference and restricted task types](clinical_ai/federation.py) | [Execution boundary](docs/compute.md) |
| Which fields may affect the final score? | [Source shards, projection and revalidation](clinical_ai/evidence.py) | [Retrieval](docs/methods.md) |
| Which evidence can be cited in each input condition? | [Paired inputs and citation checks](clinical_ai/workflow.py) | [End-to-end example](clinical_ai/demo.py) |
| When do reviewers see proposals and sign the report? | [Panel review](clinical_ai/panel.py) | [Review and adjudication](docs/review.md) |

### Public and restricted execution

The local reference was reconstructed from the research description. It illustrates selected semantics and numerical choices. In the study, Motif within DeTensor coordinated restricted tasks and MASCOT supported protected computation. The [public interface](docs/compute.md) exposes a typed task, an authorisation check and a receipt. It has **no private implementation or automatic fallback**. The local arithmetic path is explicitly invoked for research tests. It provides no confidentiality.

## Recalculate outcomes with authorised inputs

| Analysis | Inputs and unit of analysis | Code |
| --- | --- | --- |
| Patient-level validation | Final reference and predictions by participant. Paired hospital bootstrap within development strata. | [participant.py](clinical_ai/participant.py) · [definitions](docs/participant.md) |
| Retrieval comparators | Paired outcomes in validation-only hospitals. Common-positive subsets are defined separately for each comparator. | [Paired comparisons](docs/participant.md) |
| Retrieval and disclosure | Top-five retrieval, primary agreement and their intersection by query. Separately, authorised targets in the top 20 and final responses of up to two fragments. The restricted-field analysis flips all paired differences from a source case together. | [retrieval_eval.py](clinical_ai/retrieval_eval.py) · [examples](docs/retrieval_eval.md) |
| Reviewer and reader outcomes | Paired ratings, statement judgements and changes in reading errors | [reader_metrics.py](clinical_ai/reader_metrics.py) · [definitions](docs/review.md) |
| Main manuscript | Arithmetic checks of Tables 1 and 2 and selected Results text in a locally supplied English DOCX | [verify_aggregates.py](clinical_ai/verify_aggregates.py) · [supported layout](docs/aggregate_checks.md) |

```sh
python -m clinical_ai verify-manuscript /path/to/manuscript.docx
```

Only check names are printed by default. Run this command locally with a trusted manuscript. The optional `--json` flag prints derived aggregates. Summary tables alone cannot regenerate the clinical predictions, hospital bootstrap or secure-runtime measurements.

**Compatibility.** The original `supplement` command expects the older v52 layout. The [label-weighted statistics](docs/metrics.md), [bounds](docs/bounds.md), [optional plots](docs/plotting.md) and [legacy review](clinical_ai/review.py) remain available. For current patient-level analyses start with `participant.py`, and use the final signed reference from `PanelReview`.

## Verification environment

The example and tests can run offline once dependencies are installed. The reference run used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and python-docx 1.2.0. The [workflow](.github/workflows/reference.yml) defines additional checks on clean Python environments.

## Distribution

[Release procedure](SECURITY.md) · [MIT licence for the included public code](LICENSE)
