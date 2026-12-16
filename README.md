# Decentralized clinical decision support

**Research code for _Decentralized AI for privacy-preserving and traceable clinical decision support across 39 hospitals_**

[中文说明](README.zh-CN.md) · [Code availability](CODE_AVAILABILITY.md) · [Restricted components](docs/compute.md) · [Data handling](SECURITY.md)

This repository implements the paper’s methods for matching sparse observations to authorised evidence, tracing the returned claims and evaluating paired decisions across sites. It includes a runnable **local reference implementation**, an aggregate analysis library and optional plotting functions.

The reference was reconstructed from the manuscript and supplementary methods. The original hospital software, protected runtime, clinical records, trained parameters and experiment outputs are outside this release. The offline checks establish software behaviour only. This package is for methods research and has no clinical deployment interface.

> **Motif and DeTensor require prior access approval.** Request access to both through [DeTensor compute-core](https://gitlab.distribute-compute.cn/detensor/compute-core). Access to this repository does not grant access to either component. The local checks require neither. The restricted interface raises an error without an authorised adapter.

## Run the code

From the directory containing `pyproject.toml`, use Python 3.10 or later in an isolated environment.

```sh
python -m pip install ".[all]"
python -m clinical_ai check
python -m unittest discover -s tests -v
```

Use `python -m pip install .` for the NumPy and SciPy core alone. The `supplement` extra adds python-docx. The `plots` extra adds Matplotlib. Running the code requires no network connection, cloud credentials or model downloads after installation.

The self-check constructs disposable symbols in memory. It runs one local counterfactual training step, combines mock node updates, retrieves projected evidence, exercises the four input conditions, verifies a source-linked claim and checks revocation. It reports success without printing model outputs or writing a dataset.

## What is implemented

| Question | Code | Method |
| --- | --- | --- |
| How are incomplete observations represented? | [observations.py](clinical_ai/observations.py) | Assertion states, measurement ambiguity, clinical relations and order-invariant encoding |
| How are related inputs kept together? | [variants.py](clinical_ai/variants.py) | Grouped splitting, masking and approved counterfactual edits |
| How is relevance learnt? | [ranker.py](clinical_ai/ranker.py) | Shared encoder, relevance and evidence-role heads, six losses, Adam updates |
| What may a recipient see? | [evidence.py](clinical_ai/evidence.py) | Versioned source shards, projection before scoring, release thresholds and revocation |
| How are model updates combined? | [federation.py](clinical_ai/federation.py) | Local fixed-point reference and a separate interface for restricted jobs |
| When is a conclusion revealed? | [review.py](clinical_ai/review.py) | Locked independent assessments, evidence review, claim verification and final comparison |
| How are the conditions paired? | [workflow.py](clinical_ai/workflow.py) | Original or structured input, with or without retrieved evidence, local callback and manual fallback |
| How are endpoints computed? | [metrics.py](clinical_ai/metrics.py) and [bounds.py](clinical_ai/bounds.py) | Label-weighted exact matching, participant bounds, paired contrasts, discrimination and calibration |
| How are aggregate tables checked? | [supplement.py](clinical_ai/supplement.py) | Optional local reader for the English and Chinese v52 layouts |
| How are figures created? | [plots.py](clinical_ai/plots.py) | In-memory charts from caller-supplied arrays |

## Check a separately obtained supplement

The optional reader accepts a local, authorised copy of the v52 Word supplement. Keep that document outside the checkout. The environment variable below denotes its absolute path.

```sh
python -m clinical_ai supplement "$SUPPLEMENT_DOCX"
```

By default the command validates the layout and computes summaries without displaying numerical results. The explicit `--show-summary` flag sends aggregate JSON to standard output. Use that option only in a private session with appropriate permission. The included CI workflow never reads an external document.

The [table reader](docs/supplement.md) uses S15, S16, S19, S83, S86 and S88. It computes site-level comparisons, paired outcomes and binned scores. The two contribution groups use the printed group rates. A different table layout can be analysed through the [array API](docs/metrics.md).

## Interpret the scope

The study separates evidence relevance, diagnostic set agreement and the probability of an abnormal finding. The ranker scores the relevance of evidence. Diagnostic predictions must come from a separately supplied local generator. Statistical functions consume caller-supplied reference labels, predictions or aggregate counts.

The [implementation notes](docs/methods.md) distinguish manuscript specifications from choices made for this reconstruction. [Local ranker training](docs/ranking.md), [federation](docs/compute.md), [review](docs/review.md), [participant bounds](docs/bounds.md) and [plotting](docs/plotting.md) have separate API guides. The original system’s privacy properties and clinical performance cannot be established from this repository alone.
