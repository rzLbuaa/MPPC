# From clinical observations to a reviewed decision

The runnable [offline check](../clinical_ai/check.py) links training, retrieval, review and revocation with symbolic inputs. It uses a deterministic test callback in place of a diagnostic model.

## Correspondence with the manuscript

| Method | Included in this repository | Supplied by an authorised application |
| --- | --- | --- |
| Equation (1) and Supplementary Note 1 | Typed findings, local literal matching, status and relation encoding, unit ambiguity | Clinical vocabulary, context-aware annotation, unit ranges and validated measurement rules |
| Equations (2)–(4) | Local optimisation, six loss terms and counterfactual ordering | Training examples, evidence labels, expert approval and eligibility decisions |
| Equation (5) and Supplementary Note 3 | Local simulation of model updates, fixed-point rounding, external task interface | Private task scheduling, participant authentication, secure aggregation, MASCOT and network execution |
| Equations (6)–(8) | Source shards, scoped grants, projection, deterministic candidate selection and re-ranking | Trusted policy source, identity binding, protected candidate search and version publication |
| Evidence-first review | Locked reference, claim-guided verification and staged disclosure | Reviewer authentication, adjudication, secure UI, local text generation and validated extractor |
| Equation (9) and Supplementary Notes 4–7 | Matched-set counts, paired contrasts, feasible bounds and score metrics | Authorised predictions, reference labels or the separate aggregate tables |

## Representation and eligibility

A `View` represents one subject at one time. `Finding.key` identifies an observation slot within that view. Relative subject and time roles can be compared across examinations. Source identifiers stay outside the encoder. `annotate` accepts a local phrase vocabulary and structured findings. It uses longest literal matches and rejects unresolved duplicate keys. It cannot infer the scope of clinical negation or validate a clinical rule.

For a measurement without an explicit unit, `normalise` enumerates feasible conversions using caller-defined factors and bounds. It marks unique interpretations as inferred and retains multiple possibilities. `Measurement.consensus` returns an unknown judgement when interpretations disagree. Raw input strings stay local.

The 117-dimensional representation uses five state frequencies and 112 stable hashed features. Signed hashing can collide. Features are accumulated in canonical key order. The relation vector uses ten compatibility measures, a five-by-five assertion comparison and fifteen hashed hypothesis coordinates. These coordinates and the detailed [network wiring](ranking.md) are reconstruction choices. Hashing is a numerical feature transform and does not anonymise records.

## Project before scoring

Each `Shard` stores original evidence for one pinned model, index and policy release. A hypothesis indexes candidate fragments. An examination has one owning shard. The owner resolves multiple source versions before constructing the shard. For internal support counts, the code merges consistent criteria only within a single subject and examination. Distinct fragments cannot inflate the count for that examination.

A `Grant` binds institution, recipient, purpose, release, fragment handle, revision and expiry. Matching and field disclosure are separate. Projection drops unapproved findings and strips measurements, relations and locations unless explicitly permitted. It never includes raw measurement strings. An eligible item with no visible documented findings cannot be returned.

The public simulation computes cosine similarity on **projected** representations. Candidates require a shared documented finding and compatible subject, time and anatomy on common keys. Explicit contradictions can remain as counterevidence. The best five candidates are re-ranked by the local model. The caller supplies the release threshold. Ties are broken by opaque handle. Up to two fragments are returned. Permission changes during scoring invalidate the operation. Host applications must revalidate a fragment before reuse.

These choices allow tests of invariance to hidden fields without a private index. The implementation cannot establish the security or recall of a protected deployment. `Policy` trusts the host. Its grant objects, version labels, fragment objects and callbacks must not be accepted from untrusted clients.

## Generator and paired design

`workflow.evaluate_inputs` takes the description, structured view, hypothesis, graph, access context, policy, scorer and a local callback. The callback receives a `Request` and returns a `Prediction` or an explicit abstention. Conditions C0 and C2 use the original description. C1 and C3 use the template. Only C2 and C3 receive evidence. For this reference, the same normalised query supplies evidence to both assisted conditions. No reference label is passed to the callback.

Citations must belong to the supplied request. Timeout or abstention triggers up to five retries. Failure leaves `manual_required` true. The host supplies any subsequent clinical decision independently. Citations establish provenance only. A reviewer still has to assess factual support and applicability.

`retrieved_fact` requires access to the cited span. `source_check` rechecks retrieved references against the live policy. A host that also evaluates current findings must provide its own authoriser for those sources. [Review](review.md) describes when the reference diagnosis is locked and full conclusions can be joined.

## Reproducibility boundary

The [selected aggregate analyses](supplement.md) can be run from a compatible, separately obtained supplement. The [plot functions](plotting.md) draw new figures from supplied arrays. The repository contains no source datasets, figure values or pre-rendered panels. The learned ranking model, source graph and deployment observations used in the study cannot be recovered from summary tables.
