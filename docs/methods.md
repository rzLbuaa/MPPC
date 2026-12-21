# From clinical observations to a reviewed decision

Run `python -m clinical_ai demo` for a synthetic example of the current review procedure. The `check` command exercises both the current panel procedure and the earlier review API.

## Correspondence with the manuscript

| Method | Included in this repository | Supplied by an authorised application |
| --- | --- | --- |
| Observations and relations, Eq. (1) | Typed findings, local literal matching, status and relation encoding, unit ambiguity | Clinical vocabulary, validated annotations and measurement rules |
| Relevance learning, Eqs. (2)–(3) | Local optimisation, auxiliary objectives and counterfactual supervision | Real training examples, supervision and expert approval |
| Model update, Eq. (4) | Plaintext weighted averaging in one process and a separate task interface | Protected execution, authenticated scheduling and private task routing |
| Evidence selection, Eq. (5) | Source shards, scoped permissions, projection, local shortlist and reranking | Identity binding, protected candidate search and index publication |
| Review and signed report, Fig. 1c | Independent initial record, item judgements, reveal and explicit sign-off | Reviewer authentication, adjudication, secure user interface and language generation |
| Diagnostic outcomes, Figs. 2–3 | [Patient-level metrics](participant.md), stratified hospital resampling and paired analysis | Aligned final decisions, hospital stratum and signed reference |
| Retrieval experiments, Figs. 4–5 | [Query and request summaries](retrieval_eval.md) | Aligned candidate ranks, authorisation and applicability judgements |

## Representation and eligibility

A `View` represents one subject at one time. `Finding.key` identifies an observation slot within that view. Relative subject and time roles can be compared across examinations. Source identifiers stay outside the encoder. `annotate` accepts a local phrase vocabulary and structured findings. It uses longest literal matches and rejects unresolved duplicate keys. It cannot infer the scope of clinical negation or validate a clinical rule.

For a measurement without an explicit unit, `normalise` enumerates feasible conversions using caller-defined factors and bounds. It marks unique interpretations as inferred and retains multiple possibilities. `Measurement.consensus` returns an unknown judgement when interpretations disagree. Raw input strings stay local.

The 117-dimensional representation uses five state frequencies and 112 stable hashed features. Signed hashing can collide. Features are accumulated in canonical key order. The relation vector uses ten compatibility measures, a five-by-five assertion comparison and fifteen hashed hypothesis coordinates. These coordinates and the detailed [network wiring](ranking.md) are reconstruction choices. Hashing is a numerical feature transform and does not anonymise records.

## Project before scoring

Each `Shard` stores original evidence for one pinned model, index and policy release. A hypothesis indexes candidate fragments. An examination has one owning shard. The owner resolves multiple source versions before constructing the shard. For internal support counts, the code merges consistent criteria only within a single subject and examination. Distinct fragments cannot inflate the count for that examination.

A `Grant` binds institution, recipient, purpose, release, fragment handle, revision and expiry. Matching and field disclosure are separate. Projection drops unapproved findings and strips measurements, relations and locations unless explicitly permitted. It never includes raw measurement strings. An eligible item with no visible documented findings cannot be returned.

The public simulation computes cosine similarity on **projected** representations. Candidates require a shared documented finding and compatible subject, time and anatomy on common keys. Explicit contradictions can remain as counterevidence. The local model reranks a configurable shortlist. The original five-candidate default is preserved for compatibility. The demo sets `candidate_limit=20` to illustrate the selection experiment. The separate top-five retrieval endpoint measures rank on an evaluation set. It does not control the number of fragments a clinician receives. The caller supplies the release threshold. Ties are broken by opaque handle. Up to two fragments are returned. Permission changes during scoring invalidate the operation. Host applications must revalidate a fragment before reuse.

These choices allow tests of invariance to hidden fields without a private index. The implementation cannot establish the security or recall of a protected deployment. `Policy` trusts the host. Its grant objects, version labels, fragment objects and callbacks must not be accepted from untrusted clients.

## Generator and paired design

`workflow.evaluate_inputs` takes the description, structured view, hypothesis, graph, access context, policy, scorer and a local callback. The callback receives a `Request` and returns a `Prediction` or an explicit abstention. Conditions C0 and C2 use the original description. C1 and C3 use the template. Only C2 and C3 receive evidence. For this reference, the same normalised query supplies evidence to both assisted conditions. No reference label is passed to the callback.

Citations must belong to the supplied request. Timeout or abstention triggers up to five retries. Failure leaves `manual_required` true. The host supplies any subsequent clinical decision independently. Citations establish provenance only. A reviewer still has to assess factual support and applicability.

`retrieved_fact` requires access to the cited span. `source_check` rechecks retrieved references against the live policy. A host that also evaluates current findings must provide its own authoriser for those sources. [Review](review.md) distinguishes the first independent assessment from the report signed after the panel has seen the proposals.

## Reproducibility boundary

The [DOCX verifier](aggregate_checks.md) checks selected numerical identities with a separately supplied manuscript. The [plot functions](plotting.md) draw figures from supplied arrays. The repository contains no source datasets or clinical figure values. The learned ranking model, source graph and deployment observations used in the study cannot be recovered from summary tables.

## Earlier interfaces

The `supplement` command only accepts the legacy v52 DOCX layout. Its label-weighted summaries, binned scores and [bounds](bounds.md) belong to a separate analysis. The current primary patient-level endpoint uses one observation per participant. The original `Review` class locks a consensus before disclosure. The current workflow uses `PanelReview` and a signed final reference.
