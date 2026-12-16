# Local ranking and counterfactual training

The methods in equations (1)–(4), (7) and (8) and Supplementary Notes 1 and 2 motivate this implementation. All features, labels and policy decisions come from the caller. The package contains no patient records, trained parameters, study outputs or saved examples. The model starts with random weights. Its scores concern evidence relevance and roles, not disease probability.

## Published specification and reconstruction choices

| Aspect | Manuscript specification | Public implementation |
| --- | --- | --- |
| Shared encoder | 117 inputs, 12 coordinates, tanh | A permutation-invariant feature map feeds a single shared affine layer and tanh. |
| Re-ranking | 24 hidden units and 3,917 total parameters | Query, evidence, absolute difference and elementwise product supply 48 coordinates. A further 50 represent relations and the hypothesis. A 24-unit tanh layer feeds two relevance logits and three role logits. |
| Local optimisation | Adam, 12 epochs, learning rate 0.006, batch size 32 | Seeded minibatch shuffling, with new Adam moments for each call to `fit`. |
| Loss | Six objectives, group weights 1, 0.31 and 0.15, margin 0.24 | Relevance cross-entropy has weight 1. Four auxiliary objectives each receive a quarter of 0.31. The counterfactual objective receives 0.15. Omitted views contribute zero. |

The precise hashed features, connections, output heads and allocation within the auxiliary group are design choices for this reconstruction. Their dimensions alone cannot recover an original model. The auxiliary objectives cover role cross-entropy, paraphrase agreement between query encodings, supervised masking and supervised field projection. Masking and projection each average the relevance and role cross-entropies using revised labels for the information still visible.

## Source grouping and admissible views

1. Assign a stable, opaque key locally to each source case, including all examinations and derivatives that must remain together. Create `Variant(source, view)` for each original examination. A `View` covers one subject at one examination. Do not place identifiers inside features.
2. Call `split_by_source(variants, development=dev_count, test=test_count, seed=seed)` from `clinical_ai.variants`. Counts refer to **sources**. The returned dictionary has `train`, `development` and `test` tuples. Freeze the source split before fitting vocabularies, deriving views or tuning cutoffs. Adding distinct sources can change a new split.
3. Generate variants within their assigned partition. `mask(original, keys)` sets selected states to undocumented, removes their values and spans and prunes incident edges. Independently check that a paraphrase preserves facts before tagging it as `Variant(original.source, paraphrased_view, "paraphrase")`. Exclude all derivatives from evidence indexes and support counts.
4. Check each proposed intervention against local rules or expert review. Supply that decision to `counterfactual`. Missing approval, cross-subject edits, a different examination and unchanged query encodings for a requested reversal are rejected. Authorise both candidates for both queries and verify both are reachable before constructing a pair. Exclude failed pairs from paired supervision. Keep their exclusion reasons separate from ordinary relevance labels.

## Local API

The following function accepts arrays from a private feature pipeline. Each query and evidence matrix has shape `(N, 117)`. The relation matrix has shape `(N, 50)`. Each target is a vector of length `N`. Relevance is binary. Role classes are support (0), counterevidence (1) and insufficient information (2). Rebuild both evidence features and relation features **after** applying the relevant field projection.

```python
from clinical_ai.ranker import Inputs, Labelled, Ranker, TrainingBatch

def train_local(q, z, features, relevant, role, *, paraphrase=None,
                masked=None, projected=None, pairs=None, pair_weight=0.15):
    base = Labelled(Inputs(q, z, features), relevant, role)
    batch = TrainingBatch(base, paraphrase=paraphrase, masked=masked,
                          projected=projected, pairs=pairs)
    return Ranker(seed=0).fit(batch, seed=0, pair_weight=pair_weight)
```

The optional paraphrase uses `Inputs`. The masked and projected views each require their own `Labelled` values. All enabled views and pairs must align row by row. For a paired update, select the same eligible rows from every view. Other rows can enter an unpaired update. To test removal of pair supervision, fit from the same initial parameters and row order with `pair_weight=0`. Keep every other objective and the held-out examples fixed.

## One eligible pair

```python
from clinical_ai.variants import counterfactual, make_pair

def prepare_pair(original, replacement, action, a, b, hypothesis, *,
                 approved, authorised, reachable):
    changed = counterfactual(original, replacement, action=action, approved=approved)
    return make_pair(original, changed, a, b, hypothesis,
                     authorised=authorised, reachable=reachable)
```

Here `original` is a source-linked variant, `replacement` a finding and `a` and `b` two authorised candidate views. The flags record upstream decisions. They cannot authenticate a request or verify clinical validity. A candidate pair begins with A preferred to B. The action `reverse` imposes the opposite margin after modification. The action `retain` keeps the original margin. The action `reduce` penalises the absolute difference in the modified scores, a tie target chosen for this implementation.

The helper returns a one-row `Counterfactual`. For multiple rows, stack the corresponding query, evidence and relation arrays along axis zero in each of the four views and construct `Counterfactual(original_a, original_b, modified_a, modified_b, actions)`. Use only rows that passed all eligibility checks.

Call `model.predict(q, z, features)` for relevance and role probabilities. `state_dict()` returns parameter copies for local numerical comparisons, and `load_state_dict(mapping)` validates and replaces a complete state. See [federation and restricted computation](compute.md) for the separation between local tests and authorised distributed execution.
