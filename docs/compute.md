# Federation and restricted computation

## Access to Motif and DeTensor

Use the [compute-core project](https://gitlab.distribute-compute.cn/detensor/compute-core) to request access to **Motif** and **DeTensor**. Both require separate authorisation beyond access to this repository. The public package includes neither component, MASCOT protocol code, credentials nor a configured client. Local tests run without these systems.

In the manuscript, Motif within DeTensor coordinates tasks, dependencies and result routing. MASCOT supplies authenticated preprocessing for selected arithmetic operations. An authorised deployment must supply its own protocol integration and execution environment.

## Local numerical reference

The public Python implementation of the model update in equation (5) and Supplementary Note 3 runs in a single process. Every submitted update is visible to that process. Use disposable tensors for this calculation. It provides no privacy protection or network transport.

```python
from clinical_ai.federation import NodeUpdate, Version, aggregate_local

def one_round(base, versions, local_states, weights):
    pinned = Version(*versions)  # model, index, policy
    updates = []
    for node, trained in local_states.items():
        delta = {key: trained[key] - base[key] for key in base}
        updates.append(NodeUpdate(node, pinned, weights[node], delta))
    return aggregate_local(base, pinned, updates)
```

The caller supplies a dictionary of parameter arrays and node states trained from the same base. The function checks declared versions, distinct node identifiers, parameter names, shapes, finite values and non-negative integer weights with a positive total. The caller is responsible for the expected participant list and the provenance of each update. The output is a fresh dictionary of floating-point arrays. Publishing a new model requires the corresponding index and permission versions.

For each coordinate, the local calculation rounds the scaled delta to the nearest integer, breaking ties to even. It uses scale 2¹⁶ and field modulus 2⁶¹ − 1. It multiplies by integer weights, sums in the field, decodes the centred integer, then divides in plaintext by the scale and the total weight. A conservative check rejects a weighted sum of absolute quantised values larger than half the field range, even when cancellation would be possible. Under this bound, rounding contributes at most half a quantisation unit per coordinate of the mean update. This bound excludes floating-point error in the final division and model addition.

## Private integration contract

`RestrictedTask`, `RestrictedReceipt` and `RestrictedAdapter` are local Python types defined in this repository. They make no assumptions about any vendor SDK. The task contains opaque references to inputs held elsewhere. Treat handles as confidential. Never put clinical text, parameters or access tokens into them.

1. In a private environment, bind participant identities, allowed inputs, computation nodes, versions, purpose, recipient, output scope and abort conditions to one approved operation.
2. Implement `permits(task)` against the current policy and authenticated caller. Implement `run(task)` using the approved private runtime. Check protocol authentication, request freshness and the binding between the task and output before creating a receipt.
3. Call `execute_restricted(task, adapter=private_adapter)`. The wrapper checks permission before and after execution, compares the returned task with the request and requires explicit confirmation of authentication. It returns only an opaque handle. The private service must check authorisation again when that handle is redeemed and invalidate revoked material.
4. Missing adapters and denied or mismatched requests fail closed. Adapter exceptions propagate. The wrapper never retries using local arithmetic.

The wrapper trusts the private adapter. A Boolean flag cannot establish protocol authentication on its own. The unit tests use test doubles solely to exercise control flow. They provide no evidence of end-to-end cryptographic protection, availability or clinical performance.
