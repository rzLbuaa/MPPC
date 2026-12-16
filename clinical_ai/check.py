"""Disposable offline checks. No study data, external services or persisted outputs."""
from datetime import datetime, timedelta, timezone
from dataclasses import replace

import numpy as np

from .evidence import Access, Evidence, EvidenceGraph, Grant, Policy, Shard
from .federation import Version
from .observations import Finding, State, View
from .ranker import Labelled, Ranker, TrainingBatch
from .review import Review, Role
from .variants import Variant, counterfactual, make_pair
from .workflow import Prediction, evaluate_inputs, fit_round, retrieved_fact, source_check


def check() -> None:
    """Exercise training, local averaging, delivery, citations, review and revocation."""
    release = Version("model", "index", "policy")
    access = Access("sandbox", "reader", "test")
    fact = Finding("key", "part", State.PRESENT, span=(0, 1))
    opposite = replace(fact, state=State.ABSENT)
    query, contrast = View((fact,)), View((opposite,))
    original = Variant("symbol", query)
    changed = counterfactual(original, opposite, action="reverse", approved=True)
    pair = make_pair(original, changed, query, contrast, "token",
                     authorised=True, reachable=True)
    train = TrainingBatch(Labelled(pair.original_a, np.ones(1), np.zeros(1)), pairs=pair)
    nodes = ("left", "right")
    ranker = fit_round(Ranker(), release, {n: train for n in nodes},
                       {n: 1 for n in nodes}, epochs=1)
    expiry = datetime.now(timezone.utc) + timedelta(minutes=5)
    shards, rules = [], []
    for node, view in zip(nodes, (query, contrast), strict=True):
        e = Evidence(node, "edition", "local", "object", "token", view)
        shards.append(Shard(release, [e]))
        rules.append(Grant(access, release, node, e.revision, expiry,
                           match=True, fields=frozenset({"key"}), locations=True))
    policy = Policy(release, rules)
    graph = EvidenceGraph(release, shards)
    # A permissive cutoff on symbols exercises both paths. It has no clinical meaning.
    fragments = graph.retrieve(query, "token", access, policy, ranker, threshold=0.)
    if len(fragments) != len(nodes):
        raise RuntimeError("Incomplete self-check retrieval")

    def symbolic(req):
        return Prediction(frozenset({"symbol"}), frozenset(f.handle for f in req.evidence))

    output = evaluate_inputs("symbol", query, "token", graph, access, policy, ranker,
                             symbolic, threshold=0.)
    if any(bool(out.prediction.citations) != (key in ("C2", "C3"))
           for key, out in output.items()):
        raise RuntimeError("Unexpected condition mapping")
    verify_source = source_check(fragments, access, policy)
    review = Review(verify_source)
    for actor in ("one", "two", "three"):
        review.observe(actor, {"symbol"})
    review.lock()
    item = retrieved_fact(fragments[0], "key", Role.INSUFFICIENT, "unknown",
                          "check", access=access, policy=policy)
    claim, = review.guide([item])
    review.verify(claim.claim_id, "one", correct=True)
    review.decide(system=output["C3"].prediction.labels, before={"symbol"},
                  after={"symbol"}, physician="separate")
    policy.revoke(access, fragments[0].handle)
    if verify_source(item.source):
        raise RuntimeError("Revoked fragment still available")
