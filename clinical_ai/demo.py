"""Inspectable synthetic example. No external inputs, model files or services."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from .evidence import Access, Evidence, EvidenceGraph, Grant, Policy, Shard
from .federation import RestrictedTask, Version, execute_restricted
from .observations import Finding, State, View, normalise
from .panel import PanelReview
from .ranker import Labelled, Ranker, TrainingBatch
from .review import Role
from .variants import Variant, counterfactual, make_pair
from .workflow import Prediction, evaluate_inputs, fit_round, retrieved_fact, source_check


def _train(version, nodes):
    batches = {}
    for i, node in enumerate(nodes):
        # A different synthetic observation context for every local update.
        positive = Finding("marker", "region", State.PRESENT)
        opposite = replace(positive, state=State.ABSENT)
        context = Finding(f"context-{i}", "region", State.SUSPECTED)
        a, b = View((positive, context)), View((opposite, context))
        original = Variant(node, a)
        changed = counterfactual(original, opposite, action="reverse", approved=True)
        pair = make_pair(original, changed, a, b, "topic", authorised=True, reachable=True)
        batches[node] = TrainingBatch(
            Labelled(pair.original_a, np.ones(1), np.zeros(1)), pairs=pair)
    return fit_round(Ranker(seed=7), version, batches, {n: 1 for n in nodes},
                     seed=7, epochs=1)


def run() -> dict:
    """Build a trace exclusively from disposable symbols and explicit test decisions."""
    version = Version("example-model", "example-index", "example-policy")
    access = Access("site-Q", "viewer", "demonstration")
    nodes = ("S1", "S2", "S3", "S4", "S5")
    model = _train(version, nodes)
    now = datetime(2000, 1, 1, tzinfo=timezone.utc)
    query = View((Finding("marker", "region", State.PRESENT),
                  Finding("second_view", "region", State.LIMITED),
                  Finding("flow", "region", State.MISSING)))
    # These are original toy records, separate from the training variants.
    toy = normalise("local-string", "dimension", 2, None, {"u": 1, "v": 10}, (1, 3))
    grants = [
        Grant(access, version, n, "r1", now + timedelta(hours=-1 if n == "S5" else 1),
              match=n != "S4", fields=frozenset() if n == "S3" else frozenset({"marker"}),
              locations=True)
        for n in nodes
    ]
    policy = Policy(version, grants, clock=lambda: now)

    def index(hidden):
        shards = []
        for node in nodes:
            state = State.ABSENT if node == "S2" else State.PRESENT
            public = Finding("marker", "region", state, measurement=toy, span=(0, 6))
            other = Finding("local_only", "region", hidden)
            record = Evidence(node, "r1", "exam-" + node, "subject-" + node,
                              "topic", View((public, other)))
            shards.append(Shard(version, [record]))
        return EvidenceGraph(version, shards)

    _, current = policy.snapshot(access, version)
    graph = index(State.PRESENT)
    settings = {"candidate_limit": 20, "threshold": 0.0}  # Toy cutoff to show both roles.

    def retrieve(g):
        return g.retrieve(query, "topic", access, policy, model, **settings)

    fragments = retrieve(graph)
    unchanged = fragments == retrieve(index(State.ABSENT))
    if (not unchanged or {f.handle for f in fragments} != {"S1", "S2"}
            or any([x.key for x in f.visible.findings] != ["marker"]
                   or f.visible.findings[0].measurement is not None for f in fragments)):
        raise RuntimeError("Unexpected disclosure in the synthetic fixture")

    conditions = []

    def symbolic(request):
        # This callback only demonstrates routing and citations. It cannot diagnose.
        cited = sorted(f.handle for f in request.evidence)
        conditions.append({"input": "Template" if request.template else "Free text",
                           "citations": cited})
        return Prediction({"X"}, set(cited))

    outcomes = evaluate_inputs("marker present, second view limited", query, "topic", graph,
                               access, policy, model, symbolic, retries=0, **settings)
    cases = dict(zip(outcomes, conditions, strict=True))
    allowed = source_check(fragments, access, policy)
    panel = PanelReview(allowed)
    panel.observe("first", {"X"})
    # The example supplies the role labels explicitly, independently of learned scores.
    facts = []
    for fragment in sorted(fragments, key=lambda x: x.handle):
        state = fragment.visible.documented()["marker"].state
        role = Role.SUPPORT if state == State.PRESENT else Role.COUNTER
        facts.append(retrieved_fact(fragment, "marker", role, "illustrative", "check-marker",
                                    access=access, policy=policy))
    claims = panel.guide(facts)
    for claim in claims:
        panel.verify(claim.claim_id, "first", correct=True)
    panel.reveal(system=outcomes["C3"].prediction.labels, before={"X"}, after={"X"},
                 physician="separate")
    panel.check("second", {"X", "Y"})
    panel.check("third", {"X", "Y"})
    signed = panel.sign("third", {"X", "Y"}, adjudicated=True)
    policy.revoke(access, facts[0].source.fragment_id)
    denied = not allowed(facts[0].source)
    remaining = sorted(f.handle for f in retrieve(graph))
    if not denied or remaining != ["S2"]:
        raise RuntimeError("Revocation failed in the synthetic fixture")
    task = RestrictedTask("example", version, "demonstration", "viewer",
                          (("example", "opaque"),), "demo")
    try:
        execute_restricted(task)
    except PermissionError:
        blocked = True
    else:
        raise RuntimeError("Unconfigured restricted task was accepted")

    # The static case labels below describe this fixture, never live site policy.
    return {
        "mode": "Synthetic symbols / local plaintext / no clinical inference",
        "training": {"simulated_sites": len(nodes), "epochs": 1, "seed": 7},
        "query": {item.key: item.state.value for item in query.findings},
        "unit_source_before_projection": toy.source.value,
        "selection": {"candidate_limit": settings["candidate_limit"],
                      "delivered": len(fragments),
                      "fields": sorted(fragments[0].visible.documented()),
                      "hidden_edit_unchanged": unchanged,
                      "match_only": [g.handle for g in grants if g.handle in current and not g.fields],
                      "no_match": [g.handle for g in grants if not g.match],
                      "expired": [g.handle for g in grants if g.expires <= now]},
        "conditions": cases,
        "claims": [{"source": f.source.fragment_id, "state": f.assertion,
                    "role": f.role.value} for f in facts],
        "review": {"initial": sorted(signed.initial), "checked": len(signed.judgements),
                   "system": sorted(signed.proposals.system), "reviewers": 1 + len(signed.checks),
                   "signed": sorted(signed.reference)},
        "after_revocation": {"cached_source_denied": denied, "fresh_citations": remaining},
        "private_adapter_absent_and_blocked": blocked,
    }


def text_report(trace: dict) -> str:
    lines = [trace["mode"], f"Simulated sites: {trace['training']['simulated_sites']}",
             "Released fields: " + ", ".join(trace["selection"]["fields"])]
    for key, row in trace["conditions"].items():
        lines.append(f"{key}  {row['input']:<10}  {', '.join(row['citations']) or 'no citations'}")
    r = trace["review"]
    lines.extend([f"Review: initial {r['initial']}, checked {r['checked']}, signed {r['signed']}",
                  f"Hidden edit left results unchanged: {trace['selection']['hidden_edit_unchanged']}",
                  f"After revocation: {trace['after_revocation']['fresh_citations']}",
                  f"Private execution blocked: {trace['private_adapter_absent_and_blocked']}"])
    return "\n".join(lines)
