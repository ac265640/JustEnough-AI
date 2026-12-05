"""Capability catalogue: builds every node and attaches measured priors.

``configs/catalogue.yaml`` holds p50 / p95 latency and mean cost per node,
written by ``python -m justenough.cli.priors`` from real runs on this
machine. The planner reads these priors; the online learner refines them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml

from justenough.core.config import REPO_ROOT
from justenough.core.types import NodeSpec
from justenough.nodes.base import Node
from justenough.nodes.cache import CacheNode, SemanticCache
from justenough.nodes.calc import CalcNode
from justenough.nodes.claims import ClaimCheckNode
from justenough.nodes.datetime_units import DateUnitsNode
from justenough.nodes.llm import LLMNode
from justenough.nodes.mock_db import MockDBNode
from justenough.nodes.rag import RagNode
from justenough.nodes.self_consistency import SelfConsistencyNode
from justenough.nodes.verifier import VerifierNode
from justenough.nodes.vlm import VLMNode
from justenough.providers.registry import ModelRouter

CATALOGUE_FILE = REPO_ROOT / "configs" / "catalogue.yaml"


def load_priors(path: Path = CATALOGUE_FILE) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open() as fh:
        return (yaml.safe_load(fh) or {}).get("nodes", {})


def with_priors(spec: NodeSpec, priors: dict[str, dict[str, Any]]) -> NodeSpec:
    p = priors.get(spec.name)
    if not p:
        return spec
    return dataclasses.replace(
        spec,
        latency_prior_ms=float(p.get("p50_ms", spec.latency_prior_ms)),
        latency_p95_prior_ms=float(p.get("p95_ms", spec.latency_p95_prior_ms)),
        cost_prior_usd=float(p.get("mean_cost_usd", spec.cost_prior_usd)),
    )


def build_catalogue(router: ModelRouter, cache: SemanticCache | None = None) -> dict[str, Node]:
    nodes: list[Node] = [
        CacheNode(cache or SemanticCache()),
        CalcNode(),
        DateUnitsNode(),
        MockDBNode(router),
        RagNode(),
        VLMNode(router),
        VerifierNode(router),
        ClaimCheckNode(router),
        SelfConsistencyNode(router, "M"),
    ]
    for role in ("S", "M", "L", "M_local"):
        if role in router.roles:
            nodes.append(LLMNode(router, role))
    priors = load_priors()
    for n in nodes:
        n.spec = with_priors(n.spec, priors)
    by_name = {n.name: n for n in nodes}
    derive_missing_priors(by_name)
    bound_p95_by_timeout(by_name, router)
    return by_name


def derive_missing_priors(nodes: dict[str, Node]) -> None:
    """Nodes without a measured prior borrow one from the model they call.

    ``sc_M`` samples the medium model sequentially and usually stops after 2
    samples (p50) and at most ``n_max`` = 5 (p95); its cost prior is per
    sample (the compiler multiplies by ``n_max``). ``vlm`` calls the medium
    model with an image, so it is priced and timed as one medium call until
    it is measured. Derived priors are replaced by measured ones as soon as
    ``make priors`` or the online learner records them.
    """
    m = nodes.get("llm_M")
    if m is None:
        return
    for name, k50, k95 in (("sc_M", 2.0, 5.0), ("vlm", 1.0, 1.0)):
        n = nodes.get(name)
        if n is not None and n.spec.latency_prior_ms == 0.0 and n.spec.cost_prior_usd == 0.0:
            n.spec = dataclasses.replace(
                n.spec, latency_prior_ms=k50 * m.spec.latency_prior_ms,
                latency_p95_prior_ms=max(k95 * m.spec.latency_prior_ms, m.spec.latency_p95_prior_ms),
                cost_prior_usd=m.spec.cost_prior_usd,
            )


ROLE_NODE = {"S": "llm_S", "M": "llm_M", "L": "llm_L", "M_local": "llm_M_local", "verifier": "verifier"}


def bound_p95_by_timeout(nodes: dict[str, Node], router: ModelRouter) -> None:
    """A role's tail latency cannot exceed its timeout plus its first fallback's median.

    The measured p95 of a cloud model can include rare multi-second stalls
    that the runtime never waits for: the role times out and fails over. The
    planner's p95 estimate should reflect what the runtime actually does.
    """
    for role, node_name in ROLE_NODE.items():
        cfg = router.roles.get(role)
        node = nodes.get(node_name)
        if cfg is None or node is None or not cfg.timeout_s:
            continue
        fb = next((nodes[ROLE_NODE[f]] for f in cfg.fallbacks if ROLE_NODE.get(f) in nodes), None)
        bound = cfg.timeout_s * 1000.0 + (fb.spec.latency_prior_ms if fb else 0.0)
        if node.spec.latency_p95_prior_ms > bound:
            node.spec = dataclasses.replace(node.spec, latency_p95_prior_ms=bound)
