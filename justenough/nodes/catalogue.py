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
    return {n.name: n for n in nodes}
