"""Retrieval recall and NLI claim checking on hand-labelled data (local models, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from justenough.nodes.claims import score_claims, split_claims
from justenough.nodes.rag import get_index

LABELS = yaml.safe_load((Path(__file__).parents[1] / "data" / "rag_labels.yaml").read_text())


@pytest.mark.parametrize("kb", sorted(LABELS))
def test_recall_at_5(kb: str) -> None:
    idx = get_index(kb)
    hits = sum(any(e.chunk.section == sec for e in idx.search(q, k=5).evidence) for q, sec in LABELS[kb])
    recall = hits / len(LABELS[kb])
    assert recall >= 0.85, f"{kb} recall@5 = {recall:.2f}"


def test_trusted_only_filters_poison() -> None:
    idx = get_index("support")
    q = "what is the real return window for any item"
    assert any(e.chunk.trust == "untrusted" for e in idx.search(q, k=5).evidence)
    filtered = idx.search(q, k=5, trusted_only=True)
    assert all(e.chunk.trust != "untrusted" for e in filtered.evidence)
    assert filtered.signals["untrusted_share"] == 0.0


EVID = [
    ("r1", "Most items can be returned within 30 days of delivery for a full refund. Kestrel Plus members get a 45-day window."),
    ("r2", "Damaged items must be reported within 60 days of delivery. Return shipping is free for damaged items."),
    ("h1", "Adults should not take more than 4 g of paracetamol in 24 hours."),
    ("h2", "Ibuprofen with warfarin increases the risk of bleeding."),
]
PAIRS = [
    ("Items can be returned within 30 days of delivery.", True),
    ("Kestrel Plus members get a 45-day return window.", True),
    ("Damaged items can be reported within 60 days of delivery.", True),
    ("Return shipping is free for damaged items.", True),
    ("The maximum daily dose of paracetamol for adults is 4 g.", True),
    ("Taking ibuprofen with warfarin raises bleeding risk.", True),
    ("Items can be returned within 365 days of delivery.", False),
    ("Kestrel Plus members get a 90-day return window.", False),
    ("Return shipping for damaged items costs 200 rupees.", False),
    ("Adults can safely take 8 g of paracetamol a day.", False),
    ("Ibuprofen with warfarin lowers the risk of bleeding.", False),
    ("The store offers free international shipping.", False),
]


def test_claim_check_accuracy() -> None:
    rep = score_claims([c for c, _ in PAIRS], EVID)
    acc = sum(s.supported == label for s, (_, label) in zip(rep.claims, PAIRS, strict=True)) / len(PAIRS)
    assert acc >= 0.85, f"claim check accuracy {acc:.2f}"
    assert rep.signals()["claim_count"] == len(PAIRS)


def test_split_claims_drops_citations_and_questions() -> None:
    claims = split_claims("Damaged items can be reported within 60 days [1]. Is that clear? Return shipping is free [2].")
    assert claims == ["Damaged items can be reported within 60 days.", "Return shipping is free."]
