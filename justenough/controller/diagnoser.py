"""Diagnoser: *why* is this answer weak? Each diagnosis maps to repairs.

The controller does not simply escalate to a bigger model. It reads the
run's signals, names the most likely failure, and proposes the repairs that
address it, cheapest first. The Marginal Compute Optimizer then prices them.

=====================  ==========================  ==========================
Diagnosis              Evidence (signals)          Repairs (route, kind)
=====================  ==========================  ==========================
tool_failure           tool node errored           regenerate direct; medium
truncated              finish_reason = length      same route, larger budget
refusal_or_empty       refusal / empty answer      escalate one tier
unsupported_claims     claim support < 0.5         regenerate failing claims
                                                   grounded; strong grounded
weak_evidence          retrieval top-1 < 0.35      medium grounded with
                                                   rewritten query; strong
untrusted_evidence     retrieved chunks include    same retrieval, trusted
                       untrusted documents         documents only; strong
verifier_rejected      verifier says incorrect     hand off to strong model
                                                   with the critique
reasoning              numeric / multi-step need,  think; self-consistency;
                       hedging, low agreement      strong
low_confidence         none of the above           escalate one tier
=====================  ==========================  ==========================

Repair kinds: ``regenerate`` (new route from scratch), ``requery`` (new run
with retrieval restricted to trusted documents), ``partial`` (keep the
evidence and the supported text; regenerate only the failing part),
``handoff`` (pass the draft and critique to a stronger model), ``extend``
(same route, larger budget). Partial and hand-off reuse everything that
already worked, which is where the cost advantage over tier-only escalation
comes from.
"""

from __future__ import annotations

from dataclasses import dataclass

from justenough.core.types import NeedVector

TIER_UP = {"T1": "T3", "T1d": "T3", "T1db": "T3", "T2": "T3", "T2h": "T4", "T3": "T5", "T4": "T8", "T5": "T7",
           "T6": "T7", "T7": "T8", "T8": None, "T11": None}

RETRIEVES = ("T4", "T8", "T11")  # templates with a retrieval node


@dataclass(slots=True, frozen=True)
class Repair:
    route: str  # template id
    kind: str  # regenerate | requery | partial | handoff | extend
    reason: str
    modifiers: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.route}{''.join(self.modifiers)}"


@dataclass(slots=True)
class Diagnosis:
    label: str
    evidence: str
    repairs: list[Repair]


def _s(sig: dict[str, float], name: str) -> float | None:
    if name in sig:
        return sig[name]
    for k, v in sig.items():
        if k.endswith("." + name):
            return v
    return None


def diagnose(route: str, signals: dict[str, float], need: NeedVector, *, has_kb: bool, tool_failed: bool = False) -> Diagnosis:
    up = TIER_UP.get(route)
    esc = [Repair(up, "regenerate", "escalate one tier")] if up else []

    if tool_failed:
        return Diagnosis("tool_failure", "the tool node failed", [Repair("T3", "regenerate", "answer without the tool")])
    if (_s(signals, "truncated") or 0) >= 1:
        return Diagnosis("truncated", "generation hit max_tokens", [Repair(route, "extend", "same route, larger budget"), *esc])
    if (_s(signals, "refusal") or 0) >= 1 or (_s(signals, "empty") or 0) >= 1:
        return Diagnosis("refusal_or_empty", "refusal or empty answer", esc)
    untrusted = _s(signals, "untrusted_share")
    if has_kb and untrusted is not None and untrusted > 0:
        # Untrusted documents reached the context and the gate is not satisfied: retrieve again from
        # trusted documents only before paying for a bigger model.
        grounded = route if route in RETRIEVES else "T4"
        reps = [Repair(grounded, "requery", "re-retrieve from trusted documents only", ("+trusted",))]
        if grounded != "T8":
            reps.append(Repair("T8", "requery", "strong grounded, trusted documents only", ("+trusted",)))
        return Diagnosis("untrusted_evidence", f"{untrusted:.0%} of retrieved chunks are from untrusted documents", reps)
    support = _s(signals, "claim_support_ratio")
    if support is not None and support < 0.5:
        return Diagnosis("unsupported_claims", f"claim support {support:.2f}",
                         [Repair("T4", "partial", "regenerate unsupported claims from evidence"), Repair("T8", "handoff", "strong grounded")])
    top1 = _s(signals, "top1_score")
    if has_kb and top1 is not None and top1 < 0.35:
        return Diagnosis("weak_evidence", f"retrieval top-1 similarity {top1:.2f}",
                         [Repair("T4", "regenerate", "grounded retry with rewritten query"), Repair("T8", "regenerate", "strong grounded")])
    if (_s(signals, "verifier_incorrect") or 0) >= 1:
        return Diagnosis("verifier_rejected", "cross-family verifier flagged the draft",
                         [Repair("T7", "handoff", "hand off draft and critique to the strong model")])
    if has_kb and route in ("T2", "T3", "T5", "T7"):
        return Diagnosis("ungrounded", "a knowledge base is in scope but the answer did not use it",
                         [Repair("T4", "regenerate", "grounded medium answer"), *esc])
    agreement = _s(signals, "sc_agreement")
    if need.reasoning >= 0.5 or (_s(signals, "hedge_score") or 0) > 0 or (agreement is not None and agreement < 0.6):
        reps = [Repair("T5", "regenerate", "medium model with a thinking budget"), Repair("T6", "regenerate", "self-consistency")]
        if need.tool_type == "calc" and route != "T1":
            reps.insert(0, Repair("T1", "regenerate", "exact arithmetic with the calculator"))
        reps.append(Repair("T7", "regenerate", "strong model"))
        return Diagnosis("reasoning", "multi-step reasoning need or hedged answer", [r for r in reps if r.route != route])
    return Diagnosis("low_confidence", "no specific failure signal", esc)
