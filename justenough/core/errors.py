"""Typed errors. Callers branch on type, never on message text."""

from __future__ import annotations


class JustEnoughError(Exception):
    """Base class for all engine errors."""


class ConfigError(JustEnoughError):
    pass


class ProviderError(JustEnoughError):
    """A provider call failed. ``transient`` marks errors worth one retry."""

    def __init__(self, provider: str, message: str, *, transient: bool = False, status: int | None = None) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.transient = transient
        self.status = status


class ProviderTimeout(ProviderError):
    def __init__(self, provider: str, timeout_s: float) -> None:
        super().__init__(provider, f"timed out after {timeout_s:.1f}s", transient=True)


class ProviderUnavailable(ProviderError):
    """Provider is unreachable, unauthenticated, or its circuit is open."""


class BudgetExceeded(JustEnoughError):
    pass


class PolicyViolation(JustEnoughError):
    """A plan would break a hard constraint of the Inference Policy."""
