"""BudgetGuard for controlling paid LLM API usage in RAG Lab experiments.

Reads PAID_LLM_BUDGET_USD and PAID_LLM_MAX_CALLS from environment / .env and blocks
any further calls once either threshold would be exceeded.
Note: In Stage 1 (retrieval-only), paid LLM calls are not made (0 USD, 0 calls).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import dotenv_values


class BudgetExceededError(RuntimeError):
    """Raised when a paid LLM call would exceed PAID_LLM_BUDGET_USD or PAID_LLM_MAX_CALLS."""


def _load_env_budget_defaults(env_path: str | Path | None = None) -> tuple[float, int]:
    """Loads PAID_LLM_BUDGET_USD and PAID_LLM_MAX_CALLS from .env or os.environ."""
    env_map: dict[str, str | None] = {}
    if env_path is not None and Path(env_path).exists():
        env_map.update(dotenv_values(Path(env_path)))
    else:
        root_env = Path(__file__).resolve().parent.parent.parent / ".env"
        backend_env = Path(__file__).resolve().parent.parent.parent / "backend" / ".env"
        if root_env.exists():
            env_map.update(dotenv_values(root_env))
        if backend_env.exists():
            env_map.update(dotenv_values(backend_env))

    raw_budget = os.environ.get("PAID_LLM_BUDGET_USD") or env_map.get("PAID_LLM_BUDGET_USD") or "0.0"
    raw_calls = os.environ.get("PAID_LLM_MAX_CALLS") or env_map.get("PAID_LLM_MAX_CALLS") or "0"
    try:
        max_budget_usd = float(str(raw_budget).strip())
    except ValueError:
        max_budget_usd = 0.0
    try:
        max_calls = int(float(str(raw_calls).strip()))
    except ValueError:
        max_calls = 0
    return max_budget_usd, max_calls


@dataclass
class BudgetGuard:
    """Tracks and enforces paid LLM call count and USD cost limits."""

    max_budget_usd: float = 0.0
    max_calls: int = 0
    used_budget_usd: float = 0.0
    used_calls: int = 0
    history: list[dict[str, float | int | str]] = field(default_factory=list)

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> BudgetGuard:
        """Creates a BudgetGuard instance configured from .env or environment variables."""
        budget_usd, max_calls = _load_env_budget_defaults(env_path=env_path)
        return cls(max_budget_usd=budget_usd, max_calls=max_calls)

    def check_can_call(self, estimated_cost_usd: float = 0.0, calls: int = 1) -> None:
        """Verifies whether making `calls` with `estimated_cost_usd` stays within limits."""
        if calls < 0 or estimated_cost_usd < 0.0:
            raise ValueError("calls and estimated_cost_usd must be non-negative.")
        if self.used_calls + calls > self.max_calls:
            raise BudgetExceededError(
                f"Paid LLM call limit exceeded: used={self.used_calls}, requested={calls}, max_calls={self.max_calls}"
            )
        if self.used_budget_usd + estimated_cost_usd > self.max_budget_usd + 1e-12:
            raise BudgetExceededError(
                f"Paid LLM budget exceeded: used=${self.used_budget_usd:.6f}, "
                f"requested=${estimated_cost_usd:.6f}, max_budget=${self.max_budget_usd:.6f}"
            )

    def record_call(self, cost_usd: float = 0.0, label: str = "paid_llm", calls: int = 1) -> None:
        """Checks limits and records a paid LLM call."""
        self.check_can_call(estimated_cost_usd=cost_usd, calls=calls)
        self.used_calls += calls
        self.used_budget_usd += cost_usd
        self.history.append({
            "label": label,
            "calls": calls,
            "cost_usd": cost_usd,
            "cumulative_calls": self.used_calls,
            "cumulative_cost_usd": round(self.used_budget_usd, 8),
        })

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.used_calls)

    @property
    def remaining_budget_usd(self) -> float:
        return max(0.0, self.max_budget_usd - self.used_budget_usd)
