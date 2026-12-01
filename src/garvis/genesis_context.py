"""Genesis X contextual prediction experiment; Adrien D. Thomas.

Synthetic model only. No external actions or consciousness claims.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ContextMemory:
    """Bounded-domain predictor; observations must be independently supplied."""
    values: dict[str, int] = field(default_factory=dict)

    def predict(self, context: str) -> int | None:
        return self.values.get(context)

    def learn(self, context: str, observed: int, *, verified: bool) -> None:
        if verified:
            if type(context) is not str or type(observed) is not int:
                raise ValueError("invalid contextual observation")
            self.values[context] = observed

    def checkpoint(self) -> dict[str, int]:
        return dict(self.values)

    @classmethod
    def restore(cls, checkpoint: dict[str, int]) -> ContextMemory:
        if any(type(k) is not str or type(v) is not int for k, v in checkpoint.items()):
            raise ValueError("invalid contextual checkpoint")
        return cls(dict(checkpoint))
