"""Shared report type for bridge modules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class BridgeReport:
    """What a bridge operation carried across and what it could not.

    Attributes:
        transferred: What was written or read, one line each.
        dropped: What has no place on the other side, one line each. For example,
            survival metrics and decision curves have no table in the R results schema,
            and MEDS binary labels omit censoring / ``days_at_risk``.
    """

    transferred: Sequence[str]
    dropped: Sequence[str]

    def __str__(self) -> str:
        """Return a readable summary of transferred and dropped items."""
        lines = [f"BridgeReport: {len(self.transferred)} transferred, {len(self.dropped)} dropped"]
        if self.transferred:
            lines.append("Transferred:")
            lines.extend(f"  + {item}" for item in self.transferred)
        if self.dropped:
            lines.append("Dropped:")
            lines.extend(f"  - {item}" for item in self.dropped)
        return "\n".join(lines)
