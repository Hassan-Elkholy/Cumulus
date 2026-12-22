"""When should the persona leave on its own? (ARCHITECTURE §5)

Pure logic over (now, participant count); the session calls `check()` every
second. Resident sessions never leave on their own.
"""

from __future__ import annotations

from dataclasses import dataclass

from cumulus.config.settings import PresencePolicy


@dataclass(slots=True)
class Presence:
    policy: PresencePolicy
    resident: bool
    joined_at: float
    ever_had_company: bool = False
    empty_since: float | None = None

    def check(self, now: float, others: int) -> str | None:
        """Returns a leave reason, or None to stay."""
        if others > 0:
            self.ever_had_company = True
            self.empty_since = None
        elif self.empty_since is None:
            self.empty_since = now
        if self.resident:
            return None
        p = self.policy
        if not self.ever_had_company and now - self.joined_at >= p.join_grace_s:
            return "nobody joined"
        if (
            self.ever_had_company
            and self.empty_since is not None
            and now - self.empty_since >= p.empty_grace_s
        ):
            return "room empty"
        if p.max_duration_s is not None and now - self.joined_at >= p.max_duration_s:
            return "time limit"
        return None
