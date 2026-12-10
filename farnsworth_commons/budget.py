"""
Spending limits. The Commons runs with nobody watching, so the limits are
hard: when a cap is reached, speaking stops until the window frees up.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from .store import Store
from .voices import Reply, Voice

DAY = 86400.0


@dataclass
class Budget:
    store: Store
    daily_usd: float = 5.0
    daily_tokens: int = 2_000_000
    session_tokens: int = 150_000

    def record(self, voice: Voice, reply: Reply, session: str) -> None:
        if reply.in_tokens or reply.out_tokens:
            # Cached input is counted at a tenth, as it is billed, so a voice
            # holding a long thread is not charged its whole context every turn.
            self.store.spend(voice.name, reply.model or voice.model, session,
                             reply.in_tokens - int(0.9 * reply.cache_read),
                             reply.out_tokens, voice.cost(reply))

    def today(self) -> dict:
        return self.store.spent_since(time.time() - DAY)

    def exhausted(self, session: Optional[str] = None) -> str:
        """Empty string if there is room to speak, else the reason there is not."""
        day = self.today()
        if day["usd"] >= self.daily_usd:
            return f"daily spend limit reached (${day['usd']:.2f} of ${self.daily_usd:.2f})"
        if day["tokens"] >= self.daily_tokens:
            return f"daily token limit reached ({day['tokens']:,} of {self.daily_tokens:,})"
        if session:
            used = self.store.spent_since(0, session)["tokens"]
            if used >= self.session_tokens:
                return f"session token limit reached ({used:,} of {self.session_tokens:,})"
        return ""

    def seconds_until_free(self) -> float:
        """How long until the oldest spending in the window ages out."""
        row = self.store.one("SELECT MIN(ts) t FROM ledger WHERE ts>=?", (time.time() - DAY,))
        if not row or row["t"] is None:
            return 0.0
        return max(0.0, row["t"] + DAY - time.time())
