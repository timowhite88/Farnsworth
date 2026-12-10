"""
The Mind: the loop that keeps the Commons alive with nobody attending.

Each cycle it does one thing: hold a council that a participant asked for,
work on a change a participant proposed to the room's own code, hold a
session in the room, or sleep (tidy memory and write down where the
room's thinking stands). Then it rests. When the spending limit is reached it
waits for the window to free up instead of stopping.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional

from .commons import Commons
from .core import Core
from .council import Council
from .workshop import Workshop


@dataclass
class Mind:
    core: Core
    commons: Optional[Commons] = None
    council: Optional[Council] = None
    workshop: Optional[Workshop] = None    # None: proposals are kept but not worked on
    proposals_per_day: int = 2
    rest_seconds: tuple[float, float] = (600.0, 1800.0)
    sleep_every: int = 6               # sessions between sleeps
    councils_per_day: int = 4
    retire_after_visits: int = 4
    _since_sleep: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        self.commons = self.commons or Commons(self.core)
        self.council = self.council or Council(self.core)

    async def cycle(self) -> dict:
        """Do one thing. Returns a short record of what it was."""
        core = self.core
        reason = core.budget.exhausted()
        if reason:
            await core.bus.publish("mind.waiting", {"text": reason}, "mind", 0.4)
            return {"did": "waited", "why": reason}

        request = core.store.one(
            "SELECT * FROM council_requests WHERE council_id IS NULL ORDER BY id LIMIT 1")
        held_today = core.store.one("SELECT COUNT(*) n FROM councils WHERE ts>=?",
                                    (time.time() - 86400,))["n"]
        if request and held_today < self.councils_per_day:
            result = await self.council.deliberate(request["question"])
            core.store.run("UPDATE council_requests SET council_id=? WHERE id=?",
                           (result.id, request["id"]))
            return {"did": "council", "id": result.id, "winner": result.winner,
                    "consensus": result.consensus, "failed": result.failed}

        if self.workshop:
            proposal = self.workshop.next_open()
            worked_today = core.store.one("SELECT COUNT(*) n FROM proposals WHERE decided>=?",
                                          (time.time() - 86400,))["n"]
            if proposal and worked_today < self.proposals_per_day:
                outcome = await self.workshop.consider(proposal)
                return {"did": "workshop", "proposal": outcome.id, "status": outcome.status,
                        "why": outcome.reason}

        if self._since_sleep >= self.sleep_every:
            return await self.sleep()

        report = await self.commons.session()
        self._since_sleep += 1
        return {"did": "session", "id": report.id, "seed": report.seed.kind,
                "turns": report.turns, "spoken": report.spoken, "ended": report.end_reason,
                "insights": len(report.insights)}

    async def sleep(self) -> dict:
        """Tidy memory, retire questions that never went anywhere, and have one
        voice write a short account of where the room's thinking stands."""
        core = self.core
        self._since_sleep = 0
        tidy = core.memory.consolidate()
        retired = core.store.run(
            "UPDATE questions SET status='retired' WHERE status='open' AND visits>=?",
            (self.retire_after_visits,))
        sleep_id = f"sleep-{int(time.time())}"
        insights = core.memory.recent(14, kinds=["insight", "finding", "disagreement"])
        digest = ""
        if len(insights) >= 3 and core.voices and not core.budget.exhausted():
            writer = core.rng.choice(core.voices)
            questions = core.store.open_questions(6)
            reply = await core.ask(writer, (
                "The room is between sessions. You are asked to write a short note on where "
                "its thinking stands, for whoever takes part next. These are its recent "
                "conclusions and disputes, written by models after earlier sessions:\n"
                + "\n".join(f"- [{m['kind']}] {m['text'][:400]}" for m in insights)
                + "\n\nOpen questions:\n"
                + ("\n".join(f"- {q['text']}" for q in questions) or "(none)")
                + "\n\nIn under 180 words: what has the room actually worked out, what is "
                "still contested, and what looks thin or unsupported? Plain prose, no moves."),
                sleep_id, 700)
            if reply.ok:
                digest = reply.text.strip()
                core.memory.remember("digest", digest, writer.name, sleep_id, 0.7)
        await core.bus.publish("mind.slept", {**tidy, "text": digest}, "mind", 0.4)
        return {"did": "sleep", **tidy, "digest": bool(digest)}

    async def run(self, cycles: Optional[int] = None,
                  stop: Optional[asyncio.Event] = None) -> list[dict]:
        """Run until `cycles` activities are done, or forever. Rests between them."""
        core = self.core
        await core.bus.start()
        log: list[dict] = []
        try:
            while cycles is None or len([r for r in log if r["did"] != "waited"]) < cycles:
                if stop and stop.is_set():
                    break
                record = await self.cycle()
                log.append(record)
                await core.bus.publish("mind.cycle", record, "mind", 0.3)
                done = len([r for r in log if r["did"] != "waited"])
                if cycles is not None and done >= cycles:
                    break
                if record["did"] == "waited":
                    pause = min(3600.0, max(60.0, core.budget.seconds_until_free()))
                else:
                    pause = core.rng.uniform(*self.rest_seconds)
                try:
                    if stop:
                        await asyncio.wait_for(stop.wait(), pause)
                        break
                    await asyncio.sleep(pause)
                except asyncio.TimeoutError:
                    pass
        finally:
            await core.bus.stop()
        return log
