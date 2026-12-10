"""The shared parts every activity needs: store, bus, memory, budget, voices."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from .budget import Budget
from .bus import Nexus
from .charter import system_prompt
from .embed import cosine
from .embodiment import Deck
from .memory import Memory
from .store import Store
from .voices import Reply, Thread, Voice


@dataclass
class Core:
    store: Store
    voices: list[Voice]
    bus: Optional[Nexus] = None
    memory: Optional[Memory] = None
    budget: Optional[Budget] = None
    rng: random.Random = field(default_factory=random.Random)
    deck: Optional[Deck] = None      # the room's bodies, if it has any
    continuity: bool = False    # each voice keeps one continuing context across turns and sessions

    def __post_init__(self) -> None:
        self.bus = self.bus or Nexus(self.store)
        self.memory = self.memory or Memory(self.store)
        self.budget = self.budget or Budget(self.store)
        names = [v.name for v in self.voices]
        if len(set(names)) != len(names):
            raise ValueError(f"voice names must be unique: {names}")
        if self.continuity:
            for v in self.voices:
                v.thread = Thread(self.store, v.name)

    def voice(self, name: str) -> Voice:
        return next(v for v in self.voices if v.name == name)

    def pin_question(self, text: str, asker: str, session: str) -> int:
        """Pin an open question. Asking one that is already pinned raises its heat
        instead of adding a copy, so questions several voices care about surface."""
        text = " ".join(text.split())[:600]
        if not text:
            return 0
        vec = self.memory.embedder.embed(text)
        for q in self.store.open_questions(200):
            if cosine(vec, self.memory.embedder.embed(q["text"])) >= 0.4:
                self.store.run("UPDATE questions SET heat=heat+1 WHERE id=?", (q["id"],))
                return q["id"]
        return self.store.add_question(text, asker, session)

    async def ask(self, voice: Voice, prompt: str, session: str,
                  max_tokens: int = 1200, hall: bool = False,
                  delta: Optional[str] = None) -> Reply:
        """One call to one voice, under the charter, counted against the budget.
        With `delta`, the turn goes into the voice's continuing thread (see Voice.speak)."""
        reason = self.budget.exhausted(session)
        if reason:
            return Reply(stop="error", error=f"budget: {reason}")
        reply = await voice.speak(system_prompt(voice.name, voice.model, hall,
                                                threaded=delta is not None and voice.thread is not None,
                                                body=bool(self.deck and self.deck.active(hall))),
                                  prompt, max_tokens, delta)
        self.budget.record(voice, reply, session)
        return reply
