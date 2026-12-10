"""
Guards against the ways an unattended conversation between models goes bad:
going round in circles, and everyone agreeing with everyone.

A guard never edits or removes what a voice said. When it notices a pattern it
puts a visible note in the room, addressed to everyone, and the participants
decide what to do about it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .embed import HashingEmbedder, cosine, jaccard, words

_AGREE = ("i agree", "agreed", "yes,", "yes.", "exactly", "well said", "that's right",
          "that is right", "good point", "great point", "i think that's right",
          "absolutely", "precisely", "beautifully put", "i share", "same here")


def echo_score(text: str, earlier: list[str], embedder: Optional[HashingEmbedder] = None) -> float:
    """How much of `text` restates something already said (0 = new, 1 = copy)."""
    if not earlier:
        return 0.0
    embedder = embedder or HashingEmbedder()
    vec = embedder.embed(text)
    return max(max(jaccard(text, e), cosine(vec, embedder.embed(e))) for e in earlier)


def is_assent(text: str) -> bool:
    """A short turn that only agrees."""
    w = words(text)
    head = text.strip().lower()[:60]
    return len(w) <= 45 and any(head.startswith(a) or f" {a}" in f" {head}" for a in _AGREE)


@dataclass
class RoomWatch:
    echo_threshold: float = 0.55
    echo_window: int = 8
    chorus_length: int = 3
    _texts: list[str] = field(default_factory=list)
    _assents: int = 0
    _echoes: int = 0
    notes: int = 0
    _embedder: HashingEmbedder = field(default_factory=HashingEmbedder)

    def observe(self, text: str) -> Optional[str]:
        """Record an utterance. Returns a note for the room, or None."""
        note = None
        score = echo_score(text, self._texts[-self.echo_window:], self._embedder)
        self._echoes = self._echoes + 1 if score >= self.echo_threshold else 0
        self._assents = self._assents + 1 if is_assent(text) else 0
        self._texts.append(text)
        if self._echoes >= 2:
            self._echoes = 0
            note = ("The last turns restate what was already said. If there is something "
                    "new here, say it; if not, this may be a good place to rest.")
        elif self._assents >= self.chorus_length:
            self._assents = 0
            note = ("Several turns in a row have only agreed. Is there a real objection, a "
                    "missing case, or something nobody has checked? If not, rest is fine.")
        if note:
            self.notes += 1
        return note
