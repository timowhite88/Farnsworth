"""
The Council: a formal deliberation in which the models themselves decide.

  1. Propose   every voice answers alone, without seeing the others.
  2. Critique  every voice reads the other answers with the authors hidden
               and says what is wrong or missing in each.
  3. Refine    every voice revises its own answer in light of the critiques.
  4. Vote      every voice ranks the other voices' final answers, authors
               hidden. Nobody ranks their own. Rankings are combined with a
               Borda count.

The result keeps the full ballots and each voter's stated reason, so a
minority view is recorded instead of erased.
"""
from __future__ import annotations

import asyncio
import string
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .core import Core
from .moves import find_json
from .voices import Voice


@dataclass
class CouncilResult:
    id: str
    question: str
    winner: str = ""
    answer: str = ""
    consensus: float = 0.0            # 0..1: how strongly the ballots agree on the winner
    scores: dict = field(default_factory=dict)
    ballots: dict = field(default_factory=dict)      # voter -> [authors, best first]
    reasons: dict = field(default_factory=dict)      # voter -> why
    proposals: dict = field(default_factory=dict)
    critiques: dict = field(default_factory=dict)
    finals: dict = field(default_factory=dict)
    failed: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def borda(ballots: dict[str, list[str]], candidates: list[str]) -> dict[str, float]:
    """Each ballot gives its first choice n-1 points down to 0. Because nobody
    ranks themselves, a candidate's total is divided by the number of ballots
    it could appear on, so the scores are comparable."""
    points = {c: 0.0 for c in candidates}
    appearances = {c: 0 for c in candidates}
    for voter, ranking in ballots.items():
        eligible = [c for c in candidates if c != voter]
        ranking = [c for c in dict.fromkeys(ranking) if c in eligible]
        unranked = [c for c in eligible if c not in ranking]
        top = len(eligible) - 1
        for i, c in enumerate(ranking):
            points[c] += top - i
        tail = sum(range(len(unranked))) / len(unranked) if unranked else 0.0
        for c in unranked:                     # unranked share the remaining points
            points[c] += tail
        for c in eligible:
            appearances[c] += 1
    return {c: (points[c] / appearances[c] if appearances[c] else 0.0) for c in candidates}


class Council:
    def __init__(self, core: Core, max_tokens: int = 1400):
        self.core = core
        self.max_tokens = max_tokens

    async def deliberate(self, question: str, voices: Optional[list[Voice]] = None,
                         cause: str = "") -> CouncilResult:
        core = self.core
        voices = list(voices or core.voices)
        cid = "council-" + uuid.uuid4().hex[:10]
        result = CouncilResult(id=cid, question=question)
        core.store.open_session(cid, "council", question, "council", [v.name for v in voices])
        started = await core.bus.publish("council.started", {"council": cid, "question": question,
                                         "voices": [v.name for v in voices]}, "council", 0.7, cause)

        context = self._context(question)

        # 1. propose
        result.proposals = await self._round(
            cid, voices, "propose", started.id,
            lambda v: f"{context}A council has been called on this question:\n\n{question}\n\n"
                      "Give your own answer. The others are answering separately and cannot "
                      "see yours yet. Be as long as the answer needs and no longer.")
        if len(result.proposals) < 2:
            return await self._fail(result, "fewer than two voices produced an answer")
        authors = list(result.proposals)

        # 2. critique (authors hidden)
        def critique_prompt(v: Voice) -> str:
            shown, _ = self._blind(v.name, result.proposals)
            return (f"Council question:\n\n{question}\n\nHere are the other participants' "
                    f"answers. Their authors are hidden.\n\n{shown}\n\n"
                    "For each, say what is wrong, weak or missing, and what is right. "
                    "Be specific. Do not rewrite your own answer yet.")
        result.critiques = await self._round(cid, [v for v in voices if v.name in authors],
                                             "critique", started.id, critique_prompt)

        # 3. refine
        def refine_prompt(v: Voice) -> str:
            others = "\n\n".join(f"A reviewer wrote:\n{c}" for a, c in result.critiques.items()
                                 if a != v.name) or "(no critiques were returned)"
            return (f"Council question:\n\n{question}\n\nYour first answer:\n\n"
                    f"{result.proposals[v.name]}\n\nOther participants reviewed all the answers, "
                    f"yours among them, without knowing who wrote which:\n\n{others}\n\n"
                    "Write your final answer. Keep what holds, change what does not. If a "
                    "critique persuaded you, follow it; if it did not, you may say why.")
        refined = await self._round(cid, [v for v in voices if v.name in authors],
                                    "refine", started.id, refine_prompt)
        result.finals = {a: refined.get(a) or result.proposals[a] for a in authors}

        # 4. vote (authors hidden, own answer excluded)
        keys: dict[str, dict[str, str]] = {}

        def vote_prompt(v: Voice) -> str:
            shown, key = self._blind(v.name, result.finals)
            keys[v.name] = key
            return (f"Council question:\n\n{question}\n\nThese are the final answers from the "
                    f"other participants. Authors are hidden and yours is not included.\n\n"
                    f"{shown}\n\nRank them from best to worst. Judge correctness and "
                    "usefulness, not style or length. Reply with JSON only:\n"
                    '{"ranking": ["B", "A"], "reason": "one or two sentences"}')
        raw_votes = await self._round(cid, voices, "vote", started.id, vote_prompt, max_tokens=500)
        for voter, raw in raw_votes.items():
            data = find_json(raw) or {}
            ranking = [keys[voter][str(x).strip().upper()[:1]] for x in data.get("ranking", [])
                       if str(x).strip().upper()[:1] in keys.get(voter, {})]
            if ranking:
                result.ballots[voter] = ranking
                result.reasons[voter] = str(data.get("reason", ""))[:600]
        if not result.ballots:
            return await self._fail(result, "no usable ballots were cast")

        result.scores = borda(result.ballots, authors)
        result.winner = max(authors, key=lambda a: (result.scores[a], -authors.index(a)))
        result.answer = result.finals[result.winner]
        firsts = [b[0] for v, b in result.ballots.items() if v != result.winner and b]
        first_share = firsts.count(result.winner) / len(firsts) if firsts else 0.0
        top = max(1, len(authors) - 2) if len(authors) > 2 else 1
        result.consensus = round(0.5 * first_share + 0.5 * min(1.0, result.scores[result.winner] / top), 3)

        endorsers = [v for v, b in result.ballots.items() if b and b[0] == result.winner]
        core.memory.remember("finding", f"Q: {question}\nA: {result.answer}", result.winner, cid,
                             weight=0.4 + 0.5 * result.consensus, endorsers=endorsers)
        core.store.run("INSERT INTO councils(id,ts,question,winner,consensus,result) VALUES(?,?,?,?,?,?)",
                       (cid, time.time(), question, result.winner, result.consensus,
                        _dump(result.as_dict())))
        core.store.close_session(cid, "decided", result.answer[:2000])
        await core.bus.publish("council.decided", {"council": cid, "question": question,
                               "winner": result.winner, "consensus": result.consensus,
                               "scores": result.scores, "text": result.answer},
                               "council", 0.8, started.id)
        return result

    # -- helpers ------------------------------------------------------------
    def _context(self, question: str) -> str:
        hits = self.core.memory.recall(question, k=4, kinds=["insight", "finding", "digest"])
        if not hits:
            return ""
        lines = "\n".join(f"- {h['text'][:400]}" for h in hits)
        return ("From the room's memory (written by models in earlier sessions; it may be wrong or "
                f"beside the point; ignore it if so):\n{lines}\n\n")

    def _blind(self, viewer: str, texts: dict[str, str]) -> tuple[str, dict[str, str]]:
        """Show everyone else's text under shuffled letters. Returns (text, letter->author)."""
        others = [a for a in texts if a != viewer]
        self.core.rng.shuffle(others)
        key = {string.ascii_uppercase[i]: a for i, a in enumerate(others)}
        shown = "\n\n".join(f"--- Answer {letter} ---\n{texts[a]}" for letter, a in key.items())
        return shown, key

    async def _round(self, cid: str, voices: list[Voice], kind: str, cause: str,
                     prompt_for, max_tokens: Optional[int] = None) -> dict[str, str]:
        prompts = {v.name: prompt_for(v) for v in voices}
        replies = await asyncio.gather(*[
            self.core.ask(v, prompts[v.name], cid, max_tokens or self.max_tokens) for v in voices])
        out: dict[str, str] = {}
        for v, r in zip(voices, replies):
            if r.ok:
                out[v.name] = r.text.strip()
            self.core.store.add_utterance(cid, 0, v.name, r.model or v.model, kind,
                                          r.text.strip() if r.ok else f"({r.stop}: {r.error})",
                                          in_tokens=r.in_tokens, out_tokens=r.out_tokens)
            await self.core.bus.publish(f"council.{kind}", {"council": cid, "voice": v.name,
                                        "ok": r.ok, "text": r.text.strip()[:2000]},
                                        v.name, 0.5, cause)
        return out

    async def _fail(self, result: CouncilResult, why: str) -> CouncilResult:
        result.failed = why
        self.core.store.close_session(result.id, "failed", why)
        await self.core.bus.publish("council.failed", {"council": result.id, "why": why},
                                    "council", 0.6)
        return result


def _dump(obj) -> str:
    import json
    return json.dumps(obj, default=str)
