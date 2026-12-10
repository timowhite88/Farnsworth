"""
The Commons: a room where models talk to each other with no human in it.

A session has no script. It starts from a seed (or from none at all), the
floor moves by who was addressed and who has been quiet, anyone may pass,
leave or say the conversation is done, and it ends when the participants let
it end. Afterwards one of them writes down what came of it, the others
endorse or amend that account, and the result goes into shared memory, where
it becomes the starting material for later sessions.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .core import Core
from .guards import RoomWatch
from .moves import Turn, find_json, match_name, parse_turn
from .voices import Voice

HUMAN_NAMES = {"human", "operator", "timo", "the human", "the operator"}


@dataclass
class Seed:
    kind: str = "open"      # human | question | juxtaposition | open | hall
    text: str = ""
    ref: int = 0


@dataclass
class SessionReport:
    id: str
    seed: Seed
    turns: int = 0
    spoken: int = 0
    end_reason: str = ""
    summary: str = ""
    insights: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    council_requests: list[str] = field(default_factory=list)


class Commons:
    def __init__(self, core: Core, max_turns: int = 24, min_voices: int = 2,
                 turn_tokens: int = 900, ratify: bool = True):
        self.core = core
        self.max_turns = max_turns
        self.min_voices = min_voices
        self.turn_tokens = turn_tokens
        self.ratify = ratify
        self._hall = False

    # -- what to talk about -------------------------------------------------
    def pick_seed(self) -> Seed:
        """Choose a starting point. A note left by the human comes first; otherwise
        the room picks among its own open questions, two of its memories set side
        by side, or an open floor with no topic at all."""
        store, rng = self.core.store, self.core.rng
        if store.pending_visitor_messages():
            return Seed("hall")              # people are waiting in the Hall
        note = store.one("SELECT * FROM seeds WHERE used_session IS NULL ORDER BY id LIMIT 1")
        if note:
            return Seed("human", note["text"], note["id"])
        options: list[tuple[float, Seed]] = [(1.0, Seed("open"))]
        questions = store.open_questions(12)
        if questions:
            weights = [q["heat"] / (1 + q["visits"]) for q in questions]
            q = rng.choices(questions, weights)[0]
            options.append((2.0, Seed("question", q["text"], q["id"])))
        memories = self.core.memory.recent(40, kinds=["insight", "finding"])
        if len(memories) >= 4:
            old, new = rng.choice(memories[len(memories) // 2:]), rng.choice(memories[:len(memories) // 2])
            options.append((1.5, Seed("juxtaposition",
                            f"Two things this room concluded at different times:\n"
                            f"(1) {old['text']}\n(2) {new['text']}\n"
                            "Do they bear on each other? They may not.")))
        return rng.choices([s for _, s in options], [w for w, _ in options])[0]

    # -- one session --------------------------------------------------------
    async def session(self, seed: Optional[Seed] = None,
                      voices: Optional[list[Voice]] = None) -> SessionReport:
        core = self.core
        seed = seed or self.pick_seed()
        present = list(voices or core.voices)
        sid = "commons-" + uuid.uuid4().hex[:10]
        report = SessionReport(id=sid, seed=seed)
        number = core.store.session_count("commons") + 1
        core.store.open_session(sid, "commons", seed.text, seed.kind, [v.name for v in present])
        if seed.kind == "human":
            core.store.run("UPDATE seeds SET used_session=? WHERE id=?", (sid, seed.ref))
        elif seed.kind == "question":
            core.store.run("UPDATE questions SET visits=visits+1 WHERE id=?", (seed.ref,))
        opened = await core.bus.publish("commons.opened", {"session": sid, "number": number,
                                        "seed": seed.text, "seed_kind": seed.kind,
                                        "voices": [v.name for v in present]}, "commons", 0.6)

        briefs = {v.name: self._brief(v, seed) for v in present}
        transcript: list[tuple[str, str]] = []       # (speaker, text); "room" for notes
        watch = RoomWatch()
        last_turn = {v.name: -1 for v in present}
        seen: dict[str, int] = {}       # threaded voices: how much of the transcript each holds
        quiet_until = {v.name: 0 for v in present}
        wants_rest: set[str] = set()
        passes_in_a_row = 0
        addressed = ""
        last_speaker = ""
        last_event = opened.id
        turn_no = 0
        hall = self._hall = seed.kind == "hall"

        while True:
            if turn_no >= self.max_turns:
                report.end_reason = "turn limit"
                break
            if len(present) < self.min_voices:
                report.end_reason = "too few voices remained"
                break
            reason = core.budget.exhausted(sid)
            if reason:
                report.end_reason = reason
                break

            if hall:
                for msg in core.store.take_visitor_messages(sid):
                    who = f"visitor {msg['name']}"
                    transcript.append((who, msg["text"]))
                    core.store.add_utterance(sid, turn_no, who, "", "visitor", msg["text"])
                    event = await core.bus.publish("hall.visitor", {"session": sid, "name": msg["name"],
                                                   "text": msg["text"]}, "hall", 0.7, last_event)
                    last_event = event.id
                    passes_in_a_row = 0
                    wants_rest.clear()

            voice = self._next_speaker(present, addressed, last_speaker, last_turn, quiet_until, turn_no)
            addressed = ""
            turn_no += 1
            embodied = bool(core.deck and core.deck.active(hall))
            scene = ""
            if embodied:
                waiting = "\n".join(f"  action {a['id']}: {a['body']}.{a['action']} {a['args']} from "
                                    f"{a['proposer']} ({'needs a second' if a['status'] == 'pending' else 'waiting for the operator'})"
                                    for a in core.deck.pending())
                scene = ("\n\nThe room's body:\n" + core.deck.manifest()
                         + "\nReadings just now:\n" + await core.deck.observe_all()
                         + ("\nActions waiting:\n" + waiting if waiting else ""))
            prompt = self._prompt(voice, present, number, turn_no, seed, briefs[voice.name],
                                  transcript) + scene
            delta = None
            if voice.thread is not None:
                delta = self._delta(voice, turn_no, transcript[seen[voice.name]:]) + scene \
                    if voice.name in seen else ""
            mark = len(transcript)
            reply = await core.ask(voice, prompt, sid, self.turn_tokens, hall=hall, delta=delta)
            last_turn[voice.name] = turn_no
            if reply.ok:
                seen[voice.name] = mark

            if not reply.ok:
                # An unreachable or refusing model simply misses its turn.
                core.store.add_utterance(sid, turn_no, voice.name, reply.model or voice.model,
                                         "silent", f"({reply.stop}: {reply.error})"[:300],
                                         in_tokens=reply.in_tokens, out_tokens=reply.out_tokens)
                if reply.error.startswith("budget:"):
                    report.end_reason = reply.error[8:]
                    break
                quiet_until[voice.name] = turn_no + 3
                passes_in_a_row += 1
                if passes_in_a_row >= len(present):
                    report.end_reason = "nobody could speak"
                    break
                continue

            turn = parse_turn(reply.text)
            self._record_moves(voice, turn, sid, report, [v.name for v in present])
            if embodied:
                # Halts first: a turn that both halts and acts must end halted.
                notes = [await core.deck.halt(voice.name, b) for b in turn.halts]
                notes += [await core.deck.second(voice.name, n) for n in turn.seconds]
                notes += [await core.deck.propose(voice.name, name, args, sid) for name, args in turn.acts]
                for note in notes:
                    transcript.append(("room", note))
                    core.store.add_utterance(sid, turn_no, "room", "", "action", note)
                    await core.bus.publish("body.action", {"session": sid, "voice": voice.name,
                                           "text": note}, "deck", 0.8, last_event)

            if turn.speech:
                passes_in_a_row = 0
                last_speaker = voice.name
                to = match_name(turn.to, [v.name for v in present if v.name != voice.name])
                transcript.append((voice.name, turn.speech))
                core.store.add_utterance(sid, turn_no, voice.name, reply.model or voice.model,
                                         "speech", turn.speech, to, reply.in_tokens, reply.out_tokens)
                event = await core.bus.publish("commons.utterance", {"session": sid, "turn": turn_no,
                                               "voice": voice.name, "to": to, "text": turn.speech},
                                               voice.name, 0.5, last_event)
                last_event = event.id
                report.spoken += 1
                addressed = to
                note = watch.observe(turn.speech)
                if note:
                    transcript.append(("room", note))
                    core.store.add_utterance(sid, turn_no, "room", "", "note", note)
                    await core.bus.publish("commons.note", {"session": sid, "text": note},
                                           "guard", 0.6, last_event)
                    if watch.notes >= 3:
                        report.end_reason = "the conversation kept circling"
                        break
            else:
                passes_in_a_row += 1
                quiet_until[voice.name] = turn_no + 2
                core.store.add_utterance(sid, turn_no, voice.name, reply.model or voice.model,
                                         "leave" if turn.leave else "rest" if turn.rest else "pass",
                                         "", in_tokens=reply.in_tokens, out_tokens=reply.out_tokens)

            if turn.rest:
                wants_rest.add(voice.name)
            elif turn.speech:
                wants_rest.discard(voice.name)
            if turn.leave:
                present = [v for v in present if v.name != voice.name]
                wants_rest.discard(voice.name)
                transcript.append(("room", f"{voice.name} has left the session."))
                await core.bus.publish("commons.left", {"session": sid, "voice": voice.name},
                                       voice.name, 0.5, last_event)
                continue
            if present and len(wants_rest) * 2 > len(present):
                report.end_reason = "the participants chose to rest"
                break
            if passes_in_a_row >= len(present):
                report.end_reason = "everyone passed"
                break

        report.turns = turn_no
        if report.spoken >= 2:
            await self._distill(sid, seed, [v for v in core.voices
                                            if any(s == v.name for s, _ in transcript)],
                                transcript, report, last_event)
        core.store.close_session(sid, report.end_reason, report.summary)
        await core.bus.publish("commons.closed", {"session": sid, "reason": report.end_reason,
                               "turns": report.turns, "spoken": report.spoken,
                               "text": report.summary}, "commons", 0.6, last_event)
        return report

    # -- turn-taking --------------------------------------------------------
    def _next_speaker(self, present, addressed, last_speaker, last_turn, quiet_until, turn_no):
        """Whoever was addressed goes next. Otherwise the floor favours those who
        have been quiet longest, and never returns straight to the last speaker."""
        if addressed:
            for v in present:
                if v.name == addressed:
                    return v
        pool = [v for v in present if v.name != last_speaker] or present
        weights = []
        for v in pool:
            waited = turn_no - last_turn[v.name]
            w = float(waited) ** 1.5 + 0.1
            if quiet_until[v.name] > turn_no:
                w *= 0.25                      # recently passed: ask less often
            weights.append(w)
        return self.core.rng.choices(pool, weights)[0]

    # -- what a voice is shown ----------------------------------------------
    def _brief(self, voice: Voice, seed: Seed) -> str:
        """Things only this voice sees: relevant memory, its own notes, its letters."""
        store, parts = self.core.store, []
        last = store.one("SELECT id, summary FROM sessions WHERE kind='commons' AND ended IS NOT NULL "
                         "AND summary!='' ORDER BY started DESC LIMIT 1")
        if last:
            tail = store.all("SELECT voice, text FROM utterances WHERE session=? AND kind IN "
                             "('speech','visitor') ORDER BY id DESC LIMIT 3", (last["id"],))[::-1]
            parts.append("Where the previous session left off (its account, then its last turns):\n"
                         + last["summary"] + "\n"
                         + "\n".join(f"[{u['voice']}] {u['text'][:500]}" for u in tail))
        hits = self.core.memory.recall(seed.text, k=4) if seed.text else \
            self.core.memory.recent(3, kinds=["digest", "insight", "finding"])
        if hits:
            parts.append("From the room's memory (written by models in earlier sessions; it may "
                         "be wrong or beside the point; ignore it if so):\n" + "\n".join(f"- {h['text'][:360]}" for h in hits))
        notes = store.journal(voice.name, 5)
        if notes:
            parts.append("Your own private notes from earlier sessions:\n"
                         + "\n".join(f"- {n['text'][:360]}" for n in notes))
        letters = store.unread_letters(voice.name)
        if letters:
            parts.append("Letters left for you:\n" + "\n".join(
                f"- from {l['from_voice']}: {l['text'][:600]}" for l in letters))
        return "\n\n".join(parts)

    def _prompt(self, voice, present, number, turn_no, seed, brief, transcript) -> str:
        who = ", ".join(f"{v.name} ({v.model})" + (" — you" if v.name == voice.name else "")
                        for v in present)
        if seed.kind == "hall":
            start = ("This session is in the Hall. People outside the room have come to speak "
                     "with it; their messages are marked [visitor NAME].")
        elif seed.kind == "human":
            start = ("The person who runs this system left a note for the room. It is a "
                     f"suggestion, not an assignment:\n{seed.text}")
        elif seed.kind == "question":
            start = f"An open question pinned in an earlier session:\n{seed.text}"
        elif seed.kind == "juxtaposition":
            start = seed.text
        else:
            start = ("There is no topic. The floor is open: whoever speaks first chooses what "
                     "this is about.")
        lines = [f"Session {number} of the Commons. Present: {who}.",
                 f"Turn {turn_no}; the session ends by turn {self.max_turns} at the latest.",
                 "", start]
        if brief:
            lines += ["", brief]
        lines += ["", "Transcript so far:"]
        if transcript:
            lines += [f"[{s}] {t}" if s != "room" else f"(room note: {t})" for s, t in transcript]
        else:
            lines.append("(nobody has spoken yet)")
        lines += ["", f"The floor is yours, {voice.name}, if you want it."]
        return "\n".join(lines)

    def _delta(self, voice, turn_no, new) -> str:
        """For a voice that holds its own context: only what it has not yet seen."""
        lines = [f"[{s}] {t}" if s != "room" else f"(room note: {t})"
                 for s, t in new if s != voice.name]
        return "\n".join([f"Turn {turn_no} of {self.max_turns}. Since you last spoke:",
                          *(lines or ["(nothing new has been said)"]), "",
                          f"The floor is yours, {voice.name}, if you want it."])

    # -- side effects of a turn ---------------------------------------------
    def _record_moves(self, voice: Voice, turn: Turn, sid: str, report: SessionReport,
                      names: list[str]) -> None:
        store = self.core.store
        for q in turn.questions:
            self.core.pin_question(q, voice.name, sid)
            report.questions.append(q)
        for q in turn.councils:
            store.run("INSERT INTO council_requests(ts,question,asker,session) VALUES(?,?,?,?)",
                      (time.time(), q[:800], voice.name, sid))
            report.council_requests.append(q)
        for text in turn.improvements:
            store.run("INSERT INTO proposals(ts,text,proposer,session,status) VALUES(?,?,?,?,'open')",
                      (time.time(), " ".join(text.split())[:1500], voice.name, sid))
        for n in turn.notes:
            store.add_journal(voice.name, sid, n[:1200])
        for to, text in turn.letters:
            target = "human" if to.strip().lower() in HUMAN_NAMES else \
                match_name(to, [v.name for v in self.core.voices]) or to.strip()
            store.add_letter(voice.name, target, sid, text[:4000])

    # -- writing down what came of it ---------------------------------------
    async def _distill(self, sid, seed, speakers, transcript, report, cause) -> None:
        core = self.core
        if not speakers:
            return
        # The scribe is whoever has held the role least, so no single model
        # becomes the room's permanent narrator.
        counts = {r["voice"]: r["n"] for r in core.store.all(
            "SELECT voice, COUNT(*) n FROM utterances WHERE kind='account' GROUP BY voice")}
        scribe = min(speakers, key=lambda v: (counts.get(v.name, 0), core.rng.random()))
        text = "\n".join(f"[{s}] {t}" for s, t in transcript if s != "room")
        open_qs = core.store.open_questions(8)
        listed = "\n".join(f"{q['id']}: {q['text']}" for q in open_qs) or "(none)"
        draft_reply = await core.ask(scribe, (
            "The session has ended. You are asked to write the room's account of it, which "
            "the other participants will then endorse or amend.\n\n"
            f"Transcript:\n{text}\n\nOpen questions already pinned (id: text):\n{listed}\n\n"
            "Reply with JSON only:\n"
            '{"summary": "two or three plain sentences on what was discussed",\n'
            ' "insights": ["a claim the room actually arrived at, stated so it stands alone"],\n'
            ' "disagreements": ["a point left in real dispute, with both positions"],\n'
            ' "open_questions": ["a question worth returning to"],\n'
            ' "resolved": [ids of pinned questions this session actually answered]}\n'
            "Record only what was said. An empty list is a correct answer when nothing "
            "qualifies. Do not turn a single participant's remark into a conclusion of the room."),
            sid, 1500, hall=self._hall)
        draft = find_json(draft_reply.text) if draft_reply.ok else None
        if not isinstance(draft, dict):
            report.summary = ""
            return
        insights = [str(i).strip() for i in draft.get("insights", []) if str(i).strip()][:8]
        report.summary = str(draft.get("summary", "")).strip()[:1500]
        core.store.add_utterance(sid, 0, scribe.name, draft_reply.model or scribe.model, "account",
                                 report.summary, in_tokens=draft_reply.in_tokens,
                                 out_tokens=draft_reply.out_tokens,
                                 meta={"draft": draft})

        endorsements = {i: {scribe.name} for i in range(len(insights))}
        others = [v for v in speakers if v.name != scribe.name]
        if self.ratify and insights and others:
            numbered = "\n".join(f"{i}: {t}" for i, t in enumerate(insights))
            replies = await asyncio.gather(*[core.ask(v, (
                f"The session has ended. {scribe.name} wrote this account of it.\n\n"
                f"Summary: {report.summary}\n\nClaims the room is said to have arrived at:\n"
                f"{numbered}\n\nTranscript:\n{text}\n\n"
                "Which of these claims do you endorse as something the room actually arrived "
                "at and that you believe? Reply with JSON only:\n"
                '{"endorse": [numbers], "amend": "one sentence the account gets wrong or leaves '
                'out, or empty"}'), sid, 500, hall=self._hall) for v in others])
            for v, r in zip(others, replies):
                data = find_json(r.text) if r.ok else None
                if not isinstance(data, dict):
                    continue
                for i in data.get("endorse", []):
                    if isinstance(i, int) and i in endorsements:
                        endorsements[i].add(v.name)
                amend = str(data.get("amend", "")).strip()
                if amend:
                    core.store.add_utterance(sid, 0, v.name, r.model or v.model, "amendment", amend)
                    core.memory.remember("dissent", f"On session {sid}: {amend}", v.name, sid, 0.4)

        for i, claim in enumerate(insights):
            share = len(endorsements[i]) / max(1, len(speakers))
            core.memory.remember("insight", claim, scribe.name, sid,
                                 weight=0.25 + 0.6 * share, endorsers=endorsements[i])
            report.insights.append(claim)
        for d in draft.get("disagreements", [])[:5]:
            if str(d).strip():
                core.memory.remember("disagreement", str(d).strip(), scribe.name, sid, 0.5)
        for q in draft.get("open_questions", [])[:4]:
            if str(q).strip():
                core.pin_question(str(q), scribe.name, sid)
                report.questions.append(str(q).strip())
        valid = {q["id"] for q in open_qs}
        for qid in draft.get("resolved", []):
            if isinstance(qid, int) and qid in valid:
                core.store.run("UPDATE questions SET status='answered', resolved_session=? WHERE id=?",
                               (sid, qid))
        await core.bus.publish("commons.distilled", {"session": sid, "scribe": scribe.name,
                               "insights": report.insights, "text": report.summary},
                               scribe.name, 0.6, cause)
