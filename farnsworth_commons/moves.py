"""Parse what a voice said into speech plus the moves it made."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

_MOVE = re.compile(r"^\s*>>\s*(.+?)\s*$")
_LETTER = re.compile(r"^letter\s+to\s+([^:]{1,60}):\s*(.+)$", re.I | re.S)
_ACT = re.compile(r"^act\s*:\s*([\w.\-]+)\s*(\{.*\})?\s*$", re.I | re.S)
_SECOND = re.compile(r"^second\s*:?\s*#?(\d+)?\s*$", re.I)
_HALT = re.compile(r"^halt\s*:?\s*([\w\-]*)\s*$", re.I)
_KEYED = re.compile(r"^(to|question|council|note|improve)\s*:\s*(.+)$", re.I | re.S)


@dataclass
class Turn:
    speech: str = ""
    to: str = ""
    passed: bool = False
    rest: bool = False
    leave: bool = False
    questions: list[str] = field(default_factory=list)
    councils: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    acts: list[tuple[str, Any]] = field(default_factory=list)      # (action name, parameters)
    seconds: list[Optional[int]] = field(default_factory=list)
    halts: list[str] = field(default_factory=list)
    letters: list[tuple[str, str]] = field(default_factory=list)


def parse_turn(text: str) -> Turn:
    turn = Turn()
    spoken: list[str] = []
    for line in (text or "").splitlines():
        m = _MOVE.match(line)
        if not m:
            spoken.append(line)
            continue
        body = m.group(1).strip()
        low = body.lower().rstrip(".")
        if low == "pass":
            turn.passed = True
        elif low == "rest":
            turn.rest = True
        elif low == "leave":
            turn.leave = True
        elif (am := _ACT.match(body)):
            try:
                turn.acts.append((am.group(1), json.loads(am.group(2)) if am.group(2) else {}))
            except json.JSONDecodeError:
                turn.acts.append((am.group(1), None))        # refused later, with the reason shown
        elif (sm := _SECOND.match(body)):
            turn.seconds.append(int(sm.group(1)) if sm.group(1) else None)
        elif (hm := _HALT.match(body)):
            turn.halts.append(hm.group(1))
        elif (lm := _LETTER.match(body)):
            turn.letters.append((lm.group(1).strip(), lm.group(2).strip()))
        elif (km := _KEYED.match(body)):
            key, val = km.group(1).lower(), km.group(2).strip()
            if key == "to":
                turn.to = val
            elif key == "question":
                turn.questions.append(val)
            elif key == "council":
                turn.councils.append(val)
            elif key == "improve":
                turn.improvements.append(val)
            else:
                turn.notes.append(val)
        else:
            spoken.append(line)      # not a move we know: keep it as speech
    turn.speech = "\n".join(spoken).strip()
    if not turn.speech and not (turn.rest or turn.leave):
        turn.passed = True
    return turn


def match_name(wanted: str, names: list[str]) -> str:
    """Resolve a name a model wrote ('opus', 'Opus 5.5') to a participant."""
    w = wanted.strip().lower().lstrip("@")
    if not w:
        return ""
    for n in names:
        if n.lower() == w:
            return n
    hits = [n for n in names if w in n.lower() or n.lower() in w]
    return hits[0] if len(hits) == 1 else ""


def find_json(text: str) -> Optional[Any]:
    """Pull the first JSON object out of a model's reply, tolerating prose and fences."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None
