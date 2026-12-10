"""
The Workshop: how the room changes its own harness.

A participant proposes a change in a session (`>> improve: ...`). Later, with
nobody attending, the Workshop takes the proposal through four gates:

  1. One voice reads the code it asks for and writes the change as exact
     find-and-replace edits.
  2. The edits are screened: only files inside the package, never the files
     that hold the room's limits and rules, no new imports, no calls that
     run code or reach outside the process.
  3. Every other voice reads the diff and votes. More than half must approve.
  4. The edits are applied to a copy of the code and the tests run there,
     with API keys removed from the environment.

A change that passes all four waits for the person who runs the system, who
applies it with `improve approve N`. Nothing reaches the running code any
other way unless `auto_merge` has been switched on. Whatever happens, the
outcome is written to the room's memory and to the proposer, so the room
learns what became of its idea.
"""
from __future__ import annotations

import ast
import asyncio
import difflib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .core import Core
from .moves import find_json

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
# The room may not rewrite its spending limits, what participants are told,
# the gate that judges its own changes, or the rules for moving a machine.
PROTECTED = {"budget.py", "charter.py", "workshop.py", "__main__.py", "embodiment.py"}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
BANNED_ATTRS = {"system", "popen", "spawn", "fork", "remove", "unlink", "rmtree", "rmdir",
                "create_subprocess_exec", "create_subprocess_shell", "environ", "getenv"}
SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def imports_of(source: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add("." if node.level else (node.module or "").split(".")[0])
    return found


def risky_names(source: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in BANNED_CALLS:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            found.add(node.attr)
    return found


def screen(before: dict[str, str], after: dict[str, str]) -> str:
    """Empty string if the edited files are acceptable, else the reason they are not."""
    for name, new in after.items():
        if name in PROTECTED:
            return f"{name} is protected and cannot be changed by the room"
        if name not in before:
            return f"{name} is not an existing file of the package"
        try:
            added = imports_of(new) - imports_of(before[name])
            risky = risky_names(new) - risky_names(before[name])
        except SyntaxError as exc:
            return f"{name} would not parse: {exc.msg} (line {exc.lineno})"
        if added:
            return f"{name} adds imports ({', '.join(sorted(added))}); new imports need a person"
        if risky:
            return f"{name} adds calls the room may not add ({', '.join(sorted(risky))})"
    return ""


def clean_env() -> dict[str, str]:
    """The environment for running tests on unreviewed code: no credentials."""
    return {k: v for k, v in os.environ.items()
            if not any(w in k.upper() for w in SECRET_WORDS)}


@dataclass
class Outcome:
    id: int
    status: str            # declined | rejected | failed | awaiting | merged
    reason: str = ""
    diff: str = ""
    votes: dict = field(default_factory=dict)


@dataclass
class Workshop:
    core: Core
    root: Path = ROOT
    test_cmd: Optional[list[str]] = None
    test_timeout: float = 600.0
    auto_merge: bool = False
    max_edits: int = 6
    max_file_chars: int = 60_000

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.package = self.root / PACKAGE.name
        self.test_cmd = self.test_cmd or [sys.executable, "-m", "pytest", "tests_commons", "-q", "-x"]

    # -- the queue ----------------------------------------------------------
    def propose(self, text: str, proposer: str, session: str) -> int:
        return self.core.store.run(
            "INSERT INTO proposals(ts,text,proposer,session,status) VALUES(?,?,?,?,'open')",
            (time.time(), " ".join(text.split())[:1500], proposer, session))

    def next_open(self) -> Optional[dict]:
        return self.core.store.one("SELECT * FROM proposals WHERE status='open' ORDER BY id LIMIT 1")

    def _files(self) -> dict[str, str]:
        return {p.name: p.read_text(encoding="utf-8") for p in sorted(self.package.glob("*.py"))}

    # -- one proposal through the gates ---------------------------------------
    async def consider(self, proposal: dict) -> Outcome:
        core, pid = self.core, proposal["id"]
        sid = f"workshop-{pid}"
        core.store.open_session(sid, "workshop", proposal["text"], "proposal",
                                [v.name for v in core.voices])
        outcome = await self._gates(proposal, sid)
        if outcome.status == "awaiting" and self.auto_merge:
            outcome = self.merge(pid, by="auto-merge", _diffed=outcome)
        else:
            self._record(proposal, outcome)
        core.store.close_session(sid, outcome.status, outcome.reason)
        await core.bus.publish("workshop.decided", {"proposal": pid, "status": outcome.status,
                               "text": outcome.reason}, "workshop", 0.6)
        return outcome

    async def _gates(self, proposal: dict, sid: str) -> Outcome:
        core, pid = self.core, proposal["id"]
        files = self._files()
        names = [v.name for v in core.voices]
        author = core.voice(proposal["proposer"]) if proposal["proposer"] in names \
            else core.rng.choice(core.voices)
        listing = "\n".join(
            f"- {name}{' (protected)' if name in PROTECTED else ''}: "
            f"{(ast.get_docstring(ast.parse(src)) or '').strip().splitlines()[0:1] or ['']}"
            for name, src in files.items())
        frame = ("A participant proposed a change to the code that runs this room. You are asked "
                 "to turn it into an exact change, or to decline it if it should not or cannot "
                 f"be done as code.\n\nProposal from {proposal['proposer']}:\n{proposal['text']}\n\n")

        pick = await core.ask(author, frame + f"The package's files:\n{listing}\n\n"
                              "Which files do you need to read? Reply with JSON only:\n"
                              '{"files": ["name.py"], "decline": "reason, or empty"}\n'
                              "At most three files. Protected files can be read but not changed.",
                              sid, 400)
        choice = find_json(pick.text) if pick.ok else None
        if not isinstance(choice, dict):
            return Outcome(pid, "declined", f"{author.name} gave no usable answer")
        if str(choice.get("decline", "")).strip():
            return Outcome(pid, "declined", f"{author.name}: {str(choice['decline'])[:500]}")
        wanted = [f for f in choice.get("files", []) if f in files][:3]
        if not wanted:
            return Outcome(pid, "declined", f"{author.name} named no file of the package")
        shown = "\n\n".join(f"=== {f} ===\n{files[f][:self.max_file_chars]}" for f in wanted)

        draft = await core.ask(author, frame + shown + "\n\nWrite the change. Reply with JSON only:\n"
                               '{"edits": [{"file": "name.py", "find": "text that occurs exactly '
                               'once in that file", "replace": "what to put in its place"}],\n'
                               ' "why": "one or two sentences on what this improves",\n'
                               ' "decline": "reason, or empty"}\n'
                               f"At most {self.max_edits} edits. Keep it as small as the idea allows. "
                               "No new imports, and nothing that runs commands, deletes files or "
                               "reads the environment. The existing tests must still pass.",
                               sid, 4000)
        plan = find_json(draft.text) if draft.ok else None
        if not isinstance(plan, dict):
            return Outcome(pid, "declined", f"{author.name} gave no usable change")
        if str(plan.get("decline", "")).strip():
            return Outcome(pid, "declined", f"{author.name}: {str(plan['decline'])[:500]}")

        after, problem = self._apply(files, plan.get("edits") or [])
        problem = problem or screen(files, after)
        if problem:
            return Outcome(pid, "declined", problem)
        diff = "".join(d for name in after for d in difflib.unified_diff(
            files[name].splitlines(True), after[name].splitlines(True), f"a/{name}", f"b/{name}"))
        why = str(plan.get("why", "")).strip()[:600]
        core.store.run("UPDATE proposals SET author=?, why=?, diff=?, edits=? WHERE id=?",
                       (author.name, why, diff, _dumps(plan["edits"]), pid))

        reviewers = [v for v in core.voices if v.name != author.name]
        replies = await asyncio.gather(*[core.ask(v, (
            "A change to the code that runs this room has been proposed. If the others approve "
            "it and the tests pass, the person who runs the system will be asked to apply it.\n\n"
            f"Proposal from {proposal['proposer']}:\n{proposal['text']}\n\n"
            f"{author.name} wrote this change, saying: {why}\n\n{diff}\n\n"
            "Read the diff itself, not the description. Does it do what it claims, and is the "
            "room better with it? Reply with JSON only:\n"
            '{"approve": true or false, "reason": "one or two sentences"}'), sid, 500)
            for v in reviewers])
        votes = {}
        for v, r in zip(reviewers, replies):
            data = find_json(r.text) if r.ok else None
            if isinstance(data, dict) and isinstance(data.get("approve"), bool):
                votes[v.name] = {"approve": data["approve"], "reason": str(data.get("reason", ""))[:400]}
        core.store.run("UPDATE proposals SET votes=? WHERE id=?", (_dumps(votes), pid))
        yes = sum(1 for v in votes.values() if v["approve"])
        if not reviewers or yes * 2 <= len(reviewers):
            return Outcome(pid, "rejected", f"{yes} of {len(reviewers)} reviewers approved", diff, votes)

        passed, log = await asyncio.to_thread(self._test, after)
        core.store.run("UPDATE proposals SET test_log=? WHERE id=?", (log[-4000:], pid))
        if not passed:
            return Outcome(pid, "failed", "the tests did not pass with this change", diff, votes)
        return Outcome(pid, "awaiting", f"{yes} of {len(reviewers)} approved and the tests pass; "
                       "waiting for the person who runs the system", diff, votes)

    def _apply(self, files: dict[str, str], edits: list) -> tuple[dict[str, str], str]:
        after: dict[str, str] = {}
        if not edits or len(edits) > self.max_edits:
            return after, f"a change needs between 1 and {self.max_edits} edits"
        for e in edits:
            if not isinstance(e, dict):
                return after, "an edit was not an object"
            name, find, replace = str(e.get("file", "")), str(e.get("find", "")), str(e.get("replace", ""))
            if name not in files:
                return after, f"{name or '(no file)'} is not a file of the package"
            current = after.get(name, files[name])
            if not find or current.count(find) != 1:
                return after, f"the text to replace occurs {current.count(find) if find else 0} times in {name}, not once"
            after[name] = current.replace(find, replace)
        return after, ""

    def _test(self, after: dict[str, str]) -> tuple[bool, str]:
        """Run the tests against a copy of the code with the change applied."""
        with tempfile.TemporaryDirectory(prefix="commons-workshop-") as tmp:
            copy = Path(tmp)
            shutil.copytree(self.package, copy / self.package.name,
                            ignore=shutil.ignore_patterns("__pycache__"))
            tests = self.root / "tests_commons"
            if tests.exists():
                shutil.copytree(tests, copy / "tests_commons", ignore=shutil.ignore_patterns("__pycache__"))
            for name, text in after.items():
                (copy / self.package.name / name).write_text(text, encoding="utf-8", newline="\n")
            try:
                done = subprocess.run(self.test_cmd, cwd=copy, env=clean_env(), capture_output=True,
                                      text=True, timeout=self.test_timeout, errors="replace")
            except subprocess.TimeoutExpired:
                return False, f"timed out after {self.test_timeout:.0f}s"
            return done.returncode == 0, (done.stdout + done.stderr)

    # -- the human's side -----------------------------------------------------
    def merge(self, pid: int, by: str = "human", _diffed: Optional[Outcome] = None) -> Outcome:
        """Apply an approved change to the real code. The edits are re-checked
        against the files as they are now, so a change that no longer fits is refused."""
        store = self.core.store
        p = store.one("SELECT * FROM proposals WHERE id=?", (pid,))
        if not p or p["status"] not in ("awaiting", "open") or not p["edits"]:
            return Outcome(pid, p["status"] if p else "missing", "nothing waiting under that number")
        files = self._files()
        after, problem = self._apply(files, _loads(p["edits"]))
        problem = problem or screen(files, after)
        if problem:
            outcome = Outcome(pid, "failed", f"could not be applied: {problem}", p["diff"] or "")
        else:
            for name, text in after.items():
                (self.package / name).write_text(text, encoding="utf-8", newline="\n")
            outcome = Outcome(pid, "merged", f"applied by {by}; takes effect when the room restarts",
                              p["diff"] or "")
        self._record(p, outcome)
        return outcome

    def reject(self, pid: int, reason: str = "") -> Outcome:
        p = self.core.store.one("SELECT * FROM proposals WHERE id=?", (pid,))
        if not p or p["status"] != "awaiting":
            return Outcome(pid, p["status"] if p else "missing", "nothing waiting under that number")
        outcome = Outcome(pid, "rejected", "turned down by the person who runs the system"
                          + (f": {reason}" if reason else ""))
        self._record(p, outcome)
        return outcome

    def _record(self, proposal: dict, outcome: Outcome) -> None:
        """Write the outcome where the room will find it."""
        store, pid = self.core.store, proposal["id"]
        store.run("UPDATE proposals SET status=?, reason=?, decided=? WHERE id=?",
                  (outcome.status, outcome.reason[:1000], time.time(), pid))
        note = (f"Proposal {pid} to change the room's code ({proposal['text'][:300]}) — "
                f"{outcome.status}: {outcome.reason[:400]}")
        if outcome.status != "awaiting":
            self.core.memory.remember("finding", note, "workshop", f"workshop-{pid}", 0.6)
        store.add_letter("workshop", proposal["proposer"], f"workshop-{pid}", note)


def _dumps(value) -> str:
    import json
    return json.dumps(value)


def _loads(text: str):
    import json
    return json.loads(text)
