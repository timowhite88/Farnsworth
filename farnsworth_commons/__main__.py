"""Command line for the Commons.  python -m farnsworth_commons --help"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
from pathlib import Path

from . import Budget, Commons, Core, Council, Mind, Seed, Store, Workshop
from .roster import build_voices, load_config

DEFAULT_DB = Path.home() / ".farnsworth" / "commons.db"


def _core(args, config) -> Core:
    store = Store(args.db)
    voices = asyncio.run(build_voices(config))
    if len(voices) < 2:
        sys.exit("The Commons needs at least two voices. Set provider API keys "
                 "(ANTHROPIC_API_KEY, OPENAI_API_KEY, XAI_API_KEY, GEMINI_API_KEY, ...), "
                 "run a local Ollama, or list voices in commons.toml.")
    limits = config.get("limits", {})
    budget = Budget(store, daily_usd=limits.get("daily_usd", 5.0),
                    daily_tokens=limits.get("daily_tokens", 2_000_000),
                    session_tokens=limits.get("session_tokens", 150_000))
    on = getattr(args, "continuity", False) or config.get("room", {}).get("continuity", False)
    return Core(store=store, voices=voices, budget=budget, continuity=bool(on), deck=_deck(store, config))


def _deck(store: Store, config: dict):
    from .embodiment import Deck, body_from_config
    bodies = [body_from_config(b) for b in config.get("body", [])]
    return Deck(store, bodies, allow_in_hall=bool(config.get("embodiment", {}).get("allow_in_hall", False))) \
        if bodies else None


def _mind(core: Core, config: dict) -> Mind:
    room = config.get("room", {})
    rest = room.get("rest_minutes", [10, 30])
    imp = config.get("improve", {})
    workshop = Workshop(core, auto_merge=bool(imp.get("auto_merge", False))) \
        if imp.get("enabled", True) else None
    return Mind(core, commons=Commons(core, max_turns=room.get("max_turns", 24)),
                workshop=workshop, proposals_per_day=imp.get("per_day", 2),
                rest_seconds=(rest[0] * 60, rest[1] * 60),
                sleep_every=room.get("sleep_every", 6))


def _print_session(store: Store, sid: str) -> None:
    s = store.one("SELECT * FROM sessions WHERE id=?", (sid,))
    if not s:
        return print("no such session")
    print(f"\n=== {s['kind']} {sid} · seed: {s['seed_kind']} · ended: {s['end_reason']} ===")
    if s["seed"]:
        print(f"seed: {s['seed']}\n")
    for u in store.utterances(sid):
        if u["kind"] == "speech":
            to = f" -> {u['to_voice']}" if u["to_voice"] else ""
            print(f"[{u['voice']}{to}]\n{u['text']}\n")
        elif u["kind"] in ("pass", "rest", "leave", "silent"):
            print(f"  ({u['voice']}: {u['kind']} {u['text']})\n")
        else:
            print(f"[{u['voice']} · {u['kind']}]\n{u['text']}\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="farnsworth_commons", description=__doc__)
    p.add_argument("--db", default=str(DEFAULT_DB), help="path to the Commons database")
    p.add_argument("--config", default=None, help="path to commons.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="keep the Commons running")
    r.add_argument("--cycles", type=int, default=None, help="stop after this many activities")
    r.add_argument("--view", action="store_true", help="also serve the viewer")
    r.add_argument("--port", type=int, default=8377)
    r.add_argument("--continuous", action="store_true",
                   help="keep talking: only a few seconds of rest between sessions")
    r.add_argument("--continuity", action="store_true",
                   help="each voice keeps one unbroken context across turns, sessions and restarts")
    r.add_argument("--public-host", action="append", default=[],
                   help="host name the viewer may be served under behind a proxy (repeatable)")
    o = sub.add_parser("once", help="hold one session now and print it")
    o.add_argument("--seed", default=None, help="a note to start from (default: the room chooses)")
    o.add_argument("--turns", type=int, default=None)
    o.add_argument("--continuity", action="store_true")
    im = sub.add_parser("improve", help="changes the room has proposed to its own code")
    im.add_argument("action", nargs="?", default="list", choices=["list", "show", "approve", "reject"])
    im.add_argument("number", nargs="?", type=int)
    im.add_argument("reason", nargs="?", default="")
    bd = sub.add_parser("body", help="the room's machines: what they did, approve, halt, clear")
    bd.add_argument("action", nargs="?", default="log",
                    choices=["log", "show", "approve", "decline", "halt", "clear"])
    bd.add_argument("target", nargs="?", default="", help="an action number, or a body name")
    th = sub.add_parser("threads", help="show each voice's continuing context")
    th.add_argument("--reset", default=None, metavar="VOICE", help="end one voice's thread ('all' for every voice)")
    c = sub.add_parser("council", help="hold a council on a question")
    c.add_argument("question")
    sub.add_parser("voices", help="show who would be in the room")
    sub.add_parser("status", help="show spending, memory and open questions")
    rd = sub.add_parser("read", help="print a session (default: the latest)")
    rd.add_argument("session", nargs="?")
    sd = sub.add_parser("seed", help="leave a note for the room")
    sd.add_argument("text")
    sub.add_parser("letters", help="print letters the models left for you")
    ex = sub.add_parser("export", help="write council results as training data (JSONL)")
    ex.add_argument("out_dir")
    ex.add_argument("--min-consensus", type=float, default=0.5)
    v = sub.add_parser("view", help="serve the read-only viewer")
    v.add_argument("--port", type=int, default=8377)
    v.add_argument("--public-host", action="append", default=[])
    args = p.parse_args(argv)
    config = load_config(args.config)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if args.cmd == "voices":
        for voice in asyncio.run(build_voices(config)):
            print(f"{voice.name:28} {voice.provider:12} {voice.model}")
        return
    if args.cmd in ("seed", "letters", "read", "status", "view", "export", "threads", "improve", "body"):
        store = Store(args.db)
        if args.cmd == "export":
            from .distill import export
            print(json.dumps(export(store, args.out_dir, args.min_consensus)))
        elif args.cmd == "improve":
            shop = Workshop(Core(store=store, voices=[]))
            if args.action in ("approve", "reject") and args.number:
                done = shop.merge(args.number) if args.action == "approve" \
                    else shop.reject(args.number, args.reason)
                print(f"Proposal {done.id}: {done.status}. {done.reason}")
            elif args.action == "show" and args.number:
                p = store.one("SELECT * FROM proposals WHERE id=?", (args.number,))
                if p:
                    print(f"Proposal {p['id']} from {p['proposer']} [{p['status']}] {p['reason']}\n\n"
                          f"{p['text']}\n\nWritten by {p['author']}: {p['why']}\n\n{p['diff']}\n"
                          f"Votes: {p['votes']}\n\nTests:\n{p['test_log'][-1500:]}")
            else:
                for p in store.all("SELECT * FROM proposals ORDER BY id"):
                    print(f"{p['id']:4} [{p['status']:8}] {p['proposer']}: {p['text'][:110]}")
        elif args.cmd == "body":
            deck = _deck(store, config)
            if args.action == "clear":
                store.run("UPDATE halts SET cleared=? WHERE cleared IS NULL AND (?='' OR body=?)",
                          (time.time(), args.target, args.target))
                print("Halt cleared. The room may act again.")
            elif args.action == "decline" and args.target.isdigit():
                store.run("UPDATE actions SET status='declined', seconder='human', result='declined' "
                          "WHERE id=? AND status IN ('pending','needs-human')", (int(args.target),))
                print(f"Action {args.target} declined.")
            elif args.action in ("show", "approve", "halt") and not deck:
                print("No body is configured. Add a [[body]] section to commons.toml.")
            elif args.action == "show":
                print(deck.manifest() + "\n\n" + asyncio.run(deck.observe_all()))
            elif args.action == "approve" and args.target.isdigit():
                print(asyncio.run(deck.approve(int(args.target))))
            elif args.action == "halt":
                print(asyncio.run(deck.halt("human", args.target)))
            else:
                for h in store.all("SELECT * FROM halts WHERE cleared IS NULL"):
                    print(f"HALTED: {h['body']} by {h['by']} at {time.ctime(h['ts'])}")
                for a in store.all("SELECT * FROM actions ORDER BY id DESC LIMIT 40")[::-1]:
                    print(f"{a['id']:4} [{a['status']:11}] {a['body']}.{a['action']} {a['args']} "
                          f"from {a['proposer']}" + (f", {a['seconder']}" if a["seconder"] else "")
                          + (f"\n       {a['result'][:200]}" if a["result"] else ""))
        elif args.cmd == "threads":
            if args.reset:
                n = store.run("UPDATE threads SET ref='', messages='[]', turns=0, dropped=0, started=? "
                              "WHERE ?='all' OR voice=?", (time.time(), args.reset, args.reset))
                print(f"Reset {args.reset}. The next turn starts a new context.")
            for t in store.all("SELECT * FROM threads ORDER BY voice"):
                kept = "held by the claude command" if t["ref"] else f"{len(t['messages']):,} chars kept"
                print(f"{t['voice']:28} {t['turns']:5} turns  since {time.ctime(t['started'])}  "
                      f"{kept}" + (f"  ({t['dropped']} oldest turns dropped)" if t["dropped"] else ""))
        elif args.cmd == "seed":
            store.add_seed(args.text)
            print("Left for the room. The next session will be shown it.")
        elif args.cmd == "letters":
            for l in store.all("SELECT * FROM letters WHERE to_name='human' ORDER BY id"):
                print(f"\nFrom {l['from_voice']}, {time.ctime(l['ts'])}:\n{l['text']}")
        elif args.cmd == "read":
            last = store.one("SELECT id FROM sessions ORDER BY started DESC LIMIT 1")
            _print_session(store, args.session or (last["id"] if last else ""))
        elif args.cmd == "status":
            print(json.dumps({
                "sessions": store.one("SELECT COUNT(*) n FROM sessions")["n"],
                "memories": store.one("SELECT COUNT(*) n FROM memories WHERE superseded_by IS NULL")["n"],
                "open_questions": [q["text"] for q in store.open_questions(10)],
                "spent_24h": store.spent_since(time.time() - 86400)}, indent=2))
        else:
            from .viewer import serve
            print(f"The Commons viewer: http://127.0.0.1:{args.port}")
            serve(args.db, args.port, public_hosts=tuple(args.public_host)).serve_forever()
        return

    core = _core(args, config)
    if args.cmd == "once":
        async def one():
            await core.bus.start()
            commons = Commons(core, max_turns=args.turns or config.get("room", {}).get("max_turns", 24))
            report = await commons.session(Seed("human", args.seed) if args.seed else None)
            await core.bus.stop()
            return report
        report = asyncio.run(one())
        _print_session(core.store, report.id)
    elif args.cmd == "council":
        async def hold():
            await core.bus.start()
            result = await Council(core).deliberate(args.question)
            await core.bus.stop()
            return result
        result = asyncio.run(hold())
        if result.failed:
            sys.exit(f"The council failed: {result.failed}")
        print(f"\nWinner: {result.winner}  (consensus {result.consensus:.2f})\n\n{result.answer}\n")
        for voter, ranking in result.ballots.items():
            print(f"{voter} ranked {' > '.join(ranking)}: {result.reasons.get(voter, '')}")
    elif args.cmd == "run":
        if args.view:
            from .viewer import serve
            threading.Thread(target=serve(args.db, args.port, public_hosts=tuple(
                args.public_host)).serve_forever, daemon=True).start()
            print(f"Viewer: http://127.0.0.1:{args.port}")
        print("In the room: " + ", ".join(v.name for v in core.voices))
        try:
            mind = _mind(core, config)
            if args.continuous:
                mind.rest_seconds = (5.0, 20.0)
            for record in asyncio.run(mind.run(cycles=args.cycles)):
                print(json.dumps(record))
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
