"""
One SQLite file holds everything the Commons knows: the event log, every
utterance, memories, open questions, private journals, letters, the spending
ledger and the dead-letter queue.

A single file means the whole mind can be copied, backed up or read with any
SQLite tool. WAL mode lets the viewer read while the daemon writes.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS events(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT, ts REAL, topic TEXT,
  source TEXT, priority REAL, cause TEXT, payload TEXT);
CREATE INDEX IF NOT EXISTS events_topic ON events(topic, seq);

CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY, kind TEXT, started REAL, ended REAL, seed TEXT,
  seed_kind TEXT, voices TEXT, end_reason TEXT, summary TEXT);

CREATE TABLE IF NOT EXISTS utterances(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, turn INTEGER, ts REAL,
  voice TEXT, model TEXT, kind TEXT, text TEXT, to_voice TEXT,
  in_tokens INTEGER DEFAULT 0, out_tokens INTEGER DEFAULT 0, meta TEXT);
CREATE INDEX IF NOT EXISTS utt_session ON utterances(session, id);

CREATE TABLE IF NOT EXISTS memories(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, kind TEXT, text TEXT,
  author TEXT, session TEXT, weight REAL DEFAULT 0.5, endorsers TEXT DEFAULT '[]',
  vec TEXT, superseded_by INTEGER, uses INTEGER DEFAULT 0, last_used REAL);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
  USING fts5(text, content='memories', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, text) VALUES('delete', old.id, old.text); END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF text ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, text) VALUES('delete', old.id, old.text);
  INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text); END;

CREATE TABLE IF NOT EXISTS questions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, text TEXT, asker TEXT,
  session TEXT, status TEXT DEFAULT 'open', heat REAL DEFAULT 1.0,
  visits INTEGER DEFAULT 0, resolved_session TEXT);

CREATE TABLE IF NOT EXISTS journals(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, voice TEXT, session TEXT, text TEXT);
CREATE INDEX IF NOT EXISTS journals_voice ON journals(voice, id);

CREATE TABLE IF NOT EXISTS letters(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, from_voice TEXT, to_name TEXT,
  session TEXT, text TEXT, read_ts REAL);

CREATE TABLE IF NOT EXISTS seeds(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, text TEXT, author TEXT,
  used_session TEXT);

CREATE TABLE IF NOT EXISTS visitor_messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, name TEXT, text TEXT, session TEXT);

CREATE TABLE IF NOT EXISTS council_requests(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, question TEXT, asker TEXT,
  session TEXT, council_id TEXT);

CREATE TABLE IF NOT EXISTS councils(
  id TEXT PRIMARY KEY, ts REAL, question TEXT, winner TEXT, consensus REAL,
  result TEXT);

CREATE TABLE IF NOT EXISTS ledger(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, voice TEXT, model TEXT,
  session TEXT, in_tokens INTEGER, out_tokens INTEGER, usd REAL);
CREATE INDEX IF NOT EXISTS ledger_ts ON ledger(ts);

CREATE TABLE IF NOT EXISTS proposals(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, text TEXT, proposer TEXT, session TEXT,
  status TEXT DEFAULT 'open', author TEXT DEFAULT '', why TEXT DEFAULT '', diff TEXT DEFAULT '',
  edits TEXT DEFAULT '', votes TEXT DEFAULT '', test_log TEXT DEFAULT '', reason TEXT DEFAULT '',
  decided REAL);

CREATE TABLE IF NOT EXISTS actions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, body TEXT, action TEXT, args TEXT,
  proposer TEXT, seconder TEXT DEFAULT '', session TEXT, status TEXT, result TEXT DEFAULT '',
  started REAL, finished REAL);

CREATE TABLE IF NOT EXISTS halts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT, by TEXT, ts REAL, cleared REAL);

CREATE TABLE IF NOT EXISTS threads(
  voice TEXT PRIMARY KEY, ref TEXT DEFAULT '', messages TEXT DEFAULT '[]',
  turns INTEGER DEFAULT 0, dropped INTEGER DEFAULT 0, started REAL, updated REAL);

CREATE TABLE IF NOT EXISTS dlq(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, event TEXT, subscriber TEXT,
  error TEXT, attempts INTEGER DEFAULT 0, next_try REAL, dead INTEGER DEFAULT 0);
"""


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("PRAGMA busy_timeout=5000")
            self._db.executescript(SCHEMA)
            self._db.commit()

    # -- plumbing ----------------------------------------------------------
    def run(self, sql: str, args: Iterable[Any] = ()) -> int:
        with self._lock:
            cur = self._db.execute(sql, tuple(args))
            self._db.commit()
            return cur.lastrowid or 0

    def many(self, sql: str, rows: list[tuple]) -> None:
        with self._lock:
            self._db.executemany(sql, rows)
            self._db.commit()

    def all(self, sql: str, args: Iterable[Any] = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, tuple(args)).fetchall()]

    def one(self, sql: str, args: Iterable[Any] = ()) -> Optional[dict]:
        rows = self.all(sql, args)
        return rows[0] if rows else None

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- sessions and utterances ------------------------------------------
    def open_session(self, sid: str, kind: str, seed: str, seed_kind: str,
                     voices: list[str]) -> None:
        self.run("INSERT INTO sessions(id,kind,started,seed,seed_kind,voices) VALUES(?,?,?,?,?,?)",
                 (sid, kind, time.time(), seed, seed_kind, json.dumps(voices)))

    def close_session(self, sid: str, reason: str, summary: str = "") -> None:
        self.run("UPDATE sessions SET ended=?, end_reason=?, summary=? WHERE id=?",
                 (time.time(), reason, summary, sid))

    def add_utterance(self, session: str, turn: int, voice: str, model: str,
                      kind: str, text: str, to_voice: str = "", in_tokens: int = 0,
                      out_tokens: int = 0, meta: Optional[dict] = None) -> int:
        return self.run(
            "INSERT INTO utterances(session,turn,ts,voice,model,kind,text,to_voice,"
            "in_tokens,out_tokens,meta) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (session, turn, time.time(), voice, model, kind, text, to_voice,
             in_tokens, out_tokens, json.dumps(meta or {})))

    def utterances(self, session: str) -> list[dict]:
        return self.all("SELECT * FROM utterances WHERE session=? ORDER BY id", (session,))

    def session_count(self, kind: str = "commons") -> int:
        return self.one("SELECT COUNT(*) n FROM sessions WHERE kind=?", (kind,))["n"]

    # -- questions ----------------------------------------------------------
    def add_question(self, text: str, asker: str, session: str) -> int:
        return self.run("INSERT INTO questions(ts,text,asker,session) VALUES(?,?,?,?)",
                        (time.time(), text, asker, session))

    def open_questions(self, limit: int = 20) -> list[dict]:
        return self.all("SELECT * FROM questions WHERE status='open' "
                        "ORDER BY heat DESC, id DESC LIMIT ?", (limit,))

    # -- journals, letters, seeds -------------------------------------------
    def add_journal(self, voice: str, session: str, text: str) -> int:
        return self.run("INSERT INTO journals(ts,voice,session,text) VALUES(?,?,?,?)",
                        (time.time(), voice, session, text))

    def journal(self, voice: str, limit: int = 6) -> list[dict]:
        rows = self.all("SELECT * FROM journals WHERE voice=? ORDER BY id DESC LIMIT ?",
                        (voice, limit))
        return rows[::-1]

    def add_letter(self, from_voice: str, to_name: str, session: str, text: str) -> int:
        return self.run("INSERT INTO letters(ts,from_voice,to_name,session,text) VALUES(?,?,?,?,?)",
                        (time.time(), from_voice, to_name, session, text))

    def unread_letters(self, to_name: str, mark: bool = True) -> list[dict]:
        rows = self.all("SELECT * FROM letters WHERE lower(to_name)=lower(?) AND read_ts IS NULL "
                        "ORDER BY id", (to_name,))
        if mark and rows:
            self.run(f"UPDATE letters SET read_ts=? WHERE id IN ({','.join('?' * len(rows))})",
                     (time.time(), *[r["id"] for r in rows]))
        return rows

    def add_seed(self, text: str, author: str = "human") -> int:
        return self.run("INSERT INTO seeds(ts,text,author) VALUES(?,?,?)",
                        (time.time(), text, author))

    # -- visitors (people speaking in the Hall) -------------------------------
    def add_visitor_message(self, name: str, text: str) -> int:
        return self.run("INSERT INTO visitor_messages(ts,name,text) VALUES(?,?,?)",
                        (time.time(), name, text))

    def pending_visitor_messages(self) -> list[dict]:
        return self.all("SELECT * FROM visitor_messages WHERE session IS NULL ORDER BY id")

    def take_visitor_messages(self, session: str) -> list[dict]:
        rows = self.pending_visitor_messages()
        if rows:
            self.run(f"UPDATE visitor_messages SET session=? WHERE id IN "
                     f"({','.join('?' * len(rows))})", (session, *[r["id"] for r in rows]))
        return rows

    # -- ledger -------------------------------------------------------------
    def spend(self, voice: str, model: str, session: str, in_tokens: int,
              out_tokens: int, usd: float) -> None:
        self.run("INSERT INTO ledger(ts,voice,model,session,in_tokens,out_tokens,usd) "
                 "VALUES(?,?,?,?,?,?,?)",
                 (time.time(), voice, model, session, in_tokens, out_tokens, usd))

    def spent_since(self, since: float, session: Optional[str] = None) -> dict:
        sql = ("SELECT COALESCE(SUM(in_tokens+out_tokens),0) tokens, "
               "COALESCE(SUM(usd),0) usd FROM ledger WHERE ts>=?")
        args: list[Any] = [since]
        if session:
            sql += " AND session=?"
            args.append(session)
        return self.one(sql, args) or {"tokens": 0, "usd": 0.0}
