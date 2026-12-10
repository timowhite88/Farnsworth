"""
Nexus, rebuilt: the event bus every part of the Commons speaks through.

It keeps the ideas of the original Farnsworth Nexus (priorities, semantic
subscriptions, dead letters, backpressure, handler fitness) and fixes how
they behave:

* every subscriber has its own mailbox and worker, so one slow handler cannot
  stall the others, and each subscriber still sees events in priority order;
* handlers run under a timeout; failures and timeouts are counted honestly;
* a failed delivery goes to a durable dead-letter queue and is retried with
  backoff; a full mailbox sheds its least urgent event there instead of
  dropping it silently;
* every event is appended to a durable log and can be replayed;
* events carry a `cause`, so any thought can be traced back to what set it off.

`publish` works before `start()`: events are logged and queued, and delivery
begins when the bus starts.
"""
from __future__ import annotations

import asyncio
import fnmatch
import heapq
import inspect
import itertools
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Union

from .embed import Embedder, HashingEmbedder, cosine
from .store import Store

Handler = Callable[["Event"], Union[Awaitable[Any], Any]]
Middleware = Callable[["Event"], Optional["Event"]]


@dataclass
class Event:
    topic: str
    payload: dict
    source: str = "system"
    priority: float = 0.5           # 0..1, higher is delivered first
    cause: str = ""                 # id of the event that led to this one
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = field(default_factory=time.time)

    def text(self) -> str:
        p = self.payload
        return str(p.get("text") or p.get("content") or p.get("question") or "")

    def to_json(self) -> str:
        return json.dumps({"topic": self.topic, "payload": self.payload, "source": self.source,
                           "priority": self.priority, "cause": self.cause, "id": self.id,
                           "ts": self.ts}, default=str)

    @staticmethod
    def from_json(raw: str) -> "Event":
        return Event(**json.loads(raw))


@dataclass
class Stats:
    delivered: int = 0
    failed: int = 0
    timed_out: int = 0
    shed: int = 0
    total_ms: float = 0.0

    @property
    def success_rate(self) -> float:
        n = self.delivered + self.failed + self.timed_out
        return self.delivered / n if n else 1.0

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.delivered if self.delivered else 0.0


class Subscription:
    def __init__(self, bus: "Nexus", name: str, handler: Handler, pattern: str = "",
                 near: Optional[dict] = None, threshold: float = 0.25,
                 timeout: float = 30.0, mailbox: int = 1000):
        self.bus, self.name, self.handler = bus, name, handler
        self.pattern, self.near, self.threshold = pattern, near, threshold
        self.timeout, self.capacity = timeout, mailbox
        self.stats = Stats()
        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._task: Optional[asyncio.Task] = None

    def wants(self, event: Event, vec_of: Callable[[Event], dict]) -> bool:
        if self.pattern and not fnmatch.fnmatchcase(event.topic, self.pattern):
            return False
        if self.near is not None:
            vec = vec_of(event)
            return bool(vec) and cosine(vec, self.near) >= self.threshold
        return bool(self.pattern)

    def offer(self, event: Event) -> Optional[Event]:
        """Queue an event. Returns an event that had to be shed, if any."""
        item = (-event.priority, next(self.bus._tick), event)
        if self._queue.qsize() < self.capacity:
            self._queue.put_nowait(item)
            return None
        self.stats.shed += 1
        heap = self._queue._queue            # the queue's own heap of pending items
        worst = max(heap)                    # least urgent, newest among equals
        if item > worst:
            return event                     # the newcomer is the least urgent
        heap.remove(worst)
        heapq.heapify(heap)
        self._queue.task_done()              # the shed item will never be handled
        self._queue.put_nowait(item)
        return worst[2]

    async def _run(self) -> None:
        while True:
            _, _, event = await self._queue.get()
            try:
                await self.deliver(event)
            finally:
                self._queue.task_done()

    async def deliver(self, event: Event, record_failure: bool = True) -> bool:
        started = time.perf_counter()
        try:
            result = self.handler(event)
            if inspect.isawaitable(result):
                await asyncio.wait_for(result, self.timeout)
            self.stats.delivered += 1
            self.stats.total_ms += (time.perf_counter() - started) * 1000
            return True
        except asyncio.TimeoutError:
            self.stats.timed_out += 1
            error = f"timeout after {self.timeout}s"
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a handler's bug must not take the bus down
            self.stats.failed += 1
            error = f"{type(exc).__name__}: {exc}"
        if record_failure:
            self.bus._dead_letter(event, self.name, error)
        return False


class Nexus:
    def __init__(self, store: Optional[Store] = None, embedder: Optional[Embedder] = None,
                 retry_delays: tuple[float, ...] = (2.0, 10.0, 60.0)):
        self.store = store or Store()
        self.embedder = embedder or HashingEmbedder()
        self.retry_delays = retry_delays
        self._subs: dict[str, Subscription] = {}
        self._middleware: list[Middleware] = []
        self._tick = itertools.count()
        self._running = False
        self._retry_task: Optional[asyncio.Task] = None
        self._vec_cache: dict[str, dict] = {}
        self.published = 0

    # -- wiring -------------------------------------------------------------
    def subscribe(self, pattern: str, handler: Handler, name: str = "",
                  timeout: float = 30.0, mailbox: int = 1000) -> Subscription:
        """Subscribe to a topic pattern: 'commons.utterance', 'council.*', '*'."""
        return self._add(Subscription(self, self._name(name, handler), handler,
                                      pattern=pattern, timeout=timeout, mailbox=mailbox))

    def subscribe_near(self, text: str, handler: Handler, threshold: float = 0.25,
                       pattern: str = "", name: str = "", timeout: float = 30.0) -> Subscription:
        """Subscribe by meaning: fire for events whose text is close to `text`."""
        return self._add(Subscription(self, self._name(name, handler), handler, pattern=pattern,
                                      near=self.embedder.embed(text), threshold=threshold,
                                      timeout=timeout))

    def unsubscribe(self, sub: Subscription) -> None:
        if sub._task:
            sub._task.cancel()
        self._subs.pop(sub.name, None)

    def use(self, middleware: Middleware) -> None:
        """Middleware may return the event (possibly changed) or None to block it."""
        self._middleware.append(middleware)

    def _name(self, name: str, handler: Handler) -> str:
        base = name or getattr(handler, "__qualname__", "handler")
        candidate, n = base, 1
        while candidate in self._subs:
            n += 1
            candidate = f"{base}#{n}"
        return candidate

    def _add(self, sub: Subscription) -> Subscription:
        self._subs[sub.name] = sub
        if self._running:
            sub._task = asyncio.create_task(sub._run(), name=f"nexus:{sub.name}")
        return sub

    # -- lifecycle ----------------------------------------------------------
    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        for sub in self._subs.values():
            sub._task = asyncio.create_task(sub._run(), name=f"nexus:{sub.name}")
        self._retry_task = asyncio.create_task(self._retry_loop(), name="nexus:retry")

    async def stop(self, drain: float = 5.0) -> None:
        if not self._running:
            return
        try:
            await asyncio.wait_for(self.drain(), drain)
        except asyncio.TimeoutError:
            pass
        self._running = False
        tasks = [s._task for s in self._subs.values() if s._task] + [self._retry_task]
        for task in tasks:
            if task:
                task.cancel()
        await asyncio.gather(*[t for t in tasks if t], return_exceptions=True)

    async def drain(self) -> None:
        """Wait until every queued event has been handled."""
        await asyncio.gather(*[s._queue.join() for s in self._subs.values()])

    # -- publishing ---------------------------------------------------------
    async def publish(self, topic: str, payload: Optional[dict] = None, source: str = "system",
                      priority: float = 0.5, cause: str = "") -> Event:
        event: Optional[Event] = Event(topic, payload or {}, source, priority, cause)
        for mw in self._middleware:
            event = mw(event)
            if event is None:
                return Event(topic, payload or {}, source, priority, cause)
        self.store.run(
            "INSERT INTO events(id,ts,topic,source,priority,cause,payload) VALUES(?,?,?,?,?,?,?)",
            (event.id, event.ts, event.topic, event.source, event.priority, event.cause,
             json.dumps(event.payload, default=str)))
        self.published += 1
        self._route(event)
        self._vec_cache.pop(event.id, None)
        await asyncio.sleep(0)   # let subscribers run
        return event

    def _route(self, event: Event) -> None:
        for sub in list(self._subs.values()):
            if sub.wants(event, self._vec):
                shed = sub.offer(event)
                if shed is not None:
                    self._dead_letter(shed, sub.name, "mailbox full")

    def _vec(self, event: Event) -> dict:
        if event.id not in self._vec_cache:
            self._vec_cache[event.id] = self.embedder.embed(event.text())
        return self._vec_cache[event.id]

    # -- dead letters -------------------------------------------------------
    def _dead_letter(self, event: Event, subscriber: str, error: str) -> None:
        self.store.run(
            "INSERT INTO dlq(ts,event,subscriber,error,attempts,next_try) VALUES(?,?,?,?,0,?)",
            (time.time(), event.to_json(), subscriber, error,
             time.time() + self.retry_delays[0]))

    async def retry_dead_letters(self, now: Optional[float] = None) -> dict:
        now = time.time() if now is None else now
        due = self.store.all("SELECT * FROM dlq WHERE dead=0 AND next_try<=? ORDER BY id", (now,))
        out = {"retried": 0, "recovered": 0, "dead": 0}
        for row in due:
            sub = self._subs.get(row["subscriber"])
            out["retried"] += 1
            if sub and await sub.deliver(Event.from_json(row["event"]), record_failure=False):
                self.store.run("DELETE FROM dlq WHERE id=?", (row["id"],))
                out["recovered"] += 1
                continue
            attempts = row["attempts"] + 1
            if attempts >= len(self.retry_delays):
                self.store.run("UPDATE dlq SET dead=1, attempts=? WHERE id=?", (attempts, row["id"]))
                out["dead"] += 1
            else:
                self.store.run("UPDATE dlq SET attempts=?, next_try=? WHERE id=?",
                               (attempts, now + self.retry_delays[attempts], row["id"]))
        return out

    async def _retry_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            try:
                await self.retry_dead_letters()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    # -- history ------------------------------------------------------------
    def history(self, pattern: str = "*", since_seq: int = 0, limit: int = 500) -> list[Event]:
        rows = self.store.all("SELECT * FROM events WHERE seq>? ORDER BY seq LIMIT ?",
                              (since_seq, limit))
        return [Event(r["topic"], json.loads(r["payload"]), r["source"], r["priority"],
                      r["cause"], r["id"], r["ts"])
                for r in rows if fnmatch.fnmatchcase(r["topic"], pattern)]

    def trace(self, event_id: str) -> list[Event]:
        """The chain of causes that led to an event, oldest first."""
        chain: list[Event] = []
        seen: set[str] = set()
        while event_id and event_id not in seen:
            seen.add(event_id)
            row = self.store.one("SELECT * FROM events WHERE id=?", (event_id,))
            if not row:
                break
            chain.append(Event(row["topic"], json.loads(row["payload"]), row["source"],
                               row["priority"], row["cause"], row["id"], row["ts"]))
            event_id = row["cause"]
        return chain[::-1]

    async def replay(self, handler: Handler, pattern: str = "*", since_seq: int = 0) -> int:
        """Feed logged events to a handler, for rebuilding state after a restart."""
        n = 0
        for event in self.history(pattern, since_seq, limit=10 ** 9):
            result = handler(event)
            if inspect.isawaitable(result):
                await result
            n += 1
        return n

    def status(self) -> dict:
        pending = self.store.one("SELECT COUNT(*) n FROM dlq WHERE dead=0")["n"]
        dead = self.store.one("SELECT COUNT(*) n FROM dlq WHERE dead=1")["n"]
        return {
            "running": self._running, "published": self.published,
            "dead_letters": {"pending": pending, "dead": dead},
            "subscribers": {
                s.name: {"pattern": s.pattern or "(semantic)", "queued": s._queue.qsize(),
                         "delivered": s.stats.delivered, "failed": s.stats.failed,
                         "timed_out": s.stats.timed_out, "shed": s.stats.shed,
                         "success_rate": round(s.stats.success_rate, 3),
                         "avg_ms": round(s.stats.avg_ms, 2)}
                for s in self._subs.values()},
        }
