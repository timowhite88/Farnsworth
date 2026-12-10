"""
Shared memory for the Commons.

Recall fuses three rankings with reciprocal-rank fusion: BM25 over the text
(SQLite FTS5), cosine over the embedder's vectors, and recency. A memory that
is stored twice is reinforced instead of duplicated, and remembers who
endorsed it.
"""
from __future__ import annotations

import json
import time
from typing import Iterable, Optional

from .embed import Embedder, HashingEmbedder, content_words, cosine
from .store import Store

DUPLICATE = 0.86   # cosine above which two memories of a kind are the same thought
RRF_K = 60


class Memory:
    def __init__(self, store: Store, embedder: Optional[Embedder] = None):
        self.store = store
        self.embedder = embedder or HashingEmbedder()

    # -- writing ------------------------------------------------------------
    def remember(self, kind: str, text: str, author: str = "", session: str = "",
                 weight: float = 0.5, endorsers: Iterable[str] = ()) -> int:
        text = " ".join(text.split())
        if not text:
            return 0
        vec = self.embedder.embed(text)
        endorsers = sorted(set(endorsers) | ({author} if author else set()))
        twin = self._twin(kind, vec)
        if twin:
            merged = sorted(set(json.loads(twin["endorsers"])) | set(endorsers))
            self.store.run(
                "UPDATE memories SET weight=?, endorsers=?, last_used=? WHERE id=?",
                (min(1.0, max(twin["weight"], weight) + 0.1), json.dumps(merged),
                 time.time(), twin["id"]))
            return twin["id"]
        return self.store.run(
            "INSERT INTO memories(ts,kind,text,author,session,weight,endorsers,vec) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (time.time(), kind, text, author, session, weight, json.dumps(endorsers),
             json.dumps({str(k): round(v, 5) for k, v in vec.items()})))

    def _twin(self, kind: str, vec: dict) -> Optional[dict]:
        best, best_sim = None, DUPLICATE
        for row in self._live(kinds=[kind]):
            sim = cosine(vec, _vec(row))
            if sim >= best_sim:
                best, best_sim = row, sim
        return best

    def _live(self, kinds: Optional[list[str]] = None) -> list[dict]:
        sql = "SELECT * FROM memories WHERE superseded_by IS NULL"
        args: list = []
        if kinds:
            sql += f" AND kind IN ({','.join('?' * len(kinds))})"
            args += kinds
        return self.store.all(sql, args)

    # -- reading ------------------------------------------------------------
    def recall(self, query: str, k: int = 5, kinds: Optional[list[str]] = None,
               touch: bool = True) -> list[dict]:
        rows = {r["id"]: r for r in self._live(kinds)}
        if not rows:
            return []
        scores: dict[int, float] = {}

        def fuse(ranked: list[int], gain: float = 1.0) -> None:
            for rank, mid in enumerate(ranked):
                scores[mid] = scores.get(mid, 0.0) + gain / (RRF_K + rank + 1)

        terms = list(dict.fromkeys(content_words(query)))[:24]
        if terms:
            match = " OR ".join(f'"{t}"' for t in terms)
            try:
                hits = self.store.all(
                    "SELECT rowid FROM memories_fts WHERE memories_fts MATCH ? "
                    "ORDER BY bm25(memories_fts) LIMIT 50", (match,))
                fuse([h["rowid"] for h in hits if h["rowid"] in rows])
            except Exception:
                pass  # an FTS syntax edge case must never break recall

        qv = self.embedder.embed(query)
        if qv:
            sims = sorted(((cosine(qv, _vec(r)), mid) for mid, r in rows.items()),
                          reverse=True)
            fuse([mid for sim, mid in sims[:50] if sim > 0.02])

        if not scores:
            return []
        fuse(sorted(scores, key=lambda m: rows[m]["ts"], reverse=True), gain=0.3)
        ranked = sorted(scores, key=lambda m: scores[m] * (0.6 + 0.8 * rows[m]["weight"]),
                        reverse=True)[:k]
        if touch and ranked:
            self.store.run(
                f"UPDATE memories SET uses=uses+1, last_used=? WHERE id IN "
                f"({','.join('?' * len(ranked))})", (time.time(), *ranked))
        return [_public(rows[m]) for m in ranked]

    def recent(self, k: int = 10, kinds: Optional[list[str]] = None) -> list[dict]:
        rows = sorted(self._live(kinds), key=lambda r: r["ts"], reverse=True)[:k]
        return [_public(r) for r in rows]

    def count(self) -> int:
        return self.store.one(
            "SELECT COUNT(*) n FROM memories WHERE superseded_by IS NULL")["n"]

    # -- upkeep -------------------------------------------------------------
    def consolidate(self, decay: float = 0.97, floor: float = 0.05) -> dict:
        """Merge near-duplicates and let unused memories fade. No model call."""
        rows = sorted(self._live(), key=lambda r: (-r["weight"], r["id"]))
        merged = 0
        kept: list[dict] = []
        for row in rows:
            twin = next((k for k in kept if k["kind"] == row["kind"]
                         and cosine(_vec(k), _vec(row)) >= DUPLICATE), None)
            if twin:
                ends = sorted(set(json.loads(twin["endorsers"])) | set(json.loads(row["endorsers"])))
                twin["endorsers"] = json.dumps(ends)
                self.store.run("UPDATE memories SET endorsers=? WHERE id=?", (twin["endorsers"], twin["id"]))
                self.store.run("UPDATE memories SET superseded_by=? WHERE id=?", (twin["id"], row["id"]))
                merged += 1
            else:
                kept.append(row)
        faded = 0
        now = time.time()
        for row in kept:
            idle_days = (now - (row["last_used"] or row["ts"])) / 86400
            if idle_days < 1:
                continue
            w = max(floor, row["weight"] * decay ** idle_days)
            if w < row["weight"] - 1e-6:
                self.store.run("UPDATE memories SET weight=? WHERE id=?", (w, row["id"]))
                faded += 1
        return {"merged": merged, "faded": faded, "live": len(kept)}


def _vec(row: dict) -> dict:
    cached = row.get("_vec")
    if cached is None:
        cached = {int(k): v for k, v in json.loads(row["vec"] or "{}").items()}
        row["_vec"] = cached
    return cached


def _public(row: dict) -> dict:
    return {"id": row["id"], "kind": row["kind"], "text": row["text"],
            "author": row["author"], "session": row["session"], "ts": row["ts"],
            "weight": row["weight"], "endorsers": json.loads(row["endorsers"])}
