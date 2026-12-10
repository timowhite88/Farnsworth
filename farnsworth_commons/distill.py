"""
Turn the room's councils into training data for a student model.

Each decided council yields one supervised example (question -> winning
answer) and one preference pair for every answer the winner outranked, drawn
from the models' own ballots. Examples carry the consensus score so a trainer
can weight or filter them.
"""
from __future__ import annotations

import json
from pathlib import Path

from .store import Store


def export(store: Store, out_dir: str | Path, min_consensus: float = 0.5) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sft, prefs = [], []
    for row in store.all("SELECT * FROM councils WHERE consensus>=? ORDER BY ts", (min_consensus,)):
        r = json.loads(row["result"])
        winner, finals = r.get("winner"), r.get("finals") or {}
        if not winner or winner not in finals:
            continue
        sft.append({"messages": [{"role": "user", "content": r["question"]},
                                 {"role": "assistant", "content": finals[winner]}],
                    "weight": row["consensus"], "council": row["id"]})
        scores = r.get("scores") or {}
        for loser, text in finals.items():
            if loser != winner and scores.get(winner, 0) > scores.get(loser, 0):
                prefs.append({"prompt": r["question"], "chosen": finals[winner], "rejected": text,
                              "margin": round(scores[winner] - scores[loser], 3),
                              "council": row["id"]})
    for name, rows in (("sft.jsonl", sft), ("preferences.jsonl", prefs)):
        with open(out / name, "w", encoding="utf-8") as f:
            for item in rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {"sft": len(sft), "preferences": len(prefs), "dir": str(out)}
