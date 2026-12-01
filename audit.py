"""Tamper-evident audit trail (hash chain) and case-result store."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def _last_hash(self):
        last = "GENESIS"
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = json.loads(line)["hash"]
        return last

    def log(self, actor: str, action: str, alert_id: str, payload: dict):
        rec = {"ts": datetime.now().isoformat(timespec="seconds"), "actor": actor, "action": action,
               "alert_id": alert_id, "payload": payload, "prev_hash": self._last_hash()}
        rec["hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def entries(self):
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def verify(self):
        prev = "GENESIS"
        for i, rec in enumerate(self.entries()):
            body = {k: v for k, v in rec.items() if k != "hash"}
            if rec["prev_hash"] != prev:
                return False, f"Chain broken at entry {i + 1}: prev_hash mismatch"
            h = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if h != rec["hash"]:
                return False, f"Entry {i + 1} was modified after it was written"
            prev = rec["hash"]
        return True, f"All {len(self.entries())} entries intact"


class CaseStore:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def save(self, result: dict):
        (self.folder / f"{result['alert_id']}.json").write_text(json.dumps(result, ensure_ascii=False, default=str, indent=1),
                                                                encoding="utf-8")

    def load(self, alert_id: str):
        p = self.folder / f"{alert_id}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def all(self):
        return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.folder.glob("*.json"))}

    def clear(self):
        for p in self.folder.glob("*.json"):
            p.unlink()
