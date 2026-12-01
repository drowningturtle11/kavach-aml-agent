"""Turns uploaded documents (PDF, Word, text, markdown, JSON) into regulation-library chunks."""
from __future__ import annotations

import io
import json
import re
from datetime import datetime
from pathlib import Path

CHUNK_WORDS = 180
OVERLAP_WORDS = 30


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", Path(name).stem).strip("-").upper()
    return (s[:18] or "DOC").rstrip("-")


def extract_text(name: str, data: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    if ext == ".docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in d.paragraphs if p.text.strip())
    if ext in (".txt", ".md"):
        return data.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {ext}. Use PDF, DOCX, TXT, MD or JSON.")


def chunk_text(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) <= 1:  # PDFs often lose blank lines: fall back to sentences
        paras = [s.strip() for s in re.split(r"(?<=[.;:])\s+", text) if s.strip()]
    chunks, cur = [], []
    for p in paras:
        words = p.split()
        if cur and len(cur) + len(words) > CHUNK_WORDS:
            chunks.append(" ".join(cur))
            cur = cur[-OVERLAP_WORDS:]
        cur += words
        while len(cur) > CHUNK_WORDS * 1.5:  # very long paragraph
            chunks.append(" ".join(cur[:CHUNK_WORDS]))
            cur = cur[CHUNK_WORDS - OVERLAP_WORDS:]
    if cur and len(" ".join(cur)) > 40:
        chunks.append(" ".join(cur))
    return chunks


def _title(chunk: str) -> str:
    first = re.split(r"(?<=[.;:])\s", chunk, maxsplit=1)[0]
    return (first[:90] + "...") if len(first) > 90 else first


def file_to_docs(name: str, data: bytes, existing_ids: set) -> list[dict]:
    """Returns library entries. JSON files in the library's own format are imported as-is."""
    if Path(name).suffix.lower() == ".json":
        items = json.loads(data.decode("utf-8"))
        items = items if isinstance(items, list) else [items]
        out = []
        for it in items:
            if not isinstance(it, dict) or "text" not in it:
                continue
            it.setdefault("id", f"UP-{_slug(name)}-{len(out) + 1:02d}")
            it.setdefault("title", _title(it["text"]))
            it.setdefault("source", f"{name} (uploaded)")
            it.setdefault("tags", [])
            it["type"] = "uploaded"
            it["uploaded_file"] = name
            out.append(it)
        return [d for d in out if d["id"] not in existing_ids]
    text = extract_text(name, data)
    if len(text.strip()) < 50:
        raise ValueError("No readable text found (a scanned PDF needs OCR first).")
    slug, now = _slug(name), datetime.now().isoformat(timespec="seconds")
    docs = []
    for i, ch in enumerate(chunk_text(text), 1):
        did = f"UP-{slug}-{i:02d}"
        n = 2
        while did in existing_ids:
            did = f"UP-{slug}{n}-{i:02d}"; n += 1
        docs.append({"id": did, "source": f"{name} (uploaded), part {i}", "type": "uploaded", "title": _title(ch),
                     "text": ch, "tags": [], "uploaded_file": name, "uploaded_at": now})
    return docs


class UserLibrary:
    """Uploaded documents, kept in one JSON file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def save(self, docs):
        self.path.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")

    def add(self, docs):
        self.save(self.load() + docs)

    def remove_file(self, name):
        self.save([d for d in self.load() if d.get("uploaded_file") != name])
