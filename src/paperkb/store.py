"""The per-project knowledge base: <project>/.paperkb/kb.sqlite plus files.

Layout:
    .paperkb/
      papers/<id>.pdf        copy of the original PDF
      parsed/<id>.json       sections, chunks and page numbers (worth committing)
      kb.sqlite              metadata, chunks, keyword index, vectors

Search is hybrid: SQLite FTS5 (BM25) for exact terms plus cosine similarity
over local embeddings, merged with reciprocal rank fusion (RRF).
Vectors are kept as float32 blobs and searched with numpy. For a student's
10 to 100 papers (a few thousand chunks) this takes milliseconds, and it
avoids loading SQLite extensions, which some Python builds (notably the
macOS system Python) don't allow.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .embed import Embedder
from .parse import NON_CONTENT_SECTIONS, parse_pdf

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    authors     TEXT,
    year        INTEGER,
    page_count  INTEGER,
    file_name   TEXT NOT NULL,
    file_hash   TEXT NOT NULL UNIQUE,
    added_at    TEXT NOT NULL,
    warnings    TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS sections (
    id           INTEGER PRIMARY KEY,
    paper_id     TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    section_type TEXT NOT NULL,
    title        TEXT NOT NULL,
    page_start   INTEGER NOT NULL,
    page_end     INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id            INTEGER PRIMARY KEY,
    paper_id      TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    section_type  TEXT NOT NULL,
    section_title TEXT NOT NULL,
    page_start    INTEGER NOT NULL,
    page_end      INTEGER NOT NULL,
    text          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_paper ON chunks(paper_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS chunk_vectors (
    chunk_id  INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    model     TEXT NOT NULL,
    embedding BLOB NOT NULL
);
"""

STOPWORDS = set(
    "a an and are as at be but by can do does for from has have how i in is it its "
    "of on or that the their this to was what when where which who why will with "
    "paper papers my our we you".split()
)

RRF_K = 60
# Meaning-only hits below this cosine similarity are dropped. 0 keeps all;
# tune it on real papers (see PLAN.md) so off-topic questions return nothing.
# Calibrated on 17 real RCA papers with bge-small: unrelated questions ("pizza dough",
# "capital of France") scored 0.49-0.60 at best, on-topic ones 0.675 and up.
# Questions close to the topic but not covered (e.g. "ResNet-50 on ImageNet", 0.72)
# still pass; the agent rules (AGENTS.md) handle those. Set 0 to turn off.
MIN_SIMILARITY = float(os.environ.get("PAPERKB_MIN_SIMILARITY", "0.62"))


def _slug(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:max_len].rstrip("-")) or "paper"


def _pages(a: int, b: int) -> str:
    return f"p. {a}" if a == b else f"pp. {a}-{b}"


class KnowledgeBase:
    def __init__(self, project_root: str | Path, embedder: Embedder | None = None):
        self.root = Path(project_root).expanduser().resolve()
        self.dir = self.root / ".paperkb"
        self.embedder = embedder or Embedder()
        self._db: sqlite3.Connection | None = None

    # ---------- setup ----------

    @property
    def db(self) -> sqlite3.Connection:
        if self._db is None:
            (self.dir / "papers").mkdir(parents=True, exist_ok=True)
            (self.dir / "parsed").mkdir(parents=True, exist_ok=True)
            # The MCP SDK runs each tool call in a worker thread, so the connection
            # must work across threads; server.py serialises access with a lock.
            self._db = sqlite3.connect(self.dir / "kb.sqlite", check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.executescript(SCHEMA)
            gi = self.dir / ".gitignore"
            if not gi.exists():
                gi.write_text("# PDFs and the index can be rebuilt; parsed/ is worth committing\npapers/\nkb.sqlite\n")
        return self._db

    # ---------- adding papers ----------

    def _resolve_inputs(self, paths: list[str]) -> tuple[list[Path], list[dict]]:
        files: list[Path] = []
        errors: list[dict] = []
        for raw in paths:
            p = Path(raw).expanduser()
            if not p.is_absolute():
                p = self.root / p
            if p.is_dir():
                found = sorted(x for x in p.rglob("*") if x.suffix.lower() == ".pdf" and ".paperkb" not in x.parts)
                if not found:
                    errors.append({"path": raw, "error": "folder has no PDF files"})
                files.extend(found)
            elif p.is_file() and p.suffix.lower() == ".pdf":
                files.append(p)
            elif p.is_file():
                errors.append({"path": raw, "error": "not a PDF"})
            else:
                errors.append({"path": raw, "error": "file or folder not found"})
        return files, errors

    def _new_id(self, base: str) -> str:
        pid, n = base, 2
        while self.db.execute("SELECT 1 FROM papers WHERE id = ?", (pid,)).fetchone():
            pid, n = f"{base}-{n}", n + 1
        return pid

    def _delete_paper(self, pid: str) -> None:
        for row in self.db.execute("SELECT id, text FROM chunks WHERE paper_id = ?", (pid,)).fetchall():
            self.db.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', ?, ?)",
                (row["id"], row["text"]),
            )
        self.db.execute("DELETE FROM papers WHERE id = ?", (pid,))

    def add_papers(self, paths: list[str]) -> dict:
        files, errors = self._resolve_inputs(paths)
        results = []
        for f in files:
            try:
                results.append(self._add_one(f))
            except Exception as e:
                errors.append({"path": str(f), "error": f"{e.__class__.__name__}: {e}"})
            self.db.commit()
        embedded, embed_note = self._embed_missing()
        self.db.commit()
        return {
            "added": [r for r in results if r["status"] in ("added", "updated")],
            "unchanged": [r for r in results if r["status"] == "unchanged"],
            "errors": errors,
            "chunks_embedded": embedded,
            "search_mode": "hybrid" if self.embedder.available else "keyword-only",
            **({"note": embed_note} if embed_note else {}),
        }

    def _add_one(self, path: Path) -> dict:
        from .parse import file_sha256

        h = file_sha256(path)
        row = self.db.execute("SELECT id, title FROM papers WHERE file_hash = ?", (h,)).fetchone()
        if row:
            return {"id": row["id"], "title": row["title"], "status": "unchanged"}

        parsed = parse_pdf(path)
        old = self.db.execute("SELECT id FROM papers WHERE file_name = ?", (path.name,)).fetchone()
        if old:  # same file name, new content: re-parse in place
            pid, status = old["id"], "updated"
            self._delete_paper(pid)
        else:
            pid, status = self._new_id(_slug(path.stem)), "added"

        self.db.execute(
            "INSERT INTO papers(id, title, authors, year, page_count, file_name, file_hash, added_at, warnings)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (
                pid, parsed.title, parsed.authors, parsed.year, parsed.page_count,
                path.name, h, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                json.dumps(parsed.warnings),
            ),
        )
        for s in parsed.sections:
            self.db.execute(
                "INSERT INTO sections(paper_id, section_type, title, page_start, page_end) VALUES (?,?,?,?,?)",
                (pid, s.section_type, s.title, s.page_start, s.page_end),
            )
        for c in parsed.chunks:
            cur = self.db.execute(
                "INSERT INTO chunks(paper_id, section_type, section_title, page_start, page_end, text)"
                " VALUES (?,?,?,?,?,?)",
                (pid, c.section_type, c.section_title, c.page_start, c.page_end, c.text),
            )
            self.db.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", (cur.lastrowid, c.text))

        dest = self.dir / "papers" / f"{pid}.pdf"
        if path.resolve() != dest.resolve():
            shutil.copy2(path, dest)
        (self.dir / "parsed" / f"{pid}.json").write_text(json.dumps(parsed.to_json(), indent=1))

        return {
            "id": pid,
            "title": parsed.title,
            "authors": parsed.authors or None,
            "year": parsed.year,
            "page_count": parsed.page_count,
            "sections_found": sorted({s.section_type for s in parsed.sections}),
            "chunks": len(parsed.chunks),
            "warnings": parsed.warnings,
            "status": status,
        }

    def _embed_missing(self) -> tuple[int, str | None]:
        """Embed every chunk that has no vector yet (also heals a KB built offline)."""
        if not self.embedder.available:
            return 0, f"{self.embedder.error}. Search still works by keywords; run add_papers again once the model can download to add vectors."
        rows = self.db.execute(
            "SELECT c.id, c.text FROM chunks c LEFT JOIN chunk_vectors v ON v.chunk_id = c.id"
            " WHERE v.chunk_id IS NULL"
        ).fetchall()
        if not rows:
            return 0, None
        vecs = self.embedder.embed_passages([r["text"] for r in rows])
        self.db.executemany(
            "INSERT INTO chunk_vectors(chunk_id, model, embedding) VALUES (?,?,?)",
            [(r["id"], self.embedder.model_name, np.asarray(v, dtype=np.float32).tobytes()) for r, v in zip(rows, vecs)],
        )
        return len(rows), None

    # ---------- reading ----------

    def list_papers(self) -> list[dict]:
        out = []
        for p in self.db.execute("SELECT * FROM papers ORDER BY added_at, id").fetchall():
            n_chunks, n_vec = self.db.execute(
                "SELECT COUNT(c.id), COUNT(v.chunk_id) FROM chunks c"
                " LEFT JOIN chunk_vectors v ON v.chunk_id = c.id WHERE c.paper_id = ?",
                (p["id"],),
            ).fetchone()
            secs = [r[0] for r in self.db.execute(
                "SELECT DISTINCT section_type FROM sections WHERE paper_id = ? ORDER BY page_start", (p["id"],)
            )]
            out.append({
                "id": p["id"],
                "title": p["title"],
                "authors": p["authors"] or None,
                "year": p["year"],
                "pages": p["page_count"],
                "sections": secs,
                "status": "indexed" if n_chunks and n_vec == n_chunks else "keyword-only",
                "warnings": json.loads(p["warnings"]),
            })
        return out

    def _keyword_hits(self, question: str, limit: int) -> list[int]:
        terms = [t for t in re.findall(r"[\w][\w\-\.]*[\w]|[\w]", question) if t.lower() not in STOPWORDS]
        if not terms:
            return []
        query = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
        try:
            rows = self.db.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                (query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [r[0] for r in rows]

    def _vector_hits(self, question: str, limit: int) -> tuple[list[int], dict[int, float]]:
        if not self.embedder.available:
            return [], {}
        rows = self.db.execute("SELECT chunk_id, embedding FROM chunk_vectors").fetchall()
        if not rows:
            return [], {}
        ids = np.array([r[0] for r in rows])
        mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        q = np.asarray(self.embedder.embed_query(question), dtype=np.float32)
        sims = mat @ q / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q) + 1e-9)
        top = [i for i in np.argsort(-sims)[:limit] if sims[i] >= MIN_SIMILARITY]
        # Similarity for every chunk, so keyword-only hits can be checked too.
        return [int(ids[i]) for i in top], {int(c): float(s) for c, s in zip(ids, sims)}

    def search(
        self,
        question: str,
        paper_ids: list[str] | None = None,
        section: str | None = None,
        k: int = 5,
        max_chars: int | None = None,
    ) -> dict:
        k = max(1, min(k, 10))
        pool = max(50, k * 10)  # over-fetch so filters still leave enough hits
        kw = self._keyword_hits(question, pool)
        vec, sims = self._vector_hits(question, pool)

        scores: dict[int, float] = {}
        matched: dict[int, set[str]] = {}
        for name, hits in (("keyword", kw), ("meaning", vec)):
            for rank, cid in enumerate(hits):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
                matched.setdefault(cid, set()).add(name)

        results = []
        for cid in sorted(scores, key=scores.get, reverse=True):
            row = self.db.execute(
                "SELECT c.*, p.title AS paper_title, p.year FROM chunks c JOIN papers p ON p.id = c.paper_id WHERE c.id = ?",
                (cid,),
            ).fetchone()
            if row is None:
                continue
            if paper_ids and row["paper_id"] not in paper_ids:
                continue
            if section and row["section_type"] != section:
                continue
            if not section and row["section_type"] in NON_CONTENT_SECTIONS:
                continue
            # A keyword hit on a common word ("make", "model") in an unrelated passage.
            if sims and sims.get(cid, 0.0) < MIN_SIMILARITY:
                continue
            text = row["text"]
            results.append({
                "paper_id": row["paper_id"],
                "paper_title": row["paper_title"],
                "year": row["year"],
                "section": row["section_title"],
                "section_type": row["section_type"],
                "pages": _pages(row["page_start"], row["page_end"]),
                "score": round(scores[cid], 4),
                "matched_by": sorted(matched[cid]),
                **({"similarity": round(sims[cid], 3)} if cid in sims else {}),
                # Whole passage by default: chunks are already ~350 words, and cutting
                # them hid the answer in 86% of passages on real papers.
                "text": text if max_chars is None or len(text) <= max_chars else text[:max_chars] + " …",
            })
            if len(results) >= k:
                break

        out = {
            "question": question,
            "search_mode": "hybrid" if sims else "keyword-only",
            "results": results,
        }
        if not results:
            out["note"] = (
                "No passages matched. Try other words, drop the section filter, or check list_papers. "
                "Do not answer from memory as if the papers said it."
            )
        return out
