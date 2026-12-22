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
import unicodedata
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
        section: str | list[str] | None = None,
        k: int = 5,
        max_chars: int | None = None,
    ) -> dict:
        k = max(1, min(k, 10))
        sections = {section} if isinstance(section, str) else set(section or [])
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
            if sections and row["section_type"] not in sections:
                continue
            if not sections and row["section_type"] in NON_CONTENT_SECTIONS:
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

    # ---------- brief ----------

    # (section type, max chunks): the order a reader wants a paper in.
    BRIEF_PLAN = [
        ("abstract", 1), ("method", 2), ("experiments", 1), ("results", 2),
        ("discussion", 1), ("limitations", 2), ("future_work", 1), ("conclusion", 1),
    ]

    def brief(self, paper_id: str, chunks_per_section: int | None = None) -> dict:
        """Abstract, method, results, limitations, future work and conclusion of one
        paper, read straight from the stored chunks (no search). Sections the parser
        did not find are listed in `missing`, never filled in."""
        p = self.db.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        if p is None:
            ids = [r[0] for r in self.db.execute("SELECT id FROM papers ORDER BY id")]
            return {"error": f"No paper with id '{paper_id}'.", "available_ids": ids}
        out, missing = [], []
        for stype, default_n in self.BRIEF_PLAN:
            n = chunks_per_section or default_n
            rows = self.db.execute(
                "SELECT section_title, page_start, page_end, text FROM chunks"
                " WHERE paper_id = ? AND section_type = ? ORDER BY id LIMIT ?",
                (paper_id, stype, n),
            ).fetchall()
            if not rows:
                missing.append(stype)
                continue
            total = self.db.execute(
                "SELECT COUNT(*) FROM chunks WHERE paper_id = ? AND section_type = ?", (paper_id, stype)
            ).fetchone()[0]
            out.append({
                "section_type": stype,
                "section": rows[0]["section_title"],
                "pages": _pages(rows[0]["page_start"], max(r["page_end"] for r in rows)),
                "text": "\n\n".join(r["text"] for r in rows),
                **({"truncated": f"showing {len(rows)} of {total} passages; use search_papers with section='{stype}' for the rest"}
                   if total > len(rows) else {}),
            })
        res = {
            "paper_id": paper_id, "title": p["title"], "authors": p["authors"] or None,
            "year": p["year"], "pages": p["page_count"], "sections": out,
        }
        if missing:
            res["missing"] = missing
            res["note"] = ("These sections were not found in the PDF (many papers fold limitations into "
                           "the discussion or conclusion). Use search_papers to look for them; do not guess.")
        return res

    # ---------- check against papers ----------

    # Words that often introduce a negative or limiting finding.
    CUES = re.compile(
        r"\b(fails?|failed|drops?|dropped|degrad\w*|worse|poor(?:ly)?|struggles?|unable|cannot|can't|"
        r"limitations?|only works?|does not generali[sz]e|overfit\w*|not robust|sensitive to|"
        r"inferior|deteriorat\w*|unfortunately|suffers?|underperform\w*|lower than|falls? short)\b", re.I)
    CONFLICT_SECTIONS = ["results", "experiments", "discussion", "limitations", "future_work"]

    _SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(])")
    _SIZE = re.compile(
        r"(?:(?:fewer|less|more) than |over |under |only |about |around |approximately |up to )?"
        r"\d[\d,\.]*\s?[kKmM]?\+?\s+(?:images|samples|instances|examples|traces|cases|incidents|services|"
        r"microservices|nodes|requests|users|records|logs|faults|failures|papers|parameters|epochs|GPUs|"
        r"training (?:samples|examples|images))")
    _SETTING = re.compile(
        r"\b(?:learning rate|batch size|epochs?|dropout|threshold|window size|temperature|top-?k|"
        r"hidden (?:size|dimension)|layers)\s*(?:=|of|was|is|to|:)?\s*\d[\d\.e\-]*", re.I)
    _DATASET = re.compile(
        r"\b([A-Z][\w\-]*(?:[ \-][A-Z0-9][\w\-]*)?)\s+(?:dataset|data set|benchmark|testbed|test bed)\b"
        r"|\b(?:dataset|benchmark|testbed)s?\s+(?:called|named|such as|like|including)?\s*([A-Z][\w\-]+)")

    @classmethod
    def conditions_hint(cls, text: str) -> dict:
        """Datasets, sizes and settings mentioned in a passage, found by regex.
        Hints for the reader to compare with their own setup, not facts."""
        ds = [a or b for a, b in cls._DATASET.findall(text)]
        ds = [d for d in ds if d.lower() not in {"the", "this", "our", "a", "each", "and", "that", "such"}]
        def uniq(xs):
            seen, out = set(), []
            for x in xs:
                x = " ".join(x.split())
                if x.lower() not in seen:
                    seen.add(x.lower()); out.append(x)
            return out[:5]
        return {k: v for k, v in {
            "datasets": uniq(ds),
            "sizes": uniq(cls._SIZE.findall(text)),
            "settings": uniq(cls._SETTING.findall(text)),
        }.items() if v}

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", text)} - STOPWORDS

    @classmethod
    def best_quote(cls, passage: str, query_terms: set[str], max_chars: int = 600, prefer_cues: bool = False) -> str:
        """The sentences of a passage that overlap the query most, verbatim apart from
        PDF ligatures (fi, fl) being expanded. Non-adjacent sentences are joined with ' [...] '."""
        passage = unicodedata.normalize("NFKC", passage)
        sents = [x.strip() for x in cls._SENT.split(passage) if len(x.strip()) > 25]
        if not sents:
            return passage[:max_chars]
        scored = []
        for i, sn in enumerate(sents):
            overlap = len(cls._terms(sn) & query_terms)
            bonus = 0.0
            if cls.CUES.search(sn) and overlap:
                bonus = 3.0 if prefer_cues else 0.5
            scored.append((overlap + bonus, i))
        picked = sorted(i for _, i in sorted(scored, key=lambda t: (-t[0], t[1]))[:2])
        quote, last = "", None
        for i in picked:
            quote += (" [...] " if last is not None and i != last + 1 else " " if quote else "") + sents[i]
            last = i
        return quote if len(quote) <= max_chars else quote[:max_chars].rsplit(" ", 1)[0] + " …"

    @staticmethod
    def _code_terms(code: str) -> str:
        """Imports, class and function names, and hyperparameter assignments from a snippet."""
        found = re.findall(r"^\s*(?:from|import)\s+([\w\.]+)", code, re.M)
        found += re.findall(r"\b(?:class|def)\s+(\w+)", code)
        found += [f"{a} {b}" for a, b in re.findall(r"\b(\w*(?:lr|rate|epoch|batch|size|dropout|layer|thresh|window|k)\w*)\s*[=:]\s*([\d\.e\-]+)", code, re.I)]
        found += re.findall(r"\b(?:nn|torch|tf|keras|sklearn)\.([A-Z]\w+)", code)
        seen, out = set(), []
        for f in found:
            if f.lower() not in seen:
                seen.add(f.lower()); out.append(f)
        return " ".join(out[:25])

    def check(self, description: str, code: str | None = None, paper_ids: list[str] | None = None, k: int = 5) -> dict:
        """Collect evidence from the papers about a design or code choice.

        Two searches: one over every section, one over results / limitations /
        discussion, where conflicts usually sit. Passages are sorted into
        `may_support` and `may_conflict` by a simple rule (section + cue words),
        which is a hint only: the calling model reads the quotes and decides.
        """
        extra = self._code_terms(code) if code else ""
        query = f"{description} {extra}".strip()
        qterms = self._terms(query)
        broad = self.search(query, paper_ids=paper_ids, k=k)
        focused = self.search(query, paper_ids=paper_ids, section=self.CONFLICT_SECTIONS, k=k)

        seen: set[tuple] = set()
        support: list[dict] = []
        conflict: list[dict] = []
        for r in broad["results"] + focused["results"]:
            key = (r["paper_id"], r["pages"], r["section_type"], r["text"][:60])
            if key in seen:
                continue
            seen.add(key)
            # A sentence that both overlaps the question (2+ terms) and carries a cue word.
            cue_sents = [x for x in self._SENT.split(unicodedata.normalize("NFKC", r["text"]))
                         if self.CUES.search(x) and len(self._terms(x) & qterms) >= 2]
            cues = sorted({m.group(0).lower() for x in cue_sents for m in self.CUES.finditer(x)})
            conflicty = r["section_type"] in ("limitations", "future_work") or (
                r["section_type"] in self.CONFLICT_SECTIONS and bool(cue_sents))
            item = {
                "paper_id": r["paper_id"], "paper": r["paper_title"], "year": r["year"],
                "section": r["section"], "section_type": r["section_type"], "pages": r["pages"],
                "quote": self.best_quote(r["text"], qterms, prefer_cues=conflicty),
                "conditions_hint": self.conditions_hint(r["text"]),
                **({"similarity": r["similarity"]} if "similarity" in r else {}),
                **({"cue_words": cues[:6]} if conflicty and cues else {}),
            }
            (conflict if conflicty else support).append(item)

        out = {
            "checked": description,
            "search_mode": broad["search_mode"],
            "may_support": support,
            "may_conflict": conflict,
            "how_to_use": (
                "These lists are a first sort by section and cue words, not a judgement. Read each quote, "
                "compare its conditions_hint (dataset, size, settings) with the student's own setup, and word "
                "any concern as a condition (\"Paper X found ... on <setting> (p. N); yours differs, so it may "
                "not apply\"). Cite only paper and pages given here."
            ),
        }
        if not support and not conflict:
            out["note"] = "No passage in the loaded papers matched this. Say the papers don't cover it; do not answer from memory as if they did."
        return out
