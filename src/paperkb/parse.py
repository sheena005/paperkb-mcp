"""Turn a PDF into pages, sections and section-aware chunks.

MVP parser: pypdf (BSD licence, pure Python, tiny install).
Known weakness: two-column papers can come out with jumbled reading order,
and tables lose structure. The plan is to plug Docling in behind the same
`parse_pdf` interface (see PLAN.md), so nothing else has to change.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pypdf import PdfReader

# Section headings we recognise, mapped to a normalised section type.
# Order matters: the first pattern that matches wins.
SECTION_PATTERNS: list[tuple[str, str]] = [
    ("abstract", r"abstract"),
    ("introduction", r"introduction"),
    ("related_work", r"related\s+work|background|literature\s+(review|survey)"),
    ("method", r"methods?|methodology|approach|proposed\s+(method|system|model|approach)|system\s+(design|architecture)|model"),
    ("experiments", r"experiments?|experimental\s+(setup|results)|evaluation|implementation"),
    ("results", r"results?(\s+and\s+discussion)?|findings"),
    ("discussion", r"discussion|analysis"),
    ("limitations", r"limitations?|threats\s+to\s+validity"),
    ("future_work", r"future\s+(work|directions?|scope)"),
    ("conclusion", r"conclusions?(\s+and\s+future\s+work)?|concluding\s+remarks"),
    ("references", r"references|bibliography"),
    ("acknowledgements", r"acknowledge?ments?"),
    ("appendix", r"appendix.*"),
]

# Optional numbering before a heading: "1", "2.1", "IV.", "A."
_NUM = r"(?:(?:\d+(?:\.\d+)*|[IVXLC]+|[A-H])\.?\s+)?"
_HEADING_RES = [
    (stype, re.compile(rf"^\s*{_NUM}(?:{pat})\s*:?\s*$", re.IGNORECASE))
    for stype, pat in SECTION_PATTERNS
]

# Sections we keep in the database but leave out of search by default.
NON_CONTENT_SECTIONS = {"references", "acknowledgements"}

# Numbered top-level headings that aren't a standard name ("5 ROOT CAUSE ANALYSIS",
# "IV. TRACE-BASED ROOT CAUSE ANALYSIS"), common in surveys. Their type comes from
# keywords; the rest are "body". Checked in this order.
_KEYWORD_TYPES: list[tuple[str, re.Pattern]] = [
    (stype, re.compile(pat, re.IGNORECASE))
    for stype, pat in [
        ("limitations", r"limitation|threats to validity"),
        ("future_work", r"\bfuture\b"),
        ("conclusion", r"conclu"),
        ("results", r"\bresults?\b|\bfindings\b"),
        ("experiments", r"experiment|evaluation|benchmark|dataset|case stud"),
        ("method", r"method|approach|framework|\bdesign\b|architecture|\bmodel\b|algorithm"),
        ("related_work", r"related|background|preliminar|literature"),
        ("discussion", r"discussion|lessons|insights?\b|open issues|challenges"),
    ]
]
_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10,
          "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15}
_NUMBERED_RE = re.compile(r"^\s*(?:(\d{1,2})\.?|([IVX]{1,4})\.)\s+(\S.*)$")


def _fix_spaced_caps(line: str) -> str:
    """IEEE small caps come out as "V. E VA L UAT I O N" or "V. C ONCLUSION"."""
    if not line.isupper() or len(line) > 80:
        return line
    m = re.match(r"^(\s*(?:\d{1,2}|[IVX]{1,4}|[A-H])\.?\s+)(.*)$", line)
    head, rest = (m.group(1), m.group(2)) if m else ("", line)
    # Glue runs of 3+ pieces of 1-3 letters ("E VA L UAT I O N"), but not real
    # short words like "OF" or "AND" next to normal words.
    toks = rest.split(" ")
    out, run = [], []
    for tok in toks + [""]:
        if tok and len(tok) <= 3 and tok.isalpha():
            run.append(tok)
            continue
        out.append("".join(run) if len(run) >= 3 else " ".join(run)) if run else None
        run = []
        if tok:
            out.append(tok)
    rest = " ".join(x for x in out if x)
    rest = re.sub(r"^([B-HJ-Z]) (?=[A-Z]{3,})", r"\1", rest)  # "C ONCLUSION" (not "A"/"I")
    return head + rest


def _numbered_heading(line: str) -> tuple[int, str] | None:
    """(number, heading text) if the line looks like a numbered top-level heading."""
    m = _NUMBERED_RE.match(line)
    if not m or len(line) > 80:
        return None
    num = int(m.group(1)) if m.group(1) else _ROMAN.get(m.group(2))
    rest = m.group(3).strip()
    words = rest.split()
    if num is None or not 1 <= len(words) <= 9:
        return None
    if re.search(r"[,;:\[\]]|\b(19|20)\d\d\b", rest) or rest.endswith((".", ",")):
        return None
    if not words[0][0].isupper() or not any(len(w) >= 3 for w in words):
        return None
    return num, rest


def _heading_number(line: str) -> int | None:
    m = _NUMBERED_RE.match(line)
    if not m:
        return None
    return int(m.group(1)) if m.group(1) else _ROMAN.get(m.group(2))


def _type_from_keywords(text: str) -> str:
    for stype, rx in _KEYWORD_TYPES:
        if rx.search(text):
            return stype
    return "body"


# Headings that papers often leave unnumbered even when the rest are numbered.
_UNNUMBERED_OK = {"abstract", "introduction", "references", "acknowledgements", "appendix",
                  "limitations", "future_work", "conclusion"}

# Marks of a reference-list entry: page ranges, "In: Proceedings", DOIs, "(2021)."
# Body text averages under 0.5 per 100 words (max 4 on 17 real papers); reference lists ~3+.
_REF_MARKS = re.compile(
    r"\bpp\.\s?\d+\s?[–-]\s?\d+|\b\d+\(\d+\),?\s?(?:pp\.\s?)?\d+\s?[–-]\s?\d+|\bIn:? Proc(?:eedings|\.)"
    r"|\bin Proc\.|d\s?o\s?i\s?\.\s?o\s?r\s?g|\bdoi:|\(\d{4}[a-z]?\)\.|\bvol\.\s?\d+",
    re.IGNORECASE,
)
_REF_DENSITY = 2.5  # marks per 100 words


@dataclass
class Chunk:
    section_type: str
    section_title: str
    page_start: int  # 1-based, as printed in a PDF viewer
    page_end: int
    text: str


@dataclass
class Section:
    section_type: str
    title: str
    page_start: int
    page_end: int


@dataclass
class ParsedPaper:
    title: str
    authors: str
    year: int | None
    page_count: int
    file_hash: str
    sections: list[Section] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def classify_heading(line: str) -> str | None:
    """Return a section type if this line looks like a section heading."""
    if len(line) > 60 or len(line.split()) > 7:
        return None
    for stype, rx in _HEADING_RES:
        if rx.match(line):
            return stype
    return None


_XPLORE_STAMP = re.compile(r"Authorized licensed use limited to:.*?Restrictions apply\.?", re.DOTALL)
_APPENDIX_RE = re.compile(r"^\s*[A-H](?:\.\d+)*\.?\s+(\S.*)$")
_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "via", "vs", "with"}


def _is_appendix_heading(line: str) -> bool:
    """A lettered heading such as "A.7 DETAILS OF EVALUATION" or "B Datasets".

    Strict on purpose, because it is only checked inside the reference list,
    where lines like "A deep neural network for ..." are wrapped citations.
    """
    m = _APPENDIX_RE.match(line)
    if not m or len(line) > 80:
        return False
    rest = m.group(1).strip()
    words = rest.split()
    if not 1 <= len(words) <= 8 or re.search(r"[,;]|\b(19|20)\d\d\b", rest) or rest.endswith((".", ",")):
        return False
    if not any(len(re.sub(r"\W", "", w)) >= 3 for w in words):  # "A Q B A J" (chart labels)
        return False
    return words[0][0].isupper() and all(
        w.lower() in _SMALL_WORDS or not w[0].isalpha() or w[0].isupper() for w in words
    )


# Lines that are page furniture, not a title: venue headers, arXiv stamps, DOIs,
# "Cluster Computing (2026) 29:309", file names left in PDF metadata.
_JUNK_TITLE = re.compile(
    r"^(arxiv|https?:|www\.|doi\b|preprint|published as|in proceedings|proceedings of|journal of|"
    r"ieee transactions|acm transactions|vol\.|©|copyright|microsoft word|untitled)"
    r"|\(\d{4}\)\s*\d+\s*:\s*\d+|conference paper|\.(pdf|docx?|tex)$",
    re.IGNORECASE,
)


def _clean_title(t: str) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"(\w)- ([a-z])", r"\1\2", t)        # "detec- tion" -> "detection"
    t = re.sub(r"([A-Z])- ([A-Z]{2,})", r"\1\2", t)  # "LO- CATE" -> "LOCATE"
    t = re.sub(r"(\w)- (\w)", r"\1-\2", t)          # "Multi- Agent" -> "Multi-Agent"
    words = t.split()
    # Drop page numbers in front, and drop-cap letters or page numbers at the end
    # (IEEE puts the big first letter of the introduction next to the title).
    while words and words[0].isdigit():
        words.pop(0)
    while words and (len(words[-1]) == 1 or words[-1].isdigit()):
        words.pop()
    return " ".join(words)


def _plausible_title(t: str) -> bool:
    words = t.split()
    return (
        3 <= len(words) <= 35
        and not _JUNK_TITLE.search(t)
        and sum(len(w) == 1 for w in words) / len(words) < 0.25  # small caps come out as "C L L M"
    )


def _largest_font_text(page) -> str:
    """Text set in the largest font on the page: usually the title."""
    frags: list[tuple[float, str]] = []

    def visit(text, cm, tm, font, size):
        eff = abs(size * tm[3] * cm[3]) or abs(size * tm[0] * cm[0])
        if text.strip():
            frags.append((round(eff, 1), text))

    try:
        page.extract_text(visitor_text=visit)
    except Exception:
        return ""
    sizes = [s for s, t in frags if len(t.strip()) > 1]
    if not sizes:
        return ""
    biggest = max(sizes)
    return " ".join(t.strip() for s, t in frags if s >= biggest * 0.92)


def _guess_title(reader: PdfReader, first_page_lines: list[str], fallback: str) -> str:
    # 1. PDF metadata, when it holds a real title.
    meta = reader.metadata
    if meta and meta.title and _plausible_title(_clean_title(meta.title)):
        return _clean_title(meta.title)
    # 2. The largest text on page 1 (works even when pypdf reads the page out of order).
    if reader.pages:
        big = _clean_title(_largest_font_text(reader.pages[0]))
        if _plausible_title(big):
            return big
    # 3. The first line that isn't page furniture, joined with its continuation lines.
    lines = [ln.strip() for ln in first_page_lines[:15]]
    for i, s in enumerate(lines):
        if len(s) > 10 and not _JUNK_TITLE.search(s):
            parts = [s]
            for nxt in lines[i + 1 : i + 3]:
                if parts[-1].endswith("-") or (parts[-1].isupper() and nxt.isupper()):
                    parts.append(nxt)
                else:
                    break
            t = _clean_title(" ".join(parts))
            if _plausible_title(t):
                return t
    # 4. The file name.
    return fallback


_AFFILIATION = re.compile(
    r"Univer|Institute|Polytechnic|Jiaotong|College|School|Department|Dept\.|Laborator|\bLab\b|\bInc\b|Corporation|"
    r"Microsoft|Google|Alibaba|Huawei|Tencent|Baidu|ByteDance|Amazon|\bIBM\b|Research\b|Academy|@",
)
_STOP_AUTHORS = re.compile(
    r"^\s*(abstract|keywords|index terms|additional key words|ccs concepts|acm reference|introduction)",
    re.IGNORECASE,
)
_NOT_NAME = {"introduction", "keywords", "key", "words",
    "member", "ieee", "senior", "fellow", "student", "life", "abstract", "china", "india", "usa", "japan",
    "korea", "germany", "italy", "australia", "singapore", "canada", "hong", "kong", "new", "york",
    "united", "states", "kingdom", "the", "of", "and", "for", "survey", "paper", "corresponding", "author",
}


def _looks_like_name(cand: str) -> bool:
    toks = cand.split()
    return (
        2 <= len(toks) <= 4
        and len(cand) <= 40
        and all(re.fullmatch(r"[A-Z][A-Za-z'’\-.]*", t) for t in toks)
        and not any(t.lower().strip(".") in _NOT_NAME for t in toks)
    )


def _guess_authors(meta_author: str, lines: list[str], title: str) -> str:
    """Best effort: PDF metadata, else the names just below the title on page 1."""
    if meta_author and re.search(r"[A-Za-z]{2}", meta_author) and meta_author.lower() not in ("author", "user", "admin"):
        return meta_author
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())  # noqa: E731
    t = norm(title)
    # Lines that are part of the title, so we start reading just after them.
    is_title = lambda ln: len(norm(ln)) >= 6 and norm(ln) in t  # noqa: E731
    start = next((i for i, ln in enumerate(lines[:80]) if is_title(ln)), None)
    if start is None or not t:
        return ""
    end = start
    while end + 1 < len(lines) and is_title(lines[end + 1]):
        end += 1
    names: list[str] = []
    for ln in lines[end + 1 : end + 25]:
        if _STOP_AUTHORS.match(ln) or _numbered_heading(ln) or len(ln) > 150:
            break
        m = _AFFILIATION.search(ln)
        ln = ln[: m.start()] if m else ln
        ln = re.sub(r"\b(Senior |Student |Life )?Member,? IEEE|\bFellow,? IEEE", ",", ln)
        ln = re.sub(r",?\s*and(?=[A-Z])", ", ", ln)  # "Bansal ,andDanPei"
        for cand in re.split(r",|\band\b|[\d∗*†‡§¶⋄△✉]+|\s{2,}|;", ln):
            cand = re.sub(r"\s+", " ", cand).strip(" .")
            if _looks_like_name(cand):
                cand = cand.title() if cand.isupper() else cand
                if cand not in names:
                    names.append(cand)
        if len(names) >= 20:
            break
    return ", ".join(names)


def _guess_year(reader: PdfReader, first_page_text: str) -> int | None:
    # arXiv's side stamp: "arXiv:2509.15635v1 [cs.AI]" means September 2025.
    m = re.search(r"arXiv:(\d{2})(\d{2})\.\d{4,5}v\d+\s*\[", first_page_text)
    if m:
        return 2000 + int(m.group(1))
    created = None
    meta = reader.metadata
    if meta:
        d = re.search(r"D:(\d{4})", str(meta.get("/CreationDate") or ""))
        created = int(d.group(1)) if d else None
    years = [int(y) for y in re.findall(r"\b(19[89]\d|20[0-4]\d)\b", first_page_text)]
    if created:
        years = [y for y in years if y <= created + 1]
    # Page 1 holds the publication year and older citations, never newer ones,
    # so the latest year is the best guess.
    best = max(years) if years else None
    if created and (best is None or best < created - 3):
        return created  # e.g. page 1 only mentions an old year in passing
    return best


def parse_pdf(path: str | Path, chunk_words: int = 350, overlap_words: int = 50) -> ParsedPaper:
    path = Path(path)
    reader = PdfReader(str(path))
    warnings: list[str] = []

    pages: list[list[str]] = []
    empty_pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
            # IEEE Xplore stamps every page with the reader's institution and download
            # date; it is not paper content and it fooled the year guess.
            text = _XPLORE_STAMP.sub("", text)
        except Exception as e:  # a broken page should not kill the whole paper
            text = ""
            warnings.append(f"page {i}: text extraction failed ({e.__class__.__name__})")
        lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            empty_pages.append(i)
        pages.append(lines)

    if empty_pages:
        warnings.append(
            f"no text layer on pages {empty_pages}: probably scanned images; OCR is not in the MVP"
        )
    if len(empty_pages) == len(pages):
        raise ValueError("no extractable text in this PDF (scanned?)")

    meta = reader.metadata
    title = _guess_title(reader, pages[0] if pages else [], fallback=path.stem)
    authors = _guess_authors((meta.author or "").strip() if meta else "", pages[0] if pages else [], title)
    year = _guess_year(reader, " ".join(pages[0])) if pages else None

    # Walk every line, tracking the current section, and build chunks that
    # never cross a section boundary. Each word remembers its page.
    sections: list[Section] = []
    chunks: list[Chunk] = []
    cur_type, cur_title = "front_matter", "Front matter"
    words: list[tuple[str, int]] = []  # (word, page)

    def flush_words() -> None:
        nonlocal words
        if not words:
            return
        step = max(1, chunk_words - overlap_words)
        for start in range(0, len(words), step):
            window = words[start : start + chunk_words]
            if not window:
                break
            chunks.append(
                Chunk(
                    section_type=cur_type,
                    section_title=cur_title,
                    page_start=window[0][1],
                    page_end=window[-1][1],
                    text=" ".join(w for w, _ in window),
                )
            )
            if start + chunk_words >= len(words):
                break
        words = []

    def open_section(stype: str, title: str, page: int) -> None:
        sections.append(Section(stype, title, page, page))

    # Only the last "References" heading starts the reference list; earlier ones are
    # usually table column headers ("Representative References").
    ref_heads = [(p, i) for p, lines in enumerate(pages, start=1)
                 for i, ln in enumerate(lines) if classify_heading(ln) == "references"]
    real_refs = ref_heads[-1] if ref_heads else None

    open_section(cur_type, cur_title, 1)
    after_references = False
    last_num = 0  # number of the last top-level numbered heading seen
    for page_no, lines in enumerate(pages, start=1):
        for line_no, line in enumerate(lines):
            line_fixed = _fix_spaced_caps(line)
            stype = classify_heading(line_fixed)
            title_text = line_fixed.strip()
            # In a paper with numbered headings, an unnumbered "Model", "Analysis" or
            # "Results" is a figure or table label, not a section.
            if stype and last_num and stype not in _UNNUMBERED_OK and not re.match(
                r"^\s*(?:\d|[IVX]{1,4}\.|[A-H]\.?\s)", line_fixed
            ):
                stype = None
            if stype == "references" and (page_no, line_no) != real_refs:
                stype = None
            # Appendices usually follow the reference list with lettered headings
            # ("A BENCHMARK DETAILS", "C.2 GALA"). Without this they stay labelled
            # as references, which search skips by default.
            if after_references and stype not in ("references", "acknowledgements"):
                if stype and re.match(r"^\s*\d", line):
                    # "7 Conclusion" after the reference heading: pypdf read the page
                    # out of order, so we are back in the main text.
                    after_references = False
                else:
                    stype = "appendix" if (stype or _is_appendix_heading(line)) else None
            elif stype and "." not in (line.strip().split() or [""])[0][:-1]:
                n = _heading_number(line)  # "4 EXPERIMENTAL SETUP" -> 4, not "4.1 ..."
                last_num = n if n else last_num
            elif not stype and not after_references:
                # Numbered heading with a non-standard name. It must continue the
                # numbering (next or one skipped), which rules out numbered list items,
                # footnotes and table rows.
                nh = _numbered_heading(line_fixed)
                if nh and last_num < nh[0] <= last_num + 2:
                    last_num = nh[0]
                    stype = _type_from_keywords(nh[1])
            if stype == "references":
                after_references = True
            if stype:
                flush_words()
                cur_type, cur_title = stype, title_text
                open_section(cur_type, cur_title, page_no)
                continue
            # Inline "Abstract—..." style used by IEEE papers.
            m = re.match(r"^\s*(abstract)\s*[\u2014\u2013:\-]\s*(.+)$", line, re.IGNORECASE)
            if m and cur_type == "front_matter":
                flush_words()
                cur_type, cur_title = "abstract", "Abstract"
                open_section(cur_type, cur_title, page_no)
                line = m.group(2)
            # Re-join words hyphenated across a line break.
            if words and words[-1][0].endswith("-") and line[:1].islower():
                first, *rest = line.split()
                words[-1] = (words[-1][0][:-1] + first, words[-1][1])
                words.extend((w, page_no) for w in rest)
            else:
                words.extend((w, page_no) for w in line.split())
    flush_words()

    # A reference list with no heading we could see (or one pypdf read out of order)
    # ends up inside the last section. Catch it by content, in the back half only.
    ref_title = next((s.title for s in sections if s.section_type == "references"), "References")
    moved = False
    for c in chunks:
        if c.section_type in ("references", "acknowledgements") or c.page_start <= len(pages) / 2:
            continue
        if len(_REF_MARKS.findall(c.text)) / max(1, len(c.text.split())) * 100 >= _REF_DENSITY:
            c.section_type, c.section_title, moved = "references", ref_title, True
    if moved and not any(s.section_type == "references" and s.title == ref_title for s in sections):
        sections.append(Section("references", ref_title, 1, 1))

    # Page ranges come from the text each section actually holds; this also
    # drops empty sections (a heading followed straight by another heading).
    kept = []
    for s in sections:
        mine = [c for c in chunks if c.section_type == s.section_type and c.section_title == s.title]
        if mine:
            s.page_start = min(c.page_start for c in mine)
            s.page_end = max(c.page_end for c in mine)
            kept.append(s)
    sections = kept

    sections.sort(key=lambda s: s.page_start)

    found = {s.section_type for s in sections}
    is_survey = re.search(r"\b(survey|review)\b", title, re.IGNORECASE)
    if not found & {"method", "results", "experiments"} and not is_survey:
        warnings.append(
            "could not find method or results headings; section filters may not work well for this paper"
        )

    return ParsedPaper(
        title=title,
        authors=authors,
        year=year,
        page_count=len(pages),
        file_hash=file_sha256(path),
        sections=sections,
        chunks=chunks,
        warnings=warnings,
    )
