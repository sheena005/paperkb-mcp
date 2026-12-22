"""MCP server: exposes the project's paper knowledge base to any MCP client.

The server never calls an LLM. It parses, indexes and searches papers on the
student's machine and returns evidence (text + paper + section + page). The
student's own model (Claude, Gemini, GPT, ...) writes the answer.

Run:  paperkb-mcp --project /path/to/your/project
"""

from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .store import KnowledgeBase

SectionType = Literal[
    "front_matter", "abstract", "introduction", "related_work", "method", "experiments",
    "results", "discussion", "limitations", "future_work", "conclusion", "references", "acknowledgements", "appendix", "body",
]

INSTRUCTIONS = """\
Paper knowledge base for this project's reference papers.
- Call list_papers to see what is loaded, add_papers to load PDFs.
- Call search_papers before stating anything about what a paper says.
- get_paper_brief gives one paper's abstract, method, results, limitations and future work with pages.
- Before the student commits to a design or code choice, call check_against_papers.
- Cite only what a tool returned: paper title and the pages field (e.g. "p. 4").
- If search returns nothing relevant, say the papers don't cover it; never invent a citation.
- Word conflicts as conditional: "Paper X found ... on <dataset/setting> (p. 6)", not "your code is wrong".
"""

mcp = MCPServer(name="paperkb", instructions=INSTRUCTIONS)
_kb: KnowledgeBase | None = None
# Tool calls run in worker threads and clients may send them in parallel.
# SQLite and the embedding model are used by one call at a time.
_lock = threading.RLock()


def find_project(start: str | Path | None = None) -> Path | None:
    """The project folder: --project / PAPERKB_PROJECT if given, else the nearest folder at or
    above `start` (default: the folder the agent opened) that holds a .paperkb/ folder.
    None if there is none, so a repo that was never set up never sees another project's papers."""
    if os.environ.get("PAPERKB_PROJECT"):
        return Path(os.environ["PAPERKB_PROJECT"])
    here = Path(start or os.getcwd()).resolve()
    for d in (here, *here.parents):
        if (d / ".paperkb").is_dir():
            return d
    return None


def kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        root = find_project()
        if root is None:
            raise ToolError(  # shown to the model as-is
                f"No paper knowledge base for this folder ({os.getcwd()}). paperkb only works in projects that were "
                "set up. Ask the student to run `paperkb setup` in their project folder, then restart the agent. "
                "Do not answer from memory as if papers had been checked."
            )
        _kb = KnowledgeBase(root)
    return _kb


@mcp.tool()
def add_papers(
    paths: Annotated[list[str], Field(description="PDF files or folders of PDFs. Relative paths are resolved from the project root.")],
) -> dict:
    """Add research papers (PDFs) to this project's knowledge base.

    Parses each PDF, splits it into section-aware chunks with page numbers,
    and indexes them for search. Re-adding an unchanged file does nothing;
    a changed file with the same name is re-parsed. Returns, per paper:
    id, title, year, page count, sections found, and parse warnings.
    """
    with _lock:
        return kb().add_papers(paths)


@mcp.tool()
def list_papers() -> dict:
    """List the papers in this project's knowledge base with their ids, titles, years, sections found and status."""
    with _lock:
        papers = kb().list_papers()
    return {
        "project": str(kb().root),
        "count": len(papers),
        "papers": papers,
        **({} if papers else {"note": "No papers yet. Call add_papers with PDF paths or a folder."}),
    }


@mcp.tool()
def search_papers(
    question: Annotated[str, Field(description="A question or keywords, e.g. 'which optimizer did they use' or 'ResNet-50 accuracy'.")],
    paper_ids: Annotated[list[str] | None, Field(description="Only search these paper ids (from list_papers).")] = None,
    section: Annotated[SectionType | None, Field(description="Only search one section type, e.g. 'limitations' or 'results'.")] = None,
    k: Annotated[int, Field(ge=1, le=10, description="How many passages to return. Each is a whole passage of about 350 words.")] = 5,
) -> dict:
    """Find the passages in the project's papers that best answer a question.

    Uses keyword search (exact terms like model names or metrics) plus
    meaning-based search, merged. Each result has the passage text, paper id
    and title, section, and pages to cite. References and acknowledgements
    are skipped unless you ask for that section.
    """
    with _lock:
        return kb().search(question, paper_ids=paper_ids, section=section, k=k)


@mcp.tool()
def get_paper_brief(
    paper_id: Annotated[str, Field(description="Paper id from list_papers.")],
    passages_per_section: Annotated[int | None, Field(ge=1, le=5, description="Passages per section; default 1-2 depending on the section.")] = None,
) -> dict:
    """Read one paper's abstract, method, experiments, results, limitations, future work and conclusion, with pages.

    Use this to summarise a paper (or as the base for comparing papers or listing
    research gaps). Sections are read straight from the index, not searched.
    Sections the PDF did not have are listed under `missing`.
    """
    with _lock:
        return kb().brief(paper_id, passages_per_section)


@mcp.resource("papers://{paper_id}/brief", mime_type="application/json")
def paper_brief_resource(paper_id: str) -> dict:
    """The same brief as get_paper_brief, for clients that attach resources."""
    with _lock:
        return kb().brief(paper_id)


@mcp.tool()
def check_against_papers(
    description: Annotated[str, Field(description="The design choice, architecture or approach to check, in one or two sentences, including dataset and setting, e.g. 'Training a ResNet-50 from scratch on 1,500 leaf images'.")],
    code: Annotated[str | None, Field(description="Optional code snippet that implements it. Imports, class names and hyperparameters are used to sharpen the search.")] = None,
    paper_ids: Annotated[list[str] | None, Field(description="Only check against these paper ids.")] = None,
    k: Annotated[int, Field(ge=1, le=8, description="Passages per search pass.")] = 5,
) -> dict:
    """Find evidence in the papers that may support or may conflict with the student's design or code.

    Returns two lists, may_support and may_conflict. Each item has a verbatim quote,
    paper, section, pages and a conditions_hint (datasets, sizes, settings the passage
    mentions). The sort is a rough first pass; you decide. Word any concern as a
    condition that compares the paper's setting with the student's, never as a verdict.
    """
    with _lock:
        return kb().check(description, code, paper_ids, k)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="paperkb-mcp", description=__doc__.splitlines()[0])
    parser.add_argument("--project", help="project folder that holds (or will hold) .paperkb/; default: the nearest folder "
                                          "at or above the current one that has a .paperkb/ folder")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--add", nargs="+", metavar="PATH",
                        help="index these PDFs or folders into the project, print a summary and exit "
                             "(for big folders that would time out inside an agent)")
    args = parser.parse_args(argv)
    if args.project:
        os.environ["PAPERKB_PROJECT"] = str(Path(args.project).expanduser().resolve())
    if args.add:
        if find_project() is None:  # explicit terminal command: start a knowledge base right here
            os.environ["PAPERKB_PROJECT"] = os.getcwd()
        import json
        import sys

        res = kb().add_papers([str(Path(x).expanduser().resolve()) for x in args.add])
        for p in res["added"] + res["unchanged"]:
            print(f"{p['status']:9} {p['id']}: {p['title']}", file=sys.stderr)
            for w in p.get("warnings", []):
                print(f"          warning: {w}", file=sys.stderr)
        print(json.dumps({k: v for k, v in res.items() if k not in ("added", "unchanged")}, indent=1))
        raise SystemExit(1 if res["errors"] else 0)
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
