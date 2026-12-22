# paperkb-mcp

A local MCP server that turns a project's reference papers into a searchable,
page-cited knowledge base inside the coding agent you already use
(Claude Code, Cursor, VS Code Copilot, Gemini CLI, Antigravity, Claude Desktop).

The server never calls an LLM. It parses PDFs, indexes them on your machine and
returns passages with paper, section and page. Your own model writes the answer,
so the tool costs nothing per question and works with any model.

**Status: v0.1 MVP.** Five tools: `add_papers`, `list_papers`, `search_papers`, `get_paper_brief`, `check_against_papers`.
Next up: `get_paper_brief` and `check_against_papers` (see `PLAN.md`).

## How it works

```
your-project/
  src/...
  AGENTS.md            # rules telling the agent to consult the papers (copy from this repo)
  papers/              # put your PDFs anywhere; this is just a suggestion
  .paperkb/            # created by the server
    papers/<id>.pdf    # copy of each PDF
    parsed/<id>.json   # sections, chunks and page numbers (worth committing)
    kb.sqlite          # metadata, chunks, keyword index, vectors
```

- **Parsing:** pypdf, section headings detected (abstract, method, results,
  limitations, future work, ...), plus numbered headings with other names
  ("5 ROOT CAUSE ANALYSIS", type `body`) and lettered appendices after the
  reference list. Chunks of about 350 words never cross a section, so every hit has
  a clean section and page. Title, authors and year come from PDF metadata, the
  largest text and the lines under the title on page 1.
- **Search:** SQLite FTS5 keyword search (catches "ResNet-50", "F1") plus local
  embeddings (`BAAI/bge-small-en-v1.5` via fastembed, CPU only), merged with
  reciprocal rank fusion. Passages less similar to the question than
  `PAPERKB_MIN_SIMILARITY` are dropped, so an off-topic question returns nothing
  instead of noise. If the embedding model can't download, search falls back to
  keywords only and says so in every result.
- **Re-adding** an unchanged PDF does nothing; a changed PDF with the same file
  name is re-parsed.

## Install

Python 3.10 or newer.

```bash
cd paper-mcp
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -e .
paperkb-mcp --help
```

The first `add_papers` call downloads the embedding model (about 130 MB) from
Hugging Face and caches it. After that everything runs offline.

To get the full path of the command for client configs below:
`which paperkb-mcp` (macOS/Linux) or `where paperkb-mcp` (Windows).

## Try it without an agent

```bash
pip install reportlab
python tests/make_sample_pdfs.py /tmp/demo/papers   # two made-up test papers
python tests/smoke_test.py /tmp/demo                # starts the server, adds, searches
```

The sample papers are synthetic: every number in them is invented. Use them only to
test retrieval. For a real check, load your own papers.

## Connect it to your agent

In every example, replace `/ABS/PATH/.venv/bin/paperkb-mcp` with the full path from
`which paperkb-mcp`, and `/ABS/PATH/your-project` with your project folder. On Windows
the command is `...\.venv\Scripts\paperkb-mcp.exe`.

**Claude Code** (from your project folder):

```bash
claude mcp add paperkb -- /ABS/PATH/.venv/bin/paperkb-mcp --project "$(pwd)"
```

**Cursor**: `.cursor/mcp.json` in your project:

```json
{
  "mcpServers": {
    "paperkb": {
      "command": "/ABS/PATH/.venv/bin/paperkb-mcp",
      "args": ["--project", "/ABS/PATH/your-project"]
    }
  }
}
```

**VS Code with GitHub Copilot**: `.vscode/mcp.json`:

```json
{
  "servers": {
    "paperkb": {
      "type": "stdio",
      "command": "/ABS/PATH/.venv/bin/paperkb-mcp",
      "args": ["--project", "/ABS/PATH/your-project"]
    }
  }
}
```

**Gemini CLI**: `.gemini/settings.json` in your project, same `mcpServers` block as Cursor.

**Claude Desktop**: Settings > Developer > Edit Config, same `mcpServers` block as Cursor.

**Antigravity**: per-workspace config in `.agents/mcp_config.json`; check its MCP docs
for the exact format.

Always pass `--project`. Some clients start servers from a different folder,
and the knowledge base lives in `<project>/.paperkb/`.

Then copy `AGENTS.md` into your project (as `CLAUDE.md` or `GEMINI.md` if your agent
expects that name) and ask the agent: *"Add the PDFs in papers/ to the knowledge base."*

## Install the executable (no Python needed)

Download the file for your computer from the project's Releases page (`paperkb-windows.exe` or
`paperkb-linux`), then run it once:

- **Windows:** double-click it, or run `paperkb-windows.exe` in a terminal. **Linux:** `chmod +x paperkb-linux && ./paperkb-linux`.
- It finds **Claude Code** (`claude`) and **Antigravity** (`agy`) on your computer, asks for your project
  folder and (optionally) the folder with your PDFs, registers itself with each agent, writes the agent
  rules (`CLAUDE.md`, `GEMINI.md`, `AGENTS.md`) into the project, and downloads the search model once (about 130 MB).
- Your own `CLAUDE.md` / `GEMINI.md` text is never overwritten; the rules go in a marked block that setup
  updates on re-run.
- Restart the agent in that project and ask: *"List the papers in the knowledge base."*

Without the wizard: `paperkb setup --project <folder> --agent claude|agy|all --papers <pdf folder>`.
`paperkb doctor` checks the install. The server uses the project it is opened in: it looks for `.paperkb/` in the current folder and
above it, so papers from one project never show up in another. Claude Code registers the tool for
that project only; Antigravity lists it everywhere (it has one global MCP list) but it answers only in
folders where you ran setup. Run setup once per project.

Build it yourself: `pip install -e .[build]` then `python packaging/build_exe.py` (on the OS you want the
file for; `.github/workflows/release.yml` builds Windows and Linux when you push a `v*` tag).

## Tools

| Tool | Input | Returns |
|---|---|---|
| `add_papers` | file paths or folders | per paper: id, title, year, pages, sections found, chunk count, parse warnings |
| `list_papers` | none | id, title, year, sections, status (`indexed` or `keyword-only`) |
| `search_papers` | question, optional `paper_ids`, `section`, `k` (1-10) | whole passages with paper, section, `pages` ("p. 4"), score, similarity, how it matched |
| `get_paper_brief` | `paper_id`, optional `passages_per_section` | abstract, method, experiments, results, discussion, limitations, future work, conclusion with pages; sections not found listed under `missing`. Also resource `papers://<id>/brief` |
| `check_against_papers` | `description`, optional `code`, `paper_ids`, `k` | `may_support` and `may_conflict` lists: verbatim `quote`, paper, section, pages, `conditions_hint` (datasets, sizes, settings found by regex). A first sort by section and cue words; the agent decides |

Tool calls are safe to send in parallel (some agents, such as Antigravity, do).

## Settings (environment variables)

| Variable | Default | What it does |
|---|---|---|
| `PAPERKB_PROJECT` | current folder | Same as `--project` |
| `PAPERKB_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Another fastembed text model; delete `.paperkb/kb.sqlite` and re-add papers after changing it |
| `PAPERKB_DISABLE_EMBEDDINGS` | unset | `1` = keyword search only |
| `PAPERKB_MIN_SIMILARITY` | `0.62` | Drop passages below this cosine similarity to the question (calibrated for bge-small on 17 real papers; `0` turns it off) |

## Known limits of v0.1

- pypdf can jumble reading order in two-column papers and loses table structure.
  Docling is planned as the better parser.
- Scanned PDFs with no text layer are reported in warnings and skipped (no OCR yet).
- Title, authors and year are best-effort guesses from PDF metadata and page 1; check
  them with `list_papers`.
- The similarity cutoff stops clearly unrelated questions, not ones close to the
  topic (for example ResNet accuracy against a set of RCA papers). The agent rules
  in `AGENTS.md` cover those.
- Indexing takes about 15 s per paper on a laptop CPU (17 papers: 4.5 min). Some
  agents stop a tool call after a few minutes, so add a big folder from the terminal:
  `paperkb-mcp --project /ABS/PATH/your-project --add papers/`
- Built on MCP Python SDK v2, where `FastMCP` is now called `MCPServer`. Older tutorials
  use the v1 name.
