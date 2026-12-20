# Tonight's build session (about 3 hours)

Goal for tonight: the server runs on your laptop, inside your own agent, on your own
papers, with `get_paper_brief` and `check_against_papers` added. That completes the
five-tool v0.1 from the architecture sketch.

## Bring

- The 5 to 10 PDFs you actually cite in your final-year project.
- Which agent you'll test with (Claude Code, Cursor, VS Code Copilot, Gemini CLI or Antigravity).
- 10 questions you already know the answers to from those papers, with the page.

## 1. Get it running on your laptop (20 min)

- [ ] `pip install -e .` in a fresh venv (README, Install).
- [ ] Run `tests/make_sample_pdfs.py` and `tests/smoke_test.py`. This is the first run
      with the real embedding model, so check `search_mode` says `hybrid`. In the
      sandbox it was keyword-only and scored 4 of 6; hybrid should do better.
- [ ] Connect it to your agent (README, Connect) and copy `AGENTS.md` into your project.

## 2. Load your own papers and measure (40 min)

- [ ] Ask the agent to add your papers folder. Read the warnings: missing sections,
      empty pages, wrong titles.
- [ ] Open one `.paperkb/parsed/<id>.json` for a two-column paper and check that
      the text reads in order. If it's jumbled, step 5 moves up.
- [ ] Put your 10 questions in `tests/questions.json` (question, paper id, page) and
      add a script that prints how many land in the top 3.
- [ ] Tune if needed: chunk size (350 words), `PAPERKB_MIN_SIMILARITY`, heading patterns
      in `parse.py` for the way your papers name sections.

## 3. `get_paper_brief` (40 min)

Input: paper id. Returns the abstract, method, results, limitations and future-work
passages, each with pages, read straight from the `sections` and `chunks` tables
(no search needed). This powers "summarize this paper" and is the base for compare
and gaps later.

- [ ] Add `KnowledgeBase.brief(paper_id)` in `store.py` and the tool in `server.py`.
- [ ] Cap each section at a few chunks so the output stays short.
- [ ] Also expose it as a resource `papers://<id>/brief`.

## 4. `check_against_papers` (50 min)

Input: a design idea, or a code snippet plus a one-line description of what it does.
Returns passages that may support it and passages that may conflict, each with quote,
paper, page and section. The model decides; the tool only finds evidence.

- [ ] Search with the description across all sections, and again limited to
      `results` and `limitations` (where conflicts usually sit).
- [ ] Return both lists with a `conditions_hint` per passage: dataset names, sizes and
      settings found by simple regex (for example "PlantVillage", "fewer than 2,000 images").
- [ ] Test with a real choice from your project: describe it, and check the flag is
      worded as conditional by your agent, as `AGENTS.md` asks.

## 5. If there's time: better PDF parsing (30 min)

- [ ] Try Docling on the paper that came out jumbled in step 2. If it's clearly better,
      add it as an optional parser (`pip install -e .[docling]`) that `parse_pdf` uses
      when installed. It pulls in PyTorch, so it stays optional.

## Later (v0.2)

`compare_papers`, `find_gaps`, `cite` (IEEE and APA), prompts (`review-prep`,
`check-design`), PyPI package run with `uvx`, a remote HTTP option for ChatGPT.

## Choices made in this MVP (different from the sketch)

- **pypdf instead of Docling** as the first parser: tiny install, no PyTorch, so the
  first run takes a minute instead of a big download. Docling comes back in step 5.
- **numpy search over vectors stored in SQLite, instead of sqlite-vec**: loading SQLite
  extensions fails on some Python builds (the macOS system Python is one), and brute
  force is fast enough for a few thousand chunks.
- **Keyword-only fallback**: if the embedding model can't download, the tools still
  work and every result says `keyword-only`.
