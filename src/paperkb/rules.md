# Working with this project's reference papers

This project has a paper knowledge base, served by the `paperkb` MCP server.
Copy this file into your project root. Some agents look for a different name:
Claude Code reads `CLAUDE.md`, Gemini CLI reads `GEMINI.md`. Copy or rename it to match.

## Rules for the agent

1. Before you explain, summarise or compare what a paper says, call `search_papers`
   (use `list_papers` first if you don't know the paper ids).
2. Before you choose or change an architecture, model, algorithm, hyperparameter,
   dataset split or evaluation metric, call `search_papers` with what you plan to do
   and check whether any paper reports results for it.
3. Cite only what a tool returned: the paper title and the `pages` field, for example
   "(Lightweight CNNs for Leaf Disease Detection, p. 4)". Never invent a page,
   a number or a finding.
4. If a search returns nothing relevant, say the loaded papers don't cover it.
   Don't fill the gap from memory as if a paper said it.
5. When the student's code or design seems to go against a paper, word it as a
   condition, not a verdict: "Paper X found accuracy drops to 71% on field images
   with complex backgrounds (p. 4). Your test set has plain backgrounds, so it may
   not apply." Quote the passage and let the student decide.
6. To summarise one paper, call `get_paper_brief` rather than many searches. If a section is
   listed under `missing`, say the PDF had no such section; don't fill it in.
7. Before the student commits to a design or writes code for it, call `check_against_papers`
   with a one or two sentence description (add the code if there is some). Read every quote and
   compare its `conditions_hint` (dataset, size, settings) with the student's setup. The
   `may_conflict` list is a rough sort, so judge each quote yourself; word concerns per rule 5.
8. When the student adds new PDFs to the papers folder, call `add_papers` on that folder.
