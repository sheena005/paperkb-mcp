"""End-to-end smoke test: start the server over stdio like a real agent would,
add the synthetic papers, and check that search finds the right pages.

    python tests/make_sample_pdfs.py /tmp/demo/papers
    python tests/smoke_test.py /tmp/demo

Set PAPERKB_DISABLE_EMBEDDINGS=1 to test keyword-only mode.
"""

import asyncio
import json
import os
import sys

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

# (question, section filter, expected paper id, expected page)
CASES = [
    ("Which optimizer and learning rate were used to train MobileNetV2?", None, "leaf-disease-mobilenet", 2),
    ("What accuracy does the model get on PlantVillage?", None, "leaf-disease-mobilenet", 3),
    ("Does the leaf model work on field images with complex backgrounds?", "limitations", "leaf-disease-mobilenet", 4),
    ("How much latency do cold starts add for large models?", None, "serverless-inference", 3),
    ("When are containers cheaper than serverless?", None, "serverless-inference", 3),
    ("Which cloud providers were tested?", "limitations", "serverless-inference", 4),
]


def payload(result) -> dict:
    if getattr(result, "structured_content", None):
        return result.structured_content
    if getattr(result, "structuredContent", None):
        return result.structuredContent
    return json.loads(result.content[0].text)


async def main(project: str) -> int:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "paperkb.server", "--project", project],
        env={**os.environ},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("tools:", [t.name for t in tools.tools])

            added = payload(await s.call_tool("add_papers", {"paths": ["papers"]}))
            print("search mode:", added["search_mode"], "| errors:", added["errors"], "| note:", added.get("note", "-"))
            for p in added["added"] + added["unchanged"]:
                print(f"  {p['status']:9} {p['id']}: {p.get('sections_found', '')}")

            again = payload(await s.call_tool("add_papers", {"paths": ["papers"]}))
            assert not again["added"] and len(again["unchanged"]) == 2, "re-adding should be a no-op"

            listed = payload(await s.call_tool("list_papers", {}))
            assert listed["count"] == 2, listed

            # Agents (e.g. Antigravity) send tool calls in parallel; each runs in a
            # worker thread. This used to fail with a SQLite cross-thread error.
            par = await asyncio.gather(*[
                s.call_tool("search_papers", {"question": q, "k": 1}) for q, *_ in CASES + CASES[:2]
            ])
            bad = [r for r in par if getattr(r, "is_error", False) or getattr(r, "isError", False)]
            assert not bad, f"{len(bad)} of {len(par)} parallel searches failed: {bad[0].content[0].text}"
            assert payload(await s.call_tool("list_papers", {}))["count"] == 2, "server broken after parallel calls"
            print(f"parallel: {len(par)} concurrent searches OK")

            failures = 0
            for q, section, pid, page in CASES:
                args = {"question": q, "k": 3, **({"section": section} if section else {})}
                res = payload(await s.call_tool("search_papers", args))
                top = res["results"][0] if res["results"] else None
                ok = bool(top) and top["paper_id"] == pid and top["pages"] == f"p. {page}"
                failures += not ok
                got = f"{top['paper_id']} {top['pages']} [{top['section']}]" if top else "nothing"
                print(f"{'PASS' if ok else 'FAIL'}  {q}\n      -> {got}")
            print(f"\n{len(CASES) - failures}/{len(CASES)} questions found the right paper and page")

            off = payload(await s.call_tool("search_papers", {"question": "how to make pizza dough"}))
            if off["search_mode"] == "hybrid":  # the cutoff needs embeddings
                assert not off["results"], f"off-topic question returned {len(off['results'])} passages"
                print("off-topic: 'how to make pizza dough' -> no passages (OK)")
            return failures


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else ".")))
