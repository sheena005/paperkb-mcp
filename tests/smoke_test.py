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
    # PAPERKB_EXE=/path/to/paperkb tests the built executable instead of the source.
    exe = os.environ.get("PAPERKB_EXE")
    params = StdioServerParameters(
        command=exe or sys.executable,
        args=["serve", "--project", project] if exe else ["-m", "paperkb.server", "--project", project],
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

            # get_paper_brief: sections come straight from the index, with pages.
            names = {t.name for t in tools.tools}
            assert {"get_paper_brief", "check_against_papers"} <= names, names
            brief = payload(await s.call_tool("get_paper_brief", {"paper_id": "leaf-disease-mobilenet"}))
            by_type = {x["section_type"]: x for x in brief["sections"]}
            assert "abstract" in by_type and by_type["limitations"]["pages"] == "p. 4", brief
            assert "error" in payload(await s.call_tool("get_paper_brief", {"paper_id": "nope"}))
            res = await s.read_resource("papers://leaf-disease-mobilenet/brief")
            assert json.loads(res.contents[0].text)["paper_id"] == "leaf-disease-mobilenet"
            print("brief: sections", sorted(by_type), "| resource OK")

            # check_against_papers: a design that the limitations section speaks to.
            chk = payload(await s.call_tool("check_against_papers", {
                "description": "Deploying the MobileNetV2 leaf disease model on field images with complex backgrounds",
                "code": "import torch\nmodel = mobilenet_v2()\nlr = 1e-3\n",
            }))
            hits = chk["may_support"] + chk["may_conflict"]
            assert any(h["paper_id"] == "leaf-disease-mobilenet" and h["pages"] == "p. 4" for h in chk["may_conflict"]), chk
            assert all(h["quote"] and h["pages"] and h["paper"] for h in hits)
            print(f"check: {len(chk['may_support'])} may_support, {len(chk['may_conflict'])} may_conflict (p. 4 limitation flagged)")
            offc = payload(await s.call_tool("check_against_papers", {"description": "how to make pizza dough"}))
            if off["search_mode"] == "hybrid":
                assert not offc["may_support"] and not offc["may_conflict"], offc

            # Folder linking: started the way setup registers it (no --project, cwd = a subfolder of
            # the project) it finds this project; started in a folder without .paperkb it refuses.
            sub = os.path.join(project, "subdir")
            os.makedirs(sub, exist_ok=True)
            base = {k: v for k, v in os.environ.items() if k != "PAPERKB_PROJECT"}
            for cwd, expect in ((sub, True), (os.path.dirname(os.path.abspath(project)), False)):
                p2 = StdioServerParameters(command=exe or sys.executable,
                                           args=["serve"] if exe else ["-m", "paperkb", "serve"], cwd=cwd, env=base)
                async with stdio_client(p2) as (r2, w2):
                    async with ClientSession(r2, w2) as s2:
                        await s2.initialize()
                        res = await s2.call_tool("list_papers", {})
                        if expect:
                            assert payload(res)["count"] == 2 and os.path.samefile(payload(res)["project"], project)
                        else:
                            assert getattr(res, "is_error", False) or getattr(res, "isError", False), "no .paperkb here, should refuse"
                            assert "paperkb setup" in res.content[0].text, res.content[0].text
            print("folder linking: found from a subfolder, refused outside any project")
            return failures


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else ".")))
