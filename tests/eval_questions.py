"""Measure retrieval on real papers: how many questions find the right paper and page.

    python tests/eval_questions.py /path/to/project [tests/questions.json] [--k 3]

A question counts as found at rank r if the r-th passage returned by
search_papers is from the expected paper and its page range includes one of
the expected pages. Prints top-1 and top-k hit rates. Uses the same search as
the MCP tool, called directly (no server needed).
"""

import argparse
import json
import sys
from pathlib import Path

from paperkb.store import KnowledgeBase


def page_range(pages: str) -> range:
    # "p. 4" or "pp. 4-6"
    nums = [int(x) for x in pages.split()[-1].split("-")]
    return range(nums[0], nums[-1] + 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("questions", nargs="?", default=str(Path(__file__).with_name("questions.json")))
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    qs = json.loads(Path(args.questions).read_text())["questions"]
    kb = KnowledgeBase(args.project)
    top1 = topk = 0
    for q in qs:
        res = kb.search(q["question"], k=args.k)
        rank = next(
            (i for i, h in enumerate(res["results"], 1)
             if h["paper_id"] == q["paper_id"] and set(page_range(h["pages"])) & set(q["pages"])),
            None,
        )
        top1 += rank == 1
        topk += rank is not None
        mark = f"#{rank}" if rank else "MISS"
        print(f"{mark:5} {q['question']}")
        if rank != 1:
            got = res["results"][0] if res["results"] else None
            print(f"      expected {q['paper_id']} p. {q['pages']}; "
                  f"top hit: {got['paper_id'] + ' ' + got['pages'] + ' [' + got['section'] + ']' if got else 'nothing'}")
    n = len(qs)
    print(f"\nsearch mode: {res['search_mode']}")
    print(f"top-1: {top1}/{n}   top-{args.k}: {topk}/{n}")
    return 0 if topk == n else 1


if __name__ == "__main__":
    sys.exit(main())
