"""The `paperkb` command: one program that sets itself up and also runs as the MCP server.

    paperkb                         in a terminal: guided setup (also what a double-click runs)
    paperkb setup [--project D] [--agent auto|claude|agy|all] [--papers DIR]
    paperkb serve --project D       the MCP server (agents start this themselves)
    paperkb add --project D PDF...  index PDFs or folders from the terminal
    paperkb doctor [--project D]    check the install

Started by an agent (stdin is a pipe, no arguments) it runs the server, so the same
file does both jobs. Nothing but MCP messages is written to stdout while serving.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path

from . import __version__

SERVER_NAME = "paperkb"
MARK_START, MARK_END = "<!-- paperkb:start -->", "<!-- paperkb:end -->"
AGENTS = {"claude": "Claude Code", "agy": "Antigravity"}
# Rules file each agent reads. AGENTS.md is also written for Antigravity, since several
# tools read it.
RULES_FILES = {"claude": ["CLAUDE.md"], "agy": ["GEMINI.md", "AGENTS.md"]}


def out(msg: str = "") -> None:
    print(msg, flush=True)


def server_command() -> list[str]:
    """How an agent should start this program: the exe itself when frozen."""
    if getattr(sys, "frozen", False):
        return [str(Path(sys.executable).resolve())]
    return [sys.executable, "-m", "paperkb"]


def rules_text() -> str:
    return resources.files("paperkb").joinpath("rules.md").read_text(encoding="utf-8")


def find_agents() -> dict[str, str]:
    return {k: p for k in AGENTS if (p := shutil.which(k))}


# ---------- rules file ----------

def install_rules(project: Path, agent: str) -> list[str]:
    """Write the agent rules into the project without touching anything the student wrote:
    a new file, or a marked block that is replaced on re-run or appended to an existing file."""
    block = f"{MARK_START}\n{rules_text().strip()}\n{MARK_END}\n"
    done = []
    for name in RULES_FILES[agent]:
        f = project / name
        old = f.read_text(encoding="utf-8") if f.exists() else ""
        if MARK_START in old and MARK_END in old:
            head, rest = old.split(MARK_START, 1)
            new = head + block + rest.split(MARK_END, 1)[1].lstrip("\n")
            verb = "updated"
        elif old.strip():
            new = old.rstrip("\n") + "\n\n" + block
            verb = "appended to"
        else:
            new, verb = block, "created"
        if new != old:
            f.write_text(new, encoding="utf-8")
        done.append(f"{name} ({verb if new != old else 'already up to date'})")
    return done


# ---------- registering with an agent ----------

def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60)


def register(agent: str, agent_path: str, project: Path) -> tuple[bool, str]:
    # No --project: the server finds .paperkb/ from the folder the agent opened, so one
    # registration serves every set-up project and no other folder.
    serve = [*server_command(), "serve"]
    if agent == "claude":
        # Local scope = this project only, kept in the user's own Claude Code config.
        _run([agent_path, "mcp", "remove", SERVER_NAME, "-s", "local"], cwd=project)  # fine if absent
        r = _run([agent_path, "mcp", "add", SERVER_NAME, "-s", "local", "--", *serve], cwd=project)
    else:
        r = _run([agent_path, "mcp", "add", SERVER_NAME, "--", *serve])  # "add or update"
    return r.returncode == 0, (r.stdout + r.stderr).strip()


# ---------- checks ----------

async def _probe(project: Path) -> tuple[list[str], str]:
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    cmd = server_command()
    env = {k: v for k, v in os.environ.items() if k != "PAPERKB_PROJECT"}
    # Started the way an agent does it: in the project folder, without --project.
    params = StdioServerParameters(command=cmd[0], args=[*cmd[1:], "serve"], cwd=str(project),
                                   env={**env, "PAPERKB_DISABLE_EMBEDDINGS": "1"})
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = [t.name for t in (await s.list_tools()).tools]
            res = await s.call_tool("list_papers", {})
            data = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
            if not data:
                import json
                data = json.loads(res.content[0].text)
            return tools, data.get("project", "")


def check_server(project: Path) -> tuple[bool, str]:
    """Start the server the way an agent will (in the project folder) and ask for its tools
    and which project it picked. Needs <project>/.paperkb to exist."""
    try:
        tools, found = asyncio.run(asyncio.wait_for(_probe(project), 90))
    except Exception as e:
        return False, f"{e.__class__.__name__}: {e}"
    need = {"add_papers", "list_papers", "search_papers", "get_paper_brief", "check_against_papers"}
    if Path(found).resolve() != project:
        return False, f"server picked '{found}' instead of {project}"
    return need <= set(tools), f"{', '.join(tools)}; knowledge base: {found}"


def fetch_model() -> tuple[bool, str]:
    from .embed import Embedder, model_cache_dir

    e = Embedder()
    if e.available:
        return True, f"ready ({e.model_name}, stored in {model_cache_dir()})"
    return False, e.error or "unknown error"


# ---------- commands ----------

def me() -> str:
    """How the student can run this program again: the exe's path, or `paperkb` from a pip install."""
    return f'"{Path(sys.executable).resolve()}"' if getattr(sys, "frozen", False) else "paperkb"


def next_steps(project: Path, targets: list[str], papers_added: bool, problems: int) -> str:
    """The last screen of setup: what to do now, in order, with prompts to copy."""
    names = " or ".join(AGENTS[k] for k in targets)
    launch = " / ".join(f"`{k}`" for k in targets)
    line = "=" * 64
    head = "SETUP COMPLETE" if not problems else "SETUP FINISHED WITH PROBLEMS (scroll up for the FAILED lines)"
    steps = [
        f"Open {names} inside your project folder (restart it if it was already open):\n"
        f"       cd \"{project}\"   then run {launch}",
        ("Your papers are loaded." if papers_added else
         "Put your reference PDFs in a folder (for example a `papers` folder in your project), then tell the agent:\n"
         '       "Add the PDFs in the papers folder to the knowledge base."')
        + f"\n       (Big folders can take a few minutes. You can also run:  {me()} add <folder>)",
        'Check it works:  "List the papers in the knowledge base."',
    ]
    body = "\n".join(f"  {i}. {t}" for i, t in enumerate(steps, 1))
    return f"""
{line}
  {head}
{line}
{body}

Things to ask once your papers are in:
  - "Summarize <paper> using get_paper_brief."
  - "What are the limitations and future work of each paper?"
  - "Check this design against my papers: <describe your model, dataset, settings>."
  - "Does my code contradict any paper? Quote the page."

Good to know:
  - Answers cite the paper and page. If the papers don't cover something, the agent should say so.
  - Everything stays on this computer. Nothing is uploaded and no API key is needed.
  - The tool works only in project folders where you ran setup. For another project, open a terminal
    in that folder and run:  {me()} setup
  - Something wrong? Run:  {me()} doctor   (it checks the agent, the server and the search model).
{line}"""


def cmd_setup(a: argparse.Namespace) -> int:
    project = Path(a.project or os.getcwd()).expanduser().resolve()
    if not project.is_dir():
        out(f"Project folder not found: {project}")
        return 2
    found = find_agents()
    wanted = list(AGENTS) if a.agent == "all" else list(found) if a.agent == "auto" else [a.agent]
    out(f"paperkb {__version__}  |  project: {project}")
    out("Agents found: " + (", ".join(f"{AGENTS[k]} ({v})" for k, v in found.items()) or "none"))
    problems = 0

    targets = [k for k in wanted if k in found]
    for k in wanted:
        if k not in found:
            out(f"  ! {AGENTS[k]}: command '{k}' is not on PATH. Install it, open a new terminal, run setup again.")
            problems += 1
    if not targets:
        out("\nNo supported agent found (looked for 'claude' and 'agy'). Install one and run this again.")
        return 1

    (project / ".paperkb").mkdir(exist_ok=True)  # the marker that links this folder to the tool
    out("\n1/4 Checking the server starts in this folder ...")
    ok, info = check_server(project)
    out(f"  {'OK' if ok else 'FAILED'}: {info}")
    if not ok:
        return 1

    out("\n2/4 Registering with your agent ...")
    for k in targets:
        ok, msg = register(k, found[k], project)
        out(f"  {'OK' if ok else 'FAILED'}: {AGENTS[k]}" + ("" if ok else f"\n     {msg}"))
        problems += not ok
        if ok:
            out(f"     rules for the agent: {', '.join(install_rules(project, k))}")

    if a.no_model:
        out("\n3/4 Skipping the model download (--no-model). Search is keyword-only until it downloads.")
    else:
        out("\n3/4 Downloading the search model (about 130 MB, first time only) ...")
        ok, msg = fetch_model()
        out(f"  {'OK' if ok else 'WARNING'}: {msg}")
        if not ok:
            out("     The tools still work with keyword search; run `paperkb doctor` once you're online.")

    if a.papers:
        out(f"\n4/4 Reading your papers from {a.papers} (a few seconds per paper) ...")
        from .server import main as server_main

        try:
            server_main(["--project", str(project), "--add", a.papers])
        except SystemExit as e:
            problems += bool(e.code)
    else:
        out('\n4/4 No papers folder given. Later, ask your agent: "Add the PDFs in <folder> to the knowledge base."')

    out(next_steps(project, targets, bool(a.papers), problems))
    return 1 if problems else 0


def cmd_doctor(a: argparse.Namespace) -> int:
    project = Path(a.project or os.getcwd()).expanduser().resolve()
    out(f"paperkb {__version__} | Python {sys.version.split()[0]} | {'frozen exe' if getattr(sys, 'frozen', False) else 'from source'}")
    found = find_agents()
    for k, name in AGENTS.items():
        out(f"  {name}: {found.get(k, 'not found on PATH')}")
        if k in found:
            r = _run([found[k], "mcp", "list"], cwd=project)
            line = next((x for x in (r.stdout + r.stderr).splitlines() if SERVER_NAME in x), None)
            out(f"     registered: {line.strip() if line else 'no'}")
    from .server import find_project

    here = find_project(project)
    out(f"  knowledge base for {project}: {here if here else 'none (run setup here)'}")
    if here is None:
        return 1
    ok, info = check_server(here)
    out(f"  server starts: {'OK' if ok else 'FAILED'} ({info})")
    ok2, msg = fetch_model()
    out(f"  search model: {'OK' if ok2 else 'NOT AVAILABLE'} ({msg})")
    return 0 if ok else 1


def _pause() -> None:
    if sys.platform == "win32" and getattr(sys, "frozen", False):  # keep a double-clicked window open
        input("\nPress Enter to close this window.")


def wizard() -> int:
    out(f"paperkb {__version__}: put your reference papers inside your coding agent.\n")
    found = find_agents()
    if not found:
        out("I couldn't find Claude Code ('claude') or Antigravity ('agy') on this computer.")
        out("Install one, open a new terminal, then run this again.")
        _pause()
        return 1
    out("Found: " + ", ".join(AGENTS[k] for k in found))
    default = os.getcwd()  # a double-click starts in Downloads, so always ask
    project = input(f"Your project folder [{default}]: ").strip().strip('"') or default
    papers = input("Folder with your PDFs (Enter to skip for now): ").strip().strip('"')
    code = cmd_setup(argparse.Namespace(project=project, agent="auto", papers=papers or None, no_model=False))
    _pause()
    return code


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)

    def server_main(args: list[str]) -> None:  # imported late: --version and --help stay fast
        from .server import main as run

        return run(args)

    # An agent starts us over a pipe with no arguments, or with the old `--project` style.
    if (not argv and not sys.stdin.isatty()) or (argv and argv[0].startswith("--") and argv[0] not in ("--help", "--version")):
        return server_main(argv)
    if not argv:
        raise SystemExit(wizard())

    p = argparse.ArgumentParser(prog="paperkb", description="Reference papers inside your coding agent.")
    p.add_argument("--version", action="version", version=f"paperkb {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup", help="register with your agent and install the agent rules")
    s.add_argument("--project")
    s.add_argument("--papers", help="folder of PDFs to index now")
    s.add_argument("--agent", choices=["auto", "claude", "agy", "all"], default="auto")
    s.add_argument("--no-model", action="store_true", help="don't download the search model now")
    sv = sub.add_parser("serve", help="run the MCP server (agents start this)")
    sv.add_argument("--project")
    sv.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ad = sub.add_parser("add", help="index PDFs or folders from the terminal")
    ad.add_argument("--project")
    ad.add_argument("paths", nargs="+")
    d = sub.add_parser("doctor", help="check the install")
    d.add_argument("--project")
    a = p.parse_args(argv)

    proj = ["--project", a.project] if getattr(a, "project", None) else []
    if a.cmd == "serve":
        return server_main([*proj, "--transport", a.transport])
    if a.cmd == "add":
        return server_main([*proj, "--add", *a.paths])
    raise SystemExit({"setup": cmd_setup, "doctor": cmd_doctor}[a.cmd](a))


if __name__ == "__main__":
    main()
