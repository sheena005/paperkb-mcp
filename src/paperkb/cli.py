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
    serve = [*server_command(), "serve", "--project", str(project)]
    if agent == "claude":
        # Local scope = this project only, kept in the user's own Claude Code config.
        _run([agent_path, "mcp", "remove", SERVER_NAME, "-s", "local"], cwd=project)  # fine if absent
        r = _run([agent_path, "mcp", "add", SERVER_NAME, "-s", "local", "--", *serve], cwd=project)
    else:
        r = _run([agent_path, "mcp", "add", SERVER_NAME, "--", *serve])  # "add or update"
    return r.returncode == 0, (r.stdout + r.stderr).strip()


# ---------- checks ----------

async def _list_tools(project: Path) -> list[str]:
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    cmd = server_command()
    params = StdioServerParameters(command=cmd[0], args=[*cmd[1:], "serve", "--project", str(project)],
                                   env={**os.environ, "PAPERKB_DISABLE_EMBEDDINGS": "1"})
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            return [t.name for t in (await s.list_tools()).tools]


def check_server(project: Path) -> tuple[bool, str]:
    """Start the server the way an agent will and ask it for its tools."""
    try:
        tools = asyncio.run(asyncio.wait_for(_list_tools(project), 90))
    except Exception as e:
        return False, f"{e.__class__.__name__}: {e}"
    need = {"add_papers", "list_papers", "search_papers", "get_paper_brief", "check_against_papers"}
    return need <= set(tools), ", ".join(tools)


def fetch_model() -> tuple[bool, str]:
    from .embed import Embedder, model_cache_dir

    e = Embedder()
    if e.available:
        return True, f"ready ({e.model_name}, stored in {model_cache_dir()})"
    return False, e.error or "unknown error"


# ---------- commands ----------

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

    out("\n1/4 Checking the server starts ...")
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

    names = " and ".join(AGENTS[k] for k in targets)
    out(f"\n{'Done' if not problems else 'Finished with problems'}. Restart {names} in {project}, then try:")
    out('  "List the papers in the knowledge base."')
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
    ok, info = check_server(project)
    out(f"  server starts: {'OK' if ok else 'FAILED'} ({info})")
    ok2, msg = fetch_model()
    out(f"  search model: {'OK' if ok2 else 'NOT AVAILABLE'} ({msg})")
    out(f"  knowledge base in {project}: {'found' if (project / '.paperkb' / 'kb.sqlite').exists() else 'none yet'}")
    return 0 if ok else 1


def _pause() -> None:
    if sys.platform == "win32" and getattr(sys, "frozen", False):  # keep a double-clicked window open
        input("\nPress Enter to close.")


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
