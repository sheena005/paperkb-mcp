"""Tests for the installer side (no real agent touched): rules file merging, registration
commands (with stand-in `claude` and `agy` programs) and that the packaged rules match AGENTS.md.

    python tests/test_cli.py
"""
import argparse
import os
import stat
import sys
import tempfile
from pathlib import Path

from paperkb import cli

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    assert (ROOT / "AGENTS.md").read_text() == cli.rules_text(), "src/paperkb/rules.md must equal AGENTS.md (cp AGENTS.md src/paperkb/rules.md)"

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        proj = t / "my project"  # a space on purpose
        proj.mkdir()

        # 1. Student's own CLAUDE.md is kept; our block is appended once, replaced on re-run.
        (proj / "CLAUDE.md").write_text("# Mine\nUse tabs.\n")
        assert "appended to" in cli.install_rules(proj, "claude")[0]
        first = (proj / "CLAUDE.md").read_text()
        assert first.startswith("# Mine\nUse tabs.\n") and first.count(cli.MARK_START) == 1
        assert "already up to date" in cli.install_rules(proj, "claude")[0]
        (proj / "CLAUDE.md").write_text(first.replace("Use tabs.", "Use spaces.").replace("check_against_papers", "OLD", 1))
        cli.install_rules(proj, "claude")
        again = (proj / "CLAUDE.md").read_text()
        assert "Use spaces." in again and "OLD" not in again and again.count(cli.MARK_START) == 1
        # 2. Antigravity gets GEMINI.md and AGENTS.md, created fresh.
        assert [x.split()[0] for x in cli.install_rules(proj, "agy")] == ["GEMINI.md", "AGENTS.md"]

        # 3. Registration passes the exe path and project as separate arguments.
        bindir = t / "bin"
        bindir.mkdir()
        log = t / "calls.log"
        for name in ("claude", "agy"):
            f = bindir / name
            f.write_text(f'#!/bin/sh\nprintf "%s|" "$@" >> "{log}"\necho >> "{log}"\n')
            f.chmod(f.stat().st_mode | stat.S_IEXEC)
        os.environ["PATH"] = f"{bindir}{os.pathsep}{os.environ['PATH']}"
        found = cli.find_agents()
        assert set(found) == {"claude", "agy"}
        for k in found:
            ok, _ = cli.register(k, found[k], proj)
            assert ok
        calls = log.read_text().splitlines()
        assert calls[0].startswith("mcp|remove|paperkb|-s|local|")
        assert calls[1].startswith("mcp|add|paperkb|-s|local|--|") and calls[1].endswith(f"|serve|--project|{proj}|")
        assert calls[2].startswith("mcp|add|paperkb|--|") and calls[2].endswith(f"|serve|--project|{proj}|")

        # 4. Full setup against the stand-ins, twice.
        ns = argparse.Namespace(project=str(proj), agent="auto", papers=None, no_model=True)
        assert cli.cmd_setup(ns) == 0 and cli.cmd_setup(ns) == 0
    print("cli tests OK")


if __name__ == "__main__":
    sys.exit(main())
