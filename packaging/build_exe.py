"""Build the downloadable executable for the OS this runs on.

    pip install -e .[build]
    python packaging/build_exe.py            # one file:   dist/paperkb(.exe)
    python packaging/build_exe.py --onedir   # a folder, starts faster

PyInstaller cannot cross-compile: run this on Windows for the .exe and on Linux
for the Linux binary (the GitHub Actions workflow does both).
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--onedir", action="store_true")
a = ap.parse_args()

cmd = [
    sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", "paperkb",
    "--onedir" if a.onedir else "--onefile",
    "--console",                                   # setup prints and asks questions
    "--paths", str(ROOT / "src"),
    "--collect-data", "paperkb",                    # rules.md
    "--collect-all", "fastembed",
    "--collect-data", "mcp", "--exclude-module", "mcp.cli",
    "--copy-metadata", "mcp", "--copy-metadata", "fastembed", "--copy-metadata", "pypdf",
    "--hidden-import", "paperkb.server",
    "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build" / "pyi"), "--specpath", str(ROOT / "build"),
    str(ROOT / "packaging" / "entry.py"),
]
print(" ".join(cmd))
sys.exit(subprocess.call(cmd))
