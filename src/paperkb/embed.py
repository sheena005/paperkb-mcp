"""Local embeddings with fastembed (ONNX on CPU, no PyTorch, no API key).

The model (about 130 MB) downloads from Hugging Face on first use and is
cached. If it can't load (no internet on first run, blocked network), the
server keeps working with keyword-only search and says so in its results.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_MODEL = os.environ.get("PAPERKB_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# bge models work better when queries carry this prefix; passages carry none.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def model_cache_dir() -> str:
    """Where the model is kept. fastembed's default is the system temp folder, which
    some systems empty on reboot (a 130 MB re-download), so use a stable per-user folder."""
    if os.environ.get("PAPERKB_MODEL_DIR"):
        return os.environ["PAPERKB_MODEL_DIR"]
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return str(base / "paperkb" / "models")


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None
        self.error: str | None = None
        self._tried = False

    @property
    def available(self) -> bool:
        self._load()
        return self._model is not None

    def _load(self) -> None:
        if self._tried:
            return
        self._tried = True
        if os.environ.get("PAPERKB_DISABLE_EMBEDDINGS") == "1":
            self.error = "embeddings disabled by PAPERKB_DISABLE_EMBEDDINGS=1"
            return
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(self.model_name, cache_dir=model_cache_dir())
        except Exception as e:  # network, disk, missing package...
            self.error = f"embedding model could not load: {e.__class__.__name__}: {e}"
            # stdout is the MCP channel, so diagnostics go to stderr only.
            print(f"[paperkb] {self.error}; falling back to keyword search", file=sys.stderr)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self._load()
        if self._model is None:
            raise RuntimeError(self.error or "embedding model unavailable")
        return [v.tolist() for v in self._model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        self._load()
        if self._model is None:
            raise RuntimeError(self.error or "embedding model unavailable")
        return next(iter(self._model.embed([QUERY_PREFIX + text]))).tolist()
