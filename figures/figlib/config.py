"""
Where the figure inputs live.

The notebooks never show local paths: every input is written relative to one of the roots below, which are read
from figures/paths_local.json (git-ignored). Copy paths_local.example.json to paths_local.json and fill it in.

  project      analysis folder with the benchmark results and the per-dataset evaluations
               (benchmarking_simulations/, benchmarking_immune/, figures/, binvignat/, straeten/, schafflick/,
               perez/, permutation/)
  cache        small derived tables cached by the figure helpers (niche distances, communication matrices,
               network layout, vector pages cut from PDFs)
  old_figures  Inkscape pages of the earlier figure drafts whose vector illustrations are reused
  final        folder with the hand-drawn Fig. 1 (Inkscape SVG)
  chrome       Chrome / Chromium executable, used headless to print the composed SVG pages to PDF
"""
from pathlib import Path
import json
import os
import sys

FIGURES = Path(__file__).resolve().parents[1]
REPO = FIGURES.parent
FLOREN_SRC = REPO / "src"
OUTPUT = FIGURES / "output"

_file = Path(os.environ.get("FLOREN_FIGURES_PATHS", FIGURES / "paths_local.json"))
if not _file.exists():
    raise FileNotFoundError("figures/paths_local.json is missing: copy paths_local.example.json and fill it in")
_cfg = json.loads(_file.read_text(encoding="utf-8"))

PROJECT = Path(_cfg["project"])
CACHE = Path(_cfg["cache"])
OLD_FIGURES = Path(_cfg["old_figures"])
FINAL = Path(_cfg["final"])
CHROME = _cfg["chrome"]


def use(*parts):
    """Put PROJECT/<parts> on the import path (the analysis scripts whose plotting helpers a panel reuses)."""
    p = str(PROJECT.joinpath(*parts))
    if p not in sys.path:
        sys.path.insert(0, p)
