"""S7 differential abundance / expression matrices (Fig. 3) as stand-alone figures. They are drawn by the
analysis scripts figures/3_DA/fig3_DA_final.py and figures/3_DEG/fig3_DEG_AEA.py (read-only); the summary lines
those scripts print under a matrix are returned as text instead of being drawn."""
from . import config
from .show import sized

config.use("figures", "3_DA")
config.use("figures", "3_DEG")
import fig3_DA_final as DA                        # noqa: E402
import fig3_DEG_AEA as DEG                        # noqa: E402

DEG.COLS = [("AEA", "FLOREN")] + DEG.COLS[1:]     # FLOREN's DE readout (AEA) is labelled FLOREN


def _new_texts(fig, n):
    """remove the figure texts added after the first n, return their strings"""
    new = fig.texts[n:]
    for t in new:
        t.remove()
    return [t.get_text().replace("AEA", "FLOREN") for t in new]


def da_matrix(fig, x0, top, pitch, tag="S7", lev="lev2"):
    """dot matrix (cell types × tests) at (x0, top) inches; returns the scatter (for a colour bar) and the
    summary lines (correlations with proportions, BH hits, truth hits)"""
    n = len(fig.texts)
    with sized(fig, DA):
        sc = DA.panel(fig, x0, top, pitch, tag, lev)
    return sc, _new_texts(fig, n)


def deg_matrix(fig, x0, top, pitch, tag="S7", colw=0.19):
    """DE-count matrix (cell types × tests) at (x0, top) inches; returns the bottom of the matrix (figure
    fraction) and the summary lines (genes called, correlation with DESeq2)"""
    W, H = fig.get_size_inches()
    n = len(fig.texts)
    with sized(fig, DEG):
        yb = DEG.panel(fig, x0 / W, (top + 0.70) / H, pitch, tag, colw=colw)   # the script leaves 0.78 in for its title
    lines = _new_texts(fig, n)
    return yb, lines[2:]                          # first two: the script's own title and subtitle
