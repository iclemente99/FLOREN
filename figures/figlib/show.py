"""Inline previews and per-panel output for the notebooks."""
import io

from IPython.display import Image, display

A4_W, A4_H = 8.27, 11.69


def region(fig, top, bottom, dpi=150):
    """Show the strip of `fig` between heights `top` and `bottom` (inches from the page bottom)."""
    from PIL import Image as PImage
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    im = PImage.open(buf)
    h = im.height / dpi
    box = (0, int(round((h - top) * dpi)), im.width, int(round((h - bottom) * dpi)))
    out = io.BytesIO()
    im.crop(box).save(out, format="png")
    display(Image(out.getvalue()))


def source(src, boxes, page=0, dpi=110, view=None, fix=None, attrs=None):
    """Screenshot of the page a vector crop is cut from, with the crop boxes outlined in red.
    src: PDF, or SVG with a viewBox; boxes: (x, y, w, h) in the page's own units (pt for a PDF, viewBox units for
    an SVG); view: optional (x, y, w, h) region of the page to show; fix / attrs (SVG only): the same clean-up
    function and root attributes as used for the crops."""
    import re
    from pathlib import Path
    import pymupdf
    from PIL import Image as PImage, ImageDraw
    import tempfile
    from . import compose
    src = Path(src)
    unit = 1.0
    if src.suffix.lower() == ".svg":                         # print with Chrome so the fonts are right
        vb = re.search(r'viewBox="([^"]+)"', src.read_text(encoding="utf-8", errors="ignore")[:5000]).group(1)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            from lxml import etree
            root = etree.parse(str(src)).getroot()           # same fixes as for the crops on the page
            if fix:
                fix(root)
            for k, v in (attrs or {}).items():
                root.set(k, v)
            svg = Path(tmp) / "page.svg"
            etree.ElementTree(root).write(str(svg), xml_declaration=True, encoding="utf-8")
            pdf = Path(tmp) / "page.pdf"
            compose.to_pdf(svg, pdf)
            data = pdf.read_bytes()
        doc = pymupdf.open(stream=data, filetype="pdf")
        unit = doc[0].rect.width / float(vb.split()[2])      # viewBox unit -> pt
    else:
        doc = pymupdf.open(str(src))
    pix = doc[page].get_pixmap(dpi=dpi)
    im = PImage.frombytes("RGB", (pix.width, pix.height), pix.samples)
    k = unit * dpi / 72
    d = ImageDraw.Draw(im)
    for x, y, w, h in boxes:
        d.rectangle([x * k, y * k, (x + w) * k, (y + h) * k], outline=(215, 25, 28), width=2)
    if view:
        x, y, w, h = view
        im = im.crop((int(x * k), int(y * k), int((x + w) * k), int((y + h) * k)))
    out = io.BytesIO()
    im.save(out, format="png")
    display(Image(out.getvalue()))


def pdf_page(pdf, dpi=130, page=0):
    """Show one page of a PDF as an image."""
    import pymupdf
    doc = pymupdf.open(str(pdf))
    pix = doc[page].get_pixmap(dpi=dpi)
    display(Image(pix.tobytes("png")))


def panel(fig, figure, name, dpi=220):
    """Save one panel as output/<figure>/<name>.svg and .pdf, cropped to its content, and show it."""
    import matplotlib.pyplot as plt
    from . import config
    out = config.OUTPUT / figure
    out.mkdir(parents=True, exist_ok=True)
    from matplotlib.text import Text
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    # matplotlib's tight box crops axis labels wider than the figure; every text is counted explicitly
    kw = dict(bbox_inches="tight", bbox_extra_artists=texts, pad_inches=0.04, facecolor="white")
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{name}.{ext}", **kw)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, **kw)
    plt.close(fig)
    from PIL import Image as PImage
    width = PImage.open(io.BytesIO(buf.getvalue())).width
    display(Image(buf.getvalue(), width=int(width * 160 / dpi)))          # shown at 160 px per inch


class sized:
    """The analysis scripts' helpers place axes in inches on an A4 page (module globals W, H). Inside
    `with sized(fig, module, ...)` they use the size of `fig` instead, so each panel can be its own figure."""

    def __init__(self, fig, *modules):
        self.size, self.modules, self.old = tuple(fig.get_size_inches()), modules, []

    def __enter__(self):
        for m in self.modules:
            self.old.append((m, m.W, m.H))
            m.W, m.H = self.size
        return self

    def __exit__(self, *exc):
        for m, w, h in self.old:
            m.W, m.H = w, h
