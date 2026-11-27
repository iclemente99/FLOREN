"""Inline previews for the notebooks: one region of the A4 matplotlib page, or a page of the finished PDF."""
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
