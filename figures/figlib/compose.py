"""
Helpers to place a cropped region of an existing (Inkscape) SVG page into a matplotlib A4 SVG, and to print the
result to PDF with headless Chrome (keeps vectors and text).
"""
from pathlib import Path
import copy
import subprocess
import tempfile

from lxml import etree

from . import config

CHROME = config.CHROME
SVG_NS = "http://www.w3.org/2000/svg"


def embed(page_svg, out_svg, inserts, page_h_in):
    """inserts: list of dict(src, box=(x, y, w, h) in src user units, x, y_top, w (inches on the page), fix=fn)."""
    page = etree.parse(str(page_svg)).getroot()
    for n, ins in enumerate(inserts):
        old = etree.parse(str(ins["src"])).getroot()
        if ins.get("fix"):
            ins["fix"](old)
        if ins.get("prefix", True):
            _prefix_ids(old, f"i{n}_")
        box = ins["box"]
        h = ins["w"] * box[3] / box[2]
        # plain clipped group (not a nested <svg viewBox>): Inkscape ignores the clipping of nested <svg> and
        # shows the whole source page, while clipPath groups render the same in Chrome, Word and Inkscape
        X, Y, Wp, Hp = ins["x"] * 72, (page_h_in - ins["y_top"]) * 72, ins["w"] * 72, h * 72
        s = Wp / box[2]
        defs = page.find(f"{{{SVG_NS}}}defs")
        if defs is None:
            defs = etree.Element(f"{{{SVG_NS}}}defs")
            page.insert(0, defs)
        cp = etree.SubElement(defs, f"{{{SVG_NS}}}clipPath", id=f"crop_i{n}", clipPathUnits="userSpaceOnUse")
        etree.SubElement(cp, f"{{{SVG_NS}}}rect", x=f"{X:.3f}", y=f"{Y:.3f}", width=f"{Wp:.3f}", height=f"{Hp:.3f}")
        outer = etree.SubElement(page, f"{{{SVG_NS}}}g", id=f"crop{n}", **{"clip-path": f"url(#crop_i{n})"})
        for k, v in ins.get("attrs", {}).items():
            outer.set(k, v)
        nest = etree.SubElement(outer, f"{{{SVG_NS}}}g",
                                transform=f"translate({X - box[0] * s:.4f},{Y - box[1] * s:.4f}) scale({s:.6f})")
        for child in old:
            if etree.QName(child).localname != "namedview":
                nest.append(copy.deepcopy(child))
    etree.ElementTree(page).write(str(out_svg), xml_declaration=True, encoding="utf-8")


def _prefix_ids(root, pre):
    """Make ids unique per insert (pymupdf SVGs all use clip_1, clip_2, ...): rename ids and their references."""
    import re
    ids = {el.get("id") for el in root.iter() if el.get("id")}
    if not ids:
        return
    pat = re.compile(r"#(" + "|".join(re.escape(i) for i in sorted(ids, key=len, reverse=True)) + r")(?![\w-])")
    href = "{http://www.w3.org/1999/xlink}href"
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if el.get("id"):
            el.set("id", pre + el.get("id"))
        for k, v in list(el.attrib.items()):
            if k != "id" and "#" in v:
                el.set(k, pat.sub(lambda m: "#" + pre + m.group(1), v))
        if el.get(href, "").startswith("#") and el.get(href)[1:] in ids:
            el.set(href, "#" + pre + el.get(href)[1:])


def pdf_page_svg(pdf, page, out):
    """One PDF page as SVG with real text (Arial kept), for vector crops of pages that exist only as PDF."""
    import pymupdf
    out = Path(out)
    if not out.exists():
        out.write_text(pymupdf.open(str(pdf))[page].get_svg_image(text_as_path=False), encoding="utf-8")
    return out


def to_pdf(svg, pdf):
    svg, pdf = Path(svg), Path(pdf)
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "page.html"
        html.write_text(f"""<!doctype html><html><head><style>@page {{ size: 210mm 297mm; margin: 0 }}
html, body {{ margin: 0; padding: 0 }} img {{ display: block; width: 210mm; height: 297mm }}</style></head>
<body><img src="{svg.as_uri()}"></body></html>""", encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={tmp}/c",
                        "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()],
                       check=True, capture_output=True, timeout=180)
