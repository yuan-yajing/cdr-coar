"""Audit the draft figures in paper/figures_draft/ (copy of CDR risk/paper/tools/fig_audit.py) against the Nature figure checklist.

For each figure (PDF + PNG):
  size        page size of the PDF in mm (print size)
  dpi         PNG pixel density from its size; resolution of each raster image embedded in the PDF
  fonts       smallest and largest text size (pt)
  labels      bold single lowercase letters (panel labels) and any bold single uppercase letters
  title       long text in the top 4 % of the figure (a title inside the file)
  overlaps    pairs of text objects whose boxes overlap
  on_colour   text whose box lies on non-white graphics or images (the text is removed and the page rendered
              to see what lies underneath)
Also writes a greyscale PNG of each figure to out/fig_cache/audit_grey/ for the black-and-white check.
Usage: python tools_fig_audit.py [name ...]
"""
import os
import sys
import itertools
import numpy as np
import fitz
from PIL import Image

ROOT = "D:/download/CoaR/paper"
FINAL = os.path.join(ROOT, "figures_draft")
GREY = "D:/download/CoaR/out/fig_cache/audit_grey"
PT_MM = 25.4 / 72


def spans(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for li, l in enumerate(b.get("lines", [])):
            for s in l["spans"]:
                t = s["text"].strip()
                if t:
                    out.append(dict(text=t, bbox=fitz.Rect(s["bbox"]), size=s["size"], font=s["font"],
                                    bold=bool(s["flags"] & 16) or "Bold" in s["font"], key=(b["number"], li), dir=l["dir"]))
    return out


def tight(r, f=0.18):
    """Glyph box of a span: the span box includes the line spacing above and below the glyphs."""
    h = r.height
    return fitz.Rect(r.x0 + 0.3, r.y0 + f * h, r.x1 - 0.3, r.y1 - f * h)


def overlaps(sp):
    res = []
    for a, b in itertools.combinations(sp, 2):
        if a["key"] == b["key"]:
            continue
        ra, rb = tight(a["bbox"]), tight(b["bbox"])
        inter = ra & rb
        if inter.is_empty:
            continue
        frac = inter.get_area() / max(1e-9, min(ra.get_area(), rb.get_area()))
        if frac > 0.05:
            res.append((a["text"][:30], b["text"][:30], round(frac, 2)))
    return res


def on_colour(path, sp, dpi=300):
    d = fitz.open(path)
    p = d[0]
    for s in sp:
        p.add_redact_annot(s["bbox"], fill=False)
    p.apply_redactions(images=0, graphics=0, text=0)
    pix = p.get_pixmap(dpi=dpi, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3].astype(int)
    k = dpi / 72
    res = []
    for s in sp:
        r = tight(s["bbox"], 0.22)
        x0, y0, x1, y1 = (int(max(0, v * k)) for v in (r.x0, r.y0, r.x1, r.y1))
        win = a[y0:y1, x0:x1]
        if win.size == 0:
            continue
        nonwhite = (win.min(-1) < 246)
        fr = nonwhite.mean()
        if fr > 0.03:
            col = win[nonwhite].mean(0).astype(int) if nonwhite.any() else (255, 255, 255)
            res.append((s["text"][:34], round(float(fr), 2), "#%02x%02x%02x" % tuple(col)))
    return res


def images_dpi(page):
    out = []
    for info in page.get_image_info(xrefs=True):
        bb = fitz.Rect(info["bbox"])
        if bb.width < 2:
            continue
        out.append(round(info["width"] / (bb.width / 72), 0))
    return out


def audit(name):
    pdf, png = os.path.join(FINAL, name + ".pdf"), os.path.join(FINAL, name + ".png")
    d = fitz.open(pdf)
    p = d[0]
    w_mm, h_mm = p.rect.width * PT_MM, p.rect.height * PT_MM
    im = Image.open(png)
    png_dpi = im.size[0] / (w_mm / 25.4)
    sp = spans(p)
    sizes = [s["size"] for s in sp]
    lab = sorted({s["text"] for s in sp if s["bold"] and len(s["text"]) == 1 and s["text"].isalpha()})
    title = [s["text"] for s in sp if s["bbox"].y1 < 0.04 * p.rect.height and len(s["text"].split()) >= 4]
    print(f"== {name}: {w_mm:.0f} x {h_mm:.0f} mm; PNG {im.size[0]}x{im.size[1]} px = {png_dpi:.0f} dpi; "
          f"PDF rasters {images_dpi(p) or 'none'} dpi; text {min(sizes):.1f}-{max(sizes):.1f} pt")
    print("   panel labels:", "".join(lab), "| small text (<5 pt):", sorted({s['text'][:20] for s in sp if s['size'] < 5})[:8])
    if title:
        print("   TITLE?", title)
    ov = overlaps(sp)
    if ov:
        print("   TEXT OVERLAPS:", ov)
    oc = on_colour(pdf, sp)
    if oc:
        print("   TEXT ON COLOUR:", oc)
    os.makedirs(GREY, exist_ok=True)
    im.convert("L").resize((im.size[0] // 3, im.size[1] // 3)).save(os.path.join(GREY, name + ".png"))


if __name__ == "__main__":
    names = sys.argv[1:] or sorted({f[:-4] for f in os.listdir(FINAL) if f.endswith(".pdf")},
                                   key=lambda n: (n.startswith("fig_ed"), n))
    for n in names:
        audit(n)
