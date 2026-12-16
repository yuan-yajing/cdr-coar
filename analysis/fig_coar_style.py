"""Shared style of the figures of the CoaR article (Nature-family figure guidelines, as in the previous article).

- Arial 5-7 pt text, 8 pt bold lowercase panel labels outside the axes; no titles inside the figure files.
- Widths: 89 mm (single column), 120 mm (1.5 column), 183 mm (double column); height <= 247 mm.
- Sequential colour maps with monotonic lightness, so that they read in black-and-white print. On the shaded maps
  (fig_coar_map.py) the ramps start away from the cream of land without data and the blue of the ocean.
- Categorical series are told apart by line style and marker as well as colour (palette checked with the
  colour-vision validator: CVD separation of adjacent slots >= 9).
- save(): vector PDF plus PNG at 1200 dpi (line art) or 600 dpi (figures containing maps).
Figures are written to paper/figures_draft (or to the folder named by COAR_FIG_DIR).
"""
import contextlib
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
W1, W15, W2 = 89 * MM, 120 * MM, 183 * MM
ROOT = "D:/download/CoaR"
OUT = os.path.join(ROOT, "out")
CACHE = os.path.join(OUT, "fig_cache")
FIGDIR = os.environ.get("COAR_FIG_DIR", os.path.join(ROOT, "paper", "figures_draft"))

INK, INK2, MUTED, GRID, AXIS = "#111111", "#444444", "#777777", "#e3e3e3", "#9a9a9a"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300", "#e34948"]
DASH = ["-", (0, (5, 1.6)), (0, (1.2, 1.4)), (0, (5, 1.4, 1.2, 1.4)), (0, (2.6, 1.4)), (0, (8, 2))]
MARK = ["o", "s", "^", "D", "v", "P"]
GREYS = ["#222222", "#555555", "#888888", "#bbbbbb"]
# technologies keep one colour, dash and marker in every figure
TECH = {"forest": dict(color=CAT[2], ls=DASH[0], marker="o", label="Afforestation"),
        "soil": dict(color=CAT[3], ls=DASH[1], marker="s", label="Soil carbon"),
        "offshore": dict(color=CAT[0], ls=DASH[2], marker="^", label="Geological, offshore"),
        "onshore": dict(color=CAT[5], ls=DASH[3], marker="D", label="Geological, onshore")}
# sequential ramps for maps (light -> dark; the light ends are clear of the cream land #FFF4DE and ocean #9EC5E8)
GREEN = LinearSegmentedColormap.from_list("green", ["#e2f0d3", "#bcdfa0", "#8cc779", "#58aa55", "#2f8a3f",
                                                    "#1b6a30", "#0c4520"])
PURPLE = LinearSegmentedColormap.from_list("purple", ["#ece0f1", "#d4bce2", "#b692cd", "#9467b6", "#71409b",
                                                      "#4f2479", "#2e0f4e"])
RED = LinearSegmentedColormap.from_list("red", ["#fbe1d8", "#f6b8a6", "#ec8771", "#d95843", "#b5342b",
                                                "#861c1e", "#560d12"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
                                                "#184f95", "#0d366b", "#06203f"])

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 6, "legend.frameon": False, "legend.handlelength": 2.4,
    "axes.linewidth": 0.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "lines.linewidth": 1.0,
    "lines.markersize": 3.0, "patch.linewidth": 0.5, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "axes.titlesize": 6.5, "figure.dpi": 150, "axes.unicode_minus": True})


@contextlib.contextmanager
def _pdf_layout_as_png():
    """The PDF backend rounds the extent of mathtext up to whole points, so legend rows with subscripts sit up to
    1 pt apart from those of the PNG. While the PDF is written, keep the exact extent (as in the previous article)."""
    from matplotlib import _mathtext as mt
    from matplotlib.mathtext import MathTextParser
    orig = getattr(getattr(mt, "Output", None), "to_vector", None)
    if orig is None:
        yield
        return

    def to_vector(self):
        w, h, d = self.box.width, self.box.height, self.box.depth
        gs = [(info.font, info.fontsize, info.num, info.glyph_index, ox, h - oy + info.offset)
              for ox, oy, info in self.glyphs]
        rs = [(bx, h - (by + bh), bw, bh) for bx, by, bw, bh in self.rects]
        return mt.VectorParse(w, h + d, d, gs, rs)
    MathTextParser._parse_cached.cache_clear()
    mt.Output.to_vector = to_vector
    try:
        yield
    finally:
        mt.Output.to_vector = orig
        MathTextParser._parse_cached.cache_clear()


def label(ax, letter, x=-0.16, y=1.04, **kw):
    """Panel label: lowercase bold 8 pt, top left outside the axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left", color=INK, **kw)


def style_series(k):
    return dict(color=CAT[k % len(CAT)], linestyle=DASH[k % len(DASH)], marker=MARK[k % len(MARK)])


def colorbar(fig, mappable, cax, label_text, orientation="horizontal", **kw):
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation, **kw)
    cb.set_label(label_text, fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    return cb


def halo(w=1.6):
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=w, foreground="white")]


def pct(x, nd=0):
    """Number with a true minus sign."""
    return f"{x:+.{nd}f}".replace("-", "−")


def save(fig, name, raster=False, folder=None):
    """Write <name>.pdf (vector; raster layers embedded at 600 dpi) and <name>.png
    (600 dpi if the figure contains maps, otherwise 1200 dpi)."""
    d = folder or FIGDIR
    os.makedirs(d, exist_ok=True)
    dpi = 600 if raster else 1200
    bb = fig.get_tightbbox(fig.canvas.get_renderer())                # inches; > canvas means text outside it
    w, h = fig.get_size_inches()
    print(f"content outside the canvas (mm): left {-bb.x0 * 25.4:+.1f}, right {(bb.x1 - w) * 25.4:+.1f}, "
          f"bottom {-bb.y0 * 25.4:+.1f}, top {(bb.y1 - h) * 25.4:+.1f}; printed width {bb.width * 25.4:.0f} mm",
          flush=True)
    with _pdf_layout_as_png():
        fig.savefig(os.path.join(d, name + ".pdf"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(d, name + ".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", os.path.join(d, name) + ".{pdf,png}", f"({dpi} dpi)", flush=True)
