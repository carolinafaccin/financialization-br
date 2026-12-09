"""Figure style, in two themes with the same roles:

- "brand"    Carolina Faccin's visual identity (brand.py, synced from lina-brand): for the README and the site
- "chapter"  a plain academic palette with Open Sans: for the book chapter (300 dpi)

Figures ask for roles (T.IN, T.STUDIO, T.SEQ...), never for raw colors, so both themes draw the same figure.
The chapter palette was checked with the dataviz validator: categorical red, blue and ochre pass (CVD ΔE >= 19),
and the red ramp is one hue with visible steps and a light end above 2:1 on white.
DIV is the diverging scale of the change maps (7 classes: loss in the warm arm, gain in the cool or green
arm, a neutral gray midpoint); OKLab lightness falls monotonically from the midpoint along each arm
(chapter 0.88 -> 0.78/0.80 -> 0.60/0.62 -> 0.45/0.46; brand 0.87 -> 0.83/0.82 -> 0.68/0.64 -> 0.44/0.47).
DECOMP: the two parts of the change of residents (dwellings, household size); both pairs pass the validator
(chapter: categorical slots 1 and 2; brand: CATEGORIAS 2 and 1, CVD ΔE 13.7).
"""
from types import SimpleNamespace

from . import brand
from .config import ROOT

FONTS = ROOT / "assets" / "fonts"

_BRAND = dict(
    name="lina-brand", font="Source Code Pro", fonts_dir=FONTS, dpi=200,
    INK=brand.INK, MUTED=brand.MUTED, AXIS=brand.GREY, GRID=brand.GRID, DARK=brand.DARK,
    LAND=brand.LAND, WATER=brand.WATER, BORDER="white", OUTLINE=brand.INK,
    FLOOD=brand.MAP_FLOOD, FLOOD_LEVELS=[brand.PEACH, brand.ORANGE_LIGHT, brand.LARANJA[1]],
    SEQ=brand.SEQ, CAT=brand.CAT[:3], OTHER=brand.OTHER, LIGHT=brand.GREY,
    IN=brand.ORANGE, OUT=brand.SAGE_DARK, SALE=brand.CAT[0], RENT=brand.CAT[2],
    STUDIO=brand.ORANGE, FLAT=brand.DARK, COMPACT=brand.DARK, DEV_EDGE=brand.INK,
    HIGHLIGHT=brand.ORANGE, LINE=brand.CAT[1],
    DIV=[brand.LARANJA[3], brand.LARANJA[1], "#F5B898", brand.GREY, "#BBCDA3", brand.VERDE[1], brand.VERDE[2]],
    DECOMP=[brand.CAT[1], brand.CAT[0]],
)

_CHAPTER = dict(
    name="capitulo", font="Open Sans", fonts_dir=FONTS / "open-sans", dpi=300,
    INK="#262626", MUTED="#6B6B6B", AXIS="#BDBDBD", GRID="#E6E6E6", DARK="#262626",
    LAND="#F2F1EE", WATER="#E3E8EC", BORDER="white", OUTLINE="#4D4D4D",
    FLOOD="#A9CBE6", FLOOD_LEVELS=["#D6E6F3", "#A9CBE6", "#76A9D6"],
    SEQ=["#F59C7E", "#EC7155", "#D84835", "#B5222A", "#7C0E17"],
    CAT=["#C8352B", "#2C6FAC", "#C98A1B"], OTHER="#9A9A9A", LIGHT="#C8C8C8",
    IN="#2C6FAC", OUT="#9A9A9A", SALE="#555555", RENT="#C8352B",
    STUDIO="#C8352B", FLAT="#262626", COMPACT="#C8352B", DEV_EDGE="#4D4D4D",
    HIGHLIGHT="#2C6FAC", LINE="#262626",
    DIV=["#9E1B22", "#D84835", "#F59C7E", "#D9D9D9", "#9CC2E3", "#4F8CC4", "#1F5A96"],
    DECOMP=["#C8352B", "#2C6FAC"],
)

THEMES = {"brand": _BRAND, "chapter": _CHAPTER}
T = SimpleNamespace(**_BRAND)


def use(name):
    """Switch the theme and set the matplotlib defaults."""
    import matplotlib as mpl
    from matplotlib import font_manager as fm

    T.__dict__.update(THEMES[name])
    for f in sorted(T.fonts_dir.glob("*.ttf")):
        fm.fontManager.addfont(str(f))
    families = {f.name for f in fm.fontManager.ttflist}
    mpl.rcParams.update({
        "font.family": T.font if T.font in families else "sans-serif",
        "font.size": 9.5,
        "text.color": T.INK,
        "axes.edgecolor": T.AXIS,
        "axes.labelcolor": T.MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": T.MUTED,
        "ytick.color": T.MUTED,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": T.GRID,
        "grid.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })


def header(fig, title, subtitle=None):
    """Title and subtitle at a fixed distance (in inches) from the top edge."""
    h = fig.get_figheight()
    fig.text(0.04, 1 - 0.35 / h, title, fontsize=15, fontweight="semibold", ha="left", va="top", color=T.INK)
    if subtitle:
        fig.text(0.04, 1 - 0.78 / h, subtitle, fontsize=9.5, ha="left", va="top", color=T.MUTED, linespacing=1.5)


def footer(fig, note):
    """Source line at a fixed distance (in inches) from the bottom."""
    fig.text(0.04, 0.14 / fig.get_figheight(), note, fontsize=7.5, ha="left", va="bottom", color=T.MUTED)


def halo(width=2.5):
    import matplotlib.patheffects as pe

    return [pe.withStroke(linewidth=width, foreground="white")]


def scalebar(ax, km=2, loc=(0.05, 0.05)):
    """Scale bar in projected metres, placed in axes fraction."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x, y = x0 + (x1 - x0) * loc[0], y0 + (y1 - y0) * loc[1]
    ax.plot([x, x + km * 1000], [y, y], color=T.INK, lw=2, solid_capstyle="butt")
    ax.text(x + km * 500, y + (y1 - y0) * 0.012, f"{km:g} km", ha="center", va="bottom", fontsize=8, color=T.INK)


map_axes = brand.map_axes


def save(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=T.dpi)
    plt.close(fig)
