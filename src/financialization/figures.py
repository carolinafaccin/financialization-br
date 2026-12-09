"""Figures, drawn in either theme of style.py (roles such as T.IN or T.STUDIO, never raw colors).
Text in Portuguese: the figures are drafts for the book chapter. Every figure reads the city from
d["city"]; the flood, listing and Airbnb figures are drawn only for the cities that have those inputs."""
import textwrap

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import change, metrics, style
from .data import COMPACT_M2, FLOOD_2024, TYPE_LABEL, TYPES
from .style import T

HEAD, FOOT = 1.5, 0.45  # inches reserved for header and footer
MIN_DOM = 15            # H3 cells with fewer dwellings are left without a class

POSSANTTI = "Possantti et al. (2024)"
SRC_LISTINGS = ("Fonte: elaborado pelas autoras com base em anúncios do ZAP Imóveis e do QuintoAndar "
                "(coleta de 6 out. 2026) e Possantti et al. (2024).")
SRC_ZAP = ("Fonte: elaborado pelas autoras com base em anúncios de lançamentos do ZAP Imóveis (6 out. 2026) "
           "e Possantti et al. (2024).")
SRC_FIPE = "Fonte: elaborado pelas autoras com base no Índice FipeZAP (Fipe, 2026)."
SRC_CHANGE = "Fonte: elaborado pelas autoras com base em IBGE (Censos 2010 e 2022, CNEFE 2010 e 2022) e BrazilPop (Possantti e Faccin, 2026)."


def _header(fig, title, subtitle=None):
    """style.header; when a subtitle line is too long for the figure width (the names of the cities and areas
    change the length of the text), the whole subtitle is wrapped again."""
    if subtitle:
        per_inch = 12.2 if T.font == "Source Code Pro" else 15.5  # characters per inch at 9.5 pt
        width = int(per_inch * fig.get_figwidth())
        if max(len(line) for line in subtitle.split("\n")) > width:
            subtitle = textwrap.fill(" ".join(subtitle.split()), width)
    style.header(fig, title, subtitle)


def _fmt(v, d=0):
    """Brazilian number format."""
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _signed(v, d=0, unit="%"):
    """+3%, −12% (with the true minus sign)."""
    return f"{'+' if v > 0 else '−' if v < 0 else ''}{_fmt(abs(v), d)}{unit}"


def _src(ctx, base, flood=True):
    """Source line: base, plus the flood database where the map shows it."""
    extra = f" e {POSSANTTI}" if flood and ctx.flood is not None else ""
    return f"Fonte: elaborado pelas autoras com base em {base}{extra}."


class Ctx:
    """Layers shared by the maps."""

    def __init__(self, d):
        self.city = d["city"]
        self.nb, self.outline, self.water = d["nb"], d["outline"], d["water"]
        self.floods, self.protection = d["floods"], d["protection"]
        self.flood = gpd.GeoSeries([d["flood"]], crs=self.nb.crs) if d["flood"] is not None else None
        names = set(self.nb["nome"])
        self.focus = [n for n in self.city.focus if n in names]
        self.labels = [n for n in self.city.labels if n in names]
        self.focus_bounds = None
        if self.focus:
            # the inhabited part of the focus neighborhoods (their polygons can take in islands and hills)
            t = d["t"][d["t"]["dp"] > 0]
            pts = gpd.GeoDataFrame(geometry=t.geometry.representative_point(), crs=t.crs)
            inside = gpd.sjoin(pts, self.nb[self.nb["nome"].isin(self.focus)][["geometry"]], predicate="within")
            self.focus_bounds = t.loc[inside.index.unique()].total_bounds
        # the flood and listing maps of Porto Alegre frame the whole of the central neighborhoods
        self.center_bounds = self.nb[self.nb["nome"].isin(self.focus)].total_bounds if self.focus else None


# --- layout helpers ----------------------------------------------------------------------------------

def _aspect(bounds, pad):
    return (bounds[3] - bounds[1] + 2 * pad) / (bounds[2] - bounds[0] + 2 * pad)


def _map_fig(width=9.8, height=None, legend=0.3, bounds=None, pad=500, max_h=8.55, min_h=5.4):
    """One map on the left, a legend column on the right. Without `height`, the map takes the height the
    area needs (bounds), between min_h and max_h inches."""
    if height is None:
        ax_h = min(max(width * (1 - legend - 0.01) * _aspect(bounds, pad), min_h), max_h)
        height = ax_h + HEAD + FOOT
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0.01, FOOT / height, 1 - legend - 0.01, 1 - (HEAD + FOOT) / height])
    return fig, ax, 1 - legend + 0.01, 1 - HEAD / height


def _base(ax, ctx, bounds=None, neighborhoods=True, pad=500):
    ctx.outline.plot(ax=ax, color=T.LAND, linewidth=0, zorder=0)
    if ctx.water is not None:
        ctx.water.plot(ax=ax, color=T.WATER, linewidth=0, zorder=1)
    if neighborhoods:
        ctx.nb.boundary.plot(ax=ax, color=T.BORDER, linewidth=0.7, zorder=1.5)
    ctx.outline.boundary.plot(ax=ax, color=T.OUTLINE, linewidth=0.7, zorder=2)
    style.map_axes(ax, ctx.outline.total_bounds if bounds is None else bounds, pad=pad)


def _km(ax):
    """A round scale bar of about a quarter of the map width."""
    x0, x1 = ax.get_xlim()
    target = (x1 - x0) / 4000
    return max([k for k in (0.5, 1, 2, 5, 10, 20, 50) if k <= max(target, 0.5)])


def _scalebar(ax, loc=(0.62, 0.04)):
    style.scalebar(ax, km=_km(ax), loc=loc)


def _flood_fill(ax, ctx, zorder=1.2):
    if ctx.flood is not None:
        ctx.flood.plot(ax=ax, color=T.FLOOD, linewidth=0, zorder=zorder)


def _flood_line(ax, ctx, zorder=3):
    if ctx.flood is not None:
        ctx.flood.boundary.plot(ax=ax, color=T.DARK, linewidth=0.8, zorder=zorder)


def _label(ax, nb, names, fontsize=8, min_dist=0, bounds=None):
    """Label neighborhoods in place, skipping any closer than min_dist metres to one already labeled."""
    placed = []
    for name in names:
        g = nb.loc[nb["nome"] == name, "geometry"]
        if not len(g):
            continue
        pt = g.iloc[0].representative_point()
        if bounds is not None and not (bounds[0] < pt.x < bounds[2] and bounds[1] < pt.y < bounds[3]):
            continue
        if any(pt.distance(q) < min_dist for q in placed):
            continue
        placed.append(pt)
        ax.text(pt.x, pt.y, name, ha="center", va="center", fontsize=fontsize, fontweight="semibold",
                color=T.INK, path_effects=style.halo(), zorder=6)


def _callouts(ax, nb, names, x_text, gap=1100, fontsize=7):
    """Neighborhood names outside the data (x_text, usually over the lake), tied to the
    neighborhood by a thin leader line, so the labels do not cover the map."""
    pts = []
    for name in names:
        g = nb.loc[nb["nome"] == name, "geometry"]
        if len(g):
            pts.append((name, g.iloc[0].representative_point()))
    pts.sort(key=lambda p: -p[1].y)
    y_prev = None
    for name, pt in pts:
        y = pt.y if y_prev is None else min(pt.y, y_prev - gap)
        y_prev = y
        ax.annotate(name, xy=(pt.x, pt.y), xytext=(x_text, y), ha="right", va="center", fontsize=fontsize,
                    color=T.INK, zorder=7, path_effects=style.halo(2),
                    arrowprops=dict(arrowstyle="-", color=T.INK, lw=0.6, shrinkA=2, shrinkB=0))
        ax.plot(pt.x, pt.y, "o", ms=2.2, color=T.INK, zorder=7)


def _city_labels(ax, ctx, names=None):
    """The city's neighborhood names: outside the data, over the lake, where REGISTRY says so (Porto Alegre),
    else in place."""
    names = ctx.labels if names is None else [n for n in names if n in set(ctx.nb["nome"])]
    anchor = ctx.city.callouts_left_of
    if anchor:
        x_text = ctx.nb.loc[ctx.nb["nome"] == anchor].total_bounds[0] - 2000
        _callouts(ax, ctx.nb, names, x_text)
    else:
        x0, x1 = ax.get_xlim()
        _label(ax, ctx.nb, names, fontsize=7, min_dist=(x1 - x0) / 14)


def _legend(fig, handles, x, y, title=None, **kw):
    opts = dict(loc="upper left", bbox_to_anchor=(x, y), fontsize=8.5, title_fontsize=9, handlelength=1.2,
                alignment="left", labelspacing=0.7)
    opts.update(kw)
    leg = fig.legend(handles=handles, title=title, **opts)
    leg.get_title().set_fontweight("semibold")
    return leg


def _legends(fig, groups, x, y, gap=0.25):
    """Legends stacked from (x, y) down, `gap` inches apart: groups = [(handles, title), ...]."""
    r = fig.canvas.get_renderer()
    for handles, title in groups:
        if not handles:
            continue
        leg = _legend(fig, handles, x, y, title)
        y -= leg.get_window_extent(r).height / fig.dpi / fig.get_figheight() + gap / fig.get_figheight()
    return y


def _flood_handles(ctx, fill=False):
    if ctx.flood is None:
        return []
    if fill:
        return [Patch(facecolor=T.FLOOD, label="Mancha de inundação\nde maio de 2024")]
    return [Line2D([], [], color=T.DARK, lw=1.1, label="Limite da mancha de\ninundação de maio de 2024")]


def _water_handle(ctx):
    return [Patch(facecolor=T.WATER, label=ctx.city.water)] if ctx.water is not None and len(ctx.water) else []


def _inout_handles():
    return [Line2D([], [], marker="o", ls="", color=T.IN, mec="white", markersize=9, label="Dentro da mancha de 2024"),
            Line2D([], [], marker="o", ls="", color=T.OUT, mec="white", markersize=9, label="Fora da mancha")]


def _dev_handles(total=None):
    comp = f"Lançamento compacto\n(menor unidade ≤ {COMPACT_M2} m²)"
    other = "Outro lançamento"
    if total is not None:
        comp, other = f"{comp}: {total[0]}", f"{other}: {total[1]}"
    return [Line2D([], [], marker="D", ls="", color=T.COMPACT, mec="white", markersize=7.5, label=comp),
            Line2D([], [], marker="o", ls="", color="white", mec=T.DEV_EDGE, mew=1.3, markersize=6.5, label=other)]


def _developments(ax, dv):
    """Compact developments as filled diamonds, the others as hollow circles."""
    p = dv[~dv["compacto"]]
    ax.scatter(p.geometry.x, p.geometry.y, s=26, marker="o", facecolor="white", edgecolor=T.DEV_EDGE,
               linewidth=1.2, zorder=4)
    p = dv[dv["compacto"]]
    ax.scatter(p.geometry.x, p.geometry.y, s=46, marker="D", color=T.COMPACT, edgecolor="white", linewidth=1.0,
               zorder=5)


def _choropleth(ax, g, col, breaks, colors):
    cls = pd.cut(g[col], breaks, labels=False, right=False)
    for i, color in enumerate(colors):
        sub = g[cls == i]
        if len(sub):
            sub.plot(ax=ax, color=color, linewidth=0, zorder=1.2)


def _class_labels(breaks, unit="%"):
    labs = [f"< {_fmt(breaks[1])}{unit}"]
    labs += [f"{_fmt(a)}–{_fmt(b)}{unit}" for a, b in zip(breaks[1:-2], breaks[2:-1])]
    labs.append(f"≥ {_fmt(breaks[-2])}{unit}")
    return labs


def _div_labels(breaks, unit="%"):
    """Classes of a diverging scale: '−20% ou menos', '−20 a −10%', ..., '+20% ou mais'."""
    inner = breaks[1:-1]
    labs = [f"{_signed(inner[0], unit=unit)} ou menos"]
    labs += [f"{_signed(a, unit='')} a {_signed(b, unit=unit)}" for a, b in zip(inner[:-1], inner[1:])]
    labs.append(f"{_signed(inner[-1], unit=unit)} ou mais")
    return labs


def _chart_fig(width, height, left=0.22, right=0.96, top_pad=0.35, bottom=0.85):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left, bottom / height, right - left, 1 - (HEAD + top_pad + bottom) / height])
    return fig, ax


def _clean_axis(ax):
    """Horizontal bars or dots: vertical grid only, no ticks, no left spine."""
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)


def _exposure(d):
    if "_exposure" not in d:
        d["_exposure"] = metrics.exposure_2024(d["floods"], d["t"], d["cnefe"], d["L"], d["devs"], d["cnpj"])
    return d["_exposure"].set_index("grupo")


def _hexes(d):
    if "_hex" not in d:
        d["_hex"] = metrics.hex_dwellings(d["cnefe"], d["t"])
    return d["_hex"]


def _summary(d):
    return metrics.city_summary(d["t"], flood=d["city"].floods).set_index("indicador")


# --- 1. dwellings not occupied -----------------------------------------------------------------------

SRC_CENSUS = "IBGE (Censo 2022, CNEFE 2022)"


def map_not_occupied(d, ctx, out):
    """Share of private dwellings not occupied (vacant or occasional use) by H3 cell."""
    h = _hexes(d)
    h = h[h["dom"] >= MIN_DOM]
    breaks = [0, 12, 16, 20, 30, 101]
    fig, ax, lx, ly = _map_fig(bounds=ctx.outline.total_bounds)
    _base(ax, ctx, neighborhoods=False)
    _choropleth(ax, h, "pct_nao_ocup", breaks, T.SEQ)
    ctx.nb.boundary.plot(ax=ax, color=T.BORDER, linewidth=0.5, zorder=1.5)
    _flood_line(ax, ctx)
    _city_labels(ax, ctx)
    _scalebar(ax)
    handles = [Patch(facecolor=c, label=lab) for lab, c in zip(_class_labels(breaks), T.SEQ)]
    handles.append(Patch(facecolor=T.LAND, edgecolor=T.AXIS, label=f"Menos de {MIN_DOM} domicílios"))
    _legends(fig, [(handles, "Domicílios não\nocupados (%)"), (_flood_handles(ctx) + _water_handle(ctx), None)], lx, ly)
    nao = _summary(d).loc["Não ocupados (vagos ou de uso ocasional)"]
    sd = d["sidra"]
    _header(fig, "Domicílios não ocupados",
                 f"{ctx.city.name}, 2022: {_fmt(nao['total'])} domicílios particulares vagos ou de uso ocasional "
                 f"({_fmt(nao['pct_do_estoque'], 1)}% do total), em hexágonos\nH3 de ~0,1 km². O Censo não separa "
                 f"vagos de uso ocasional nos setores; na cidade, {_fmt(100 * sd['vago'] / sd['nao_ocup'])}% "
                 "são vagos.")
    style.footer(fig, _src(ctx, SRC_CENSUS))
    style.save(fig, out)


def map_vacant_apartments(d, ctx, out):
    """Estimated apartments not occupied per H3 cell (over the 2024 flood, in Porto Alegre)."""
    h = _hexes(d)
    h = h[h["apto_nao_ocup"] >= 1]
    breaks = [1, 10, 25, 50, 100, 10_000]
    labels = ["1–9", "10–24", "25–49", "50–99", "100 ou mais"]
    fig, ax, lx, ly = _map_fig(bounds=ctx.outline.total_bounds)
    _base(ax, ctx)
    _flood_fill(ax, ctx)
    _choropleth(ax, h, "apto_nao_ocup", breaks, T.SEQ)
    _flood_line(ax, ctx)
    _city_labels(ax, ctx)
    _scalebar(ax)
    flood = [Patch(facecolor=T.FLOOD, edgecolor=T.DARK, label="Mancha de inundação\nde maio de 2024")] \
        if ctx.flood is not None else []
    _legends(fig, [([Patch(facecolor=c, label=lab) for lab, c in zip(labels, T.SEQ)],
                    "Apartamentos não\nocupados por hexágono"), (flood + _water_handle(ctx), None)], lx, ly)
    s = _summary(d).loc["Apartamentos não ocupados (estimativa)"]
    where = (f", {_fmt(s['pct_na_mancha'], 0)}% deles dentro da\nmancha de 2024. " if ctx.flood is not None
             else ".\n")
    _header(fig, "Apartamentos vazios",
                 f"Estimativa de {_fmt(s['total'])} apartamentos não ocupados em 2022 ({_fmt(s['pct_do_estoque'], 0)}% dos "
                 f"apartamentos){where}Apartamentos do CNEFE "
                 "menos apartamentos ocupados do Censo em cada setor, distribuídos pelos endereços.")
    style.footer(fig, _src(ctx, SRC_CENSUS))
    style.save(fig, out)


def neighborhoods_not_occupied(d, out, top=20, min_dp=3000):
    """Neighborhoods with the highest share of dwellings not occupied, highlighting those the flood reached
    (Porto Alegre) or those of the focus area (the other cities)."""
    city = d["city"]
    n = d["nbt"][d["nbt"]["dp"] >= min_dp].sort_values("pct_nao_ocup", ascending=False).head(top).iloc[::-1]
    if city.floods:
        hit = (n["pct_dom_inund"] >= 100 * metrics.AFFECTED).to_numpy()
        hit_label = "A inundação de 2024 atingiu 10% ou mais dos domicílios do bairro"
    else:
        hit = n["nome"].isin(city.focus).to_numpy()
        hit_label = f"{d['unit'].capitalize()} da área foco ({city.focus_name})" if city.focus_name else None
    W, H = 10, 8
    fig, ax = _chart_fig(W, H, left=0.22, right=0.92, top_pad=0.5)
    y = np.arange(len(n))
    ax.barh(y, n["pct_nao_ocup"], color=np.where(hit, T.HIGHLIGHT, T.LIGHT), height=0.66, edgecolor="white",
            linewidth=1.2)
    for i, (p, nao) in enumerate(zip(n["pct_nao_ocup"], n["nao_ocup"])):
        ax.text(p + 0.4, i, f"{_fmt(p, 1)}%  ({_fmt(nao)})", va="center", fontsize=8, color=T.INK)
    ax.set_yticks(y)
    ax.set_yticklabels(n["nome"], fontsize=8.5)
    ax.set_xlim(0, n["pct_nao_ocup"].max() * 1.3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Domicílios não ocupados (% dos domicílios particulares)")
    _clean_axis(ax)
    unit = d["unit"]
    if hit_label and hit.any():
        _legend(fig, [Patch(facecolor=T.HIGHLIGHT, label=hit_label), Patch(facecolor=T.LIGHT, label=f"Outros {unit}")],
                0.035, 1 - 1.3 / H, ncol=2)
    _header(fig, f"{unit.capitalize()} com mais domicílios vazios",
                 f"{city.name}: os {top} {unit} com maior percentual de domicílios não ocupados em 2022 (com "
                 f"{_fmt(min_dp)} domicílios ou mais);\nentre parênteses, o número de domicílios não ocupados.")
    style.footer(fig, f"Fonte: elaborado pelas autoras com base em {SRC_CENSUS}"
                      f"{' e ' + POSSANTTI if city.floods else ''}.")
    style.save(fig, out)


# --- 2. exposure to the floods -------------------------------------------------------------------------

def exposure_by_level(d, out):
    """Share of each stock inside each flood extent, from the 2015 flood to a simulated 7 m."""
    e = metrics.exposure_by_level(d["floods"], d["t"], d["cnefe"], d["L"], d["devs"], d["cnpj"])
    series = [("Domicílios (CNEFE)", T.OTHER, "Todos os domicílios"),
              ("Domicílios não ocupados (estimativa)", T.CAT[2], "Domicílios não ocupados"),
              ("Studios e kitnets à venda", T.CAT[0], "Studios e kitnets à venda"),
              (f"Lançamentos compactos (até {COMPACT_M2} m²)", T.LINE, "Lançamentos compactos")]
    W, H = 11, 7.6
    fig, ax = _chart_fig(W, H, left=0.08, right=0.72, top_pad=0.45, bottom=1.9)
    x = e["nivel_cm"].to_numpy()
    ax.axvline(530, color=T.AXIS, lw=1, zorder=0)
    for col, color, label in series:
        yv = e[col].to_numpy()
        ax.plot(x, yv, color=color, lw=2, zorder=3)
        ax.scatter(x, yv, s=26, color=color, edgecolor="white", linewidth=1.5, zorder=4)
        ax.text(x[-1] + 10, yv[-1], f"{label}  {_fmt(yv[-1], 0)}%", va="center", fontsize=8.5, color=T.INK)
    ax.set_xlim(280, 712)
    ax.set_ylim(0, 35)
    ax.set_yticks(range(0, 36, 5))
    ax.set_yticklabels([f"{v}%" for v in range(0, 36, 5)])
    ax.set_xticks([])
    ax.set_xlabel("Cota do Guaíba no Cais Mauá (cm)", labelpad=82)
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    nudge = {313: -4, 318: 4}
    for xi, lab, kind in zip(x, e["rotulo"], e["tipo"]):
        txt = f"{xi}" if kind == "simulada" else f"{xi} · {lab}"
        ax.text(xi + nudge.get(xi, 0), -0.02, txt, transform=ax.get_xaxis_transform(), rotation=90, ha="center",
                va="top", fontsize=7.5, color=T.INK if kind == "2024" else T.MUTED,
                fontweight="semibold" if kind == "2024" else "normal")
    _legend(fig, [Line2D([], [], color=c, lw=2, marker="o", mec="white", label=lab) for _, c, lab in series],
            0.035, 1 - 1.3 / H, ncol=4, columnspacing=1.4)
    _header(fig, "Quanto de cada estoque fica sob a água",
                 "Percentual de cada conjunto dentro da mancha, por cota do Guaíba: cheias estimadas, maio de 2024 e "
                 "simulações. As manchas\nmarcam o terreno abaixo de cada cota, sem o sistema de proteção. Cada "
                 "lançamento compacto vale 3 pontos.")
    style.footer(fig, "Fonte: elaborado pelas autoras com base em Possantti et al. (2024), IBGE (Censo 2022, CNEFE 2022) "
                      "e anúncios do ZAP Imóveis (6 out. 2026).")
    style.save(fig, out)


def map_flood_levels(d, ctx, out):
    """Central area: nested flood extents, the flood protection system and the developments."""
    b = ctx.center_bounds
    fig, ax, lx, ly = _map_fig(width=11, height=10.5, legend=0.27)
    _base(ax, ctx, bounds=b, neighborhoods=False, pad=300)
    layers = ["poa_inundacao_simulada_700cm", FLOOD_2024, "poa_inundacao_2023_nov_346cm"]
    labels = ["Simulada, 700 cm", "Maio de 2024, 530 cm", "Novembro de 2023, 346 cm"]
    for layer, color in zip(layers, T.FLOOD_LEVELS):
        gpd.GeoSeries([ctx.floods.loc[layer].geometry], crs=ctx.nb.crs).plot(ax=ax, color=color, linewidth=0, zorder=1.2)
    ctx.nb.boundary.plot(ax=ax, color=T.BORDER, linewidth=0.7, zorder=1.5)
    ctx.protection.plot(ax=ax, color=T.DARK, linewidth=1.6, zorder=3)
    dv = d["devs"]
    _developments(ax, dv)
    _label(ax, ctx.nb, ctx.focus, fontsize=7.5, min_dist=1100, bounds=b)
    style.scalebar(ax, km=1, loc=(0.72, 0.03))
    _legend(fig, [Patch(facecolor=c, label=lab) for lab, c in zip(labels, T.FLOOD_LEVELS)], lx, ly,
            "Manchas de inundação\n(terreno abaixo da cota)")
    _legend(fig, [Line2D([], [], color=T.DARK, lw=1.6, label="Sistema de proteção\n(diques e muro)")]
            + _dev_handles() + _water_handle(ctx), lx, ly - 0.2, labelspacing=1.0)
    s = metrics.developments_summary(dv).set_index("lancamentos")
    comp = s.loc[[i for i in s.index if i.startswith("Compactos")][0]]
    _header(fig, "O centro dentro da mancha",
                 "Área central de Porto Alegre: terreno abaixo de três cotas do Guaíba, o sistema de proteção que segurou a "
                 "cheia de 2023\ne falhou em 2024, e os lançamentos anunciados em out. 2026. "
                 f"{int(comp['na_mancha_2024'])} dos {int(comp['total'])} lançamentos compactos estão na mancha de 2024.")
    style.footer(fig, "Fonte: elaborado pelas autoras com base em Possantti et al. (2024) e anúncios de lançamentos do "
                      "ZAP Imóveis (6 out. 2026).")
    style.save(fig, out)


# --- 3. listings ----------------------------------------------------------------------------------------

def map_studios(d, ctx, out):
    """Central area: studios, kitnets and flats for sale or rent, over the 2024 flood."""
    b = ctx.center_bounds
    L = d["L"][d["L"]["local_preciso"]]
    fig, ax, lx, ly = _map_fig(width=11, height=10.5, legend=0.27)
    _base(ax, ctx, bounds=b, pad=300)
    _flood_fill(ax, ctx)
    other = L[~L["tipologia"].isin(["kitnet_studio", "flat"])]
    ax.scatter(other.geometry.x, other.geometry.y, s=1.2, color=T.LIGHT, linewidth=0, zorder=2)
    p = L[L["tipologia"] == "kitnet_studio"]
    ax.scatter(p.geometry.x, p.geometry.y, s=11, color=T.STUDIO, edgecolor="white", linewidth=0.3, zorder=3)
    p = L[L["tipologia"] == "flat"]
    ax.scatter(p.geometry.x, p.geometry.y, s=26, marker="^", color=T.FLAT, edgecolor="white", linewidth=0.5, zorder=4)
    _label(ax, ctx.nb, ctx.focus, fontsize=7.5, min_dist=1100, bounds=b)
    style.scalebar(ax, km=1, loc=(0.72, 0.03))
    n = L["tipologia"].value_counts()
    _legend(fig, [Line2D([], [], marker="o", ls="", color=T.STUDIO, mec="white", markersize=6,
                         label=f"Studio ou kitnet: {_fmt(n.get('kitnet_studio', 0))}"),
                  Line2D([], [], marker="^", ls="", color=T.FLAT, mec="white", markersize=7.5,
                         label=f"Flat: {_fmt(n.get('flat', 0))}"),
                  Line2D([], [], marker="o", ls="", color=T.LIGHT, markersize=3, label="Outros anúncios")],
            lx, ly, "Anúncios de venda\ne aluguel")
    _legend(fig, _flood_handles(ctx, fill=True) + _water_handle(ctx), lx, ly - 0.2)
    e = _exposure(d)
    _header(fig, "Studios na beira do Guaíba",
                 f"Studios, kitnets e flats anunciados para venda ou aluguel na área central. Na cidade, "
                 f"{_fmt(e.loc['Studio e kitnet à venda', 'pct_mancha_2024'], 0)}% dos studios e\nkitnets e "
                 f"{_fmt(e.loc['Flat à venda', 'pct_mancha_2024'], 0)}% dos flats à venda estão na mancha de 2024, "
                 f"contra {_fmt(e.loc['Apartamento à venda', 'pct_mancha_2024'], 0)}% dos apartamentos.")
    style.footer(fig, SRC_LISTINGS)
    style.save(fig, out)


def listings_in_flood(d, out):
    """Share of listings inside the 2024 flood by typology, sale and rent."""
    e = _exposure(d)
    base = e.loc["Domicílios (CNEFE)", "pct_mancha_2024"]
    rows = TYPES[::-1]
    W, H = 10, 6.6
    fig, ax = _chart_fig(W, H, left=0.2, right=0.95, top_pad=0.5)
    y = np.arange(len(rows))
    h = 0.36
    for k, (tr_, color) in enumerate((("à venda", T.SALE), ("para alugar", T.RENT))):
        yy = y + (h / 2 + 0.02) * (1 if k == 0 else -1)
        for yi, ty in zip(yy, rows):
            r = e.loc[f"{TYPE_LABEL[ty]} {tr_}"]
            if r["total"] < metrics.MIN_LISTINGS:
                ax.text(0.4, yi, f"menos de {metrics.MIN_LISTINGS} anúncios", va="center", fontsize=7.5, color=T.MUTED)
                continue
            ax.barh(yi, r["pct_mancha_2024"], height=h, color=color, edgecolor="white", linewidth=1)
            ax.text(r["pct_mancha_2024"] + 0.4, yi, f"{_fmt(r['pct_mancha_2024'], 0)}%  (n = {_fmt(r['total'])})",
                    va="center", fontsize=7.5, color=T.INK, path_effects=style.halo(3), zorder=5)
    ax.axvline(base, color=T.INK, lw=1, zorder=3)
    ax.text(base + 0.3, len(rows) - 0.45, f"todos os domicílios: {_fmt(base, 0)}%", fontsize=8, color=T.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([TYPE_LABEL[t] for t in rows], fontsize=9)
    ax.set_xlim(0, 36)
    ax.set_xticks(range(0, 36, 5))
    ax.set_xticklabels([f"{v}%" for v in range(0, 36, 5)])
    ax.set_xlabel("Anúncios dentro da mancha de inundação de maio de 2024")
    _clean_axis(ax)
    _legend(fig, [Patch(facecolor=T.SALE, label="Venda"), Patch(facecolor=T.RENT, label="Aluguel")],
            0.035, 1 - 1.2 / H, ncol=2)
    _header(fig, "Os compactos estão mais expostos",
                 "Percentual dos anúncios de cada tipologia dentro da mancha de 2024 (só anúncios com endereço ou rua). "
                 "A linha marca\na parcela de todos os domicílios da cidade dentro da mancha.")
    style.footer(fig, SRC_LISTINGS)
    style.save(fig, out)


def _dumbbell(ax, rows, inside, outside):
    y = np.arange(len(rows))
    for yi, a, b in zip(y, inside, outside):
        if not (np.isnan(a) or np.isnan(b)):
            ax.plot([a, b], [yi, yi], color=T.LIGHT, lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(outside, y, s=70, color=T.OUT, edgecolor="white", linewidth=2, zorder=3)
    ax.scatter(inside, y, s=70, color=T.IN, edgecolor="white", linewidth=2, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=9)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    _clean_axis(ax)
    return y


def price_inside_outside(d, out):
    """Median asking price per m² inside vs outside the 2024 flood, in the neighborhoods it reached."""
    p = d["price"]
    W, H = 12, 6.4
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=1 - (HEAD + 0.75) / H, bottom=0.85 / H, wspace=0.12)
    rows = [TYPE_LABEL[t] for t in TYPES][::-1]
    for ax, (tr_, title) in zip(axes, (("venda", "Venda (R$/m²)"), ("aluguel", "Aluguel (R$/m² por mês)"))):
        q = p[p["transacao"] == tr_].set_index("tipologia").reindex(TYPES[::-1])
        a_, b_ = q["m2_dentro"].to_numpy(float), q["m2_fora"].to_numpy(float)
        y = _dumbbell(ax, rows, a_, b_)
        lo, hi = np.nanmin(np.r_[a_, b_]), np.nanmax(np.r_[a_, b_])
        ax.set_xlim(lo * 0.8, hi * 1.08)
        for yi, a, b, dif in zip(y, a_, b_, q["dif_pct"]):
            if np.isnan(a) or np.isnan(b):
                ax.text(lo * 0.82, yi, "menos de 20 anúncios", va="center", fontsize=7.5, color=T.MUTED)
                continue
            ax.text((a + b) / 2, yi + 0.26, f"{'+' if dif > 0 else '−' if dif < 0 else ''}{_fmt(abs(dif), 0)}%",
                    ha="center", fontsize=7.5, color=T.INK)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="semibold", color=T.INK, pad=10)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _fmt(v, 0)))
    _legend(fig, _inout_handles(), 0.035, 1 - 1.15 / H, ncol=2)
    n_aff = len(metrics.affected_neighborhoods(d["nbt"]))
    _header(fig, "Studios e casas valem menos dentro da mancha",
                 f"Mediana do preço pedido por m², dentro e fora da mancha de 2024, só nos {n_aff} bairros em que a "
                 "inundação atingiu\n10% ou mais dos domicílios. O percentual compara dentro com fora.")
    style.footer(fig, SRC_LISTINGS)
    style.save(fig, out)


def yield_inside_outside(d, out):
    """Gross rental yield by typology, inside vs outside the 2024 flood."""
    q = metrics.yields(d["price"]).set_index("tipologia").iloc[::-1]
    W, H = 10, 5.6
    fig, ax = _chart_fig(W, H, left=0.2, right=0.95, top_pad=0.5)
    a_, b_ = q["dentro"].to_numpy(float), q["fora"].to_numpy(float)
    yy = _dumbbell(ax, [TYPE_LABEL[t] for t in q.index], a_, b_)
    for yi, a, b in zip(yy, a_, b_):
        if abs(a - b) < 0.3:
            ax.text(max(a, b) + 0.15, yi, f"{_fmt(a, 1)}% e {_fmt(b, 1)}%", va="center", fontsize=7.5, color=T.INK)
            continue
        for v, right in ((a, a > b), (b, b > a)):
            ax.text(v + (0.15 if right else -0.15), yi, f"{_fmt(v, 1)}%", ha="left" if right else "right", va="center",
                    fontsize=7.5, color=T.INK)
    ax.set_xlim(4.5, 11.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{_fmt(v, 0)}%"))
    ax.set_xlabel("Rentabilidade bruta anual (aluguel × 12 ÷ preço de venda, medianas por m²)")
    _legend(fig, _inout_handles(), 0.035, 1 - 1.2 / H, ncol=2)
    _header(fig, "Studios rendem menos que apartamentos",
                 "Rentabilidade bruta pelos anúncios, nos bairros atingidos pela inundação de 2024, dentro e fora da mancha. "
                 "Tipologias\ncom menos de 20 anúncios de venda ou de aluguel de um dos lados ficam de fora.")
    style.footer(fig, SRC_LISTINGS)
    style.save(fig, out)


def map_furnished(d, ctx, out):
    """Share of furnished rentals by neighborhood."""
    nb = ctx.nb.merge(d["nbt"][["nome", "pct_mobiliado", "n_aluguel"]], on="nome", how="left")
    breaks = [0, 20, 30, 40, 101]
    colors = T.SEQ[:4]
    fig, ax, lx, ly = _map_fig(height=10.5)
    _base(ax, ctx, neighborhoods=False)
    _choropleth(ax, nb, "pct_mobiliado", breaks, colors)
    ctx.nb.boundary.plot(ax=ax, color=T.BORDER, linewidth=0.7, zorder=1.5)
    _flood_line(ax, ctx)
    top = nb.dropna(subset=["pct_mobiliado"]).sort_values("pct_mobiliado", ascending=False)["nome"].head(3).tolist()
    _city_labels(ax, ctx, list(dict.fromkeys(top + ["Centro Histórico"])))
    style.scalebar(ax, km=5, loc=(0.62, 0.04))
    handles = [Patch(facecolor=c, label=lab) for lab, c in zip(_class_labels(breaks), colors)]
    handles.append(Patch(facecolor=T.LAND, edgecolor=T.AXIS, label=f"Menos de {metrics.MIN_LISTINGS} anúncios"))
    _legend(fig, handles, lx, ly, "Aluguéis anunciados\nmobiliados (%)")
    _legend(fig, _flood_handles(ctx) + _water_handle(ctx), lx, ly - 0.27)
    f = metrics.furnished(d["L"]).set_index("tipologia")
    rent = d["L"][(d["L"]["transacao"] == "aluguel") & d["L"]["mobiliado"].notna()]
    _header(fig, "Aluguel mobiliado",
                 f"Percentual dos anúncios de aluguel mensal que se declaram mobiliados, por bairro. Na cidade são "
                 f"{_fmt(100 * rent['mobiliado'].astype(float).mean(), 0)}%;\n"
                 f"entre studios e kitnets, {_fmt(f.loc['kitnet_studio', 'pct'], 0)}%. É o indicador mais próximo de "
                 "aluguel de curta duração nos anúncios.")
    style.footer(fig, "Fonte: elaborado pelas autoras com base em anúncios do ZAP Imóveis e do QuintoAndar (6 out. 2026) "
                      "e Possantti et al. (2024).")
    style.save(fig, out)


def furnished_by_type(d, out):
    """Share of furnished rentals by typology, inside vs outside the 2024 flood."""
    f = metrics.furnished(d["L"]).set_index("tipologia")
    f = f[(f["n_dentro"] >= metrics.MIN_LISTINGS) & (f["n_fora"] >= metrics.MIN_LISTINGS)].iloc[::-1]
    W, H = 10, 5.4
    fig, ax = _chart_fig(W, H, left=0.2, right=0.95, top_pad=0.5)
    a_, b_ = f["pct_dentro"].to_numpy(float), f["pct_fora"].to_numpy(float)
    yy = _dumbbell(ax, [f"{TYPE_LABEL[t]} ({_fmt(n)})" for t, n in zip(f.index, f["n"])], a_, b_)
    for yi, a, b in zip(yy, a_, b_):
        for v, right in ((a, a > b), (b, b >= a)):
            ax.text(v + (1 if right else -1), yi, f"{_fmt(v, 0)}%", ha="left" if right else "right", va="center",
                    fontsize=7.5, color=T.INK)
    ax.set_xlim(0, 65)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{_fmt(v, 0)}%"))
    ax.set_xlabel("Anúncios de aluguel mobiliados (entre parênteses, o número de anúncios)")
    _legend(fig, _inout_handles(), 0.035, 1 - 1.2 / H, ncol=2)
    _header(fig, "Menos mobília dentro da mancha",
                 "Percentual de aluguéis anunciados como mobiliados, por tipologia, dentro e fora da mancha de 2024 "
                 "(tipologias com\n20 anúncios ou mais de cada lado).")
    style.footer(fig, SRC_LISTINGS)
    style.save(fig, out)


# --- 4. developments and firms ------------------------------------------------------------------------

def map_developments(d, ctx, out):
    """New developments listed on ZAP, compact vs others, over the 2024 flood; compact ones in the flood numbered."""
    dv = d["devs"]
    xs, ys = dv.geometry.x, dv.geometry.y
    b = (xs.quantile(0.02) - 1500, ys.quantile(0.02) - 1500, xs.quantile(0.98) + 1500, ys.quantile(0.98) + 1500)
    fig, ax, lx, ly = _map_fig(width=11, height=10, legend=0.32)
    _base(ax, ctx, bounds=b, pad=200)
    _flood_fill(ax, ctx)
    _developments(ax, dv)
    hit = dv[dv["compacto"] & dv["inund"]].sort_values(["incorporadora", "empreendimento"])
    names = []
    for i, (_, r) in enumerate(hit.iterrows(), 1):
        ax.annotate(str(i), (r.geometry.x, r.geometry.y), xytext=(5, 3), textcoords="offset points", fontsize=8,
                    fontweight="semibold", color=T.INK, path_effects=style.halo(), zorder=6)
        names.append(f"{i}. {(r['empreendimento'] or '').title()} ({(r['incorporadora'] or '').title()}, "
                     f"{_fmt(r['area_min'])} m²)")
    style.scalebar(ax, km=2)
    s = metrics.developments_summary(dv).set_index("lancamentos")
    comp = s.loc[[i for i in s.index if i.startswith("Compactos")][0]]
    other = s.loc["Outros"]
    _legend(fig, _dev_handles((int(comp["total"]), int(other["total"]))), lx, ly, "Lançamentos", labelspacing=1.1)
    _legend(fig, _flood_handles(ctx, fill=True) + _water_handle(ctx), lx, ly - 0.2)
    fig.text(lx + 0.005, ly - 0.36, "Compactos na mancha", fontsize=9, fontweight="semibold", color=T.INK, va="top")
    fig.text(lx + 0.005, ly - 0.39, "\n".join(names), fontsize=7.5, color=T.INK, va="top", linespacing=1.7)
    _header(fig, "Lançamentos compactos na mancha",
                 f"Empreendimentos anunciados como lançamento no ZAP em out. 2026. {_fmt(comp['pct_na_mancha'], 0)}% dos "
                 f"compactos estão na mancha de maio\nde 2024, contra {_fmt(other['pct_na_mancha'], 0)}% dos demais; "
                 "os compactos dentro da mancha estão numerados.")
    style.footer(fig, SRC_ZAP)
    style.save(fig, out)


def developments_area(d, out):
    """Smallest unit of each development, inside vs outside the 2024 flood."""
    dv = d["devs"].dropna(subset=["area_min"])
    W, H = 10, 4.8
    fig, ax = _chart_fig(W, H, left=0.2, right=0.93, top_pad=0.5)
    rng = np.random.default_rng(7)
    for yi, inund in ((1, True), (0, False)):
        p = dv[dv["inund"] == inund]
        jit = rng.uniform(-0.18, 0.18, len(p))
        comp = p["compacto"].to_numpy()
        ax.scatter(p["area_min"][~comp], (yi + jit)[~comp], s=30, facecolor="white", edgecolor=T.DEV_EDGE,
                   linewidth=1.2, zorder=3)
        ax.scatter(p["area_min"][comp], (yi + jit)[comp], s=40, marker="D", color=T.COMPACT, edgecolor="white",
                   linewidth=1.0, zorder=4)
        ax.text(1.01, yi, f"n = {len(p)}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=T.MUTED)
    ax.axvline(COMPACT_M2, color=T.INK, lw=1)
    ax.text(COMPACT_M2 * 1.04, 1.42, f"{COMPACT_M2} m²", fontsize=8, color=T.INK)
    ax.set_xscale("log")
    ax.set_xticks([20, 35, 50, 100, 200, 400])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Fora da mancha", "Dentro da mancha\nde maio de 2024"], fontsize=9)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Área da menor unidade do empreendimento (m², escala logarítmica)")
    _clean_axis(ax)
    _legend(fig, [Line2D([], [], marker="D", ls="", color=T.COMPACT, mec="white", markersize=7,
                         label=f"Compacto (≤ {COMPACT_M2} m²)"),
                  Line2D([], [], marker="o", ls="", color="white", mec=T.DEV_EDGE, mew=1.3, markersize=7, label="Outro")],
            0.035, 1 - 1.2 / H, ncol=2)
    inside = dv[dv["inund"]]
    _header(fig, "O tamanho dos lançamentos",
                 "Cada ponto é um lançamento anunciado no ZAP em out. 2026, pela área da sua menor unidade. Dentro da "
                 f"mancha,\n{int(inside['compacto'].sum())} dos {len(inside)} lançamentos começam em unidades de até "
                 f"{COMPACT_M2} m²; fora dela, {int(dv.loc[~dv['inund'], 'compacto'].sum())} de {int((~dv['inund']).sum())}.")
    style.footer(fig, SRC_ZAP)
    style.save(fig, out)


def map_cnpj(d, ctx, out):
    """Small multiples: real-estate firms by activity, counted in H3 cells (resolution 8, ~0.7 km²)."""
    groups = [("Incorporação", "Incorporação"), ("Holdings", "Holdings não financeiras"),
              ("Compra e venda de imóveis próprios", "Compra e venda de imóveis próprios"),
              ("Aluguel de imóveis próprios", "Aluguel de imóveis próprios")]
    hx = metrics.hex_counts(d["cnpj"], "grupo", res=8)
    for grp, _ in groups:
        if grp not in hx:
            hx[grp] = 0
    breaks = [1, 3, 6, 11, 21, 100_000]
    labels = ["1–2", "3–5", "6–10", "11–20", "21 ou mais"]
    minx, miny, maxx, maxy = ctx.outline.total_bounds
    W = 12
    panel_w = (W - 0.4) / 4
    panel_h = min(panel_w * (maxy - miny + 800) / (maxx - minx + 800), 6.5)
    H = HEAD + 0.95 + panel_h + FOOT + 0.1
    fig, axes = plt.subplots(1, 4, figsize=(W, H))
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - (HEAD + 0.9) / H, bottom=(FOOT + 0.05) / H, wspace=0.03)
    for ax, (grp, title) in zip(axes, groups):
        _base(ax, ctx, neighborhoods=False, pad=400)
        _choropleth(ax, hx, grp, breaks, T.SEQ)
        _flood_line(ax, ctx)
        ax.set_title(f"{title}\n{_fmt(int(hx[grp].sum()))} estabelecimentos", loc="left", fontsize=9,
                     fontweight="semibold", color=T.INK, pad=4)
    _scalebar(axes[0], loc=(0.06, 0.06))
    flood = [Line2D([], [], color=T.DARK, lw=1.1, label="Mancha de maio de 2024")] if ctx.flood is not None else []
    _legend(fig, [Patch(facecolor=c, label=lab) for lab, c in zip(labels, T.SEQ)] + flood,
            0.035, 1 - (HEAD - 0.12) / H, "Estabelecimentos por hexágono H3 (~0,7 km²)", ncol=6, columnspacing=1.2,
            fontsize=8)
    _header(fig, "Onde estão as empresas do mercado imobiliário",
                 f"{ctx.city.name}: estabelecimentos ativos com atividade principal imobiliária, pelo endereço de "
                 "registro (sede ou filial,\nnão os imóveis). Muitas holdings e incorporadoras de propósito específico "
                 "registram o endereço de um escritório.")
    style.footer(fig, _src(ctx, "Receita Federal (CNPJ, set. 2026, estabelecimentos ativos)"))
    style.save(fig, out)


# --- 5. FipeZAP -----------------------------------------------------------------------------------------

MONTHS = ["jan.", "fev.", "mar.", "abr.", "maio", "jun.", "jul.", "ago.", "set.", "out.", "nov.", "dez."]


def fipezap_ref(city):
    """Month the changes are measured from: April 2024 (the month before the flood) in Porto Alegre, the
    base of the indices (January 2019) elsewhere."""
    return "2024-04-01" if city.floods else "2019-01-01"


def _month(ym):
    """'2026-08' -> 'ago. 2026'."""
    y, m = ym.split("-")
    return f"{MONTHS[int(m) - 1]} {y}"


def _may_2024(ax, city):
    if not city.floods:
        return
    x = pd.Timestamp("2024-05-01")
    ax.axvline(x, color=T.AXIS, lw=1, zorder=0)
    ax.text(x, 1.0, " maio 2024", transform=ax.get_xaxis_transform(), fontsize=8, color=T.MUTED, va="top")


def fipezap_bedrooms(d, out):
    """FipeZAP sale price index by number of bedrooms, Jan 2019 = 100."""
    city = d["city"]
    fz = d["fz"].set_index("data")
    fz = fz[fz.index >= "2019-01-01"]
    series = [("venda_1D", "1 dormitório"), ("venda_2D", "2 dormitórios"), ("venda_3D", "3 dormitórios"),
              ("venda_4D", "4 dormitórios ou mais")]
    series = [(c, lab) for c, lab in series if c in fz]
    colors = T.SEQ[1:]
    W, H = 11, 6.4
    fig, ax = _chart_fig(W, H, left=0.07, right=0.76, top_pad=0.45, bottom=0.75)
    for (col, lab), color in zip(series, colors):
        s = fz[col].dropna()
        ax.plot(s.index, s.values, color=color, lw=2)
        ax.text(s.index[-1] + pd.Timedelta(days=40), s.iloc[-1], f"{lab}  {_fmt(s.iloc[-1], 0)}", va="center",
                fontsize=8.5, color=T.INK)
    ax.axhline(100, color=T.AXIS, lw=0.8, zorder=0)
    _may_2024(ax, city)
    ax.set_ylabel("Índice (jan. 2019 = 100)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    _legend(fig, [Line2D([], [], color=c, lw=2, label=lab) for (_, lab), c in zip(series, colors)], 0.035,
            1 - 1.15 / H, ncol=4, columnspacing=1.4)
    ref = fipezap_ref(city)
    ch = metrics.fipezap_change(d["fz"], ref).set_index("serie")
    since = "abril de 2024" if city.floods else "janeiro de 2019"
    _header(fig, "Os pequenos valorizaram mais" if city.floods else "Preço de venda por número de dormitórios",
                 f"Índice FipeZAP do preço anunciado de venda em {city.name}, por número de dormitórios. Desde {since}, "
                 f"o de 1\ndormitório variou {_signed(ch.loc['venda_1D', 'variacao_pct'])} e o de 4 ou mais "
                 f"{_signed(ch.loc['venda_4D', 'variacao_pct'])} (valores nominais).")
    style.footer(fig, SRC_FIPE)
    style.save(fig, out)


def fipezap_rent(d, out):
    """FipeZAP: sale and rent indices since 2019, and the rental yield."""
    city = d["city"]
    fz = d["fz"].set_index("data")
    fz = fz[fz.index >= "2019-01-01"]
    W, H = 12, 6.2
    fig, axes = plt.subplots(1, 2, figsize=(W, H))
    fig.subplots_adjust(left=0.06, right=0.93, top=1 - (HEAD + 0.55) / H, bottom=0.75 / H, wspace=0.25)
    ax = axes[0]
    for col, color in (("aluguel_Total", T.RENT), ("venda_Total", T.SALE)):
        s = fz[col].dropna()
        ax.plot(s.index, s.values, color=color, lw=2)
        ax.text(s.index[-1] + pd.Timedelta(days=40), s.iloc[-1], _fmt(s.iloc[-1], 0), va="center", fontsize=8.5,
                color=T.INK)
    ax.axhline(100, color=T.AXIS, lw=0.8, zorder=0)
    ax.set_title("Índices de preço (jan. 2019 = 100)", loc="left", fontsize=10.5, fontweight="semibold",
                 color=T.INK, pad=14)
    ax2 = axes[1]
    s = fz["rentabilidade_anual"].dropna()
    ax2.plot(s.index, s.values, color=T.LINE, lw=2)
    ax2.text(s.index[-1] + pd.Timedelta(days=40), s.iloc[-1], f"{_fmt(s.iloc[-1], 1)}%", va="center", fontsize=8.5,
             color=T.INK)
    ax2.set_ylim(0, s.max() * 1.25)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{_fmt(v, 0)}%"))
    ax2.set_title("Rentabilidade do aluguel (% ao ano)", loc="left", fontsize=10.5, fontweight="semibold",
                  color=T.INK, pad=14)
    for a in axes:
        _may_2024(a, city)
        a.grid(axis="x", visible=False)
        a.tick_params(length=0)
    _legend(fig, [Line2D([], [], color=T.RENT, lw=2, label="Aluguel"),
                  Line2D([], [], color=T.SALE, lw=2, label="Venda")], 0.035, 1 - 1.15 / H, ncol=2)
    ch = metrics.fipezap_change(d["fz"], fipezap_ref(city)).set_index("serie")
    since = "abril de 2024" if city.floods else "janeiro de 2019"
    _header(fig, "O aluguel acelerou depois da enchente" if city.floods else "Aluguel, venda e rentabilidade",
                 f"Índice FipeZAP de {city.name}, imóveis residenciais. De {since} a "
                 f"{_month(ch.loc['aluguel_Total', 'ultimo_mes'])}, o aluguel anunciado variou "
                 f"{_signed(ch.loc['aluguel_Total', 'variacao_pct'])} e\no preço de venda "
                 f"{_signed(ch.loc['venda_Total', 'variacao_pct'])} (valores nominais); a rentabilidade bruta foi de "
                 f"{_fmt(ch.loc['rentabilidade_anual', 'valor_ref'], 1)}% para "
                 f"{_fmt(ch.loc['rentabilidade_anual', 'ultimo'], 1)}% ao ano.")
    style.footer(fig, SRC_FIPE)
    style.save(fig, out)


# --- 6. residents and dwellings, 2010 to 2022 ------------------------------------------------------------

RES_BREAKS = [-np.inf, -20, -10, -3, 3, 10, 20, np.inf]
PP_BREAKS = [-np.inf, -10, -5, -2, 2, 5, 10, np.inf]


def _hex_map(d, ctx, out, h, col, breaks, colors, labels, legend_title, empty, title, subtitle, source, focus):
    """A choropleth of H3 cells for the whole city or, with focus, for the focus area."""
    bounds = ctx.focus_bounds if focus else ctx.outline.total_bounds
    pad = 300 if focus else 500
    fig, ax, lx, ly = _map_fig(width=11 if focus else 9.8, legend=0.27 if focus else 0.3, bounds=bounds, pad=pad,
                               max_h=9 if focus else 8.55)
    _base(ax, ctx, bounds=bounds, neighborhoods=False, pad=pad)
    _choropleth(ax, h, col, breaks, colors)
    ctx.nb.boundary.plot(ax=ax, color=T.BORDER, linewidth=0.8 if focus else 0.5, zorder=1.5)
    _flood_line(ax, ctx)
    if focus:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        _label(ax, ctx.nb, ctx.focus, fontsize=7.5, min_dist=(x1 - x0) / 12, bounds=(x0, y0, x1, y1))
    else:
        _city_labels(ax, ctx)
    _scalebar(ax)
    handles = [Patch(facecolor=c, label=lab) for lab, c in zip(labels, colors)]
    handles.append(Patch(facecolor=T.LAND, edgecolor=T.AXIS, label=empty))
    _legends(fig, [(handles, legend_title), (_flood_handles(ctx) + _water_handle(ctx), None)], lx, ly)
    _header(fig, f"{title}: {ctx.city.focus_name}" if focus else title, f"{ctx.city.name}: {subtitle}")
    style.footer(fig, source)
    style.save(fig, out)


def _change_city(d):
    return change.city_totals(d["change_nb"], d["sidra"]).set_index("indicador")


def map_residents_change(d, ctx, out, focus=False):
    """Change of residents from 2010 to 2022 by H3 cell."""
    h = d["change_hex"]
    tot = _change_city(d).loc["Moradores"]
    _hex_map(d, ctx, out, h[h["classe"]], "dpop_pct", RES_BREAKS, T.DIV, _div_labels(RES_BREAKS),
             "Moradores,\n2010 a 2022", f"Menos de {change.MIN_POP} moradores\nem 2010",
             "Onde a população diminuiu",
             f"variação dos moradores de 2010 a 2022 em hexágonos H3 de ~0,7 km². A cidade passou de "
             f"{_fmt(tot['2010'])}\npara {_fmt(tot['2022'])} moradores ({_signed(tot['var_2010_2022_pct'], 1)}).",
             SRC_CHANGE, focus)


def map_not_occupied_change(d, ctx, out, focus=False):
    """Change of the share of dwellings not occupied, 2010 to 2022, in percentage points."""
    h = d["change_hex"]
    s = d["change_nb"].sum(numeric_only=True)
    p10 = 100 * (s["vago_2010"] + s["ocas_2010"]) / s["dom_2010"]
    p22 = 100 * s["nao_ocup_2022"] / s["dom_2022"]
    _hex_map(d, ctx, out, h[h["classe"]], "dnao_ocup_pp", PP_BREAKS, T.DIV[::-1], _div_labels(PP_BREAKS, " p.p."),
             "Domicílios não\nocupados, 2010 a 2022", f"Menos de {change.MIN_POP} moradores\nem 2010",
             "Mais domicílios vazios",
             f"variação da parcela de domicílios não ocupados (vagos ou de uso ocasional) de 2010 a 2022, em pontos "
             f"percentuais,\nem hexágonos H3 de ~0,7 km². Na cidade, a parcela foi de {_fmt(p10, 1)}% para "
             f"{_fmt(p22, 1)}%.",
             SRC_CHANGE, focus)


def map_occasional_2010(d, ctx, out, focus=False):
    """Share of dwellings of occasional use in 2010 (the last census that gives it address by address)."""
    h = d["change_hex"]
    h = h[h["dom_2010"] >= change.MIN_DOM]
    breaks = [0, 2, 5, 10, 20, 101]
    tot = _change_city(d).loc["Não ocupados: de uso ocasional"]
    _hex_map(d, ctx, out, h, "pct_ocas_2010", breaks, T.SEQ, _class_labels(breaks),
             "Domicílios de uso\nocasional, 2010 (%)", f"Menos de {change.MIN_DOM} domicílios",
             "Uso ocasional: casa de praia, temporada e afins",
             f"domicílios de uso ocasional em 2010, em % dos domicílios particulares. É o último censo que marca "
             f"o uso ocasional\nendereço a endereço. Na cidade eram {_fmt(tot['2010'])}; em 2022, "
             f"{_fmt(tot['2022'])} ({_signed(tot['var_2010_2022_pct'], 0)}, SIDRA 4711).",
             "Fonte: elaborado pelas autoras com base em IBGE (CNEFE 2010; Censo 2022, tabela 4711 do SIDRA).", focus)


def _change_chart(d, out, n, title, subtitle):
    """Two panels by neighborhood: the change of residents split in its two parts, and the share of dwellings
    not occupied in 2010 and 2022."""
    n = n.sort_values("dpop_pct", ascending=False)
    rows = len(n)
    W, H = 12, HEAD + 0.85 + 0.34 * rows + 1.05
    fig = plt.figure(figsize=(W, H))
    top, bottom = 1 - (HEAD + 0.75) / H, 1.05 / H
    ax = fig.add_axes([0.2, bottom, 0.45, top - bottom])
    ax2 = fig.add_axes([0.72, bottom, 0.24, top - bottom], sharey=ax)
    y = np.arange(rows)
    dom, mor = n["efeito_domicilios_pct"].to_numpy(), n["efeito_moradores_pct"].to_numpy()
    for yi, a, b in zip(y, dom, mor):
        pos, neg = 0.0, 0.0
        for v, color in ((a, T.DECOMP[0]), (b, T.DECOMP[1])):
            left = pos if v >= 0 else neg + v
            ax.barh(yi, abs(v), left=left, height=0.62, color=color, edgecolor="white", linewidth=1.2)
            if v >= 0:
                pos += v
            else:
                neg += v
    tot = n["dpop_pct"].to_numpy()
    ax.scatter(tot, y, marker="|", s=160, color=T.INK, linewidth=2, zorder=5)
    lo, hi = min(np.nanmin(np.minimum(dom, 0) + np.minimum(mor, 0)), -5), max(
        np.nanmax(np.maximum(dom, 0) + np.maximum(mor, 0)), 5)
    span = hi - lo
    for yi, v in zip(y, tot):
        ax.text(hi + 0.02 * span, yi, _signed(v), va="center", fontsize=8, color=T.INK)
    ax.axvline(0, color=T.AXIS, lw=1, zorder=0)
    ax.set_xlim(lo - 0.04 * span, hi + 0.14 * span)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _signed(v)))
    ax.set_yticks(y)
    ax.set_yticklabels(n["nome"], fontsize=8.5)
    ax.set_ylim(-0.6, rows - 0.4)
    ax.set_xlabel("Variação dos moradores, 2010 a 2022 (% dos moradores de 2010)")
    _clean_axis(ax)
    ax.set_title("De onde vem a variação dos moradores", loc="left", fontsize=10, fontweight="semibold",
                 color=T.INK, pad=8)
    a10, a22 = n["pct_nao_ocup_2010"].to_numpy(float), n["pct_nao_ocup_2022"].to_numpy(float)
    for yi, a, b in zip(y, a10, a22):
        ax2.plot([a, b], [yi, yi], color=T.LIGHT, lw=2, zorder=1, solid_capstyle="round")
    ax2.scatter(a10, y, s=46, facecolor="white", edgecolor=T.SEQ[2], linewidth=1.6, zorder=3)
    ax2.scatter(a22, y, s=46, color=T.SEQ[3], edgecolor="white", linewidth=1.2, zorder=3)
    ax2.set_xlim(0, max(np.nanmax(np.r_[a10, a22]) * 1.12, 10))
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{_fmt(v, 0)}%"))
    ax2.set_xlabel("Domicílios não ocupados (%)")
    ax2.tick_params(labelleft=False)
    _clean_axis(ax2)
    ax2.set_title("Domicílios não ocupados", loc="left", fontsize=10, fontweight="semibold", color=T.INK, pad=8)
    _legend(fig, [Patch(facecolor=T.DECOMP[0], label="Domicílios ocupados (a mais ou a menos)"),
                  Patch(facecolor=T.DECOMP[1], label="Moradores por domicílio"),
                  Line2D([], [], marker="|", ls="", color=T.INK, markersize=11, mew=2, label="Variação total"),
                  Line2D([], [], marker="o", ls="", mfc="white", mec=T.SEQ[2], mew=1.6, markersize=7, label="2010"),
                  Line2D([], [], marker="o", ls="", color=T.SEQ[3], mec="white", markersize=7, label="2022")],
            0.035, 1 - (HEAD - 0.05) / H, ncol=5, columnspacing=1.4)
    _header(fig, title, subtitle)
    style.footer(fig, SRC_CHANGE)
    style.save(fig, out)


_DECOMP_NOTE = ("Barras: a parte da variação que vem de domicílios ocupados a mais ou a menos e a que vem dos "
                "moradores por domicílio;\na marca preta é a soma. À direita, os não ocupados em 2010 (CNEFE) e "
                "2022 (Censo). {rows}.")


def neighborhoods_change_focus(d, out, min_pop=3000):
    """The focus neighborhoods: the two parts of the change of residents and the dwellings not occupied."""
    city = d["city"]
    n = d["change_nb"][d["change_nb"]["nome"].isin(city.focus) & (d["change_nb"]["pop_2010"] >= min_pop)]
    _change_chart(d, out, n, f"Moradores e domicílios: {city.focus_name} {city.of}",
                  _DECOMP_NOTE.format(rows=f"Só {d['unit']} com {_fmt(min_pop / 1000)} mil moradores ou mais"))


def neighborhoods_change_losses(d, out, top=20, min_pop=5000):
    """The neighborhoods that lost most residents from 2010 to 2022 (in number of residents)."""
    c = d["change_nb"]
    c = c[c["pop_2010"] >= min_pop].assign(perda=lambda x: x["pop_2022"] - x["pop_2010"])
    n = c.sort_values("perda").head(top)
    _change_chart(d, out, n, f"Os {d['unit']} {d['city'].of} que mais perderam moradores",
                  _DECOMP_NOTE.format(rows=f"Os {len(n)} de maior perda ({_fmt(min_pop / 1000)} mil moradores "
                                           "ou mais)"))


# --- 7. Airbnb ------------------------------------------------------------------------------------------

def _src_airbnb(d):
    return (f"Fonte: elaborado pelas autoras com base em Inside Airbnb ({d['city'].name}, "
            f"{_day(d['airbnb_date'])}) e IBGE (Censos 2010 e 2022, CNEFE).")


def _day(iso):
    y, m, dd = iso.split("-")
    return f"{int(dd)} {MONTHS[int(m) - 1]} {y}"


def map_airbnb(d, ctx, out, focus=False):
    """Whole-home Airbnb listings in operation per 100 private dwellings, by H3 cell."""
    h = d["change_hex"]
    h = h[(h["airbnb_inteiros"] > 0) & (h["dom_2022"] >= change.MIN_DOM)]
    breaks = [0, 1, 2, 5, 10, np.inf]
    labels = ["Menos de 1", "1–2", "2–5", "5–10", "10 ou mais"]
    a = d["airbnb"]
    n_act = int((a["ativo"] & a["inteiro"]).sum())
    occ = d["sidra"]["ocasional"]
    _hex_map(d, ctx, out, h, "airbnb_por_100dom", breaks, T.SEQ, labels,
             "Anúncios por 100\ndomicílios", "Sem anúncio ativo\nou menos de "
             f"{change.MIN_DOM} domicílios", "Airbnb: imóveis inteiros",
             f"anúncios de imóvel inteiro em operação (avaliados nos últimos 12 meses) por 100 domicílios "
             f"particulares de 2022.\nNa cidade são {_fmt(n_act)}; o Censo de 2022 contou {_fmt(occ)} domicílios "
             "de uso ocasional.", _src_airbnb(d), focus)


def airbnb_vs_vacancy(d, out, min_dom=2000, top=10):
    """By neighborhood: Airbnb whole homes per 100 dwellings against the change of dwellings not occupied."""
    city = d["city"]
    c = d["change_nb"]
    c = c[c["dom_2022"] >= min_dom].dropna(subset=["airbnb_por_100dom", "dnao_ocup_pp"])
    r = c[["airbnb_por_100dom", "dnao_ocup_pp", "docup_pct"]].rank()  # Spearman: Pearson on the ranks
    rho = r["airbnb_por_100dom"].corr(r["dnao_ocup_pp"])
    rho_occ = r["airbnb_por_100dom"].corr(r["docup_pct"])
    W, H = 11, 8
    fig, ax = _chart_fig(W, H, left=0.09, right=0.96, top_pad=0.45, bottom=0.8)
    foc = c["nome"].isin(city.focus).to_numpy()
    size = 8 + 120 * c["dom_2022"] / c["dom_2022"].max()
    ax.scatter(c.loc[~foc, "airbnb_por_100dom"], c.loc[~foc, "dnao_ocup_pp"], s=size[~foc], color=T.LIGHT,
               edgecolor="white", linewidth=1.5, zorder=2)
    ax.scatter(c.loc[foc, "airbnb_por_100dom"], c.loc[foc, "dnao_ocup_pp"], s=size[foc], color=T.HIGHLIGHT,
               edgecolor="white", linewidth=1.5, zorder=3)
    for _, r in c.sort_values("airbnb_por_100dom", ascending=False).head(top).iterrows():
        ax.annotate(r["nome"], (r["airbnb_por_100dom"], r["dnao_ocup_pp"]), xytext=(5, 3), textcoords="offset points",
                    fontsize=7.5, color=T.INK, path_effects=style.halo(2), zorder=5)
    ax.axhline(0, color=T.AXIS, lw=1, zorder=0)
    ax.set_xlim(0, c["airbnb_por_100dom"].max() * 1.15)
    ax.set_xlabel("Anúncios de imóvel inteiro em operação por 100 domicílios (2026)")
    ax.set_ylabel("Variação dos domicílios não ocupados, 2010 a 2022 (p.p.)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _signed(v, unit="")))
    ax.tick_params(length=0)
    handles = [Line2D([], [], marker="o", ls="", color=T.LIGHT, markersize=8, label=f"Outros {d['unit']}")]
    if foc.any():
        handles.insert(0, Line2D([], [], marker="o", ls="", color=T.HIGHLIGHT, markersize=8,
                                 label=f"{d['unit'].capitalize()} da área foco ({city.focus_name})"))
    _legend(fig, handles, 0.035, 1 - (HEAD - 0.05) / H, ncol=2)
    _header(fig, "Airbnb e domicílios vazios",
                 f"{city.name}: {d['unit']} com {_fmt(min_dom)} domicílios ou mais (o tamanho do ponto). Correlação "
                 f"de postos com a variação\ndos não ocupados: {_signed(rho, 2, '')}; com a dos ocupados: {_signed(rho_occ, 2, '')}. "
                 "Anúncios de 2026 e Censo de 2022: associação, não efeito.")
    style.footer(fig, _src_airbnb(d))
    style.save(fig, out)


def airbnb_by_year(d, out):
    """Whole-home listings on the site now, by the year of their first review, focus area and rest."""
    city = d["city"]
    y = change.airbnb_by_year(d["airbnb"], city.focus).set_index("ano")
    y = y[y.index >= 2012]
    W, H = 11, 6.2
    fig, ax = _chart_fig(W, H, left=0.08, right=0.97, top_pad=0.45, bottom=0.75)
    x = y.index.to_numpy()
    f = y.get("foco", pd.Series(0, index=y.index)).to_numpy()
    r = y.get("resto", pd.Series(0, index=y.index)).to_numpy()
    ax.bar(x, f, width=0.72, color=T.HIGHLIGHT, edgecolor="white", linewidth=1.2, label=city.focus_name)
    ax.bar(x, r, bottom=f, width=0.72, color=T.LIGHT, edgecolor="white", linewidth=1.2, label="Resto da cidade")
    for xi, a, b in zip(x, f, r):
        ax.text(xi, a + b, _fmt(a + b), ha="center", va="bottom", fontsize=7.5, color=T.INK)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.set_ylabel("Anúncios de imóvel inteiro")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _fmt(v)))
    name = city.focus_name or "área foco"
    _legend(fig, [Patch(facecolor=T.HIGHLIGHT, label=name[0].upper() + name[1:]),
                  Patch(facecolor=T.LIGHT, label="Resto da cidade")], 0.035, 1 - 1.15 / H, ncol=2)
    _header(fig, "Quando os anúncios de hoje começaram",
                 f"{city.name}: anúncios de imóvel inteiro no Airbnb em {_day(d['airbnb_date'])}, pelo ano da "
                 "primeira avaliação (a melhor pista\nde quando começaram). Os que saíram do site antes da coleta não "
                 f"aparecem; {x[-1]} vai só até a coleta.")
    style.footer(fig, _src_airbnb(d))
    style.save(fig, out)


# --- all ------------------------------------------------------------------------------------------------

def _foco(fn):
    return lambda d, ctx, out: fn(d, ctx, out, focus=True)


# name, function, is a map, inputs it needs (floods, listings, fipezap, change, airbnb, focus)
FIGURES = [
    ("01_map_not_occupied", map_not_occupied, True, ()),
    ("02_map_vacant_apartments", map_vacant_apartments, True, ()),
    ("03_neighborhoods_not_occupied", neighborhoods_not_occupied, False, ()),
    ("04_exposure_by_level", exposure_by_level, False, ("floods", "listings")),
    ("05_map_flood_levels", map_flood_levels, True, ("floods", "listings")),
    ("06_map_studios", map_studios, True, ("floods", "listings")),
    ("07_listings_in_flood", listings_in_flood, False, ("floods", "listings")),
    ("08_price_inside_outside", price_inside_outside, False, ("floods", "listings")),
    ("09_yield_inside_outside", yield_inside_outside, False, ("floods", "listings")),
    ("10_map_furnished", map_furnished, True, ("floods", "listings")),
    ("11_furnished_by_type", furnished_by_type, False, ("floods", "listings")),
    ("12_map_developments", map_developments, True, ("floods", "listings")),
    ("13_developments_area", developments_area, False, ("floods", "listings")),
    ("14_map_cnpj", map_cnpj, True, ()),
    ("15_fipezap_bedrooms", fipezap_bedrooms, False, ("fipezap",)),
    ("16_fipezap_rent", fipezap_rent, False, ("fipezap",)),
    ("17_map_residents_change", map_residents_change, True, ("change",)),
    ("17b_map_residents_change_focus", _foco(map_residents_change), True, ("change", "focus")),
    ("18_map_not_occupied_change", map_not_occupied_change, True, ("change",)),
    ("18b_map_not_occupied_change_focus", _foco(map_not_occupied_change), True, ("change", "focus")),
    ("19_map_occasional_2010", map_occasional_2010, True, ("change",)),
    ("19b_map_occasional_2010_focus", _foco(map_occasional_2010), True, ("change", "focus")),
    ("20_neighborhoods_change_focus", neighborhoods_change_focus, False, ("change", "focus")),
    ("21_neighborhoods_change_losses", neighborhoods_change_losses, False, ("change",)),
    ("22_map_airbnb", map_airbnb, True, ("change", "airbnb")),
    ("22b_map_airbnb_focus", _foco(map_airbnb), True, ("change", "airbnb", "focus")),
    ("23_airbnb_vs_vacancy", airbnb_vs_vacancy, False, ("change", "airbnb")),
    ("24_airbnb_by_year", airbnb_by_year, False, ("change", "airbnb", "focus")),
]


def _has(d, ctx):
    return dict(floods=d["floods"] is not None, listings=d["L"] is not None, fipezap=d["fz"] is not None,
                change=d.get("change_nb") is not None, airbnb=d.get("airbnb") is not None,
                focus=ctx.focus_bounds is not None)


def draw_all(d, fig_dir, theme="chapter", only=None):
    """Draw the figures the city's inputs allow, in one theme, into fig_dir/<theme folder> (capitulo or
    lina-brand)."""
    style.use(theme)
    out = fig_dir / T.name
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(d)
    has = _has(d, ctx)
    for name, fn, is_map, needs in FIGURES:
        if (only and name not in only) or not all(has[n] for n in needs):
            continue
        print(f"  {T.name}/{name}")
        if is_map:
            fn(d, ctx, out / f"{name}.png")
        else:
            fn(d, out / f"{name}.png")
