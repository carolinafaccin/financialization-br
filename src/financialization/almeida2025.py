"""Retrospective of Almeida, Faccin & Campos (2025), Cadernos Metrópole 27(64), e6469490.

Rebuilds the paper's tables and figures from the data the authors used (copied to sources_dir/almeida2025)
and from the census:

- Gráficos 1 to 3: units and developments launched (Censo Imobiliário, Sinduscon-RS, 2007 to 2018)
- Figura 1: units and developments launched by neighborhood, 2007 to 2015
- Figura 2: dwellings not occupied (2022) and growth of dwellings (2010 to 2022) by neighborhood, with the
  2010 and 2022 CNEFE addresses (the paper's 2010 counts came from the tract tables matched by name)
- Tabela 1: population and dwellings 2000, 2010, 2022 against SIDRA
- Tabela 2: launches by bedrooms (Sinduscon-RS, Sept 2024) against the report
- Figura 3: price per m² (Agente Imóvel 2022-2023, and ZAP Oct 2026) and the studio and one-bedroom
  developments of Melnick and Cyrela Goldsztein (2020 to 2024) by neighborhood

Outputs go to outputs_dir/tables/porto_alegre/almeida2025 and outputs_dir/figures/porto_alegre/<theme>/almeida2025.
"""
from dataclasses import dataclass

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import config as C
from . import data, metrics, style
from .figures import HEAD, FOOT, Ctx, _base, _choropleth, _fmt, _label, _legend
from .style import T

DIR = "almeida2025"
CENSO_IMOB = f"{DIR}/censo_imobiliario_sinduscon/t0/Censo do Mercado Imobiliário 2007-2015_v2.xlsx"
EMPREEND = f"{DIR}/empreendimentos_incorporadoras/t0/CM_64_Base empreendimentos.xlsx"
VALOR_M2 = f"{DIR}/valor_m2_bairros/t0/Bairros_valorização_2023.shp"
CRESC = f"{DIR}/bairros_ibge/t0/poa_cresc_dom_2010-2022_bairros.xlsx"

YEARS = list(range(2007, 2016))
YEARS_LATE = [2016, 2017, 2018]
TYPOLOGY = {"Apto JK": "JK", "1 Dorm": "1 dormitório", "2 Dorm": "2 dormitórios", "3 Dorm": "3 dormitórios",
            "4 Dorm": "4 dormitórios", "Flats": "Flat"}

# Neighborhood names in the developments base -> names of Lei Complementar 12.112/2016
NB_ALIAS = {"Moinhos": "Moinhos de Vento", "Bom fim": "Bom Fim", "Passo d'Areia": "Passo da Areia",
            "Passo d'Areaia": "Passo da Areia", "Mont Serrat": "Montserrat", "Mont'Serrat": "Montserrat",
            "Praia de Belas - RS": "Praia de Belas", "Independencia": "Independência"}

# Published in the paper
PAPER_TABLE1 = {
    2022: dict(pop=1_322_584, total=687_602, ocupados=528_151, nao_ocup=128_263, vago=101_013, ocasional=27_250),
    2010: dict(pop=1_409_351, total=574_831, ocupados=508_813, nao_ocup=65_226, vago=48_934, ocasional=16_292),
    2000: dict(pop=1_360_590, total=503_536, ocupados=441_828, nao_ocup=57_559, vago=42_736, ocasional=14_823),
}
# IBGE, SIDRA (consulted 2026-10-14): population, tables 202 (2000, 2010) and 4709 (2022); dwellings recorded,
# tables 1310 (2000, 2010) and 4711 (2022). Total = private + collective; occupied = private occupied (permanent
# and improvised); not occupied = vacant + occasional use (2000 also had 3,478 "fechados", left out as in the paper).
SIDRA = {
    2022: dict(pop=1_332_845, total=687_679, ocupados=558_607, nao_ocup=128_239, vago=100_997, ocasional=27_242),
    2010: dict(pop=1_409_351, total=574_831, ocupados=508_813, nao_ocup=65_226, vago=48_934, ocasional=16_292),
    2000: dict(pop=1_360_590, total=503_536, ocupados=441_828, nao_ocup=57_559, vago=42_736, ocasional=14_823),
}

# Tabela 2: Panorama do Mercado Imobiliário de Porto Alegre, Sinduscon-RS/Alphaplan/Órulo (ref. Sept 2024),
# vertical residential launches in the last 12 months, read from the report (pages 4 and 5)
SINDUSCON_2024 = pd.DataFrame({
    "tipologia": ["Studio", "1 dormitório", "2 dormitórios", "3 dormitórios", "4 dormitórios"],
    "unidades": [1169, 394, 400, 748, 50], "pct_unidades": [42, 14, 14, 27, 2],
    "vgv_mi": [555, 225, 349, 1457, 261], "pct_vgv": [19, 8, 12, 51, 9]})
PAPER_TABLE2_VGV = ["555 Mi", "225 Mi", "349 Mi", "1.457 Bi", "261 Mi"]


# --- data ---------------------------------------------------------------------------------------------

def _nome_key(s):
    return " ".join(str(s).split()).upper()


def production(src):
    """Units and developments launched per year (Gráfico 1) and units by typology (Gráficos 2 and 3)."""
    x = pd.read_excel(src / CENSO_IMOB, sheet_name="tipologia", header=None)
    year = pd.DataFrame({"ano": YEARS, "empreendimentos": x.iloc[1, 1:10].astype(int).to_numpy(),
                         "unidades": x.iloc[2, 1:10].astype(int).to_numpy()})
    rows = x.iloc[6:12]
    typ = pd.DataFrame({TYPOLOGY[r[0]]: list(r[1:10]) + list(r[11:14]) for r in rows.itertuples(index=False)},
                       index=YEARS + YEARS_LATE).astype(int)
    typ.index.name = "ano"
    return year, typ


def production_by_neighborhood(src, nb):
    """Units and developments launched by neighborhood, 2007-2015 and 2016-2018 (Figura 1)."""
    x = pd.read_excel(src / CENSO_IMOB, sheet_name="bairros", header=None)
    x = x.iloc[2:].copy()
    x = x[x[1].notna() & (x[1] != "Total")]
    # the authors linked each Sinduscon-RS name to a 2016 neighborhood (column 0); Alto Petrópolis, Jardim
    # Planalto and Protásio Alves have no 2016 equivalent and stay off the map
    nome = x[0].map(_nome_key, na_action="ignore")
    cols = {}
    for k, y in enumerate(YEARS + YEARS_LATE):
        cols[f"u{y}"] = pd.to_numeric(x[2 + 2 * k], errors="coerce").fillna(0)
        cols[f"e{y}"] = pd.to_numeric(x[3 + 2 * k], errors="coerce").fillna(0)
    t = pd.DataFrame(cols)
    t.insert(0, "bairro_sinduscon", x[1].str.strip())
    t.insert(1, "NOME", nome)
    t["unidades_2007_2015"] = t[[f"u{y}" for y in YEARS]].sum(axis=1)
    t["empreend_2007_2015"] = t[[f"e{y}" for y in YEARS]].sum(axis=1)
    t["unidades_2016_2018"] = t[[f"u{y}" for y in YEARS_LATE]].sum(axis=1)
    t["empreend_2016_2018"] = t[[f"e{y}" for y in YEARS_LATE]].sum(axis=1)
    t["no_mapa"] = t["NOME"].isin(set(nb["NOME"]))
    return t


def _join_nb(points, nb):
    """Neighborhood of each point; points just outside every polygon take the nearest one."""
    j = gpd.sjoin(points[["geometry"]], nb[["nome", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    miss = j["nome"].isna()
    if miss.any():
        near = gpd.sjoin_nearest(points.loc[miss[miss].index, ["geometry"]], nb[["nome", "geometry"]])
        j.loc[miss, "nome"] = near.loc[~near.index.duplicated(), "nome"]
    return j["nome"]


def dwellings_2010_2022(src, out, city, nb, cnefe, t):
    """Private dwellings by neighborhood in 2010 and 2022, from the CNEFE addresses of each census.

    2010: every private dwelling address (occupied, vacant, occasional use, improvised); the 2010 CNEFE carries
    the condition of each dwelling. 2022: CNEFE private dwellings (they add up to V0003); occupied and not
    occupied come from the tract tables, spread over the tract's addresses.
    """
    c10 = data.load_cnefe_2010(src, out, city)
    c10["nome"] = _join_nb(c10, nb)
    occ = c10["condicao_domicilio"].isin(["ocupado", "ocupado_sem_entrevista", "improvisado"])
    a = c10.groupby("nome").agg(dom_2010=("nome", "size"))
    a["ocup_2010"] = occ.groupby(c10["nome"]).sum()
    a["vago_2010"] = (c10["condicao_domicilio"] == "vago").groupby(c10["nome"]).sum()
    a["ocasional_2010"] = (c10["condicao_domicilio"] == "uso_ocasional").groupby(c10["nome"]).sum()
    d = metrics.dwellings(cnefe).copy()
    d["nome"] = _join_nb(d, nb)
    tt = t.set_index("cd_setor")
    w = (tt["nao_ocup"] / tt["cnefe_dom"].where(tt["cnefe_dom"] > 0)).clip(upper=1)
    d["nao_ocup"] = d["cd_setor"].map(w).fillna(0)
    a["dom_2022"] = d.groupby("nome").size()
    a["nao_ocup_2022"] = d.groupby("nome")["nao_ocup"].sum()
    a["ocup_2022"] = a["dom_2022"] - a["nao_ocup_2022"]
    a = a.reindex(nb["nome"]).fillna(0)
    a["cresc_dom"] = a["dom_2022"] - a["dom_2010"]
    a["cresc_ocup"] = a["ocup_2022"] - a["ocup_2010"]
    a["cresc_dom_pct"] = 100 * a["cresc_dom"] / a["dom_2010"].where(a["dom_2010"] > 0)
    a["pct_nao_ocup_2010"] = 100 * (a["vago_2010"] + a["ocasional_2010"]) / a["dom_2010"].where(a["dom_2010"] > 0)
    a["pct_nao_ocup_2022"] = 100 * a["nao_ocup_2022"] / a["dom_2022"].where(a["dom_2022"] > 0)
    # what the paper mapped (sheet by Carolina Faccin from the census tables, matched by neighborhood name)
    p = pd.read_excel(src / CRESC)
    p["nome"] = p["bairro_atual"].replace({"Menino-Deus": "Menino Deus", "Mont’Serrat": "Montserrat",
                                           "Coronel Aparício Borges": "Cel. Aparicio Borges"})
    p = p.set_index("nome")
    a["artigo_dom_2010"] = p["total_domicilios_2010"]
    a["artigo_dom_2022"] = p["total_domicilios_2022"]
    a["artigo_cresc"] = p["crescimento_total"]
    return a.round(1).reset_index()


def _placeholder_coords(df):
    """Coordinates shared by developments at different addresses: a geocoder fallback, not a location."""
    key = df["latitude"].round(5).astype(str) + "," + df["longitude"].round(5).astype(str)
    n_addr = df.groupby(key)["endereco"].transform(lambda s: s.fillna(df.loc[s.index, "empreendimento"]).nunique())
    return df["latitude"].isna() | (n_addr > 1)


def developments(src, nb):
    """Melnick and Cyrela Goldsztein developments of the authors' base, with a checked neighborhood.

    The base has a neighborhood name for Cyrela and coordinates for most of Melnick; every Cyrela row and some
    Melnick rows carry a fallback coordinate shared by projects at different addresses. The neighborhood comes
    from the coordinate when it is a real one, otherwise from the name.
    """
    cy = pd.read_excel(src / EMPREEND, sheet_name="Cyrela")
    cy.columns = [" ".join(str(c).split()) for c in cy.columns]
    cy = pd.DataFrame({"incorporadora": "Cyrela Goldsztein", "empreendimento": cy["Nome Empreendimento"],
                       "municipio": cy["Município"], "bairro_base": cy["Bairro"], "endereco": cy["Endereço"],
                       "latitude": cy["Latitude"], "longitude": cy["Longitude"], "ano": cy["Ano"],
                       "unidades": cy["Porte do empreendimento"], "subtipo": cy["Subtipo de imóvel"],
                       "area": cy["Área privativa"], "dormitorios": cy["Número de dormitórios"],
                       "preco": cy["Preço de venda"]})
    # Vista Praia de Belas has no município in the base; the Gravataí row says so
    cy["municipio"] = cy["municipio"].fillna(cy["bairro_base"].notna().map({True: "Porto Alegre", False: None}))
    me = pd.read_excel(src / EMPREEND, sheet_name="Melnick", header=1)
    me.columns = [" ".join(str(c).split()) for c in me.columns]
    me = pd.DataFrame({"incorporadora": "Melnick", "empreendimento": me["Nome Empreendimento"],
                       "municipio": me["Município"], "bairro_base": me["Unnamed: 3"], "endereco": me["Endereço"],
                       "latitude": me["Latitude"], "longitude": me["Longitude"], "ano": me["Ano de Lançamento"],
                       "unidades": me["Porte do empreendimento"], "subtipo": me["Subtipo de imóvel"],
                       "area": me["Área construída privativa"], "dormitorios": me["Número de dormitórios"],
                       "preco": me["Preço de venda"]})
    d = pd.concat([cy, me], ignore_index=True)
    d = d[d["empreendimento"].notna()].copy()
    for c in ["ano", "unidades", "area", "dormitorios", "preco", "latitude", "longitude"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["empreendimento", "municipio", "bairro_base", "endereco", "subtipo"]:
        d[c] = d[c].astype("string").str.strip()
    # the authors' own class: "apt e studio" (studios and one-bedroom units, sometimes joinable)
    d["compacto"] = (d["subtipo"] == "apt e studio").fillna(False).astype(bool)
    d["linha_go"] = d["empreendimento"].str.upper().str.startswith("GO ").fillna(False).astype(bool)
    d["preco_m2"] = d["preco"] / d["area"]
    d["coord_valida"] = ~_placeholder_coords(d)
    g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d["longitude"], d["latitude"]), crs=4674).to_crs(nb.crs)
    by_point = gpd.sjoin(g.loc[g["coord_valida"], ["geometry"]], nb[["nome", "geometry"]], predicate="within")["nome"]
    names = {n.upper(): n for n in nb["nome"]}
    by_name = d["bairro_base"].astype("string").str.strip().replace(NB_ALIAS).str.upper().map(names)
    d["bairro_ponto"] = by_point.reindex(d.index)
    d["bairro_nome"] = by_name
    d["bairro"] = d["bairro_ponto"].fillna(d["bairro_nome"])
    # the coordinate the paper's map counted: every point, fallbacks included
    d["bairro_mapa_artigo"] = gpd.sjoin(g[["geometry"]].dropna(), nb[["nome", "geometry"]],
                                        predicate="within")["nome"].reindex(d.index)
    return d


def agente_imovel(src, nb):
    """Asking price per m² by neighborhood, Agente Imóvel 2022-2023 (the layer behind Figura 3)."""
    g = gpd.read_file(src / VALOR_M2)
    g["NOME"] = g["NOME"].map(_nome_key)
    v = g.groupby("NOME")["PREÇO M2"].max()
    return nb.set_index("NOME")["nome"].to_frame().join(v.rename("m2_agente_2023")).set_index("nome")[
        "m2_agente_2023"].replace(0, np.nan)


# --- checks -------------------------------------------------------------------------------------------

def table1():
    rows = []
    for year in (2022, 2010, 2000):
        for k in ("pop", "total", "ocupados", "nao_ocup", "vago", "ocasional"):
            pub, off = PAPER_TABLE1[year][k], SIDRA[year][k]
            rows.append(dict(ano=year, variavel=k, artigo=pub, ibge=off, diferenca=pub - off, ok=pub == off))
    return pd.DataFrame(rows)


def table2():
    t = SINDUSCON_2024.copy()
    t["artigo_vgv"] = PAPER_TABLE2_VGV
    return t


# --- figures ------------------------------------------------------------------------------------------

def _two_maps(width=12, height=8.2, legend_h=1.45):
    """Two city maps side by side with a legend band under each."""
    fig = plt.figure(figsize=(width, height))
    h = 1 - (HEAD + FOOT + legend_h) / height
    b = (FOOT + legend_h) / height
    axes = [fig.add_axes([0.01, b, 0.48, h]), fig.add_axes([0.51, b, 0.48, h])]
    return fig, axes, (FOOT + legend_h - 0.1) / height


def _ramp(n):
    return T.SEQ[-n:] if n < len(T.SEQ) else T.SEQ


def _choro_panel(ax, ctx, g, col, breaks, colors, labels, title, lx, ly, fig, nodata=None):
    _base(ax, ctx, neighborhoods=False)
    _choropleth(ax, g, col, breaks, colors)
    ctx.nb.boundary.plot(ax=ax, color=T.BORDER, linewidth=0.6, zorder=1.5)
    handles = [Patch(facecolor=c, label=lab) for lab, c in zip(labels, colors)]
    if nodata:
        handles.append(Patch(facecolor=T.LAND, edgecolor=T.AXIS, label=nodata))
    _legend(fig, handles, lx, ly, title, ncol=2, columnspacing=1.2)


def map_production(d, r, ctx, out):
    """Figura 1: units and developments launched by neighborhood, 2007-2015."""
    p = r.production_nb[r.production_nb["no_mapa"]].groupby("NOME")[["unidades_2007_2015", "empreend_2007_2015"]].sum()
    g = ctx.nb.merge(p, left_on="NOME", right_index=True, how="left").fillna({"unidades_2007_2015": 0,
                                                                              "empreend_2007_2015": 0})
    fig, (a1, a2), ly = _two_maps()
    bu, be = [1, 500, 1000, 2000, 3000, 1e9], [1, 20, 50, 100, 200, 1e9]
    _choro_panel(a1, ctx, g, "unidades_2007_2015", bu, T.SEQ, ["1–499", "500–999", "1.000–1.999", "2.000–2.999",
                 f"3.000–{_fmt(g['unidades_2007_2015'].max())}"], "Unidades lançadas, 2007–2015", 0.04, ly, fig,
                 "Nenhuma")
    _choro_panel(a2, ctx, g, "empreend_2007_2015", be, T.SEQ, ["1–19", "20–49", "50–99", "100–199",
                 f"200–{_fmt(g['empreend_2007_2015'].max())}"], "Empreendimentos lançados, 2007–2015", 0.54, ly, fig,
                 "Nenhum")
    top_u = g.sort_values("unidades_2007_2015", ascending=False)["nome"].head(3).tolist()
    top_e = g.sort_values("empreend_2007_2015", ascending=False)["nome"].head(3).tolist()
    _label(a1, ctx.nb, top_u, fontsize=7, min_dist=1500)
    _label(a2, ctx.nb, top_e, fontsize=7, min_dist=1500)
    style.scalebar(a2, km=5, loc=(0.62, 0.04))
    y = r.year
    style.header(fig, "Onde se lançou entre 2007 e 2015",
                 f"Unidades e empreendimentos residenciais lançados por bairro: {_fmt(y['unidades'].sum())} unidades em "
                 f"{_fmt(y['empreendimentos'].sum())} empreendimentos.\nRefaz a Figura 1 de Almeida, Faccin e Campos "
                 "(2025) com os nomes do Sinduscon-RS ligados aos bairros de 2016.")
    style.footer(fig, "Fonte: elaborado pelas autoras com base no Censo Imobiliário (Sinduscon-RS, 2007 a 2015).")
    style.save(fig, out)


def production_chart(d, r, out):
    """Gráficos 1 to 3: units and developments per year, and units by typology, 2007-2018."""
    y, typ = r.year, r.typologies
    W, H = 11, 8.4
    fig = plt.figure(figsize=(W, H))
    top = 1 - (HEAD + 0.2) / H
    a1 = fig.add_axes([0.07, 0.56, 0.4, top - 0.56])
    a3 = fig.add_axes([0.57, 0.56, 0.4, top - 0.56])
    a2 = fig.add_axes([0.07, 0.1, 0.4, 0.36])
    a4 = fig.add_axes([0.57, 0.1, 0.4, 0.36])
    a1.bar(y["ano"], y["unidades"], color=T.CAT[0], width=0.7)
    a1.set_title("Unidades lançadas", loc="left", fontsize=10, fontweight="semibold")
    a3.plot(y["ano"], y["empreendimentos"], color=T.CAT[1], lw=2, marker="o", mec="white")
    a3.set_ylim(0, 500)
    a3.set_title("Empreendimentos lançados", loc="left", fontsize=10, fontweight="semibold")
    for ax in (a1, a3):
        ax.set_xticks(YEARS)
        ax.set_xticklabels([str(v)[2:] for v in YEARS])
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _fmt(v)))
    big = ["2 dormitórios", "3 dormitórios"]
    small = ["1 dormitório", "4 dormitórios", "JK", "Flat"]
    colors = dict(zip(big + small, [T.CAT[0], T.CAT[1], T.CAT[0], T.CAT[1], T.CAT[2], T.DARK]))
    for ax, cols, ttl in ((a2, big, "Unidades de 2 e 3 dormitórios"),
                          (a4, small, "Unidades de 1 e 4 dormitórios, JK e flats")):
        for c in cols:
            v = typ[c]
            for part in (v.loc[YEARS], v.loc[YEARS_LATE]):
                ax.plot(part.index, part.values, color=colors[c], lw=2, marker="o", ms=4, mec="white")
        ends = typ.loc[2018, cols].sort_values()
        gap = 0.06 * typ[cols].to_numpy().max()
        y_prev = -np.inf
        for c, v_end in ends.items():
            y_prev = max(v_end, y_prev + gap)
            ax.text(2018.3, y_prev, c, va="center", fontsize=8, color=T.INK)
        ax.axvspan(2015.5, 2018.5, color=T.GRID, alpha=0.5, lw=0, zorder=0)
        ax.set_xlim(2006.5, 2020.3)
        ax.set_xticks(YEARS + YEARS_LATE)
        ax.set_xticklabels([str(v)[2:] for v in YEARS + YEARS_LATE])
        ax.grid(axis="x", visible=False)
        ax.set_title(ttl, loc="left", fontsize=10, fontweight="semibold")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _fmt(v)))
    a2.set_ylim(0, None)
    a4.set_ylim(0, None)
    style.header(fig, "Lançamentos residenciais em Porto Alegre, 2007–2018",
                 "Refaz os Gráficos 1 a 3 de Almeida, Faccin e Campos (2025). Em cinza, 2016 a 2018 (Gráfico 3). "
                 "As tipologias somam\nmenos unidades que o total do Gráfico 1: o Censo Imobiliário não classifica "
                 "todas as unidades.")
    style.footer(fig, "Fonte: elaborado pelas autoras com base no Censo Imobiliário (Sinduscon-RS, 2007 a 2018).")
    style.save(fig, out)


def map_not_occupied_growth(d, r, ctx, out):
    """Figura 2: dwellings not occupied (2022) and growth of private dwellings (2010-2022) by neighborhood."""
    g = ctx.nb.merge(r.dwellings, on="nome", how="left")
    fig, (a1, a2), ly = _two_maps()
    bp = [0, 15, 20, 25, 30, 101]
    _choro_panel(a1, ctx, g, "pct_nao_ocup_2022", bp, T.SEQ, ["menos de 15%", "15–20%", "20–25%", "25–30%",
                 "30% ou mais"], "Domicílios não ocupados, 2022", 0.04, ly, fig)
    bg = [-1e9, 0, 1000, 2500, 4000, 1e9]
    div = [T.CAT[1], T.SEQ[0], T.SEQ[1], T.SEQ[3], T.SEQ[4]]
    _choro_panel(a2, ctx, g, "cresc_dom", bg, div, ["perdeu domicílios", "0–999", "1.000–2.499", "2.500–3.999",
                 "4.000 ou mais"], "Crescimento de domicílios particulares, 2010–2022", 0.54, ly, fig)
    _label(a1, ctx.nb, g.sort_values("pct_nao_ocup_2022", ascending=False)["nome"].head(4).tolist(), fontsize=7, min_dist=1500)
    _label(a2, ctx.nb, g.sort_values("cresc_dom", ascending=False)["nome"].head(4).tolist(), fontsize=7, min_dist=1500)
    style.scalebar(a2, km=5, loc=(0.62, 0.04))
    s = r.dwellings.sum(numeric_only=True)
    style.header(fig, "Domicílios vazios e domicílios novos",
                 f"De 2010 a 2022 a cidade ganhou {_fmt(s['cresc_dom'])} domicílios particulares e perdeu "
                 f"{_fmt(SIDRA[2010]['pop'] - SIDRA[2022]['pop'])} moradores. Refaz a Figura 2 de\nAlmeida, Faccin e "
                 "Campos (2025) com os endereços do CNEFE de 2010 e 2022 (todos os domicílios particulares, "
                 "ocupados ou não).")
    style.footer(fig, "Fonte: elaborado pelas autoras com base em IBGE (Censos 2010 e 2022, CNEFE 2010 e 2022).")
    style.save(fig, out)


def map_price_studios(d, r, ctx, out):
    """Figura 3: price per m² (ZAP, Oct 2026) and studio/one-bedroom developments of Melnick and Cyrela."""
    dv = r.developments
    f3 = dv[dv["compacto"] & dv["ano"].between(2020, 2024) & (dv["municipio"] == "Porto Alegre")]
    n = f3.groupby("bairro").size().rename("lanc")
    g = ctx.nb.merge(d.nbt[["nome", "m2_venda_apto"]], on="nome", how="left").merge(
        n, left_on="nome", right_index=True, how="left").fillna({"lanc": 0})
    fig, (a1, a2), ly = _two_maps()
    bp = [0, 6000, 8000, 10000, 12000, 1e9]
    _choro_panel(a1, ctx, g, "m2_venda_apto", bp, T.SEQ, ["menos de R$ 6 mil", "R$ 6–8 mil", "R$ 8–10 mil",
                 "R$ 10–12 mil", "R$ 12 mil ou mais"], "Apartamentos à venda: mediana do R$/m², out. 2026",
                 0.04, ly, fig, f"Menos de {metrics.MIN_LISTINGS} anúncios")
    bl = [1, 2, 3, 1e9]
    _choro_panel(a2, ctx, g, "lanc", bl, [T.SEQ[1], T.SEQ[3], T.SEQ[4]], ["1", "2", "3 ou mais"],
                 "Empreendimentos de studios e 1 dormitório,\nMelnick e Cyrela Goldsztein, 2020–2024", 0.54, ly, fig,
                 "Nenhum")
    _label(a1, ctx.nb, g.sort_values("m2_venda_apto", ascending=False)["nome"].head(3).tolist(), fontsize=7,
           min_dist=2500)
    _label(a2, ctx.nb, n.sort_values(ascending=False).index[:4].tolist(), fontsize=7, min_dist=2500)
    style.scalebar(a2, km=5, loc=(0.62, 0.04))
    both = g.set_index("nome")[["m2_venda_apto"]].join(r.agente_imovel).dropna()
    rho = both.corr(method="spearman").iloc[0, 1]
    style.header(fig, "Preço do m² e studios de investimento",
                 f"{len(f3)} empreendimentos compactos de Melnick e Cyrela Goldsztein (2020–2024) em "
                 f"{n.size} bairros. Refaz a Figura 3 de Almeida, Faccin e Campos (2025)\ncom os anúncios do ZAP e "
                 f"a localização conferida; a ordem dos bairros pelo preço segue a do Agente Imóvel de 2022–2023 "
                 f"(Spearman {_fmt(rho, 2)}).")
    style.footer(fig, "Fonte: elaborado pelas autoras com base em anúncios do ZAP Imóveis (6 out. 2026) e na base de "
                      "empreendimentos de Almeida, Faccin e Campos (2025).")
    style.save(fig, out)


FIGURES = [
    ("a25_graficos_1_3_lancamentos", production_chart, False),
    ("a25_figura_1_lancamentos_bairros", map_production, True),
    ("a25_figura_2_nao_ocupados_crescimento", map_not_occupied_growth, True),
    ("a25_figura_3_preco_studios", map_price_studios, True),
]


# --- run ----------------------------------------------------------------------------------------------

@dataclass
class Retrospective:
    """The paper's tables, rebuilt by build(); none is None (the retrospective runs only for Porto Alegre,
    city.published, where every input exists)."""
    year: pd.DataFrame            # Gráfico 1: units and developments launched per year
    typologies: pd.DataFrame      # Gráficos 2 and 3: units launched by typology and year
    production_nb: pd.DataFrame   # Figura 1: units and developments launched by neighborhood
    dwellings: pd.DataFrame       # Figura 2: dwellings not occupied (2022) and growth (2010-2022) by neighborhood
    developments: pd.DataFrame    # Figura 3: developments of Melnick and Cyrela Goldsztein
    agente_imovel: pd.DataFrame   # Figura 3: price per m² by neighborhood, Agente Imóvel 2022-2023


def build(d, src, out):
    """Retrospective of the city d (a CityData of pipeline.py)."""
    year, typ = production(src)
    return Retrospective(
        year=year, typologies=typ, production_nb=production_by_neighborhood(src, d.nb),
        dwellings=dwellings_2010_2022(src, out, d.city, d.nb, d.cnefe, d.t),
        developments=developments(src, d.nb), agente_imovel=agente_imovel(src, d.nb))


def run_tables(d, r, out):
    t = out.tables / DIR
    t.mkdir(parents=True, exist_ok=True)
    tb1 = table1()
    tb1.to_csv(t / "tabela_1_ibge.csv", index=False)
    table2().to_csv(t / "tabela_2_sinduscon.csv", index=False)
    r.year.to_csv(t / "grafico_1_lancamentos_ano.csv", index=False)
    r.typologies.reset_index().to_csv(t / "graficos_2_3_tipologias.csv", index=False)
    r.production_nb.drop(columns=[c for c in r.production_nb if c[0] in "ue" and c[1:].isdigit()]).to_csv(
        t / "figura_1_lancamentos_bairros.csv", index=False)
    r.dwellings.to_csv(t / "figura_2_domicilios_bairros.csv", index=False)
    r.developments.to_csv(t / "figura_3_empreendimentos_melnick_cyrela.csv", index=False)
    nb3 = d.nbt[["nome", "m2_venda_apto"]].set_index("nome").join(r.agente_imovel)
    nb3.round(0).reset_index().to_csv(t / "figura_3_preco_m2_bairros.csv", index=False)
    for _, row in tb1[~tb1["ok"]].iterrows():
        print(f"  Tabela 1 {row['ano']} {row['variavel']}: artigo {row['artigo']}, IBGE {row['ibge']}")
    try:  # local module, not distributed
        from .checagens_almeida2025 import checks
    except ImportError:
        return
    ck = checks(r.year, r.typologies, r.production_nb, r.dwellings, r.developments)
    ck.to_csv(t / "checagens.csv", index=False)
    for _, row in ck.iterrows():
        print(f"  {'ok ' if row['confere'] else 'DIF'} {row['trecho']}: {row['artigo']} | {row['recalculado']}")


def run_figures(d, r, fig_dir, themes, only=None):
    """Draw the figures; the lina-brand ones also go to docs/img for the README and the site (the
    retrospective is closed, unlike the figures of the ongoing analysis)."""
    import shutil

    docs = C.ROOT / "docs" / "img"
    docs.mkdir(parents=True, exist_ok=True)
    for theme in themes:
        style.use(theme)
        o = fig_dir / T.name / DIR
        o.mkdir(parents=True, exist_ok=True)
        ctx = Ctx(d)
        for name, fn, is_map in FIGURES:
            if only and name not in only:
                continue
            print(f"  {T.name}/{DIR}/{name}")
            fn(d, r, ctx, o / f"{name}.png") if is_map else fn(d, r, o / f"{name}.png")
            if theme == "brand":
                shutil.copy(o / f"{name}.png", docs / f"{name}.png")
