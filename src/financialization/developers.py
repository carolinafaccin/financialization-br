"""National geography of real-estate developers (CNAE 4110-7/00, incorporação de empreendimentos imobiliários).

Every establishment of the CNPJ registry with that main activity, open or closed, by municipality and year the
activity started, with the share capital of the company. Runs for the whole country at once
(`pipeline.py --only brasil`), independent of the city steps. Reads, under sources_dir/receita_federal/cnpj/<month>/t1,
an extract of the open CNPJ data of the Receita Federal: imobiliario/ (every establishment of CNAE divisions 41
and 68, in any registration situation, with the dates of situation and start of activity), empresas/ (legal form
and share capital) and municipios_tom_ibge.csv (the Receita Federal municipality codes linked to the IBGE ones).

- An establishment is a headquarters (matriz) or a branch (filial). Companies are counted by their headquarters;
  branches are counted apart, since developers often register a branch at each building site.
- "Active" is the registry status 02 in the extraction month; a company that closed is still counted in the year
  it opened, so the yearly series of openings does not lose the early years to closures.
- Share capital is the declared capital of the company (one value per CNPJ root), in current reais, not deflated.
"""
import geopandas as gpd
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import style
from .style import T

MONTH = "2026-01"
CNPJ_T1 = f"receita_federal/cnpj/{MONTH}/t1"
POP_2022 = "ibge/censo/populacao_municipal_sidra/t0/sidra_tabela_4714_2022_brasil.json"
MUNICIPIOS = "ibge/malha_municipal/2024/t1/municipios.gpkg"
DEVELOPER = "4110700"
ACTIVITIES = {"4110700": "Incorporação", "4120400": "Construção de edifícios", "6810201": "Compra e venda de imóveis próprios",
              "6810202": "Aluguel de imóveis próprios", "6810203": "Loteamento de imóveis próprios",
              "6821801": "Corretagem", "6821802": "Corretagem no aluguel", "6822600": "Gestão e administração"}
LEGAL = {"2062": "Ltda.", "2240": "Ltda. unipessoal", "2054": "S.A. fechada", "2046": "S.A. aberta",
         "2135": "Empresário individual", "2305": "Eireli"}
CAPITALS = {"1100205", "1302603", "1200401", "5002704", "1600303", "5300108", "1400100", "5103403", "1721000", "3550308",
            "2211001", "3304557", "1501402", "5208707", "2927408", "4205407", "2111300", "2704302", "4314902", "4106902",
            "3106200", "2304400", "2611606", "2507507", "2800308", "2408102", "3205309"}
PERIODS = [(0, 1999, "até 1999"), (2000, 2009, "2000–2009"), (2010, 2019, "2010–2019"), (2020, 2100, "2020–2025")]
# label positions on the national map (points), where the default would collide
LABEL_OFFSETS = {"Goiânia": (-8, -2, "right"), "Brasília": (8, 4, "left"), "São Paulo": (-10, -10, "right"),
                 "Rio de Janeiro": (9, 2, "left"), "Ribeirão Preto": (-8, 4, "right"), "Recife": (9, -6, "left"),
                 "João Pessoa": (9, 4, "left"), "Curitiba": (-10, -4, "right"), "Porto Alegre": (-10, 0, "right"),
                 "Florianópolis": (10, 0, "left"), "Belo Horizonte": (9, 4, "left")}
SOURCE = f"Fonte: Receita Federal, CNPJ ({MONTH}, todas as situações cadastrais); IBGE, Censo 2022. Elaboração própria."


def size_class(pop):
    return pd.cut(pop, [0, 20e3, 100e3, 500e3, np.inf], right=False,
                  labels=["até 20 mil", "20 a 100 mil", "100 a 500 mil", "500 mil ou mais"])


def load(src):
    """Developer establishments with municipality (IBGE code), year, status, legal form and share capital."""
    t1 = src / CNPJ_T1
    e = ds.dataset(str(t1 / "imobiliario")).to_table(filter=ds.field("cnae_principal") == DEVELOPER).to_pandas()
    tom = pd.read_csv(t1 / "municipios_tom_ibge.csv", dtype=str, encoding="utf-8")
    e = e.merge(tom[["municipio_tom", "cod_municipio"]], on="municipio_tom", how="left")
    emp = ds.dataset(str(t1 / "empresas")).to_table(
        columns=["cnpj_basico", "natureza_juridica", "capital_social"],
        filter=ds.field("cnpj_basico").isin(e.cnpj_basico.unique().tolist())).to_pandas().drop_duplicates("cnpj_basico")
    emp["capital_social"] = pd.to_numeric(emp.capital_social.str.replace(",", ".", regex=False), errors="coerce")
    e = e.merge(emp, on="cnpj_basico", how="left")
    e["ano"] = pd.to_numeric(e.data_inicio_atividade.str[:4], errors="coerce").astype("Int64")
    e["ativa"] = e.situacao_cadastral == "02"
    e["matriz"] = e.matriz_filial == "1"
    e["forma"] = e.natureza_juridica.map(LEGAL).fillna("Outras")
    e["periodo"] = pd.cut(e.ano.astype(float), [p[0] - 0.5 for p in PERIODS] + [2100.5], labels=[p[2] for p in PERIODS])
    return e


def population(src):
    rows = json.loads((src / POP_2022).read_text(encoding="utf-8"))[1:]
    p = pd.DataFrame({"cod_municipio": [r["D1C"] for r in rows], "municipio": [r["D1N"] for r in rows],
                      "pop_2022": pd.to_numeric([r["V"] for r in rows], errors="coerce")})
    p["uf"] = p.municipio.str[-2:]
    p["municipio"] = p.municipio.str[:-5]
    p["porte"] = size_class(p.pop_2022)
    p["capital_uf"] = p.cod_municipio.isin(CAPITALS)
    return p


def tables(e, pop):
    hq = e[e.matriz]
    by_year = hq.groupby("ano").agg(abertas=("cnpj_basico", "size"), ainda_ativas=("ativa", "sum"),
                                    capital_mediano=("capital_social", "median"))
    by_year["filiais_abertas"] = e[~e.matriz].groupby("ano").size()
    by_year = by_year.fillna({"filiais_abertas": 0}).astype({"filiais_abertas": int}).reset_index()
    act = hq[hq.ativa]
    m = pd.DataFrame({
        "matrizes_ativas": act.groupby("cod_municipio").size(),
        "filiais_ativas": e[~e.matriz & e.ativa].groupby("cod_municipio").size(),
        "matrizes_ja_abertas": hq.groupby("cod_municipio").size(),
        "capital_social_ativas": act.groupby("cod_municipio").capital_social.sum(),
        "capital_social_mediano_ativas": act.groupby("cod_municipio").capital_social.median(),
        "sa_ativas": act[act.forma.str.startswith("S.A.")].groupby("cod_municipio").size(),
    })
    for lo, hi, label in PERIODS:
        m[f"abertas_{label}"] = hq[hq.ano.between(lo, hi)].groupby("cod_municipio").size()
    m = pop.merge(m, left_on="cod_municipio", right_index=True, how="left")
    count_cols = [c for c in m.columns if c.startswith(("matrizes", "filiais", "abertas", "sa_"))]
    m[count_cols] = m[count_cols].fillna(0).astype(int)
    m["ativas_por_100mil"] = m.matrizes_ativas / m.pop_2022 * 1e5
    by_size = m.groupby("porte", observed=True).agg(municipios=("cod_municipio", "size"), pop_2022=("pop_2022", "sum"),
                                                    matrizes_ativas=("matrizes_ativas", "sum"),
                                                    abertas_2020_2025=("abertas_2020–2025", "sum"),
                                                    capital_social_ativas=("capital_social_ativas", "sum"))
    by_size.loc["capitais"] = m[m.capital_uf].agg({"cod_municipio": "size", "pop_2022": "sum", "matrizes_ativas": "sum",
                                                   "abertas_2020–2025": "sum", "capital_social_ativas": "sum"}).values
    by_size["ativas_por_100mil"] = by_size.matrizes_ativas / by_size.pop_2022 * 1e5
    by_size["parcela_das_ativas_pct"] = by_size.matrizes_ativas / m.matrizes_ativas.sum() * 100
    forms = hq.groupby(["periodo", "forma"], observed=True).size().unstack(fill_value=0)
    return by_year, m.sort_values("matrizes_ativas", ascending=False), by_size.reset_index(), forms.reset_index()


def fig_years(by_year, out, first=1990):
    d = by_year[by_year.ano.between(first, 2025)]
    W, H = 9.5, 5.4
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.09, right=0.97, top=1 - 1.75 / H, bottom=0.75 / H)
    closed = d.abertas - d.ainda_ativas
    ax.bar(d.ano, d.ainda_ativas, color=T.HIGHLIGHT, width=0.8, edgecolor="white", linewidth=0.5)
    ax.bar(d.ano, closed, bottom=d.ainda_ativas, color=T.LIGHT, width=0.8, edgecolor="white", linewidth=0.5)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.set_xlim(first - 1, 2026)
    top = d.loc[d.abertas.idxmax()]
    ax.annotate(f"{int(top.abertas):,}".replace(",", ".") + f" em {int(top.ano)}", (top.ano, top.abertas),
                xytext=(-6, 4), textcoords="offset points", ha="right", fontsize=8.5, color=T.INK)
    fig.legend(handles=[Patch(facecolor=T.HIGHLIGHT, label="ainda ativas em jan. 2026"),
                        Patch(facecolor=T.LIGHT, label="baixadas, suspensas ou inaptas")],
               loc="upper left", bbox_to_anchor=(0.035, 1 - 1.3 / H), ncol=2, fontsize=8.5, handlelength=1.1)
    total = int(by_year.ainda_ativas.sum())
    style.header(fig, "Incorporadoras abertas por ano no Brasil",
                 "Empresas (matrizes) com atividade principal de incorporação imobiliária, pelo ano de início de atividade.\n"
                 + f"{total:,}".replace(",", ".") + " seguem ativas em janeiro de 2026; as abertas há pouco tiveram menos tempo para fechar.")
    style.footer(fig, SOURCE)
    style.save(fig, out)


def fig_map(m, src, out, label_top=12):
    mun = gpd.read_file(src / MUNICIPIOS, columns=["cd_mun", "geometry"])
    mun["cd_mun"] = mun.cd_mun.astype(str)
    states = mun.assign(uf=mun.cd_mun.str[:2], geometry=mun.geometry.simplify(3_000)).dissolve("uf")
    pts = mun.set_index("cd_mun").geometry.representative_point()
    d = m[m.matrizes_ativas > 0].join(pts.rename("pt"), on="cod_municipio").dropna(subset=["pt"])
    d = d.sort_values("matrizes_ativas", ascending=False)
    vmax = d.matrizes_ativas.max()
    size = lambda n: 2 + 900 * n / vmax  # noqa: E731
    recent = d["abertas_2020–2025"] / d.matrizes_ja_abertas.clip(lower=1)
    cls = pd.cut(recent, [-0.01, 0.25, 0.5, 1.01], labels=[0, 1, 2]).astype(int)
    colors = [T.SEQ[0], T.SEQ[2], T.SEQ[4]]
    W, H = 9.5, 9.2
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.02, 0.9 / H, 0.7, 1 - 2.2 / H])
    states.plot(ax=ax, color=T.LAND, edgecolor="white", linewidth=0.6)
    ax.scatter([p.x for p in d.pt], [p.y for p in d.pt], s=size(d.matrizes_ativas), c=[colors[c] for c in cls],
               edgecolor="white", linewidth=0.4, zorder=3)
    for _, r in d.head(label_top).iterrows():
        dx, dy, ha = LABEL_OFFSETS.get(r.municipio, (7, 3, "left"))
        ax.annotate(r.municipio, (r.pt.x, r.pt.y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, ha=ha,
                    color=T.INK, path_effects=style.halo(2), zorder=4)
    style.map_axes(ax, states.total_bounds, pad=50_000)
    x0 = 0.74
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=c, markersize=8, label=lab) for c, lab in
                        zip(colors, ["menos de 25%", "25 a 50%", "mais da metade"])],
               loc="upper left", bbox_to_anchor=(x0, 1 - 1.6 / H), fontsize=8.5, title="Abertas de 2020 a 2025\n(parte das já abertas)",
               title_fontsize=8.5, alignment="left", labelspacing=0.7)
    ref = [r for r in (100, 1_000, 5_000) if r < vmax]
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=T.LIGHT, markersize=np.sqrt(size(r)),
                               label=f"{r:,}".replace(",", ".")) for r in ref],
               loc="upper left", bbox_to_anchor=(x0, 1 - 3.6 / H), fontsize=8.5, title="Incorporadoras ativas",
               title_fontsize=8.5, alignment="left", labelspacing=1.6, borderpad=1)
    style.header(fig, "Onde estão as incorporadoras",
                 "Incorporadoras ativas (matrizes) por município do endereço da sede, em janeiro de 2026.")
    style.footer(fig, SOURCE)
    style.save(fig, out)


def fig_top(m, out, n=20):
    d = m.nlargest(n, "matrizes_ativas").iloc[::-1]
    W, H = 9.5, 1.9 + 0.27 * n + 0.9
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.24, right=0.88, top=1 - 1.85 / H, bottom=1.0 / H)
    left = np.zeros(len(d))
    labels = [p[2] for p in PERIODS]
    cols = [T.SEQ[0], T.SEQ[1], T.SEQ[3], T.SEQ[4]]
    # openings of companies still active, by period (the bar sums to the active headquarters)
    y = np.arange(len(d))
    for lab, c in zip(labels, cols):
        v = d[f"abertas_{lab}"].to_numpy() * (d.matrizes_ativas / d.matrizes_ja_abertas.clip(lower=1)).to_numpy()
        ax.barh(y, v, left=left, color=c, height=0.66, edgecolor="white", linewidth=0.8)
        left += v
    for i, (_, r) in enumerate(d.iterrows()):
        ax.annotate(f"{r.matrizes_ativas:,}".replace(",", ".") + f" · {r.ativas_por_100mil:.0f}/100 mil",
                    (r.matrizes_ativas, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=T.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.municipio} ({r.uf})" for _, r in d.iterrows()], fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, d.matrizes_ativas.max() * 1.22)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    fig.legend(handles=[Patch(facecolor=c, label=lab) for c, lab in zip(cols, labels)], loc="upper left",
               bbox_to_anchor=(0.035, 1 - 1.3 / H), ncol=4, fontsize=8.5, handlelength=1.1,
               title="Década de abertura (proporcional às ainda ativas)", title_fontsize=8.5, alignment="left")
    style.header(fig, f"Os {n} municípios com mais incorporadoras",
                 "Incorporadoras ativas (matrizes) em janeiro de 2026 e por 100 mil habitantes (Censo 2022).")
    style.footer(fig, SOURCE)
    style.save(fig, out)


def run(src, out_root):
    """Tables in outputs_dir/tables/brasil, figures in outputs_dir/figures/brasil/lina-brand."""
    tab, figs = out_root / "tables" / "brasil", out_root / "figures" / "brasil" / "lina-brand"
    tab.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    style.use("brand")
    e = load(src)
    by_year, m, by_size, forms = tables(e, population(src))
    by_year.to_csv(tab / "incorporadoras_por_ano.csv", index=False, encoding="utf-8")
    m.round(2).to_csv(tab / "incorporadoras_por_municipio.csv", index=False, encoding="utf-8")
    by_size.round(2).to_csv(tab / "incorporadoras_por_porte.csv", index=False, encoding="utf-8")
    forms.to_csv(tab / "incorporadoras_forma_juridica.csv", index=False, encoding="utf-8")
    fig_years(by_year, figs / "18_brasil_aberturas_por_ano.png")
    fig_map(m, src, figs / "19_brasil_mapa_incorporadoras.png")
    fig_top(m, figs / "20_brasil_municipios.png")
    no_mun = e.cod_municipio.isna().sum()
    print(f"  {len(e):,} establishments ({e.matriz.sum():,} headquarters), {no_mun} without IBGE code;"
          f" {int(m.matrizes_ativas.sum()):,} active headquarters in {int((m.matrizes_ativas > 0).sum())} municipalities")
    print(by_size.to_string(index=False))
    return by_year, m, by_size, forms
