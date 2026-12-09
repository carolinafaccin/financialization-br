"""Indicators: dwellings not occupied by tract, exposure to floods, prices, furnished rentals,
developments, real-estate firms, the FipeZAP series, the change of residents and dwellings from 2000 to
2022 and the Airbnb listings."""
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon

from .data import COMPACT_M2, FLOOD_2024, TYPE_LABEL, TYPES

MIN_LISTINGS = 20      # cells with fewer listings get no median
AFFECTED = 0.10        # a neighborhood is "affected" when the 2024 flood reached at least 10% of its dwellings

# Published in Almeida, Faccin & Campos (2025), p. 12: dwellings not occupied (vacant or occasional use)
PUBLISHED = {"nao_ocup": 128_239, "pct_nao_ocup": 18.68}


def inside(g, geom):
    """Boolean array: points of g inside geom (prepared, vectorized)."""
    shapely.prepare(geom)
    return shapely.contains_xy(geom, g.geometry.x.to_numpy(), g.geometry.y.to_numpy())


def dwellings(cnefe):
    """CNEFE addresses that are private dwellings (they add up to V0003 of the census)."""
    return cnefe[cnefe["cod_especie"] == "1"]


def assign_tracts(cnefe, tr):
    """CNEFE addresses with the census tract of the tract tables (`cd_setor`).

    The tract code printed in the CNEFE is used when the tract tables have it. About 22 thousand
    dwellings of Porto Alegre carry codes that are not in those tables; they take the tract they fall in
    (or the nearest one, for the few points just outside every polygon).
    """
    c = cnefe.copy()
    known = c["cod_setor"].isin(set(tr["cd_setor"]))
    c["cd_setor"] = c["cod_setor"].where(known)
    rest = gpd.sjoin(c.loc[~known, ["geometry"]], tr[["cd_setor", "geometry"]], how="left", predicate="within")
    rest = rest[~rest.index.duplicated()]
    miss = rest["cd_setor"].isna()
    if miss.any():
        near = gpd.sjoin_nearest(rest.loc[miss, ["geometry"]], tr[["cd_setor", "geometry"]])
        rest.loc[miss, "cd_setor"] = near.loc[~near.index.duplicated(), "cd_setor"]
    c.loc[~known, "cd_setor"] = rest["cd_setor"]
    return c


# --- tracts -----------------------------------------------------------------------------------------

def tracts(tr, cnefe, flood=None):
    """Tract table with the CNEFE dwelling stock by type and the dwellings reached by the 2024 flood
    (none without a flood extent).

    Dwellings not occupied by type are estimated as CNEFE stock minus occupied dwellings of that type
    in the census (the census tables do not split vacant dwellings by type). Tracts where the census
    suppressed the counts by type get no estimate.
    """
    d = dwellings(cnefe).copy()
    d["tipo"] = d["cod_tipo_especi"].map({"101": "casa", "102": "casa", "103": "apto"}).fillna("outro")
    d["inund"] = inside(d, flood) if flood is not None else False
    stock = d.pivot_table(index="cd_setor", columns="tipo", values="inund", aggfunc="size", fill_value=0)
    stock = stock.reindex(columns=["casa", "apto", "outro"], fill_value=0).add_prefix("cnefe_")
    stock["cnefe_dom"] = stock.sum(axis=1)
    stock["dom_inund"] = d.groupby("cd_setor")["inund"].sum()
    t = tr.merge(stock, left_on="cd_setor", right_index=True, how="left")
    for c in ["cnefe_casa", "cnefe_apto", "cnefe_outro", "cnefe_dom", "dom_inund"]:
        t[c] = t[c].fillna(0)
    # bounded by the tract's dwellings not occupied: the CNEFE and the census do not always agree
    t["apto_nao_ocup"] = (t["cnefe_apto"] - t["dppo_apto"]).clip(lower=0).clip(upper=t["nao_ocup"])
    t["casa_nao_ocup"] = (t["cnefe_casa"] - t["dppo_casa"] - t["dppo_vila"]).clip(lower=0).clip(upper=t["nao_ocup"])
    with np.errstate(divide="ignore", invalid="ignore"):
        t["pct_nao_ocup"] = 100 * t["nao_ocup"] / t["dp"].where(t["dp"] > 0)
        t["pct_apto"] = 100 * t["cnefe_apto"] / t["dp"].where(t["dp"] > 0)
        t["pct_1morador"] = 100 * t["dppo_1morador"] / t["dppo"].where(t["dppo"] > 0)
        t["frac_inund"] = (t["dom_inund"] / t["cnefe_dom"].where(t["cnefe_dom"] > 0)).fillna(0)
    t["nao_ocup_inund"] = t["nao_ocup"] * t["frac_inund"]
    t["apto_nao_ocup_inund"] = t["apto_nao_ocup"] * t["frac_inund"]
    return t


def h3_cells(g, res):
    """H3 cell of each point of g (any projected CRS)."""
    ll = g.geometry.to_crs(4326)
    return [h3.latlng_to_cell(y, x, res) for x, y in zip(ll.x, ll.y)]


def h3_polygons(cells, crs):
    """GeoDataFrame of H3 cell polygons, indexed by cell, in the given CRS."""
    cells = list(cells)
    geoms = [Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells]
    return gpd.GeoDataFrame({"h3": cells}, geometry=geoms, crs=4326).to_crs(crs).set_index("h3")


def hex_dwellings(cnefe, t, res=9):
    """Dwellings and dwellings not occupied by H3 cell.

    The census gives dwellings not occupied by tract only, so each CNEFE dwelling carries its tract's
    share (dasymetric allocation): every dwelling of the tract weighs nao_ocup / dwellings, and every
    apartment weighs apartments not occupied / apartments. Cells inherit the tract rates, mixed where
    a cell straddles tracts.
    """
    d = dwellings(cnefe).copy()
    tt = t.set_index("cd_setor")
    w_all = (tt["nao_ocup"] / tt["cnefe_dom"].where(tt["cnefe_dom"] > 0)).clip(upper=1)
    w_apto = (tt["apto_nao_ocup"] / tt["cnefe_apto"].where(tt["cnefe_apto"] > 0)).clip(upper=1)
    apto = d["cod_tipo_especi"] == "103"
    d["nao_ocup"] = d["cd_setor"].map(w_all).fillna(0)
    d["apto"] = apto.astype(int)
    d["apto_nao_ocup"] = np.where(apto, d["cd_setor"].map(w_apto).fillna(0), 0.0)
    d["h3"] = h3_cells(d, res)
    h = d.groupby("h3").agg(dom=("nao_ocup", "size"), nao_ocup=("nao_ocup", "sum"), apto=("apto", "sum"),
                            apto_nao_ocup=("apto_nao_ocup", "sum"))
    h["pct_nao_ocup"] = 100 * h["nao_ocup"] / h["dom"]
    return h3_polygons(h.index, cnefe.crs).join(h)


def hex_counts(points, by, res=8):
    """Points per H3 cell and group (columns), with the cell polygons."""
    p = points.assign(h3=h3_cells(points, res))
    c = p.groupby(["h3", by]).size().unstack(fill_value=0)
    return h3_polygons(c.index, points.crs).join(c)


def city_summary(t, flood=True):
    """Dwellings, occupied and not occupied, for the city and within the 2024 flood (when there is one)."""
    def row(label, total, part):
        return dict(indicador=label, total=round(total), na_mancha_2024=round(part),
                    pct_na_mancha=round(100 * part / total, 1) if total else np.nan)
    tot = t["dp"].sum()
    rows = [
        row("Domicílios particulares", tot, (t["dp"] * t["frac_inund"]).sum()),
        row("Ocupados", t["dpo"].sum(), (t["dpo"] * t["frac_inund"]).sum()),
        row("Não ocupados (vagos ou de uso ocasional)", t["nao_ocup"].sum(), t["nao_ocup_inund"].sum()),
        row("Apartamentos (CNEFE)", t["cnefe_apto"].sum(), (t["cnefe_apto"] * t["frac_inund"]).sum()),
        row("Apartamentos não ocupados (estimativa)", t["apto_nao_ocup"].sum(), t["apto_nao_ocup_inund"].sum()),
        row("Casas não ocupadas (estimativa)", t["casa_nao_ocup"].sum(), (t["casa_nao_ocup"] * t["frac_inund"]).sum()),
    ]
    s = pd.DataFrame(rows)
    s["pct_do_estoque"] = [100.0, 100 * t["dpo"].sum() / tot, 100 * t["nao_ocup"].sum() / tot,
                           100 * t["cnefe_apto"].sum() / tot,
                           100 * t["apto_nao_ocup"].sum() / t["cnefe_apto"].sum(),
                           100 * t["casa_nao_ocup"].sum() / t["cnefe_casa"].sum()]
    s["pct_do_estoque"] = s["pct_do_estoque"].round(1)
    return s if flood else s.drop(columns=["na_mancha_2024", "pct_na_mancha"])


def validate(t):
    """Computed vs published (Almeida, Faccin & Campos, 2025)."""
    nao, pct = t["nao_ocup"].sum(), round(100 * t["nao_ocup"].sum() / t["dp"].sum(), 2)
    return pd.DataFrame([
        dict(check="Domicílios não ocupados", published=PUBLISHED["nao_ocup"], computed=int(nao),
             ok=int(nao) == PUBLISHED["nao_ocup"]),
        # The paper divides by 686,491 dwellings; the tract table adds up to 686,846
        dict(check="% não ocupados", published=PUBLISHED["pct_nao_ocup"], computed=pct,
             ok=abs(pct - PUBLISHED["pct_nao_ocup"]) < 0.05),
    ])


def by_type(t, sidra):
    """Dwellings not occupied by type, estimated per tract (CNEFE stock minus occupied), against the city
    totals by type that the census published later (SIDRA 9866)."""
    rows = [("Apartamentos", t["apto_nao_ocup"].sum(), sidra["apto_vago"] + sidra["apto_ocasional"]),
            ("Casas (inclusive de vila ou condomínio)", t["casa_nao_ocup"].sum(),
             sidra["casa_vago"] + sidra["casa_ocasional"])]
    r = pd.DataFrame(rows, columns=["tipo", "estimativa", "ibge"])
    r["dif_pct"] = (100 * (r["estimativa"] / r["ibge"] - 1)).round(1)
    r["estimativa"] = r["estimativa"].round()
    return r


# --- exposure to the floods -------------------------------------------------------------------------

def _groups(cnefe, L, devs, cnpj):
    """Point sets compared across flood levels: label -> GeoDataFrame."""
    d = dwellings(cnefe)
    p = L[L["local_preciso"]]
    sale = p[p["transacao"] == "venda"]
    return {
        "Domicílios (CNEFE)": d,
        "Apartamentos (CNEFE)": d[d["cod_tipo_especi"] == "103"],
        "Studios e kitnets à venda": sale[sale["tipologia"] == "kitnet_studio"],
        "Apartamentos à venda": sale[sale["tipologia"] == "apartamento"],
        f"Lançamentos compactos (até {COMPACT_M2} m²)": devs[devs["compacto"]],
        "Outros lançamentos": devs[~devs["compacto"]],
        "Incorporadoras (CNPJ)": cnpj[cnpj["grupo"] == "Incorporação"],
    }


def exposure_by_level(floods, t, cnefe, L, devs, cnpj):
    """Share of each group inside each flood extent, plus the estimated dwellings not occupied."""
    groups = _groups(cnefe, L, devs, cnpj)
    d = dwellings(cnefe)
    rows = []
    for layer, f in floods.drop(index=[i for i in floods.index if i.startswith("rh")]).iterrows():
        r = dict(layer=layer, nivel_cm=f["nivel_cm"], rotulo=f["rotulo"], tipo=f["tipo"])
        for label, g in groups.items():
            r[label] = 100 * inside(g, f.geometry).mean() if len(g) else np.nan
        # dwellings not occupied: each tract's count times the share of its dwellings inside
        frac = d[inside(d, f.geometry)].groupby("cd_setor").size() / t.set_index("cd_setor")["cnefe_dom"]
        frac = frac.reindex(t["cd_setor"]).fillna(0).to_numpy()
        r["Domicílios não ocupados (estimativa)"] = 100 * (t["nao_ocup"].to_numpy() * frac).sum() / t["nao_ocup"].sum()
        rows.append(r)
    return pd.DataFrame(rows).sort_values("nivel_cm").round(1)


def exposure_2024(floods, t, cnefe, L, devs, cnpj):
    """How much of each stock lies inside the May 2024 flood (and the Sentinel-2 observed water)."""
    f24 = floods.loc[FLOOD_2024].geometry
    sen = floods.loc[[i for i in floods.index if i.startswith("rh")][0]].geometry
    p = L[L["local_preciso"]]
    sets = {}
    for label, g in _groups(cnefe, L, devs, cnpj).items():
        sets[label] = g
    for tr_, lab in (("venda", "à venda"), ("aluguel", "para alugar")):
        for ty in TYPES:
            sets[f"{TYPE_LABEL[ty]} {lab}"] = p[(p["transacao"] == tr_) & (p["tipologia"] == ty)]
    rent = p[p["transacao"] == "aluguel"]
    sets["Aluguéis mobiliados"] = rent[rent["mobiliado"] == True]  # noqa: E712
    sets["Aluguéis sem mobília"] = rent[rent["mobiliado"] == False]  # noqa: E712
    for grp in cnpj["grupo"].unique():
        sets[f"CNPJ: {grp}"] = cnpj[cnpj["grupo"] == grp]
    rows = []
    for label, g in sets.items():
        a, b = inside(g, f24), inside(g, sen)
        rows.append(dict(grupo=label, total=len(g), na_mancha_2024=int(a.sum()),
                         pct_mancha_2024=round(100 * a.mean(), 1) if len(g) else np.nan,
                         pct_sentinel2=round(100 * b.mean(), 1) if len(g) else np.nan))
    return pd.DataFrame(rows)


# --- listings ---------------------------------------------------------------------------------------

def flag_flood(L, flood):
    L = L.copy()
    L["inund"] = inside(L, flood)
    return L


def affected_neighborhoods(nb_table):
    return nb_table.loc[nb_table["pct_dom_inund"] >= 100 * AFFECTED, "nome"].tolist()


def price_flood(L, affected):
    """Median R$/m² inside vs outside the 2024 flood, only in the affected neighborhoods."""
    p = L[L["local_preciso"] & L["nome"].isin(affected)]
    g = p.groupby(["transacao", "tipologia", "inund"])["preco_m2"].agg(["size", "median"]).unstack("inund")
    g.columns = [f"{a}_{'dentro' if b else 'fora'}" for a, b in g.columns]
    g = g.rename(columns={"size_dentro": "n_dentro", "size_fora": "n_fora",
                          "median_dentro": "m2_dentro", "median_fora": "m2_fora"}).reset_index()
    for side in ("dentro", "fora"):
        g.loc[g[f"n_{side}"].fillna(0) < MIN_LISTINGS, f"m2_{side}"] = np.nan
    g["dif_pct"] = 100 * (g["m2_dentro"] / g["m2_fora"] - 1)
    g = g[g["tipologia"].isin(TYPES)]
    g["ordem"] = g["tipologia"].map({t: i for i, t in enumerate(TYPES)})
    return g.sort_values(["transacao", "ordem"]).drop(columns="ordem").round(1)


def yields(price):
    """Gross annual yield (12 × median rent per m² / median sale price per m²), inside vs outside."""
    v = price[price["transacao"] == "venda"].set_index("tipologia")
    a = price[price["transacao"] == "aluguel"].set_index("tipologia")
    y = pd.DataFrame({side: 100 * 12 * a[f"m2_{side}"] / v[f"m2_{side}"] for side in ("dentro", "fora")})
    return y.reindex([t for t in TYPES if t in y.index]).dropna(how="all").round(2).reset_index()


def furnished(L):
    """Share of furnished rentals by typology, inside and outside the 2024 flood (precise locations)."""
    r = L[(L["transacao"] == "aluguel") & L["local_preciso"] & L["mobiliado"].notna()].copy()
    r["mobiliado"] = r["mobiliado"].astype(float)
    g = r.groupby(["tipologia", "inund"])["mobiliado"].agg(["size", "mean"]).unstack("inund")
    g.columns = [f"{a}_{'dentro' if b else 'fora'}" for a, b in g.columns]
    g = g.rename(columns={"size_dentro": "n_dentro", "size_fora": "n_fora",
                          "mean_dentro": "pct_dentro", "mean_fora": "pct_fora"})
    g[["pct_dentro", "pct_fora"]] *= 100
    tot = r.groupby("tipologia")["mobiliado"].agg(n="size", pct="mean")
    g["n"], g["pct"] = tot["n"], 100 * tot["pct"]
    return g.reindex([t for t in TYPES if t in g.index]).reset_index().round(1)


# --- neighborhoods ----------------------------------------------------------------------------------

def neighborhoods(nb, t, L, devs, cnpj):
    """One row per neighborhood: dwellings, not occupied, flood, listings, developments and firms (listings
    and developments only where they were collected)."""
    pts = t.copy()
    pts["geometry"] = t.geometry.representative_point()
    pts = gpd.sjoin(pts, nb[["nome", "geometry"]], predicate="within").drop(columns="index_right")
    a = pts.groupby("nome")[["dp", "nao_ocup", "cnefe_dom", "dom_inund", "nao_ocup_inund", "cnefe_apto", "apto_nao_ocup",
                             "dppo", "dppo_1morador"]].sum()
    a["pct_nao_ocup"] = 100 * a["nao_ocup"] / a["dp"]
    a["pct_dom_inund"] = 100 * a["dom_inund"] / a["cnefe_dom"]
    a["pct_apto_nao_ocup"] = 100 * a["apto_nao_ocup"] / a["cnefe_apto"].where(a["cnefe_apto"] > 0)
    a["pct_1morador"] = 100 * a["dppo_1morador"] / a["dppo"]
    cj = gpd.sjoin(cnpj, nb[["nome", "geometry"]], predicate="within")
    for grp, col in (("Incorporação", "cnpj_incorporacao"), ("Aluguel de imóveis próprios", "cnpj_aluguel"),
                     ("Holdings", "cnpj_holdings")):
        a[col] = cj[cj["grupo"] == grp].groupby("nome").size()
    fill = ["cnpj_incorporacao", "cnpj_aluguel", "cnpj_holdings"]
    if L is None:
        a[fill] = a[fill].fillna(0).astype(int)
        return a.reindex(nb["nome"]).fillna({c: 0 for c in fill}).round(1).reset_index()
    sale = L[L["transacao"] == "venda"]
    rent = L[L["transacao"] == "aluguel"]
    a["anuncios_studio"] = L[L["tipologia"].isin(["kitnet_studio", "flat"])].groupby("nome").size()
    apt_sale = sale[sale["tipologia"] == "apartamento"].groupby("nome")["preco_m2"].agg(["size", "median"])
    a["m2_venda_apto"] = apt_sale["median"].where(apt_sale["size"] >= MIN_LISTINGS)
    r = rent[rent["mobiliado"].notna()].astype({"mobiliado": float}).groupby("nome")["mobiliado"].agg(["size", "mean"])
    a["n_aluguel"] = r["size"]
    a["pct_mobiliado"] = (100 * r["mean"]).where(r["size"] >= MIN_LISTINGS)
    dv = gpd.sjoin(devs, nb[["nome", "geometry"]], predicate="within")
    a["lancamentos"] = dv.groupby("nome").size()
    a["lancamentos_compactos"] = dv[dv["compacto"]].groupby("nome").size()
    fill += ["anuncios_studio", "n_aluguel", "lancamentos", "lancamentos_compactos"]
    a[fill] = a[fill].fillna(0).astype(int)
    a = a.reindex(nb["nome"]).fillna({c: 0 for c in fill})
    return a.round(1).reset_index()


# --- developments and firms -------------------------------------------------------------------------

def developments(devs, flood):
    d = devs.copy()
    d["inund"] = inside(d, flood)
    cols = ["incorporadora", "empreendimento", "bairro", "area_min", "area_max", "quartos_min", "quartos_max",
            "status", "preco", "compacto", "inund"]
    return d, d[cols].sort_values(["inund", "compacto", "incorporadora"], ascending=[False, False, True])


def developments_summary(d):
    g = pd.crosstab(d["compacto"], d["inund"], margins=True)
    g.index = g.index.map({True: f"Compactos (menor unidade até {COMPACT_M2} m²)", False: "Outros", "All": "Total"})
    g.columns = g.columns.map({True: "na_mancha_2024", False: "fora", "All": "total"})
    g["pct_na_mancha"] = (100 * g["na_mancha_2024"] / g["total"]).round(1)
    return g.reset_index(names="lancamentos")


def cnpj_summary(cnpj):
    s = cnpj.groupby("grupo").agg(estabelecimentos=("cnpj_basico", "size"),
                                  ltda=("natureza_juridica", lambda x: (x == "2062").sum()),
                                  sa_fechada=("natureza_juridica", lambda x: (x == "2054").sum()))
    return s.sort_values("estabelecimentos", ascending=False).reset_index()


# --- FipeZAP ----------------------------------------------------------------------------------------

def fipezap(f):
    """Monthly series: sale price index by bedrooms and rent index (both rebased to Jan 2019 = 100), and the
    rental yield in % a year (FipeZAP publishes it as a monthly fraction)."""
    v = f[(f["transacao"] == "Venda") & (f["metrica"] == "Número-Índice")].pivot(
        index="data", columns="dormitorios", values="valor")
    base = v.loc[v.index >= "2019-01-01"].iloc[0]
    v = 100 * v / base
    v.columns = [f"venda_{c}" for c in v.columns]
    loc = f[(f["transacao"] == "Locação") & (f["metrica"] == "Número-Índice") & (f["dormitorios"] == "Total")]
    loc = loc.set_index("data")["valor"]
    loc = 100 * loc / loc[loc.index >= "2019-01-01"].iloc[0]
    y = f[f["transacao"].str.startswith("Rentabilidade") & (f["dormitorios"] == "Total")].set_index("data")["valor"]
    out = v.join(loc.rename("aluguel_Total"), how="outer").join((1200 * y).rename("rentabilidade_anual"), how="outer")
    return out.reset_index()


def fipezap_change(fz, ref="2024-04-01"):
    """Change from `ref` (April 2024, the month before the Porto Alegre flood, by default) to the latest
    month, per series."""
    s = fz.set_index("data")
    rows = []
    for c in s.columns:
        x = s[c].dropna()
        if x.empty or pd.Timestamp(ref) not in x.index:
            continue
        rows.append(dict(serie=c, mes_ref=ref[:7], valor_ref=round(x[ref], 2), ultimo_mes=x.index[-1].strftime("%Y-%m"),
                         ultimo=round(x.iloc[-1], 2), variacao_pct=round(100 * (x.iloc[-1] / x[ref] - 1), 1)))
    return pd.DataFrame(rows)
