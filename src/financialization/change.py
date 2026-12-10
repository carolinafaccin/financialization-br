"""Residents and dwellings from 2000 to 2022, and the Airbnb listings, by neighborhood and by H3 cell.

The question: where did a neighborhood lose residents because dwellings left the residential market (more
dwellings not occupied, some of them rented by the night) and where because households got smaller?

- Residents and occupied permanent private dwellings of 2000, 2010 and 2022 come from the BrazilPop weighted
  points: each tract's census count spread over its own addresses, so any area can be summed with the same
  method in the three censuses.
- Dwellings by condition in 2010 come from the 2010 CNEFE, which marks each private dwelling as occupied,
  vacant or of occasional use (the 2022 tract tables give only "not occupied", vacant and occasional use
  together; the split exists only for the whole municipality, in SIDRA 4711).
- Dwellings not occupied in 2022: the tract count (V0003 - V0007) spread over the tract's CNEFE 2022
  dwellings, as in metrics.hex_dwellings.

The change of residents splits in two parts that add up to it (2010 -> 2022):
  dwellings  (occupied dwellings 2022 - 2010) x residents per occupied dwelling 2010
  household  occupied dwellings 2022 x (residents per dwelling 2022 - 2010)
"""
import geopandas as gpd
import numpy as np
import pandas as pd

from . import metrics

# The change maps use H3 resolution 8 (~0.7 km²): in cells of resolution 9 (~0.1 km²) the change mixes the
# real one with the different placement of the addresses in each census (2010 along the street faces, 2022
# at the address coordinates)
RES = 8
MIN_POP = 500    # H3 cells with fewer residents in 2010 (or dwellings in 2022) are left without a class
MIN_DOM = 150
OCC_2010 = ["ocupado", "ocupado_sem_entrevista"]


def _assign(points, nb):
    """Neighborhood name of each point; points just outside every polygon take the nearest one."""
    j = gpd.sjoin(points[["geometry"]], nb[["nome", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    miss = j["nome"].isna()
    if miss.any():
        near = gpd.sjoin_nearest(points.loc[miss[miss].index, ["geometry"]], nb[["nome", "geometry"]])
        j.loc[miss, "nome"] = near.loc[~near.index.duplicated(), "nome"]
    return j["nome"].to_numpy()


def _nao_ocup_2022(cnefe, t):
    """CNEFE 2022 private dwellings with the share of their tract that is not occupied."""
    d = metrics.dwellings(cnefe).copy()
    tt = t.set_index("cd_setor")
    w = (tt["nao_ocup"] / tt["cnefe_dom"].where(tt["cnefe_dom"] > 0)).clip(upper=1)
    d["nao_ocup"] = d["cd_setor"].map(w).fillna(0)
    return d


def _sum(points, cnefe10, d22, airbnb, key):
    """The counts of every source summed by `key` (a column added to each frame)."""
    a = points.pivot_table(index=key, columns="ano", values=["w_people", "w_households"], aggfunc="sum")
    a.columns = [f"{'pop' if v == 'w_people' else 'ocup'}_{y}" for v, y in a.columns]
    c = cnefe10["condicao_domicilio"]
    a["dom_2010"] = cnefe10.groupby(key).size()
    a["vago_2010"] = (c == "vago").groupby(cnefe10[key]).sum()
    a["ocas_2010"] = (c == "uso_ocasional").groupby(cnefe10[key]).sum()
    a["dom_2022"] = d22.groupby(key).size()
    a["nao_ocup_2022"] = d22.groupby(key)["nao_ocup"].sum()
    if airbnb is not None:
        act = airbnb[airbnb["ativo"]]
        a["airbnb"] = airbnb.groupby(key).size()
        a["airbnb_ativos"] = act.groupby(key).size()
        a["airbnb_inteiros"] = act[act["inteiro"]].groupby(key).size()
    return a.fillna(0)


def _rates(a):
    with np.errstate(divide="ignore", invalid="ignore"):
        a["dpop_pct"] = 100 * (a["pop_2022"] / a["pop_2010"] - 1)
        a["dpop_2000_2010_pct"] = 100 * (a["pop_2010"] / a["pop_2000"] - 1)
        a["docup_pct"] = 100 * (a["ocup_2022"] / a["ocup_2010"] - 1)
        a["ddom_pct"] = 100 * (a["dom_2022"] / a["dom_2010"] - 1)
        a["mpd_2010"] = a["pop_2010"] / a["ocup_2010"]
        a["mpd_2022"] = a["pop_2022"] / a["ocup_2022"]
        # the two parts of the change of residents, in % of the 2010 residents
        a["efeito_domicilios_pct"] = 100 * (a["ocup_2022"] - a["ocup_2010"]) * a["mpd_2010"] / a["pop_2010"]
        a["efeito_moradores_pct"] = 100 * a["ocup_2022"] * (a["mpd_2022"] - a["mpd_2010"]) / a["pop_2010"]
        a["pct_nao_ocup_2010"] = 100 * (a["vago_2010"] + a["ocas_2010"]) / a["dom_2010"]
        a["pct_ocas_2010"] = 100 * a["ocas_2010"] / a["dom_2010"]
        a["pct_vago_2010"] = 100 * a["vago_2010"] / a["dom_2010"]
        a["pct_nao_ocup_2022"] = 100 * a["nao_ocup_2022"] / a["dom_2022"]
        a["dnao_ocup_pp"] = a["pct_nao_ocup_2022"] - a["pct_nao_ocup_2010"]
        a["nao_ocup_a_mais"] = a["nao_ocup_2022"] - a["vago_2010"] - a["ocas_2010"]
        if "airbnb_inteiros" in a:
            a["airbnb_por_100dom"] = 100 * a["airbnb_inteiros"] / a["dom_2022"]
    return a.replace([np.inf, -np.inf], np.nan)


def build(points, cnefe10, cnefe, t, nb, airbnb=None, res=RES):
    """(by neighborhood, by H3 cell): residents, dwellings and Airbnb listings, with the rates."""
    d22 = _nao_ocup_2022(cnefe, t)[["nao_ocup", "geometry"]]
    points = points[["ano", "w_people", "w_households", "geometry"]].copy()
    cnefe10 = cnefe10[["condicao_domicilio", "geometry"]].copy()
    frames = [points, cnefe10, d22]
    if airbnb is not None:
        frames.append(airbnb)  # keeps nome and h3, used by airbnb_by_year and the maps
    for f in frames:
        f["nome"] = _assign(f, nb)
        f["h3"] = metrics.h3_cells(f, res)
    by_nb = _rates(_sum(points, cnefe10, d22, airbnb, "nome")).reindex(nb["nome"]).reset_index()
    h = _rates(_sum(points, cnefe10, d22, airbnb, "h3"))
    h = metrics.h3_polygons(h.index, nb.crs).join(h)
    h["classe"] = (h["pop_2010"] >= MIN_POP) & (h["dom_2022"] >= MIN_DOM)
    return by_nb, h


def city_totals(by_nb, sidra):
    """The city in 2000, 2010 and 2022: residents, occupied dwellings, vacant and occasional use (2010 from the
    CNEFE addresses, 2022 from SIDRA 4711)."""
    s = by_nb.sum(numeric_only=True)
    rows = [
        ("Moradores", s["pop_2000"], s["pop_2010"], s["pop_2022"]),
        ("Domicílios particulares permanentes ocupados", s["ocup_2000"], s["ocup_2010"], s["ocup_2022"]),
        ("Domicílios particulares (CNEFE 2010; Censo 2022)", np.nan, s["dom_2010"], sidra["dp"]),
        ("Não ocupados: vagos", np.nan, s["vago_2010"], sidra["vago"]),
        ("Não ocupados: de uso ocasional", np.nan, s["ocas_2010"], sidra["ocasional"]),
    ]
    r = pd.DataFrame(rows, columns=["indicador", "2000", "2010", "2022"])
    r["var_2010_2022_pct"] = (100 * (r["2022"] / r["2010"] - 1)).round(1)
    return r.round(0)


def airbnb_by_year(airbnb, focus):
    """Listings now on the site by year of their first review (the closest to the year they started), whole
    homes, in the focus area and in the rest of the city."""
    a = airbnb[airbnb["inteiro"] & airbnb["first_review"].notna()].copy()
    a["ano"] = a["first_review"].dt.year
    a["area"] = np.where(a["nome"].isin(focus), "foco", "resto")
    g = a.groupby(["ano", "area"]).size().unstack(fill_value=0)
    act = a[a["ativo"]].groupby(["ano", "area"]).size().unstack(fill_value=0).add_suffix("_ativos")
    return g.join(act, how="left").fillna(0).astype(int).reset_index()
