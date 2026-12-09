import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from financialization import metrics


def test_inside():
    g = gpd.GeoDataFrame(geometry=gpd.points_from_xy([0.5, 2, 0.9], [0.5, 2, 0.1]))
    assert metrics.inside(g, box(0, 0, 1, 1)).tolist() == [True, False, True]


def test_fipezap_change():
    fz = pd.DataFrame({"data": pd.to_datetime(["2024-04-01", "2025-01-01", "2026-08-01"]),
                       "venda_Total": [100.0, 105.0, 110.0]})
    r = metrics.fipezap_change(fz).iloc[0]
    assert r["variacao_pct"] == 10.0 and r["ultimo_mes"] == "2026-08"


def test_yields():
    price = pd.DataFrame({"transacao": ["venda", "aluguel"], "tipologia": ["apartamento", "apartamento"],
                          "m2_dentro": [6000.0, 40.0], "m2_fora": [6000.0, 50.0]})
    y = metrics.yields(price).set_index("tipologia")
    assert y.loc["apartamento", "dentro"] == 8.0 and y.loc["apartamento", "fora"] == 10.0


def test_placeholder_coords():
    from financialization import almeida2025
    df = pd.DataFrame({"empreendimento": ["A", "B", "C", "D"], "endereco": ["Rua 1", "Rua 2", "Rua 3", "Rua 3"],
                       "latitude": [-30.03, -30.03, -30.05, -30.05], "longitude": [-51.2, -51.2, -51.1, -51.1]})
    # A and B share a point at different addresses (fallback); C and D are two phases at the same address
    assert almeida2025._placeholder_coords(df).tolist() == [True, True, False, False]


def test_table1_matches_sidra_before_2022():
    from financialization import almeida2025
    t = almeida2025.table1()
    assert t[t["ano"] < 2022]["ok"].all() and not t[t["ano"] == 2022]["ok"].all()


def test_change_parts_add_up():
    from financialization import change
    a = pd.DataFrame({"pop_2000": [90.0], "pop_2010": [100.0], "pop_2022": [88.0], "ocup_2010": [40.0],
                      "ocup_2022": [38.0], "dom_2010": [50.0], "vago_2010": [5.0], "ocas_2010": [3.0],
                      "dom_2022": [52.0], "nao_ocup_2022": [14.0]})
    r = change._rates(a).iloc[0]
    assert abs(r["efeito_domicilios_pct"] + r["efeito_moradores_pct"] - r["dpop_pct"]) < 1e-9
    assert r["efeito_domicilios_pct"] == -5.0


def test_resolve_any_city():
    from financialization import cities
    c = cities.REGISTRY["sao_paulo"]
    assert c.uf == "35" and c.sigla == "SP" and cities.slugify("Florianópolis") == "florianopolis"
