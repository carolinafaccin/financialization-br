"""FINANCIALIZATION-BR pipeline: census, CNEFE, population points, floods, listings, Inside Airbnb, FipeZAP and CNPJ ->
tables and figures, for one or more Brazilian cities.

    python pipeline.py                                   # Porto Alegre, everything
    python pipeline.py --city rio_de_janeiro florianopolis sao_paulo
    python pipeline.py --city 4106902                    # any municipality, by its IBGE code
    python pipeline.py --only tables                     # tables (and the checks against the 2025 paper)
    python pipeline.py --only figures --fig 01_map_not_occupied 17_map_residents_change
    python pipeline.py --only figures --theme chapter
    python pipeline.py --only almeida2025                # retrospective of Almeida, Faccin & Campos (2025)
    python pipeline.py --only brasil                     # real-estate developers (CNPJ) in every municipality

A city runs every analysis its inputs allow: the census, CNEFE, population-point, CNPJ and FipeZAP ones anywhere
(FipeZAP covers 56 cities), the flood and listing ones only where REGISTRY (cities.py) has floods and
listings (Porto Alegre), the Airbnb ones where Inside Airbnb publishes the city.

Outputs go to outputs_dir/tables/<city>, outputs_dir/figures/<city>/capitulo (plain palette, Open Sans,
300 dpi, for the book chapter) and outputs_dir/figures/<city>/lina-brand (the author's visual identity).
The first run of a city caches its extracts of the big files in outputs_dir/cache/<city> (minutes; São
Paulo takes longest); later runs take seconds.
"""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry.base import BaseGeometry

sys.path.insert(0, str(Path(__file__).parent / "src"))

from financialization import almeida2025, change, cities, config, data, developers, figures, metrics  # noqa: E402
from financialization.data import FLOOD_2024  # noqa: E402


@dataclass(eq=False)  # eq=False keeps hashing by identity, so figures.py can cache what it derives from one city
class CityData:
    """What build() loads and computes for one city, read by the tables, figures.py and almeida2025.py.

    The national inputs (census, CNEFE, SIDRA, CNPJ) exist for every municipality, so their fields are always
    set. The local ones are None where the city lacks the input, and every reader checks for None (the
    tables and figures that need it are skipped)."""
    city: cities.City
    nb: gpd.GeoDataFrame            # neighborhoods: NOME, nome, geometry (data.load_neighborhoods)
    unit: str                       # "bairros" or "distritos": what nb holds, for the text of the figures
    outline: gpd.GeoSeries          # the city limit, union of nb
    water: gpd.GeoDataFrame         # water bodies around the city (IBGE)
    sidra: dict                     # municipal totals of the 2022 census (SIDRA 4711 and 9866)
    cnefe: gpd.GeoDataFrame         # CNEFE 2022 addresses with their census tract
    t: gpd.GeoDataFrame             # census tracts with the dwelling stock and the estimates of not occupied
    nbt: pd.DataFrame               # one row per neighborhood (metrics.neighborhoods)
    cnpj: gpd.GeoDataFrame          # active real-estate establishments (CNPJ)
    # Flood extents: only where city.floods (Possantti et al. (2024) mapped the Guaíba basin, so Porto Alegre).
    floods: gpd.GeoDataFrame | None = None     # one dissolved polygon per flood layer
    protection: gpd.GeoDataFrame | None = None  # flood protection lines
    flood: BaseGeometry | None = None          # the 2024 flood (floods.loc[FLOOD_2024])
    # Listings: only where city.listings (the ZAP and QuintoAndar collections were made for Porto Alegre).
    L: gpd.GeoDataFrame | None = None          # listings for rent and sale, flagged inside or outside the flood
    steps: pd.DataFrame | None = None          # listings left after each cleaning step
    devs: gpd.GeoDataFrame | None = None       # ZAP new developments (lançamentos), flagged for the flood
    devs_table: pd.DataFrame | None = None     # devs as the developments.csv table
    price: pd.DataFrame | None = None          # R$/m² inside vs outside the flood, in the affected neighborhoods
    # FipeZAP: None where FipeZAP publishes no series for the city (it covers 56).
    fz: pd.DataFrame | None = None
    # Inside Airbnb: only where city.airbnb (Inside Airbnb publishes a few Brazilian cities).
    airbnb: gpd.GeoDataFrame | None = None     # latest snapshot
    airbnb_date: str | None = None             # its date
    # 2000-2022 change: None when population_dir is not set (the BrazilPop points are an optional input).
    change_nb: pd.DataFrame | None = None      # residents, dwellings and rates by neighborhood (change.build)
    change_hex: gpd.GeoDataFrame | None = None  # the same by H3 cell


def build(src, out, city):
    """Load every input the city has and compute the shared tables."""
    tr = data.load_tracts(src, out, city)
    nb, unit = data.load_neighborhoods(src, city, tr)
    line = data.outline(nb)
    water = data.load_water(src, out, city, line)
    floods = protection = flood = None
    if city.floods:
        floods, protection = data.load_floods(src, out, city, line)
        flood = floods.loc[FLOOD_2024].geometry
    sidra = data.load_sidra(src, city)
    cnefe = metrics.assign_tracts(data.load_cnefe(src, out, city), tr)
    t = metrics.tracts(tr, cnefe, flood)
    L = steps = devs = devs_table = price = None
    if city.listings:
        L, steps = data.load_listings(src, out, city, nb)
        L = metrics.flag_flood(L, flood)
        devs, devs_table = metrics.developments(data.load_developments(src, out, city), flood)
    cnpj = data.load_cnpj(src, out, city)
    nbt = metrics.neighborhoods(nb, t, L, devs, cnpj)
    if city.listings:
        price = metrics.price_flood(L, metrics.affected_neighborhoods(nbt))
    fz = data.load_fipezap(src, city)
    airbnb, airbnb_date = data.load_airbnb(src, city)
    change_nb = change_hex = None
    points = data.load_points(out, city, line)
    if points is not None:
        cnefe10 = data.load_cnefe_2010(src, out, city)
        change_nb, change_hex = change.build(points, cnefe10, cnefe, t, nb, airbnb)
    return CityData(
        city=city, nb=nb, unit=unit, outline=line, water=water, sidra=sidra, cnefe=cnefe, t=t, nbt=nbt, cnpj=cnpj,
        floods=floods, protection=protection, flood=flood,
        L=L, steps=steps, devs=devs, devs_table=devs_table, price=price,
        fz=metrics.fipezap(fz) if fz is not None else None, airbnb=airbnb, airbnb_date=airbnb_date,
        change_nb=change_nb, change_hex=change_hex)


def run_tables(d, out):
    t, city = out.tables, d.city
    ok = True
    if city.published:
        val = metrics.validate(d.t)
        val.to_csv(t / "validation.csv", index=False)
        for _, r in val.iterrows():
            print(f"  {'ok ' if r['ok'] else 'FAIL'} {r['check']}: published {r['published']}, computed {r['computed']}")
        ok = val["ok"].all()
    metrics.city_summary(d.t, flood=city.floods).to_csv(t / "city_summary.csv", index=False)
    bt = metrics.by_type(d.t, d.sidra)
    bt.to_csv(t / "validation_by_type.csv", index=False)
    for _, r in bt.iterrows():
        print(f"  {r['tipo']} não ocupados: estimativa {r['estimativa']:.0f}, IBGE {r['ibge']} ({r['dif_pct']:+.1f}%)")
    d.t.drop(columns="geometry").round(2).to_csv(t / "tracts.csv", index=False)
    d.nbt.to_csv(t / "neighborhoods.csv", index=False)
    metrics.cnpj_summary(d.cnpj).to_csv(t / "cnpj.csv", index=False)
    if city.floods and city.listings:
        args = (d.floods, d.t, d.cnefe, d.L, d.devs, d.cnpj)
        metrics.exposure_by_level(*args).to_csv(t / "exposure_by_level.csv", index=False)
        metrics.exposure_2024(*args).to_csv(t / "exposure_2024.csv", index=False)
    if city.listings:
        d.steps.to_csv(t / "listings_cleaning.csv", index=False)
        d.price.to_csv(t / "price_flood.csv", index=False)
        metrics.yields(d.price).to_csv(t / "yield_flood.csv", index=False)
        metrics.furnished(d.L).to_csv(t / "furnished.csv", index=False)
        d.devs_table.to_csv(t / "developments.csv", index=False)
        metrics.developments_summary(d.devs).to_csv(t / "developments_summary.csv", index=False)
    if d.fz is not None:
        d.fz.round({c: 3 for c in d.fz.columns if c != "data"}).to_csv(t / "fipezap.csv", index=False)
        metrics.fipezap_change(d.fz, figures.fipezap_ref(city)).to_csv(t / "fipezap_change.csv", index=False)
    if d.change_nb is not None:
        d.change_nb.round(2).to_csv(t / "change_neighborhoods.csv", index=False)
        d.change_hex.drop(columns="geometry").reset_index().round(2).to_csv(t / "change_h3.csv", index=False)
        tot = change.city_totals(d.change_nb, d.sidra)
        tot.to_csv(t / "change_city.csv", index=False)
        print(tot.to_string(index=False))
    if d.airbnb is not None and d.change_nb is not None:
        change.airbnb_by_year(d.airbnb, city.focus).to_csv(t / "airbnb_by_year.csv", index=False)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", nargs="+", default=["porto_alegre"],
                    help=f"cities: {', '.join(cities.REGISTRY)} or an IBGE code (default: porto_alegre)")
    ap.add_argument("--only", nargs="+", choices=["tables", "figures", "almeida2025", "brasil"])
    ap.add_argument("--fig", nargs="+", help="figure names to draw (default: all)")
    ap.add_argument("--theme", nargs="+", choices=["chapter", "brand"], default=["chapter", "brand"])
    args = ap.parse_args()
    steps = args.only or ["tables", "figures", "almeida2025"]
    ok = True
    if "brasil" in steps:
        print("brasil: real-estate developers in every municipality")
        developers.run(config.sources(), config.outputs())
        if args.only and set(args.only) == {"brasil"}:
            return
    for key in args.city:
        city = cities.resolve(key, config.sources())
        src, out = config.load(city)
        print(f"{city.name}: loading inputs")
        d = build(src, out, city)
        if "tables" in steps:
            print("tables")
            ok = run_tables(d, out) and ok
        if "figures" in steps:
            print("figures")
            for theme in args.theme:
                figures.draw_all(d, out.figures, theme, args.fig)
        if "almeida2025" in steps and city.published:
            print("almeida2025")
            r = almeida2025.build(d, src, out)
            almeida2025.run_tables(d, r, out)
            almeida2025.run_figures(d, r, out.figures, args.theme, args.fig)
        print(f"done -> {out.tables.parent.parent}/<tables|figures>/{city.slug}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
