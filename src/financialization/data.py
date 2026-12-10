"""Load the inputs from sources_dir for one city. The big national or state files are read once and the
city's extract is cached in outputs_dir/cache/<city>."""
import gzip
import io
import json

import geopandas as gpd
import numpy as np
import pandas as pd

from . import config as C

# Flood extents of Porto Alegre in the Possantti et al. (2024) database: layer -> (level at Cais Mauá in cm,
# label, kind). The historical ones are estimates and the others are hydraulic simulations, except May 2024.
FLOODS = {
    "poa_inundacao_2015_294cm": (294, "2015", "histórica"),
    "poa_inundacao_1967_313cm": (313, "1967", "histórica"),
    "poa_inundacao_2023_set_318cm": (318, "set. 2023", "histórica"),
    "poa_inundacao_2023_nov_346cm": (346, "nov. 2023", "histórica"),
    "poa_inundacao_1941_475cm": (475, "1941", "histórica"),
    "poa_inundacao_simulada_500cm": (500, "500 cm", "simulada"),
    "poa_inundacao_2024_530cm": (530, "maio 2024", "2024"),
    "poa_inundacao_simulada_550cm": (550, "550 cm", "simulada"),
    "poa_inundacao_simulada_600cm": (600, "600 cm", "simulada"),
    "poa_inundacao_simulada_650cm": (650, "650 cm", "simulada"),
    "poa_inundacao_simulada_700cm": (700, "700 cm", "simulada"),
}
FLOOD_2024 = "poa_inundacao_2024_530cm"
FLOOD_2024_SENTINEL = "rhguaiba_sentinel2_agua_obs_06-05-24_validada"
PROTECTION = "poa_sb_drenagem_protecao_linhas"

# CNEFE 2022: address kind and dwelling type
ESPECIE = {"1": "Domicílio particular", "2": "Domicílio coletivo", "3": "Estab. agropecuário", "4": "Estab. de ensino",
           "5": "Estab. de saúde", "6": "Outras finalidades", "7": "Edificação em construção", "8": "Estab. religioso"}
TIPO_DOMICILIO = {"101": "casa", "102": "casa de vila ou condomínio", "103": "apartamento", "104": "outro"}

# Listing typologies used in the analysis, in figure order (land and rural are left out)
TYPES = ["kitnet_studio", "flat", "apartamento", "cobertura", "casa_condominio", "casa"]
TYPE_LABEL = {"kitnet_studio": "Studio e kitnet", "flat": "Flat", "apartamento": "Apartamento",
              "cobertura": "Cobertura", "casa_condominio": "Casa em condomínio", "casa": "Casa"}
AREA = (15, 1000)        # m² of usable area accepted (same as the collection)
TRIM = (0.01, 0.99)      # quantiles of R$/m² dropped in each transaction × typology (same as the collection)
COMPACT_M2 = 35          # a development is "compact" when its smallest unit has up to this area

# Real-estate activities (CNAE 2.3 subclasses) -> group
CNAE = {
    "4110700": "Incorporação",
    "6810201": "Compra e venda de imóveis próprios",
    "6810202": "Aluguel de imóveis próprios",
    "6810203": "Compra e venda de imóveis próprios",  # loteamento de imóveis próprios
    "6462000": "Holdings",
    "6821801": "Corretagem e gestão",
    "6821802": "Corretagem e gestão",
    "6822600": "Corretagem e gestão",
    "5510801": "Hotéis e alojamento",
    "5510802": "Hotéis e alojamento",
    "5590699": "Hotéis e alojamento",
}

# A neighborhood map from the IBGE 2022 tracts needs the bairro name on most of them; otherwise (São Paulo,
# where the IBGE has no bairros) the districts are used
MIN_BAIRRO = 0.9


def _parquet(path, **kw):
    """read_parquet that survives the Google Drive file stream: a file not yet on the disk sometimes fails with
    "Couldn't deserialize thrift"; reading its bytes first brings it down whole. A folder is read file by file."""
    if path.is_dir():
        return pd.concat([_parquet(f, **kw) for f in sorted(path.glob("*.parquet"))], ignore_index=True)
    try:
        return pd.read_parquet(path, **kw)
    except OSError:
        return pd.read_parquet(io.BytesIO(path.read_bytes()), **kw)


# --- base layers -------------------------------------------------------------------------------------

def _nome(s):
    """'JARDIM DO  SALSO' -> 'Jardim do Salso'."""
    s = " ".join(s.split()).title()
    for w in ("Do", "Da", "Dos", "Das", "De", "E"):
        s = s.replace(f" {w} ", f" {w.lower()} ")
    return s


def load_neighborhoods(src, city, tr):
    """Neighborhoods: the city's own map when REGISTRY has one (Porto Alegre: the 94 of Lei Complementar
    12.112/2016), else the IBGE 2022 tracts dissolved by bairro (or by district, see MIN_BAIRRO).
    Returns (neighborhoods, "bairros" or "distritos")."""
    if city.neighborhoods:
        b = gpd.read_file(src / city.neighborhoods["path"]).to_crs(city.crs)
        b["NOME"] = b[city.neighborhoods["field"]].map(lambda s: " ".join(s.split()).upper())
        b = b.dissolve("NOME", as_index=False)[["NOME", "geometry"]]
        b["nome"] = b["NOME"].map(_nome)
        return b, "bairros"
    named = tr["bairro_ibge"].notna() & (tr["bairro_ibge"].str.strip() != "")
    use_bairro = tr.loc[named, "pop"].sum() >= MIN_BAIRRO * tr["pop"].sum()
    name = tr["bairro_ibge"].where(named, tr["distrito_ibge"]) if use_bairro else tr["distrito_ibge"]
    b = tr.assign(nome=name.str.strip())[["nome", "geometry"]].dissolve("nome", as_index=False)
    b["NOME"] = b["nome"].str.upper()
    b["geometry"] = b.geometry.buffer(0)
    return b[["NOME", "nome", "geometry"]], "bairros" if use_bairro else "distritos"


def outline(nb):
    return gpd.GeoSeries([nb.union_all()], crs=nb.crs)


def load_water(src, out, city, line):
    """Water bodies (IBGE BC250), clipped around the city and cached."""
    cache = out.cache / "water.gpkg"
    if cache.exists():
        return gpd.read_file(cache)
    w, s, e, n = line.to_crs(4674).total_bounds
    g = gpd.read_file(src / C.WATER, bbox=(w - 0.1, s - 0.1, e + 0.1, n + 0.1)).to_crs(city.crs)[["geometry"]]
    g.to_file(cache)
    return g


def load_floods(src, out, city, line):
    """Flood extents within the city, one dissolved polygon per layer, plus the flood protection lines."""
    cache = out.cache / "floods.gpkg"
    if not cache.exists():
        rows = []
        bbox = tuple(line.to_crs(4326).total_bounds)
        for layer in list(FLOODS) + [FLOOD_2024_SENTINEL]:
            g = gpd.read_file(src / C.FLOODS, layer=layer, bbox=bbox if layer.startswith("rh") else None)
            geom = g.to_crs(city.crs).geometry.force_2d().make_valid().union_all().intersection(line.iloc[0])
            level, label, kind = FLOODS.get(layer, (530, "maio 2024 (Sentinel-2)", "observada"))
            rows.append(dict(layer=layer, nivel_cm=level, rotulo=label, tipo=kind, geometry=geom))
        gpd.GeoDataFrame(rows, crs=city.crs).to_file(cache, layer="floods")
        p = gpd.read_file(src / C.FLOODS, layer=PROTECTION).to_crs(city.crs)
        p["geometry"] = p.geometry.force_2d()
        p[["geometry"]].to_file(cache, layer="protection")
    return gpd.read_file(cache, layer="floods").set_index("layer"), gpd.read_file(cache, layer="protection")


# --- census 2022 by tract ------------------------------------------------------------------------------

def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def _city_rows(path, key, code, **kw):
    """Rows of a national CSV whose `key` column starts with the city code, read in chunks."""
    parts = []
    for chunk in pd.read_csv(path, dtype=str, chunksize=200_000, **kw):
        parts.append(chunk[chunk[key].str.startswith(code)])
    return pd.concat(parts, ignore_index=True)


def load_tracts(src, out, city):
    """Census tracts of the city with the counts used here.

    dp       private dwellings (occupied + vacant + occasional use), V0003
    dpo      occupied private dwellings, V0007
    nao_ocup dp - dpo: vacant + occasional use (the tract tables do not split them)
    pop      residents, V0001
    dppo, dppo_casa, dppo_vila, dppo_apto, dppo_1morador
             occupied permanent dwellings: all, houses, houses in villas or condominiums, apartments,
             one resident
    renda    mean monthly income of the household heads with income (R$), V06004
    """
    cache = out.cache / "tracts.gpkg"
    if cache.exists():
        return gpd.read_file(cache)
    b = _city_rows(src / C.BASICO, "CD_MUN", city.code, sep=";", encoding="latin-1",
                   usecols=["CD_SETOR", "CD_MUN", "NM_DIST", "NM_BAIRRO", "SITUACAO", "v0001", "v0003", "v0007"])
    b = b[b["CD_MUN"] == city.code].rename(columns={
        "CD_SETOR": "cd_setor", "NM_BAIRRO": "bairro_ibge", "NM_DIST": "distrito_ibge", "SITUACAO": "situacao",
        "v0001": "pop", "v0003": "dp", "v0007": "dpo"})
    d = _city_rows(src / C.DOMICILIO1, "cd_setor", city.code,
                   usecols=["cd_setor", "v00001", "v00017", "v00047", "v00048", "v00049"]).rename(
        columns={"v00001": "dppo", "v00017": "dppo_1morador", "v00047": "dppo_casa", "v00048": "dppo_vila",
                 "v00049": "dppo_apto"})
    r = _city_rows(src / C.RENDA, "cd_setor", city.code, usecols=["cd_setor", "v06004"]).rename(
        columns={"v06004": "renda"})
    t = b.merge(d, on="cd_setor", how="left").merge(r, on="cd_setor", how="left")
    for c in ["pop", "dp", "dpo", "dppo", "dppo_1morador", "dppo_casa", "dppo_vila", "dppo_apto", "renda"]:
        t[c] = _num(t[c])
    for c in ["pop", "dp", "dpo"]:
        t[c] = t[c].fillna(0)
    t["nao_ocup"] = t["dp"] - t["dpo"]
    g = gpd.read_file(src / C.SETORES, where=f"cd_mun = '{city.code}'", columns=["cd_setor"]).to_crs(city.crs)
    g = g.dissolve("cd_setor", as_index=False)  # a few tracts come in two rows
    g = g.merge(t.drop(columns="CD_MUN"), on="cd_setor", how="left")
    g.to_file(cache)
    return g


def load_sidra(src, city):
    """Municipal totals of the 2022 census (SIDRA): dwellings by kind (4711) and not occupied by type (9866)."""
    def values(table):
        out = {}
        for v in json.loads((src / C.SIDRA.format(table=table)).read_text(encoding="utf-8")):
            for r in v["resultados"]:
                key = tuple(list(c["categoria"].values())[0] for c in r["classificacoes"])
                for s in r["series"]:
                    if s["localidade"]["id"] == city.code:
                        out[key] = int(s["serie"]["2022"]) if s["serie"]["2022"].isdigit() else 0
        return out

    a, b = values("4711"), values("9866")
    vago, ocas = "Domicílio particular permanente não ocupado - vago", \
        "Domicílio particular permanente não ocupado - de uso ocasional"
    return dict(
        dp=a[("Particular",)], dpp=a[("Particular permanente",)], ocupados=a[("Particular permanente ocupado",)],
        nao_ocup=a[("Particular permanente não ocupado",)], vago=a[("Particular permanente não ocupado - vago",)],
        ocasional=a[("Particular permanente não ocupado - uso ocasional",)],
        apto_vago=b[(vago, "Apartamento")], apto_ocasional=b[(ocas, "Apartamento")],
        casa_vago=b[(vago, "Casa")] + b[(vago, "Casa de vila ou em condomínio")],
        casa_ocasional=b[(ocas, "Casa")] + b[(ocas, "Casa de vila ou em condomínio")])


# --- CNEFE addresses ------------------------------------------------------------------------------------

def load_cnefe(src, out, city):
    """CNEFE 2022 addresses of the city (one row per address: dwelling, establishment, building site...)."""
    cache = out.cache / "cnefe.parquet"
    if not cache.exists():
        cols = ["cod_setor", "cod_municipio", "nom_seglogr", "num_endereco", "latitude", "longitude",
                "cod_especie", "cod_tipo_especi"]
        path = src / C.CNEFE.format(uf=city.uf, sigla=city.sigla.lower())
        c = _city_rows(path, "cod_municipio", city.code, sep=";", usecols=cols)
        c = c[c["cod_municipio"] == city.code].drop(columns="cod_municipio")
        c["latitude"], c["longitude"] = _num(c["latitude"]), _num(c["longitude"])
        c.to_parquet(cache)
    c = pd.read_parquet(cache)
    c["cod_setor"] = c["cod_setor"].str[:15]  # CNEFE codes end with a letter (P: final tract code)
    return gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c["longitude"], c["latitude"]), crs=4674).to_crs(city.crs)


def load_cnefe_2010(src, out, city):
    """CNEFE 2010 private dwellings of the city, georeferenced in the BrazilPop pipeline, with the condition of each one
    (occupied, vacant, occasional use, improvised): the only census that splits vacant from occasional use
    address by address."""
    cache = out.cache / "cnefe2010.parquet"
    if not cache.exists():
        c = _parquet(src / C.CNEFE_2010.format(uf=city.uf),
                            columns=["cod_mun", "cd_setor", "condicao_domicilio", "tipo_domicilio", "lon", "lat",
                                     "metodo"],
                            filters=[("cod_mun", "==", city.code)])
        c[c["condicao_domicilio"].notna()].drop(columns="cod_mun").to_parquet(cache)
    c = pd.read_parquet(cache)
    return gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c["lon"], c["lat"]), crs=4674).to_crs(city.crs)


# --- residents per address, 2000, 2010 and 2022 (BrazilPop points) --------------------------------------

YEARS = (2000, 2010, 2022)


def load_points(out, city, line):
    """Residents (w_people) and occupied permanent private dwellings (w_households) per address in each census, from the
    weighted points behind the BrazilPop grids (each tract's census count spread over its addresses).
    None when population_dir is not set."""
    bp = C.population()
    if bp is None:
        return None
    cache = out.cache / "population_points.parquet"
    if not cache.exists():
        w, s, e, n = line.to_crs(4674).total_bounds
        parts = []
        for year in YEARS:
            p = _parquet(bp / C.POINTS.format(year=year, uf=city.uf),
                                columns=["lon", "lat", "zone", "apartment", "w_people", "w_households"],
                                filters=[("lon", ">=", w - 0.05), ("lon", "<=", e + 0.05), ("lat", ">=", s - 0.05),
                                         ("lat", "<=", n + 0.05)])
            # zones of 2000 can be a subdistrict ("S" + code) or a run of tracts: the code comes after the letters
            p = p[p["zone"].str.replace(r"^[A-Z]+", "", regex=True).str.startswith(city.code)]
            parts.append(p.assign(ano=year))
        pd.concat(parts, ignore_index=True).to_parquet(cache)
    p = pd.read_parquet(cache)
    return gpd.GeoDataFrame(p, geometry=gpd.points_from_xy(p["lon"], p["lat"]), crs=4674).to_crs(city.crs)


# --- listings (ZAP Imóveis and QuintoAndar, collected from the portals' public pages) --------------------

def _t0(src, city, portal, transacao):
    return src / city.listings[portal] / transacao / city.listings["date"] / "t0" / "anuncios.jsonl.gz"


def _t0_extras(src, out, city):
    """From the raw listings: the furnished flag (both portals) and the ZAP developments (lançamentos)."""
    cache_f, cache_d = out.cache / "listings_furnished.parquet", out.cache / "developments.parquet"
    if cache_f.exists() and cache_d.exists():
        return pd.read_parquet(cache_f), pd.read_parquet(cache_d)
    furn, devs = [], []
    for transacao in ("venda", "aluguel"):
        with gzip.open(_t0(src, city, "zap", transacao), "rt", encoding="utf-8") as f:
            for line in f:
                a = json.loads(line)["anuncio"]
                am = a.get("amenities") or {}
                furn.append(("zap", str(a["id"]), transacao, "FURNISHED" in (am.get("values") or [])))
                if a.get("listingType") == "DEVELOPMENT":
                    co = (a.get("address") or {}).get("coordinates") or {}
                    areas = [x for x in (am.get("usableAreas") or []) if x]
                    beds = [x for x in (am.get("bedrooms") or []) if x is not None]
                    devs.append(dict(id=str(a["id"]), incorporadora=(a.get("propertyDeveloper") or {}).get("name"),
                                     empreendimento=a.get("condominiumName"),
                                     bairro=(a.get("address") or {}).get("neighborhood"),
                                     latitude=co.get("latitude"), longitude=co.get("longitude"),
                                     status=a.get("constructionStatus"),
                                     area_min=min(areas) if areas else np.nan, area_max=max(areas) if areas else np.nan,
                                     quartos_min=min(beds) if beds else np.nan, quartos_max=max(beds) if beds else np.nan,
                                     preco=((a.get("prices") or {}).get("sale") or {}).get("value")))
        with gzip.open(_t0(src, city, "quintoandar", transacao), "rt", encoding="utf-8") as f:
            for line in f:
                a = json.loads(line)["anuncio"]
                furn.append(("quintoandar", str(a["id"]), transacao, bool(a.get("isFurnished"))))
    furn = pd.DataFrame(furn, columns=["portal", "id", "transacao", "mobiliado"]).drop_duplicates(["portal", "id", "transacao"])
    devs = pd.DataFrame(devs).drop_duplicates("id")
    furn.to_parquet(cache_f)
    devs.to_parquet(cache_d)
    return furn, devs


def load_listings(src, out, city, nb):
    """Listings for rent and sale, cleaned as in the collection; returns (listings, cleaning steps).

    Adds `mobiliado` and `local_preciso` (the point is the address or the street, not the neighborhood
    centroid; only those enter the inside/outside-the-flood comparisons).
    """
    furn, _ = _t0_extras(src, out, city)
    parts = []
    for portal in ("zap", "quintoandar"):
        for transacao in ("venda", "aluguel"):
            parts.append(pd.read_parquet(src / city.listings[portal] / transacao / city.listings["date"] / "t1"
                                         / "anuncios.parquet"))
    df = pd.concat(parts, ignore_index=True)
    df["id"] = df["id"].astype(str)
    df = df.merge(furn, on=["portal", "id", "transacao"], how="left")
    df = df[df["latitude"].notna() & df["longitude"].notna()]
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs=4326).to_crs(city.crs)

    steps = [("Anúncios com coordenadas", len(g))]
    g = gpd.sjoin(g, nb[["nome", "geometry"]], how="inner", predicate="within").drop(columns="index_right")
    steps.append(("Dentro do município", len(g)))
    g = g[(g["transacao"] == "venda") | (g["periodo"] == "mensal")]
    steps.append(("Venda ou aluguel mensal", len(g)))
    key = g[["transacao", "tipologia", "preco", "area_util", "quartos"]].assign(
        x=g.geometry.x.round(-1), y=g.geometry.y.round(-1))
    g = g[~key.duplicated()]
    steps.append(("Sem duplicatas", len(g)))
    g = g[g["tipologia"].isin(TYPES) & g["preco"].notna() & g["area_util"].between(*AREA)].copy()
    steps.append((f"Residencial construído, {AREA[0]}–{AREA[1]} m²", len(g)))
    g["preco_m2"] = g["preco"] / g["area_util"]
    q = g.groupby(["transacao", "tipologia"])["preco_m2"]
    g = g[g["preco_m2"].between(q.transform("quantile", TRIM[0]), q.transform("quantile", TRIM[1]))].copy()
    steps.append(("R$/m² entre os percentis 1 e 99", len(g)))
    # QuintoAndar gives the street without the number; ZAP flags listings placed at the neighborhood
    g["local_preciso"] = g["geo_precisao"].isin(["endereco", "rua", "nao_informada"])
    return g, pd.DataFrame(steps, columns=["etapa", "anuncios"])


def load_developments(src, out, city):
    """ZAP listings of new developments (lançamentos), with developer and smallest/largest unit."""
    _, d = _t0_extras(src, out, city)
    d = d[d["latitude"].notna()]
    g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d["longitude"], d["latitude"]), crs=4326).to_crs(city.crs)
    g["compacto"] = g["area_min"] <= COMPACT_M2
    return g


# --- Inside Airbnb ---------------------------------------------------------------------------------------

AIRBNB_COLS = ["id", "host_id", "host_listings_count", "calculated_host_listings_count", "latitude", "longitude",
               "room_type", "property_type", "accommodates", "price", "minimum_nights", "availability_365",
               "number_of_reviews", "number_of_reviews_ltm", "first_review", "last_review", "estimated_occupancy_l365d"]


def load_airbnb(src, city):
    """Latest Inside Airbnb snapshot of the city: (listings, snapshot date), or (None, None).

    `inteiro`: the whole home is rented (room_type 'Entire home/apt'); `ativo`: at least one review in the
    last 12 months, the usual Inside Airbnb criterion for a listing in operation.
    """
    if not city.airbnb:
        return None, None
    base = src / C.AIRBNB.format(city=city.airbnb)
    snap = sorted(p.name for p in base.iterdir() if p.is_dir())[-1]
    head = pd.read_csv(base / snap / "t0" / "listings.csv.gz", nrows=0).columns
    a = pd.read_csv(base / snap / "t0" / "listings.csv.gz", usecols=[c for c in AIRBNB_COLS if c in head],
                    low_memory=False)
    for c in ("first_review", "last_review"):
        a[c] = pd.to_datetime(a[c], errors="coerce")
    a["price"] = pd.to_numeric(a["price"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    a["inteiro"] = a["room_type"] == "Entire home/apt"
    a["ativo"] = a["number_of_reviews_ltm"].fillna(0) > 0
    g = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(a["longitude"], a["latitude"]), crs=4326).to_crs(city.crs)
    return g, snap


# --- FipeZAP and CNPJ ----------------------------------------------------------------------------------

def load_fipezap(src, city):
    """FipeZAP monthly series of the city, residential (latest download); None when FipeZAP has no series."""
    t1 = sorted((src / C.FIPEZAP).glob("*/t1/fipezap_cidades.parquet"))[-1]
    f = pd.read_parquet(t1)
    f = f[(f["cidade"] == (city.fipezap or city.name)) & (f["segmento"] == "Imóveis residenciais")]
    return f.reset_index(drop=True) if len(f) else None


def load_cnpj(src, out, city):
    """Active establishments of the city in real-estate activities (CNPJ, Sept 2026), geocoded."""
    cache = out.cache / "cnpj_imobiliario.parquet"
    if not cache.exists():
        e = _parquet(src / C.CNPJ.format(sigla=city.sigla), filters=[("cod_municipio", "==", city.code)])
        e = e[e["cnae_principal"].isin(CNAE)]
        emp = _parquet(src / C.CNPJ_EMPRESAS, columns=["cnpj_basico", "natureza_juridica", "porte"],
                       filters=[("cnpj_basico", "in", e["cnpj_basico"].unique().tolist())])
        e = e.merge(emp.drop_duplicates("cnpj_basico"), on="cnpj_basico", how="left")
        e.to_parquet(cache)
    e = pd.read_parquet(cache)
    e["grupo"] = e["cnae_principal"].map(CNAE)
    e = e[e["lat"].notna() & (e["precisao"] != "municipio")]
    return gpd.GeoDataFrame(e, geometry=gpd.points_from_xy(e["lon"], e["lat"]), crs=4326).to_crs(city.crs)
