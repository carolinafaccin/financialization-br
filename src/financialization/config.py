"""Paths: read from config/config.local.json (gitignored), like the other repositories.

- sources_dir    shared raw-data catalog (census, CNEFE, floods, listings, FipeZAP, CNPJ, SIDRA, Inside Airbnb)
- outputs_dir    this project's outputs, one folder per city in each kind: tables/<slug>, figures/<slug>
                 (with a folder per theme), cache/<slug> (the city's extracts of the big files)
- population_dir population points, one folder per census year (<year>/points_uf=<IBGE state code>.parquet,
                 columns lon, lat, zone, apartment, w_people, w_households; SIRGAS 2000): the census count of each tract spread
                 over its addresses, the points behind the BrazilPop grids (Possantti & Faccin, 2026,
                 doi:10.5281/zenodo.22918300). Optional: the 2010-2022 change analyses are skipped without it
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# National inputs in sources_dir ({uf} = IBGE state code, {sigla} = state abbreviation)
CENSUS = "ibge/censo/2022"
BASICO = f"{CENSUS}/agregados_por_setores/t0/basico_br/Agregados_por_setores_basico_BR_20250417.csv"
DOMICILIO1 = f"{CENSUS}/agregados_por_setores/t1/caracteristicas_domicilio1.csv"
RENDA = f"{CENSUS}/agregados_por_setores/t1/renda_responsavel.csv"
SETORES = f"{CENSUS}/setores_censitarios/t1/br_setores.gpkg"
CNEFE = f"{CENSUS}/cnefe/t0/{{uf}}_{{sigla}}.csv"
CNEFE_2010 = "ibge/censo/2010/cnefe/t2/uf={uf}.parquet"   # CNEFE 2010 georeferenced, with the use of each address
SIDRA = "ibge/censo/domicilios_municipais_sidra/t0/sidra_tabela_{table}_2022.json"
FLOODS = "possantti/inundacoes_rhguaiba_2024/t0/floods_rhguaiba_2024_db_v4.gpkg"
WATER = "ibge/hidrografia/2017/t0/hid_trecho_massa_dagua_a.shp"
FIPEZAP = "fipe/fipezap"
CNPJ = "receita_federal/cnpj/2026-09/t2/estabelecimentos/uf={sigla}"
CNPJ_EMPRESAS = "receita_federal/cnpj/2026-09/t1/empresas"
AIRBNB = "inside_airbnb/anuncios/{city}"
# In population_dir: weighted points of each census (one row per address, with residents and dwellings)
POINTS = "{year}/points_uf={uf}.parquet"


def _utf8_console():
    for s in (sys.stdout, sys.stderr):
        if s.encoding and s.encoding.lower() not in ("utf-8", "utf8"):
            s.reconfigure(encoding="utf-8")


def _cfg():
    _utf8_console()
    path = ROOT / "config" / "config.local.json"
    if not path.exists():
        raise SystemExit(f"Missing {path.name}: copy config/config.local.json.example and set the folders.")
    return json.loads(path.read_text(encoding="utf-8"))


def sources():
    return Path(_cfg()["sources_dir"])


def outputs():
    return Path(_cfg()["outputs_dir"])


def population():
    p = _cfg().get("population_dir")
    return Path(p) if p else None


class Out:
    """The city's output folders: out.tables, out.figures, out.cache (outputs_dir/<kind>/<slug>)."""

    def __init__(self, root, slug):
        self.root = root
        for kind in ("tables", "figures", "cache"):
            setattr(self, kind, root / kind / slug)
            getattr(self, kind).mkdir(parents=True, exist_ok=True)


def load(city):
    """Return (sources_dir, the city's output folders)."""
    cfg = _cfg()
    return Path(cfg["sources_dir"]), Out(Path(cfg["outputs_dir"]), city.slug)
