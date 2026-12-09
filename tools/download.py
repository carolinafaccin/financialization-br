"""Download the inputs this repository adds to sources_dir, writing the manifest of each product.

    python tools/download.py sidra                     # SIDRA 4711 and 9866, every municipality (Census 2022)
    python tools/download.py airbnb rio-de-janeiro     # latest Inside Airbnb snapshot of a city

- SIDRA 4711 (dwellings by kind: occupied, vacant, occasional use) and 9866 (dwellings not occupied by
  kind and type) at municipality level -> ibge/censo/domicilios_municipais_sidra/t0/
- Inside Airbnb (CC BY 4.0) listings, reviews and neighbourhoods of the latest snapshot listed on
  insideairbnb.com/get-the-data -> inside_airbnb/anuncios/<cidade>/<date>/t0/

Files already downloaded are kept. Each run appends to _docs/manifesto_download.csv of the product.
"""
import csv
import gzip
import re
import sys
import urllib.request
from datetime import date
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from financialization import config  # noqa: E402

UA = {"User-Agent": "financialization-br (pesquisa academica) - dados publicos"}
SIDRA = {
    "4711": "https://servicodados.ibge.gov.br/api/v3/agregados/4711/periodos/2022/variaveis/617"
            "?localidades=N6[all]&classificacao=3[9697,2504,59998,60001,60002,60003,2505]",
    "9866": "https://servicodados.ibge.gov.br/api/v3/agregados/9866/periodos/2022/variaveis/13063"
            "?localidades=N6[all]&classificacao=3[486,487]|125[2932,6815,121264,3247]",
}
# (all categories of every municipality in one call returns HTTP 500: only the categories used here)
AIRBNB_INDEX = "https://insideairbnb.com/get-the-data/"
AIRBNB_FILES = ["data/listings.csv.gz", "data/reviews.csv.gz", "visualisations/neighbourhoods.geojson"]


def _get(url, dest):
    if dest.exists():
        return dest.stat().st_size, False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(part, "wb") as f:
        if r.headers.get("Content-Encoding") == "gzip":  # the IBGE API compresses the transfer
            f.write(gzip.decompress(r.read()))
        else:
            while block := r.read(1 << 20):
                f.write(block)
    part.rename(dest)
    return dest.stat().st_size, True


def _manifest(docs, rows):
    docs.mkdir(parents=True, exist_ok=True)
    path = docs / "manifesto_download.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["url", "caminho", "bytes", "baixado_em"])
        w.writerows(rows)


def sidra(src):
    base = src / "ibge" / "censo" / "domicilios_municipais_sidra"
    rows = []
    for table, url in SIDRA.items():
        dest = base / "t0" / f"sidra_tabela_{table}_2022.json"
        size, new = _get(url, dest)
        print(f"  {dest.name}: {size:,} bytes{'' if new else ' (já existia)'}")
        if new:
            rows.append([url, f"t0/{dest.name}", size, date.today().isoformat()])
    _manifest(base / "_docs", rows)


def airbnb(src, city):
    with urllib.request.urlopen(urllib.request.Request(AIRBNB_INDEX, headers=UA), timeout=120) as r:
        html = r.read().decode("utf-8")
    found = sorted(set(re.findall(rf"https://data\.insideairbnb\.com/brazil/(\w\w)/{re.escape(city)}/"
                                  rf"(\d{{4}}-\d\d-\d\d)/data/listings\.csv\.gz", html)))
    if not found:
        raise SystemExit(f"Inside Airbnb não lista {city} no Brasil")
    uf, snap = found[-1]
    base = src / "inside_airbnb" / "anuncios" / city.replace("-", "_").replace("ã", "a")
    rows = []
    for f in AIRBNB_FILES:
        url = f"https://data.insideairbnb.com/brazil/{uf}/{quote(city)}/{snap}/{f}"
        dest = base / snap / "t0" / Path(f).name
        size, new = _get(url, dest)
        print(f"  {snap}/{dest.name}: {size:,} bytes{'' if new else ' (já existia)'}")
        if new:
            rows.append([url, f"{snap}/t0/{dest.name}", size, date.today().isoformat()])
    _manifest(base / snap / "_docs", rows)


if __name__ == "__main__":
    src, _ = config.load()
    what = sys.argv[1:]
    if not what or what[0] not in ("sidra", "airbnb"):
        raise SystemExit(__doc__)
    if what[0] == "sidra":
        sidra(src)
    else:
        for c in what[1:]:
            airbnb(src, c)
