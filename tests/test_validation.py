"""The census tables must reproduce the count published in Almeida, Faccin & Campos (2025)
(needs sources_dir; skipped without config)."""
import pytest

from financialization import cities, config, data, metrics

CFG = config.ROOT / "config" / "config.local.json"
pytestmark = pytest.mark.skipif(not CFG.exists(), reason="config/config.local.json not set")


@pytest.fixture(scope="module")
def poa():
    city = cities.resolve("porto_alegre", config.sources())
    src, out = config.load(city)
    return city, src, out


@pytest.fixture(scope="module")
def tracts(poa):
    city, src, out = poa
    return data.load_tracts(src, out, city)


def test_published_counts(tracts):
    val = metrics.validate(tracts)
    assert val["ok"].all(), val[~val["ok"]].to_string()


def test_cnefe_dwellings_match_census(poa, tracts):
    city, src, out = poa
    cnefe = data.load_cnefe(src, out, city)
    assert len(metrics.dwellings(cnefe)) == tracts["dp"].sum()


def test_sidra_matches_tracts(poa, tracts):
    """SIDRA 4711 and the tract table give the same occupied and private dwellings."""
    city, src, _ = poa
    s = data.load_sidra(src, city)
    assert s["dp"] == tracts["dp"].sum() and s["vago"] + s["ocasional"] == s["nao_ocup"]
