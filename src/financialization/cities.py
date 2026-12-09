"""The cities the pipeline runs for. Any Brazilian municipality works from its IBGE code: the census,
CNEFE, CNPJ, SIDRA and population-point inputs are national. A city in REGISTRY adds what is local: its own
neighborhood map, flood extents, listings, the names written on the maps and the area of the zoomed maps.

    cities.resolve("rio_de_janeiro", src)   # a registered city
    cities.resolve("4106902", src)          # any municipality (Curitiba), with the IBGE defaults
"""
import json
import unicodedata
from dataclasses import dataclass, field

import geopandas as gpd

UF = {"11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO", "21": "MA", "22": "PI",
      "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL", "28": "SE", "29": "BA", "31": "MG", "32": "ES",
      "33": "RJ", "35": "SP", "41": "PR", "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF"}

SIDRA_4711 = "ibge/censo/domicilios_municipais_sidra/t0/sidra_tabela_4711_2022.json"
SETORES = "ibge/censo/2022/setores_censitarios/t1/br_setores.gpkg"


@dataclass
class City:
    code: str                    # IBGE municipality code (7 digits)
    name: str
    slug: str                    # folder name in outputs_dir
    crs: int = 0                 # SIRGAS 2000 / UTM zone of the city (from its tracts when 0)
    neighborhoods: dict = None   # local map: dict(path=..., field=...); None: the IBGE 2022 neighborhoods
    floods: bool = False         # Possantti et al. (2024) flood extents (Porto Alegre only)
    listings: dict = None        # ZAP and QuintoAndar collections: portal -> folder, date
    fipezap: str = None          # city name in the FipeZAP series (default: the IBGE name, when FipeZAP has it)
    airbnb: str = None           # folder of the Inside Airbnb snapshots
    labels: list = field(default_factory=list)   # neighborhoods named on the city maps
    callouts_left_of: str = None  # name the labels outside the data, left of this neighborhood (over the lake)
    focus: list = field(default_factory=list)    # neighborhoods of the zoomed maps
    focus_name: str = None       # how the text calls the focus area
    water: str = "Corpos d'água"  # legend label of the water layer
    published: bool = False      # check the counts against Almeida, Faccin & Campos (2025)
    article: str = "de"          # "do Rio de Janeiro", "de São Paulo"

    @property
    def of(self):
        """'de São Paulo', 'do Rio de Janeiro'."""
        return f"{self.article} {self.name}"

    @property
    def uf(self):
        return self.code[:2]

    @property
    def sigla(self):
        return UF[self.uf]


POA_CENTER = ["Centro Histórico", "Floresta", "São Geraldo", "Navegantes", "Farrapos", "Humaitá", "Cidade Baixa",
              "Menino Deus", "Praia de Belas", "Azenha", "Santana", "Bom Fim", "Independência", "Moinhos de Vento",
              "Farroupilha", "São João", "Santa Cecília", "Rio Branco", "Auxiliadora", "Cristal", "Santa Tereza",
              "Medianeira", "Marcílio Dias"]

REGISTRY = {
    "porto_alegre": City(
        code="4314902", name="Porto Alegre", slug="porto_alegre", crs=31982,
        neighborhoods=dict(path="prefeituras_municipais/porto_alegre/bairros_2016/t0/Bairros_LC12112_16.shp",
                           field="NOME"),
        floods=True,
        listings=dict(zap="grupo_olx/zap_imoveis/anuncios/porto_alegre_rs",
                      quintoandar="quintoandar/anuncios/porto_alegre_rs", date="2026-10-06"),
        labels=["Navegantes", "Floresta", "Moinhos de Vento", "Centro Histórico", "Bom Fim", "Cidade Baixa",
                "Menino Deus", "Cristal"],
        callouts_left_of="Centro Histórico",
        focus=POA_CENTER, focus_name="área central", water="Lago Guaíba e rios", published=True),
    "rio_de_janeiro": City(
        code="3304557", name="Rio de Janeiro", slug="rio_de_janeiro", airbnb="rio_de_janeiro", article="do",
        labels=["Copacabana", "Barra da Tijuca", "Centro", "Tijuca", "Madureira", "Campo Grande", "Santa Cruz",
                "Recreio dos Bandeirantes", "Bangu", "Ilha do Governador"],
        focus=["Copacabana", "Leme", "Ipanema", "Leblon", "Lagoa", "Gávea", "Jardim Botânico", "Humaitá", "Botafogo",
               "Urca", "Flamengo", "Laranjeiras", "Cosme Velho", "Catete", "Glória", "Santa Teresa", "Centro", "Lapa",
               "São Conrado", "Vidigal", "Rocinha"],
        focus_name="Zona Sul e Centro"),
    "florianopolis": City(
        code="4205407", name="Florianópolis", slug="florianopolis",
        labels=["Centro", "Canasvieiras", "Ingleses Centro", "Jurere Leste", "Lagoa", "Campeche", "Trindade",
                "Barra da Lagoa", "Ribeirão da Ilha", "Estreito"],
        focus=["Canasvieiras", "Jurere Leste", "Jurere Oeste", "Daniela", "Ponta das Canas", "Cachoeira do Bom Jesus",
               "Cachoeira do Bom Jesus Leste", "Lagoinha do Norte", "Ingleses Norte", "Ingleses Centro", "Ingleses Sul",
               "Santinho", "Canto do Lamim", "Vargem Pequena", "Vargem Grande", "Vargem do Bom Jesus", "Rio Vermelho",
               "Ratones", "Santo Antônio de Lisboa", "Cacupé", "Sambaqui"],
        focus_name="norte da ilha"),
    "sao_paulo": City(
        code="3550308", name="São Paulo", slug="sao_paulo", airbnb="sao_paulo",
        labels=["Sé", "República", "Pinheiros", "Itaim Bibi", "Moema", "Santo Amaro", "Tatuapé", "Santana",
                "Capão Redondo", "Itaquera", "Parelheiros", "Perus"],
        focus=["Sé", "República", "Bela Vista", "Consolação", "Santa Cecília", "Bom Retiro", "Liberdade", "Cambuci",
               "Pinheiros", "Jardim Paulista", "Itaim Bibi", "Vila Mariana", "Moema", "Perdizes", "Barra Funda",
               "Mooca", "Brás", "Pari", "Lapa", "Butantã", "Alto de Pinheiros", "Saúde", "Campo Belo", "Ipiranga",
               "Vila Leopoldina", "Jaguara", "Belém", "Água Rasa"],
        focus_name="centro expandido"),
}


def slugify(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return "_".join("".join(c if c.isalnum() else " " for c in s).split())


def _sidra_name(src, code):
    """'Curitiba - PR' -> 'Curitiba', from the SIDRA table already in sources_dir."""
    for v in json.loads((src / SIDRA_4711).read_text(encoding="utf-8")):
        for s in v["resultados"][0]["series"]:
            if s["localidade"]["id"] == code:
                return s["localidade"]["nome"].rsplit(" - ", 1)[0]
    raise SystemExit(f"Município {code} não está na tabela 4711 do SIDRA")


def _utm(src, code):
    """SIRGAS 2000 / UTM zone of the city's tracts: EPSG 31960 + zone in the south, 31954 + zone in the north."""
    g = gpd.read_file(src / SETORES, where=f"cd_mun = '{code}'", columns=["cd_setor"])
    w, s, e, n = g.to_crs(4674).total_bounds
    zone = int(((w + e) / 2 + 180) // 6) + 1
    return (31960 if (s + n) / 2 < 0 else 31954) + zone


def resolve(key, src):
    """City from a slug of REGISTRY, an IBGE code or a name ('São Paulo')."""
    key = str(key)
    by_code = {c.code: c for c in REGISTRY.values()}
    if key in REGISTRY:
        city = REGISTRY[key]
    elif key in by_code:
        city = by_code[key]
    elif key.isdigit() and len(key) == 7:
        name = _sidra_name(src, key)
        city = City(code=key, name=name, slug=slugify(name))
    elif slugify(key) in REGISTRY:
        city = REGISTRY[slugify(key)]
    else:
        raise SystemExit(f"Cidade desconhecida: {key}. Use um nome de {sorted(REGISTRY)} ou o código do IBGE.")
    if not city.crs:
        city.crs = _utm(src, city.code)
    return city
