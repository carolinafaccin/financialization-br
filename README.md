# FINANCIALIZATION-BR

**Financialization of housing in Brazilian cities.** It started with Porto Alegre and runs for any municipality from its IBGE code (registered so far: Porto Alegre, Rio de Janeiro, Florianópolis and São Paulo). Data analyses for the papers led by Nicole Leal de Almeida on real-estate financialization in Porto Alegre:

- *Financeirização do espaço urbano e capitalismo de plataforma: produção imobiliária em Porto Alegre-RS* ([Almeida, Faccin & Campos, 2025](http://dx.doi.org/10.1590/2236-9996.2025-6469490-pt)), rebuilt retrospectively (`python pipeline.py --only almeida2025`: its tables and figures redone from the authors' data and the census);
- a book chapter on short-term rentals in Brazilian cities (Almeida & Faccin, 2027), on where the compact "investment" units of Porto Alegre are and how they are sold, in a city that flooded in May 2024.

Work in progress: figures and key results will be added here when the analysis is closed.

## How it works

```mermaid
flowchart LR
    A["IBGE Census 2010 and 2022<br/>tracts, CNEFE, SIDRA"] --> P
    E["BrazilPop points<br/>residents per address<br/>2000, 2010, 2022"] --> P
    D["FipeZAP index<br/>CNPJ (Receita Federal)"] --> P
    G["Inside Airbnb<br/>(Rio, São Paulo)"] --> P
    B["Flood extents<br/>(Possantti et al., 2024)"] --> P
    C["ZAP Imóveis + QuintoAndar<br/>(own collection, Oct 2026)"] --> P
    P["pipeline.py --city ..."] --> T["tables (CSV)"]
    P --> F["figures (PNG)"]
    P --> V["validation vs. the 2025 paper"]
```

Every city gets what its inputs allow. The census, CNEFE, population points, SIDRA and CNPJ inputs are national, so steps 1, 5 and 6 run anywhere (FipeZAP covers 56 cities); floods and listings (steps 2 to 4) exist only for Porto Alegre; the Airbnb step (7) runs where Inside Airbnb publishes the city. Local inputs (a city's own neighborhood map, the names on the maps, the area of the zoomed maps) are set in `src/financialization/cities.py`; a city not registered there takes the IBGE 2022 neighborhoods (or districts, where the IBGE has no neighborhoods, as in São Paulo).

1. **Dwellings not occupied.** Census 2022 tracts give occupied dwellings and all private dwellings; the difference is vacant plus occasional use (the tract tables do not split them). CNEFE 2022 addresses give the stock by type, so apartments not occupied are estimated per tract as CNEFE apartments minus occupied apartments. Tract totals are spread over the CNEFE addresses and summed in H3 cells (resolution 9, about 0.1 km²).
2. **Exposure to floods.** Every stock (dwellings, listings by typology, new developments, real-estate firms) is overlaid on the flood extents of Porto Alegre: historical estimates (1941 to 2023), May 2024 and simulations from 500 to 700 cm.
3. **Listings.** Asking prices for sale and rent (usable area of 15 to 1,000 m², the extreme 1% of R$/m² dropped at each end by transaction and typology), inside vs outside the May 2024 flood; the furnished flag stands in for short-term rental readiness.
4. **Developments.** ZAP listings of new developments, with developer and smallest unit ("compact" when up to 35 m²).
5. **Market.** FipeZAP sale index by bedrooms, rent index and rental yield; real-estate firms by activity from the CNPJ registry.
6. **Residents and dwellings, 2010 to 2022.** Residents and occupied dwellings of each census come from the weighted points behind the BrazilPop grids (each tract's count spread over its own addresses), so neighborhoods and H3 cells (resolution 8, about 0.7 km²) are summed the same way in both years. The change of residents splits into a part from occupied dwellings gained or lost and a part from household size. Dwellings not occupied in 2010 come from the 2010 CNEFE, which marks each dwelling as vacant or of occasional use; in 2022 only the municipal total splits them (SIDRA 4711).
7. **Airbnb.** Inside Airbnb listings of whole homes with a review in the last 12 months, per 100 private dwellings, by H3 cell and neighborhood, against the change of dwellings not occupied; listings by year of first review.

**Brazil: real-estate developers in every municipality** (`python pipeline.py --only brasil`). Every company registered with incorporação imobiliária (CNAE 4110-7/00) as main activity in the CNPJ registry of January 2026, all registration situations, by the municipality of its head office and the year it started: openings per year, active developers per municipality and per 100 thousand residents (Census 2022), by municipality size and legal form. Writes `tables/brasil/incorporadoras_*.csv` and figures 18 to 20 in `figures/brasil/`.

- 122.7 thousand developers (head offices) are active, out of 186.9 thousand ever opened (610 of the active ones have a municipality code that does not match the IBGE list, so the municipal tables add up to 122.1 thousand); openings peaked at 14,059 in 2024.
- Municipalities of 500 thousand residents or more hold half of the active developers (104 per 100 thousand residents); the capitals hold 43% (112 per 100 thousand); municipalities up to 20 thousand, 4%.
- São Paulo has 20.2 thousand (176 per 100 thousand), Curitiba 4.9 thousand (276), Belo Horizonte 3.9 thousand and Rio de Janeiro 3.3 thousand (54). Among the smaller ones, coastal Santa Catarina stands out (Itapema, 1,051 per 100 thousand).
- The CNPJ gives the head office address, not where the company builds; a developer per project (SPE) inflates the count where large firms open one company per building.

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp config/config.local.json.example config/config.local.json   # set the folders
python tools/download.py sidra                     # SIDRA tables of every municipality (once)
python tools/download.py airbnb rio-de-janeiro     # latest Inside Airbnb snapshot of a city
python pipeline.py                                 # Porto Alegre: tables + figures
python pipeline.py --city rio_de_janeiro florianopolis sao_paulo
python pipeline.py --city 4106902                  # any municipality, by its IBGE code (here Curitiba)
python pipeline.py --only figures --fig 05_map_flood_levels --theme chapter
python pipeline.py --only almeida2025                # retrospective of the 2025 paper
pytest                                             # unit tests + validation against the 2025 paper
```

`config/config.local.json` (gitignored) sets the folders:

| Key | Purpose |
|---|---|
| `sources_dir` | Raw-data catalog with the inputs of the table below; the path of each file under it is in `src/financialization/config.py` (and `cities.py`, `developers.py`, `almeida2025.py`) |
| `outputs_dir` | This project's outputs, one folder per city in each kind: `tables/<city>/`, `figures/<city>/`, `cache/<city>/` (the city's extracts of the big files, built on its first run) |
| `population_dir` | Population points, one folder per census year: `<year>/pontos_uf=<IBGE state code>.parquet` with `lon`, `lat` (SIRGAS 2000), `zona` (census tract), `tipo`, `w_pes` (residents) and `w_dom` (occupied private dwellings), for 2000, 2010 and 2022. Optional: without it, steps 6 and 7 are skipped |

Figures come in two themes with the same content: `figures/<city>/capitulo/` (plain palette, Open Sans, 300 dpi, for the book chapter) and `figures/<city>/lina-brand/` (the author's visual identity, for this README and the site).

## Data

No input is distributed with this repository: only the code, the four rebuilt figures of the 2025 paper (`docs/img/`) and, when the analysis closes, aggregated tables and figures. What each step needs and where it comes from:

| Input | Source | Public | Steps |
|---|---|---|---|
| Census 2022: tract aggregates, tract map and the CNEFE 2022 addresses | [IBGE](https://www.ibge.gov.br/) | yes | 1, 2, 6 |
| SIDRA tables 4711 and 9866 (dwellings by kind, every municipality) and 4714 (population 2022) | IBGE, SIDRA API (`python tools/download.py sidra` for 4711 and 9866) | yes | 1, 6, Brazil |
| Hydrography (water bodies, 2017) and municipal mesh (2024) | IBGE | yes | maps, Brazil |
| CNEFE 2010 with coordinates and the use of each address | built from the IBGE CNEFE 2010 for BrazilPop | not distributed | 6 |
| Population points of 2000, 2010 and 2022 (`population_dir`) | the points behind the BrazilPop grids, Possantti & Faccin (2026), [doi:10.5281/zenodo.22918300](https://doi.org/10.5281/zenodo.22918300) | the grids are on Zenodo; the points are not distributed | 6, 7 |
| Flood extents of the Guaíba basin (historical, May 2024, simulations) | Possantti et al. (2024), [doi:10.5281/zenodo.11177244](https://doi.org/10.5281/zenodo.11177244), CC BY 4.0 | yes | 2 to 4 |
| Neighborhoods of Porto Alegre (Lei Complementar 12.112/2016) | Prefeitura de Porto Alegre | yes | Porto Alegre maps |
| Listings of ZAP Imóveis and QuintoAndar, Porto Alegre, 6 October 2026 | own collection of the portals' public listing pages | not distributed | 3, 4 |
| FipeZAP sale and rent indices | [Fipe](https://www.fipe.org.br/) | yes | 5 |
| CNPJ registry: establishments (September 2026) for the cities; for Brazil, every establishment of CNAE divisions 41 and 68 in any registration situation (January 2026), with the companies' legal form and share capital | Receita Federal, open CNPJ data | yes | 5, Brazil |
| Inside Airbnb listings and reviews (Rio de Janeiro, São Paulo) | [Inside Airbnb](https://insideairbnb.com/get-the-data/), CC BY 4.0 (`python tools/download.py airbnb <city>`) | yes | 7 |
| Data of Almeida, Faccin & Campos (2025): Censo Imobiliário 2007–2015 (Sinduscon-RS), the authors' base of Melnick and Cyrela developments, price per m² by neighborhood (Agente Imóvel) and growth of dwellings by neighborhood | the paper's authors (`sources_dir/almeida2025`) | not distributed | `--only almeida2025` |

Steps 1 and 5 and the Brazil step need only public data. Steps 3 and 4 (and the exposure tables of step 2) need the listings, steps 6 and 7 the population points and the georeferenced CNEFE 2010, and `--only almeida2025` the paper's data.

## License

Code: GPL-3.0. Fonts in `assets/fonts`: Source Code Pro and Open Sans, both under the SIL Open Font License 1.1 (license files next to them). Data: see the table above; census, CNEFE, SIDRA and CNPJ data are public (IBGE, Receita Federal); the flood database (Possantti et al., 2024) and Inside Airbnb data are CC BY 4.0; BrazilPop (Possantti & Faccin, 2026) is on Zenodo; listings are asking prices collected from public portal pages and are not redistributed.
