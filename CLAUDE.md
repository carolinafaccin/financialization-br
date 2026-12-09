# CLAUDE.md

Read the README for what the pipeline does and how to run it. This file is about where code goes.

## Module boundaries

- `data.py` only reads and validates: it opens the inputs in `sources_dir`, keeps the city's rows, cleans and checks them (types, coordinates, duplicates, the listing cleaning steps) and caches the extracts in `outputs_dir/cache/<city>`. No indicators, no rates, no figures.
- `metrics.py` (and `change.py`, for 2000–2022) only calculates: it takes data frames and returns data frames. It does not open files in `sources_dir` and does not draw. Constants it shares with `data.py` (such as `FLOOD_2024`) are imported from there.
- `figures.py` only draws: it takes what `metrics.py` computed and turns it into a figure. When a figure needs a number that is not yet in `CityData`, the calculation goes into `metrics.py` and the figure calls it; it is not written inline in the figure.
- `pipeline.py` wires them together: `build()` calls `data` and `metrics` and returns a `CityData`, `run_tables()` writes the tables and `figures.draw_all()` draws.
- `almeida2025.py` (the retrospective of the 2025 paper, Porto Alegre only) and `developers.py` (the national run, `--only brasil`) are closed analyses that read, compute and draw in one module. New city analyses do not follow that pattern: they go into `data`, `metrics` and `figures`.

## CityData

- `build()` returns a `CityData` (`pipeline.py`), not a dictionary. Every field is declared there, with a comment on what it holds.
- The fields of the national inputs (census, CNEFE, SIDRA, CNPJ) are always set. The fields of the local inputs (floods, listings, FipeZAP, Inside Airbnb, the 2000–2022 change) are `None` where the city lacks the input, and the comment above each group says why. Code that reads one of them checks for `None` first; `figures._has` does it for the figures.
- A new result shared by the tables and the figures is a new field of `CityData`, set in `build()`. Do not attach attributes to a `CityData` from outside `build()`. What only one figure needs stays in that figure, computed by a function of `metrics.py`; what several figures derive from the same city is cached in `figures.py` (`functools.lru_cache(maxsize=1)` on a function of `d`, as `_hexes`).
- Results of `almeida2025.py` live in its own `Retrospective`, not in `CityData`.

## City

- `City` (`cities.py`) describes what is local to a city: its neighborhood map, the inputs it has, the names written on its maps.
- A new field of `City` must serve more than one city. If only one city needs a setting, solve it in the data (a local input in `sources_dir`) or in a parameter of the function that uses it, not as a field that every other city carries empty. The flags that today exist only for Porto Alegre (`floods`, `listings`, `published`) describe inputs that other cities can gain.

## Checking a change

- A refactor must not change the outputs. Run Porto Alegre before and after (`python pipeline.py --only tables almeida2025 --theme chapter`) and compare `outputs_dir/tables/porto_alegre` byte by byte (`diff -r`).
- `pytest` runs the tests in `tests/`.
