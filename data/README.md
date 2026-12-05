# Data

Data files are not stored in this repository because of their size. This is how to get them:

## 1. Barcelona tree inventory (Open Data BCN)
Download as CSV and save in `data/raw/` with these names:
- `arbrat_viari.csv`: [Street trees](https://opendata-ajuntament.barcelona.cat/data/en/dataset/arbrat-viari)
- `arbrat_zona.csv`: [Zone trees](https://opendata-ajuntament.barcelona.cat/data/en/dataset/arbrat-zona)
- `arbrat_parcs.csv`: [Park trees](https://opendata-ajuntament.barcelona.cat/data/en/dataset/arbrat-parcs)

License: CC BY 4.0, Ajuntament de Barcelona.

## 2. Pl@ntNet-300K metadata (only for the check in notebook 01)
`species_metadata.csv` and `plantnet300K_metadata.csv`, linked from the
[Pl@ntNet-300K repository](https://github.com/plantnet/PlantNet-300K).
Save them in `data/raw/plantnet/`.

## 3. iNaturalist photos
Downloaded with the project script:
    python src/download_inaturalist.py
Photos are saved in `data/raw/inaturalist/<species>/`, and the author and license
of each photo in `data/raw/inaturalist/inaturalist_photos.csv`.
Only research-grade observations with open licenses (CC0, CC BY and variants) are used.

The second download adds up to 500 more photos per species, skipping every
observation of the first one:
    python src/download_more_inaturalist.py
They are saved in `data/raw/inaturalist_extra/<species>/`, with their authors and
licences in `data/raw/inaturalist_extra/inaturalist_extra_photos.csv`.