"""
Download MORE iNaturalist photos of the 15 species: only observations that
were not in the first download, so no photo is repeated and the photos
deleted while cleaning do not come back.

Usage (from the project folder, with the virtual environment activated):
    python src/download_more_inaturalist.py

Saves the new photos in data/raw/inaturalist_extra/<species>/, apart from
the first ones so they can be cleaned by hand, and a CSV with the author,
license and location of each new photo.
"""
import pandas as pd

# Reuse the settings and functions of the first download script (same folder)
from download_inaturalist import SPECIES, PROJECT_ROOT, search_photos, download

EXTRA_PER_SPECIES = 500   # new photos per species (about 800 per species in total)
FIRST_CSV = PROJECT_ROOT / "data" / "raw" / "inaturalist" / "inaturalist_photos.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "inaturalist_extra"

if __name__ == "__main__":
    # Every observation of the first download, including the ones deleted while cleaning
    known_ids = set(pd.read_csv(FIRST_CSV)["observation_id"])
    print("Observations already downloaded:", len(known_ids))

    all_photos = []
    for species, inat_name in SPECIES.items():
        photos = search_photos(inat_name, EXTRA_PER_SPECIES, skip_ids=known_ids)
        print(f"{species}: {len(photos)} new photos")
        download(photos, OUTPUT_DIR / species.replace(" ", "_"))
        for p in photos:
            p["species"] = species
        all_photos.extend(photos)

    # Author, license, etc. of every new photo, in its own CSV (the first one is not touched)
    pd.DataFrame(all_photos).to_csv(OUTPUT_DIR / "inaturalist_extra_photos.csv", index=False)
    print("Done:", len(all_photos), "new photos in total")