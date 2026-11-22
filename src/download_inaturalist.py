"""
Download iNaturalist photos of the project's 15 tree species.

Usage (from the project folder, with the virtual environment activated):
    python src/download_inaturalist.py

Saves the photos in data/raw/inaturalist/<species>/ and a CSV with the
author, license and location of each photo, so they can be credited.
"""
import time               # pauses between requests
from pathlib import Path  # folder and file paths

import pandas as pd
import requests           # HTTP requests to the API

# --- Settings ---
# Name in the Barcelona inventory -> name used by iNaturalist
SPECIES = {
    "Platanus x acerifolia": "Platanus × hispanica",   # synonym used by iNaturalist
    "Celtis australis": "Celtis australis",
    "Tipuana tipu": "Tipuana tipu",
    "Styphnolobium japonicum": "Styphnolobium japonicum",
    "Pinus pinea": "Pinus pinea",
    "Melia azedarach": "Melia azedarach",
    "Brachychiton populneus": "Brachychiton populneus",
    "Ligustrum lucidum": "Ligustrum lucidum",
    "Jacaranda mimosifolia": "Jacaranda mimosifolia",
    "Cupressus sempervirens": "Cupressus sempervirens",
    "Pinus halepensis": "Pinus halepensis",
    "Cercis siliquastrum": "Cercis siliquastrum",
    "Quercus ilex": "Quercus ilex",
    "Pyrus calleryana": "Pyrus calleryana",
    "Ulmus pumila": "Ulmus pumila",
}
PHOTOS_PER_SPECIES = 300
# Project folder = two levels above this file (src/ -> project), wherever the terminal is
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "inaturalist"
API_URL = "https://api.inaturalist.org/v1/observations"
# Only openly licensed photos (can be used with attribution)
LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"


def search_photos(inat_name, n, skip_ids=()):
    """Query the API for research-grade observations of a species and return up to n photos.
    Observations whose id is in skip_ids are left out (for example, ones downloaded before)."""
    photos = []
    page = 1
    while len(photos) < n:
        params = {
            "taxon_name": inat_name,
            "quality_grade": "research",  # identification confirmed by the community
            "photos": "true",             # only observations with photos
            "photo_license": LICENSES,
            "per_page": 200,              # max results per request
            "page": page,
        }
        resp = requests.get(API_URL, params=params, timeout=30)
        resp.raise_for_status()           # stop if the API returns an error
        results = resp.json()["results"]
        if not results:                   # no more observations
            break
        for obs in results:
            if obs["id"] in skip_ids:     # already downloaded before: skip it
                continue
            photo = obs["photos"][0]      # only the first photo of each observation
            photos.append({
                "observation_id": obs["id"],
                "url": photo["url"].replace("square", "medium"),  # ~500 px version
                "license": photo["license_code"],
                "author": obs["user"]["login"],
                "location": obs.get("location"),  # "lat,lon" or empty
            })
            if len(photos) >= n:
                break
        page += 1
        time.sleep(1)  # 1 s pause: iNaturalist asks clients not to overload the API
    return photos


def download(photos, folder):
    """Download every photo in the list into the given folder."""
    folder.mkdir(parents=True, exist_ok=True)  # create the folder if needed
    for photo in photos:
        target = folder / f"{photo['observation_id']}.jpg"
        if target.exists():       # skip photos we already have
            continue
        r = requests.get(photo["url"], timeout=30)
        if r.ok:                  # only save successful downloads
            target.write_bytes(r.content)
        time.sleep(0.5)


if __name__ == "__main__":       # only runs when the script is executed directly
    all_photos = []
    for species, inat_name in SPECIES.items():
        photos = search_photos(inat_name, PHOTOS_PER_SPECIES)
        print(f"{species}: {len(photos)} photos")
        # Folder name with underscores instead of spaces: Platanus_x_acerifolia
        download(photos, OUTPUT_DIR / species.replace(" ", "_"))
        for p in photos:
            p["species"] = species
        all_photos.extend(photos)
    # Save author, license, etc. of every photo to a CSV
    pd.DataFrame(all_photos).to_csv(OUTPUT_DIR / "inaturalist_photos.csv", index=False)
    print("Done:", len(all_photos), "photos in total")