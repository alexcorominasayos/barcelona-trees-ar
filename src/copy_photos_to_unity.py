"""
Copy the photos chosen for the Unity plaza into the Unity project and write their credits.

The photos come from the test set, so the model never saw them while training.
They are iNaturalist photos with Creative Commons licences, so each one is credited
to its author in unity/BarcelonaTreesAR/Assets/Photos/CREDITS.md.

Usage (from the project folder, with the virtual environment activated):
    python src/copy_photos_to_unity.py
"""
import shutil
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent      # project folder, wherever the terminal is
TEST_DIR = PROJECT_ROOT / "data" / "processed" / "images" / "test"
PHOTOS_CSV = PROJECT_ROOT / "data" / "raw" / "inaturalist" / "inaturalist_photos.csv"
UNITY_PHOTOS_DIR = PROJECT_ROOT / "unity" / "BarcelonaTreesAR" / "Assets" / "Photos"

# Test photos chosen with the Streamlit panel: the model is sure about these ten...
SURE_PHOTOS = [
    "Brachychiton_populneus/342674575.jpg",
    "Celtis_australis/395890991.jpg",
    "Cercis_siliquastrum/371847068.jpg",
    "Cupressus_sempervirens/339414124.jpg",
    "Jacaranda_mimosifolia/359370467.jpg",
    "Melia_azedarach/411119740.jpg",
    "Pinus_halepensis/404937949.jpg",
    "Pinus_pinea/403241059.jpg",
    "Platanus_x_acerifolia/318931248.jpg",
    "Quercus_ilex/412226377.jpg",
]
# ...and not sure about these two, to show the yellow "Not sure" answer in the demo
NOT_SURE_PHOTOS = [
    "Ligustrum_lucidum/407475612.jpg",
    "Pyrus_calleryana/409775698.jpg",
]


def licence_name(code):
    """Turn an iNaturalist licence code into its usual name: cc-by-nc -> CC BY-NC, cc0 -> CC0."""
    return "CC0" if code == "cc0" else "CC " + code[3:].upper()


# Author and licence of every photo of the first download, looked up by observation id
credits = pd.read_csv(PHOTOS_CSV).drop_duplicates("observation_id").set_index("observation_id")

UNITY_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
rows = []
for photo in SURE_PHOTOS + NOT_SURE_PHOTOS:
    species, file_name = photo.split("/")
    observation_id = int(Path(file_name).stem)        # the file name is the iNaturalist observation id
    new_name = f"{species}_{observation_id}.jpg"      # e.g. Platanus_x_acerifolia_318931248.jpg
    shutil.copy(TEST_DIR / species / file_name, UNITY_PHOTOS_DIR / new_name)

    info = credits.loc[observation_id]
    link = f"https://www.inaturalist.org/observations/{observation_id}"
    rows.append(f"| {new_name} | *{species.replace('_', ' ')}* | {info['author']} "
                f"| {licence_name(info['license'])} | [{observation_id}]({link}) |")

# Credits file next to the photos, as a Markdown table that GitHub shows nicely
lines = [
    "# Photo credits",
    "",
    "Photos of the plaza scene, from the test set of the model. They come from "
    "[iNaturalist](https://www.inaturalist.org/) and are used under each author's "
    "Creative Commons licence.",
    "",
    "| File | Species | Author | Licence | Observation |",
    "| --- | --- | --- | --- | --- |",
    *rows,
]
(UNITY_PHOTOS_DIR / "CREDITS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Copied {len(rows)} photos and wrote CREDITS.md in {UNITY_PHOTOS_DIR}")
