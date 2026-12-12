"""
API that identifies the species of a Barcelona street tree from a photo.

Usage (from the project folder, with the virtual environment activated):
    python src/api.py

Then open http://localhost:5000/docs (Swagger UI) or http://localhost:5000/redoc (ReDoc)
to read the documentation and try every endpoint from the browser.

Endpoints:
    GET  /                 is the server running?
    POST /process          send a photo (form field "file") and get the species as JSON.
                           Optional form fields "lat" and "lon": the user's location, to
                           combine the photo with the trees of the inventory around them
    GET  /species          the 15 species the model knows (?sort=trees or ?sort=name)
    GET  /species/{name}   one species, for example /species/Celtis_australis

The Unity app and the Streamlit panel both send their photos to POST /process.
"""
import asyncio
import io
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import keras
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from sklearn.neighbors import KDTree

# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent      # project folder, wherever the terminal is
MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_finetuned.keras"
SPECIES_INFO_PATH = PROJECT_ROOT / "data" / "species_info.csv"
IMG_SIZE = (224, 224)            # same size as in training
SURE_THRESHOLD = 0.70            # on validation, answers at least this sure were right 88% of the time
                                 # (94% when the location is added, notebook 05)
MAX_BYTES = 10 * 1024 * 1024     # 10 MB: more than any phone photo, and it keeps the server's memory safe

# Location: Barcelona's tree inventory (Open Data BCN), the same three files as notebooks 01 and 05.
# They are not in Git (see data/README.md). Without them the API still works, using the photo only
RAW = PROJECT_ROOT / "data" / "raw"
INVENTORY_FILES = [RAW / "arbrat_viari.csv",    # street trees
                   RAW / "arbrat_zona.csv",     # trees in green zones
                   RAW / "arbrat_parcs.csv"]    # trees in parks
RADIUS_M = 30            # look for inventory trees up to 30 m around the user (chosen on validation, notebook 05)
LOCATION_WEIGHT = 4      # how much the map counts against the photo (chosen on validation, notebook 05)
ALPHA = 1                # every species gets 1 imaginary tree nearby, so the map never rules one out completely
# Latitude/longitude -> metres, as in notebook 05: a flat map around the centre of Barcelona.
# Over a few kilometres the error of treating the Earth as flat is tiny
LAT0, LON0 = 41.39, 2.17
M_PER_DEG_LAT = 111_320                                 # one degree of latitude is always ~111 km
M_PER_DEG_LON = 111_320 * np.cos(np.radians(LAT0))      # degrees of longitude shrink away from the equator

# uvicorn's logger writes our messages in the terminal with the same "INFO:" format as its own
# (it is called "uvicorn.error", but it is uvicorn's logger for every kind of message)
logger = logging.getLogger("uvicorn.error")

# Things the server loads once at start-up (see lifespan below) and then reuses in every request
loaded = {}


# ---------------------------------------------------------------------------
# 2. Response models (Pydantic): the agreement on the data
# ---------------------------------------------------------------------------
# Unity (JsonUtility) and Streamlit read these exact field names, so they are the
# "contract" between the API and its clients. Declaring them with Pydantic:
#   - shows the JSON in /docs and /redoc, with a description and an example for each field
#   - makes FastAPI check every answer before sending it (a field with the wrong type
#     becomes a clear error on the server instead of a strange bug in Unity)
# New fields can be added safely: JsonUtility simply ignores the fields it does not know.

class SpeciesInfo(BaseModel):
    """One of the 15 species the model knows, with data from the Barcelona tree inventory."""
    species: str = Field(description="Scientific name", examples=["Brachychiton populneus"])
    common_name_es: str = Field(description="Common name in Spanish", examples=["Árbol botella"])
    common_name_ca: str = Field(description="Common name in Catalan", examples=["Arbre ampolla"])
    trees_in_barcelona: int = Field(ge=0, description="Trees of this species in the city's street-tree inventory",
                                    examples=[6605])


class SpeciesGuess(SpeciesInfo):
    """A species and how likely the model thinks it is (it inherits the 4 fields of SpeciesInfo)."""
    confidence: float = Field(ge=0, le=1, description="Probability, from 0 to 1", examples=[0.85])


class ImageDetails(BaseModel):
    """Technical details of the photo the server received."""
    filename: str | None = Field(description="File name sent by the client", examples=["capture.jpg"])
    format: str | None = Field(description="Format detected by Pillow", examples=["JPEG"])
    width: int = Field(description="Width in pixels, after applying the phone's rotation", examples=[648])
    height: int = Field(description="Height in pixels", examples=[648])
    size_kb: float = Field(description="File size in kilobytes", examples=[61.4])


class NearbySpecies(BaseModel):
    """One species and how many of its trees the inventory has near the user."""
    species: str = Field(description="Scientific name", examples=["Platanus x acerifolia"])
    trees: int = Field(ge=0, description="Trees of this species within the radius", examples=[12])


class LocationDetails(BaseModel):
    """What the map added to the answer. Only present when the client sends lat and lon."""
    latitude: float = Field(examples=[41.3870])
    longitude: float = Field(examples=[2.1701])
    radius_m: int = Field(description="Inventory trees are searched within this distance", examples=[RADIUS_M])
    trees_nearby: int = Field(ge=0, description="Inventory trees of the 15 species within radius_m",
                              examples=[18])
    used: bool = Field(description="True if there were trees nearby, so the map was combined with the photo. "
                                   "False (for example outside Barcelona): the answer is the photo only")
    nearby_species: list[NearbySpecies] = Field(description="Most common species within radius_m, up to 3")
    photo_only: SpeciesGuess = Field(description="What the photo alone said, before adding the map")


class Prediction(SpeciesGuess):
    """Answer of POST /process: the best species at the top level, then the top 3 and some details."""
    sure: bool = Field(description=f"True if confidence >= {SURE_THRESHOLD}. "
                                   "If False, the apps suggest taking a closer photo of the leaves")
    top3: list[SpeciesGuess] = Field(description="The 3 most likely species, from most to least likely")
    image: ImageDetails
    processing_ms: int = Field(description="Time the server took to answer, in milliseconds", examples=[95])
    timestamp: str = Field(description="When the answer was made (server's local time)",
                           examples=["2026-12-06T18:30:00"])
    location: LocationDetails | None = Field(
        default=None, description="Only when lat and lon are sent and the server has the tree inventory "
                                  "(see GET /). The species, confidence and top3 above already include it")


class Status(BaseModel):
    """Answer of GET /: a quick check that the server is up."""
    status: str = Field(examples=["ok"])
    species: int = Field(description="Number of species the model knows", examples=[15])
    model: str = Field(description="Model file in use", examples=["mobilenetv2_finetuned.keras"])
    location: bool = Field(description="True if the tree inventory is loaded, so POST /process uses lat and lon")
    inventory_trees: int = Field(description="Inventory trees of the 15 species the server knows the place of",
                                 examples=[156000])


# ---------------------------------------------------------------------------
# 3. Start-up and shutdown (lifespan)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the server starts (the code before yield) and once when it stops (after yield)."""
    start = time.perf_counter()
    # Common names and number of trees of each species, from the Barcelona inventory (notebook 01)
    loaded["species_info"] = pd.read_csv(SPECIES_INFO_PATH, index_col="species")
    # The model's outputs follow the alphabetical order of the photo folders, as in training
    loaded["class_names"] = sorted(loaded["species_info"].index)
    loaded["model"] = keras.models.load_model(MODEL_PATH)
    # Where every tree of the 15 species is, ready to answer "which trees are near this point?"
    loaded["tree_index"], loaded["tree_labels"] = load_inventory(loaded["class_names"])
    # Warm-up: the first prediction is the slowest, because TensorFlow prepares its computation.
    # Make it now with a black image, so the first real photo does not have to wait
    loaded["model"].predict(np.zeros((1, *IMG_SIZE, 3), dtype="float32"), verbose=0)
    logger.info(f"Model ready in {time.perf_counter() - start:.1f} s. Docs at http://localhost:5000/docs")

    yield                        # the server answers requests while the lifespan waits here

    loaded.clear()               # the server is stopping (Ctrl+C): free the memory


app = FastAPI(
    title="Barcelona Trees API",
    description="Identifies the 15 most common street-tree species of Barcelona from a photo, "
                "ideally of the leaves. Model: MobileNetV2 fine-tuned with transfer learning. "
                "On 620 test photos it is right 69.4% of the time, and 90.8% within its top 3. "
                "Optionally, it combines the photo with the trees of Barcelona's inventory around the user "
                "(form fields lat and lon): in a simulation, 90.5% right and 99.5% within the top 3.",
    version="1.2.0",
    lifespan=lifespan,           # use the start-up and shutdown code above
)

# Not added on purpose (both appear in the course notes):
#   - CORS middleware: CORS only applies to JavaScript running inside a web browser. Unity (Editor,
#     desktop or phone app) and Streamlit (its Python server calls the API with requests) are not
#     browsers, so they do not need it. It would be needed for a Unity WebGL build.
#   - OAuth2 + JWT login: the API runs on a local network for a demo and stores no personal data.
#     A login would add a /token step to Unity and Streamlit and a secret key to keep out of Git.


# ---------------------------------------------------------------------------
# 4. Helper functions
# ---------------------------------------------------------------------------
def species_card(name):
    """Scientific name, common names and number of trees of one species, from species_info.csv."""
    info = loaded["species_info"].loc[name]
    return {
        "species": name.replace("_", " "),
        "common_name_es": info["name_es"],
        "common_name_ca": info["name_ca"],
        "trees_in_barcelona": int(info["trees_in_barcelona"]),
    }


def describe(index, probability):
    """The card of the species at position `index` of the model's output, plus its probability."""
    return {**species_card(loaded["class_names"][index]), "confidence": round(float(probability), 3)}


def open_image(image_bytes):
    """Open the bytes of a photo with Pillow. Returns the upright RGB image and its format."""
    image = Image.open(io.BytesIO(image_bytes))
    image_format = image.format                   # "JPEG", "PNG"... (read it now: the next lines lose it)
    image = ImageOps.exif_transpose(image)        # phone photos: apply the rotation saved in the file
    image = image.convert("RGB")                  # same colour mode as in training; decodes every pixel
    return image, image_format


def predict(image):
    """Turn an RGB photo into what the model expects and return one probability per species."""
    array = np.asarray(image, dtype="float32")    # pixel values 0-255; the model rescales them itself
    # Crop the centre to a square and resize, like crop_to_aspect_ratio=True in training
    array = keras.preprocessing.image.smart_resize(array, IMG_SIZE)
    batch = np.expand_dims(array, axis=0)         # the model works on batches: shape (1, 224, 224, 3)
    return loaded["model"].predict(batch, verbose=0)[0]


# --- Location helpers (the same formula as notebook 05) ---------------------
def base_species(name):
    """Same rule as notebook 01: keep genus + species (+ "x" for hybrids), drop the variety."""
    parts = name.replace("×", "x").split()
    if len(parts) >= 3 and parts[1] == "x":       # hybrids like "Platanus x acerifolia"
        return " ".join(parts[:3])
    return " ".join(parts[:2])


def to_metres(lat, lon):
    """Latitude/longitude -> metres east and north of the centre of Barcelona (one row per point)."""
    return np.column_stack([(np.asarray(lon) - LON0) * M_PER_DEG_LON,
                            (np.asarray(lat) - LAT0) * M_PER_DEG_LAT])


def load_inventory(class_names):
    """
    Read the inventory and keep the trees of the 15 species, with their place and class number.
    Returns (KDTree, labels), or (None, None) if the files are missing: then lat and lon are ignored.
    A KDTree sorts the points by position, so finding the trees within 30 m of a point takes
    microseconds instead of measuring the distance to every tree of the city.
    """
    if not all(f.exists() for f in INVENTORY_FILES):
        logger.warning("Tree inventory not found in data/raw: lat and lon will be ignored (photo only)")
        return None, None
    columns = ["cat_nom_cientific", "latitud", "longitud"]      # only what the location needs
    trees = pd.concat([pd.read_csv(f, usecols=columns) for f in INVENTORY_FILES], ignore_index=True)
    trees = trees.dropna()                                      # a tree without coordinates is no use here
    trees["species"] = trees["cat_nom_cientific"].apply(base_species).str.replace(" ", "_")
    trees = trees[trees["species"].isin(class_names)]           # only the species the model knows
    # Class number of each tree, in the same order as the model's outputs
    labels = trees["species"].map({name: i for i, name in enumerate(class_names)}).to_numpy()
    logger.info(f"Tree inventory ready: {len(trees):,} trees of the {len(class_names)} species")
    return KDTree(to_metres(trees["latitud"], trees["longitud"])), labels


def trees_around(lat, lon):
    """How many inventory trees of each species are within RADIUS_M of the point (one count per species)."""
    neighbours = loaded["tree_index"].query_radius(to_metres([lat], [lon]), r=RADIUS_M)[0]
    return np.bincount(loaded["tree_labels"][neighbours], minlength=len(loaded["class_names"]))


def add_location(probs, counts):
    """
    Combine the photo with the map (naive Bayes, notebook 05):
    score = probability from the photo x (share of the species among the trees nearby) ^ LOCATION_WEIGHT.
    The model was trained with class weights, so it has no favourite species of its own: the map
    brings in which species are common right here. The scores are scaled to add up to 1 again.
    """
    local_share = (counts + ALPHA) / (counts.sum() + ALPHA * len(counts))
    scores = probs * local_share ** LOCATION_WEIGHT
    return scores / scores.sum()


# ---------------------------------------------------------------------------
# 5. Endpoints
# ---------------------------------------------------------------------------
@app.get("/", response_model=Status, tags=["server"], summary="Check that the server is running")
def health():
    """Unity's connection test (ApiConnectionTest) calls this when the scene starts."""
    has_inventory = loaded["tree_index"] is not None
    return {"status": "ok", "species": len(loaded["class_names"]), "model": MODEL_PATH.name,
            "location": has_inventory,
            "inventory_trees": len(loaded["tree_labels"]) if has_inventory else 0}


@app.post(
    "/process",
    response_model=Prediction,       # the answer must have the shape of Prediction (section 2)
    tags=["model"],
    summary="Identify the tree species in a photo",
    responses={                      # documents the possible errors in /docs, next to the 200 answer
        400: {"description": "The file is empty or is not an image, or only one of lat and lon was sent"},
        413: {"description": "The file is larger than 10 MB"},
        422: {"description": "No form field called 'file', or lat/lon are not numbers in range "
                             "(FastAPI checks it by itself)"},
    },
)
async def process(
    file: UploadFile = File(description="Photo of the tree, JPEG or PNG"),
    # Optional form fields: a client that does not send them (like the Unity app) gets the photo-only
    # answer, exactly as before. ge/le: FastAPI answers 422 if a value is outside the range
    lat: float | None = Form(default=None, ge=-90, le=90, description="User's latitude, e.g. 41.3870"),
    lon: float | None = Form(default=None, ge=-180, le=180, description="User's longitude, e.g. 2.1701"),
):
    """
    Receive a photo and return the most likely species, whether the model is sure about it,
    and the 3 most likely species. The Unity app sends a capture of its viewfinder and the
    Streamlit panel sends the uploaded photo, both in the multipart form field "file".
    With lat and lon, the answer also takes into account which species grow within 30 m.
    """
    start = time.perf_counter()                   # to measure how long the answer takes

    # Step 0: a location needs both numbers
    if (lat is None) != (lon is None):
        raise HTTPException(status_code=400, detail="Send both lat and lon, or neither")

    # Step 1: check the type the client declares. A client that does not know the type sends
    # none or the generic "application/octet-stream": those pass, and step 3 checks the real content
    declared_type = file.content_type or "application/octet-stream"
    if not (declared_type.startswith("image/") or declared_type == "application/octet-stream"):
        raise HTTPException(status_code=400, detail=f"The file is not an image ({declared_type})")

    # Step 2: read the bytes. await: while they are read, the server can attend other requests.
    # Read one byte more than the limit at most: if that extra byte arrives, the file is too big
    contents = await file.read(MAX_BYTES + 1)
    await file.close()                            # free the temporary file FastAPI keeps for uploads
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="The file is empty")
    if len(contents) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="The file is larger than 10 MB")

    # Steps 3 and 4 keep the CPU busy: decoding a 12-megapixel phone photo and running the model
    # take about 0.1 s each. await alone does not free a busy CPU, so this work goes to a worker
    # thread with asyncio.to_thread, and meanwhile the server can answer other requests

    # Step 3: open it with Pillow. If Pillow cannot read it, it is not a valid image
    try:
        image, image_format = await asyncio.to_thread(open_image, contents)
    except Exception:                             # any error here means the bytes are not a usable image
        raise HTTPException(status_code=400, detail="The file could not be read as an image")

    # Step 4: ask the model for one probability per species
    probs = await asyncio.to_thread(predict, image)

    # Step 5 (only with lat and lon): combine the photo with the trees around the user
    location = None
    if lat is not None and loaded["tree_index"] is not None:
        counts = trees_around(lat, lon)           # trees of each species within RADIUS_M
        photo_probs = probs                       # keep what the photo alone said, to show it
        used = bool(counts.sum() > 0)             # no trees nearby (outside Barcelona...): photo only
        if used:
            probs = add_location(photo_probs, counts)
        photo_best = int(np.argmax(photo_probs))
        location = {
            "latitude": lat,
            "longitude": lon,
            "radius_m": RADIUS_M,
            "trees_nearby": int(counts.sum()),
            "used": used,
            "nearby_species": [{"species": loaded["class_names"][i].replace("_", " "), "trees": int(counts[i])}
                               for i in np.argsort(counts)[::-1][:3] if counts[i] > 0],
            "photo_only": describe(photo_best, photo_probs[photo_best]),
        }

    top3 = np.argsort(probs)[::-1][:3]            # positions of the 3 highest probabilities
    best = top3[0]

    # Step 6: build the answer. FastAPI checks it against Prediction and turns it into JSON
    answer = {
        **describe(best, probs[best]),            # the best answer, at the top level of the JSON
        "sure": bool(probs[best] >= SURE_THRESHOLD),   # False: the app suggests a closer photo
        "top3": [describe(i, probs[i]) for i in top3],
        "image": {
            "filename": file.filename,
            "format": image_format,
            "width": image.width,
            "height": image.height,
            "size_kb": round(len(contents) / 1024, 1),
        },
        "processing_ms": round((time.perf_counter() - start) * 1000),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "location": location,                     # None (null in JSON) without lat and lon
    }
    # One line per photo in the server's terminal, handy during the demo
    place = f", {location['trees_nearby']} trees within {RADIUS_M} m" if location else ""
    logger.info(f"{answer['species']} {answer['confidence']:.0%} in {answer['processing_ms']} ms "
                f"({file.filename}, {image.width}x{image.height}{place})")
    return answer


@app.get("/species", response_model=list[SpeciesInfo], tags=["species"],
         summary="List the 15 species the model knows")
def list_species(sort: Literal["trees", "name"] = "trees"):
    """
    The model can only answer one of these species (a closed set): a photo of any other tree
    gets the most similar one. Query parameter `sort`: "trees" (most common in Barcelona first,
    the default) or "name" (alphabetical). Any other value gets a 422 error automatically.
    """
    names = loaded["class_names"]                 # already in alphabetical order
    if sort == "trees":
        names = sorted(names, key=lambda name: loaded["species_info"].loc[name, "trees_in_barcelona"],
                       reverse=True)              # reverse=True: from most to fewest trees
    return [species_card(name) for name in names]


@app.get("/species/{name}", response_model=SpeciesInfo, tags=["species"],
         summary="Get one species by its scientific name",
         responses={404: {"description": "The model does not know that species"}})
def get_species(name: str):
    """
    Path parameter `name`: the scientific name, with spaces or underscores and in any case,
    for example "Celtis australis", "celtis_australis" or "CELTIS AUSTRALIS".
    """
    wanted = name.strip().replace(" ", "_").lower()   # the same spelling as in species_info.csv, lowercase
    for species in loaded["class_names"]:
        if species.lower() == wanted:
            return species_card(species)
    raise HTTPException(status_code=404, detail=f"'{name}' is not one of the 15 species. See GET /species")


if __name__ == "__main__":
    # host 0.0.0.0: also reachable from other devices on the same Wi-Fi (a phone with the Unity app)
    # No reload=True: it restarts the server every time a file is saved, and each restart loads
    # TensorFlow and the model again (30-60 s). Useful while writing code, not during a demo.
    uvicorn.run(app, host="0.0.0.0", port=5000)
