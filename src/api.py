"""
API that identifies the species of a Barcelona street tree from a photo.

Usage (from the project folder, with the virtual environment activated):
    python src/api.py

Then open http://localhost:5000/docs (Swagger UI) or http://localhost:5000/redoc (ReDoc)
to read the documentation and try every endpoint from the browser.

Endpoints:
    GET  /                 is the server running?
    POST /process          send a photo (form field "file") and get the species as JSON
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
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent      # project folder, wherever the terminal is
MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_finetuned.keras"
SPECIES_INFO_PATH = PROJECT_ROOT / "data" / "species_info.csv"
IMG_SIZE = (224, 224)            # same size as in training
SURE_THRESHOLD = 0.70            # on validation, answers at least this sure were right 88% of the time
MAX_BYTES = 10 * 1024 * 1024     # 10 MB: more than any phone photo, and it keeps the server's memory safe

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


class Prediction(SpeciesGuess):
    """Answer of POST /process: the best species at the top level, then the top 3 and some details."""
    sure: bool = Field(description=f"True if confidence >= {SURE_THRESHOLD}. "
                                   "If False, the apps suggest taking a closer photo of the leaves")
    top3: list[SpeciesGuess] = Field(description="The 3 most likely species, from most to least likely")
    image: ImageDetails
    processing_ms: int = Field(description="Time the server took to answer, in milliseconds", examples=[95])
    timestamp: str = Field(description="When the answer was made (server's local time)",
                           examples=["2026-12-06T18:30:00"])


class Status(BaseModel):
    """Answer of GET /: a quick check that the server is up."""
    status: str = Field(examples=["ok"])
    species: int = Field(description="Number of species the model knows", examples=[15])
    model: str = Field(description="Model file in use", examples=["mobilenetv2_finetuned.keras"])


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
                "On 620 test photos it is right 69.4% of the time, and 90.8% within its top 3.",
    version="1.1.0",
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


# ---------------------------------------------------------------------------
# 5. Endpoints
# ---------------------------------------------------------------------------
@app.get("/", response_model=Status, tags=["server"], summary="Check that the server is running")
def health():
    """Unity's connection test (ApiConnectionTest) calls this when the scene starts."""
    return {"status": "ok", "species": len(loaded["class_names"]), "model": MODEL_PATH.name}


@app.post(
    "/process",
    response_model=Prediction,       # the answer must have the shape of Prediction (section 2)
    tags=["model"],
    summary="Identify the tree species in a photo",
    responses={                      # documents the possible errors in /docs, next to the 200 answer
        400: {"description": "The file is empty or is not an image"},
        413: {"description": "The file is larger than 10 MB"},
        422: {"description": "The request has no form field called 'file' (FastAPI checks it by itself)"},
    },
)
async def process(file: UploadFile = File(description="Photo of the tree, JPEG or PNG")):
    """
    Receive a photo and return the most likely species, whether the model is sure about it,
    and the 3 most likely species. The Unity app sends a capture of its viewfinder and the
    Streamlit panel sends the uploaded photo, both in the multipart form field "file".
    """
    start = time.perf_counter()                   # to measure how long the answer takes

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
    top3 = np.argsort(probs)[::-1][:3]            # positions of the 3 highest probabilities
    best = top3[0]

    # Step 5: build the answer. FastAPI checks it against Prediction and turns it into JSON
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
    }
    # One line per photo in the server's terminal, handy during the demo
    logger.info(f"{answer['species']} {answer['confidence']:.0%} in {answer['processing_ms']} ms "
                f"({file.filename}, {image.width}x{image.height})")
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
