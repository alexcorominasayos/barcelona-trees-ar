"""
API that identifies the species of a Barcelona street tree from a photo.

Usage (from the project folder, with the virtual environment activated):
    python src/api.py

Then open http://localhost:5000/docs to try it from the browser.
The Unity app and the Streamlit panel send a photo to POST /process
and get back a JSON with the most likely species.
"""
import io
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent      # project folder, wherever the terminal is
MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_finetuned.keras"
SPECIES_INFO_PATH = PROJECT_ROOT / "data" / "species_info.csv"
IMG_SIZE = (224, 224)       # same size as in training
SURE_THRESHOLD = 0.70       # on validation, answers at least this sure were right 88% of the time

# Common names and number of trees of each species, from the Barcelona inventory (notebook 01)
species_info = pd.read_csv(SPECIES_INFO_PATH, index_col="species")
# The model's outputs follow the alphabetical order of the photo folders, as in training
CLASS_NAMES = sorted(species_info.index)

app = FastAPI(title="Barcelona Trees API")
model = keras.models.load_model(MODEL_PATH)   # loaded once, when the server starts


def prepare(image_bytes):
    """Turn the bytes of a photo into what the model expects: a batch of one 224x224 RGB image."""
    image = Image.open(io.BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image)        # phone photos: apply the rotation saved in the file
    image = image.convert("RGB")                  # same colour mode as in training
    array = np.asarray(image, dtype="float32")    # pixel values 0-255; the model rescales them itself
    # Crop the centre to a square and resize, like crop_to_aspect_ratio=True in training
    array = keras.preprocessing.image.smart_resize(array, IMG_SIZE)
    return np.expand_dims(array, axis=0)          # the model works on batches: shape (1, 224, 224, 3)


def describe(index, probability):
    """Name, common names, number of trees and probability of one species, ready for the JSON answer."""
    name = CLASS_NAMES[index]
    info = species_info.loc[name]
    return {
        "species": name.replace("_", " "),
        "common_name_es": info["name_es"],
        "common_name_ca": info["name_ca"],
        "trees_in_barcelona": int(info["trees_in_barcelona"]),
        "confidence": round(float(probability), 3),
    }


@app.get("/")
def health():
    """Quick check that the server is running."""
    return {"status": "ok", "species": len(CLASS_NAMES)}


@app.post("/process")
async def process(file: UploadFile = File(...)):
    """Receive a photo (JPEG or PNG) and return the most likely species and the top 3."""
    try:
        batch = prepare(await file.read())
    except Exception:
        raise HTTPException(status_code=400, detail="The file is not a valid image")
    probs = model.predict(batch, verbose=0)[0]     # one probability per species
    top3 = np.argsort(probs)[::-1][:3]             # positions of the 3 highest probabilities
    return {
        **describe(top3[0], probs[top3[0]]),       # the best answer, at the top level of the JSON
        "sure": bool(probs[top3[0]] >= SURE_THRESHOLD),   # False: the app should suggest a closer photo
        "top3": [describe(i, probs[i]) for i in top3],
    }


if __name__ == "__main__":
    # host 0.0.0.0: also reachable from other devices on the same Wi-Fi (the phone with Unity)
    uvicorn.run(app, host="0.0.0.0", port=5000)